import json
import os
from typing import Dict, List

import torch
from torch.utils.data import Dataset

from .packet import load_packet
from .prompt import describe_objects, ego_accel, map_context_from_raw, scene_text_from_edump, scene_text_from_info, validate_reason


class ReasonPacketDataset(Dataset):
    """label jsonl rows  {"sample_token", "meta_action", "reason", ...}  +  <packet_dir>/<sample_token>.pt

    meta_source: which meta-action goes into the prompt
        "gt"   : rule applied to the GT trajectory (what the reason was written for)  -> default for training
        "pred" : rule applied to the model's own 1st-pass trajectory                   -> what inference will see
    with_objects: add 'Nearby objects: ...' text from detected agents (ablation lever)
    """

    def __init__(
        self,
        label_file: str,
        packet_dir: str,
        meta_source: str = "gt",
        with_objects: bool = False,
        lang: str = "en",
        object_topn: int = 5,
        validate: bool = True,
        max_samples: int = None,
    ):
        assert meta_source in ("gt", "pred")
        self.packet_dir, self.meta_source = packet_dir, meta_source
        self.with_objects, self.lang, self.object_topn = with_objects, lang, object_topn
        rows, n_missing, n_bad = [], 0, 0
        with open(label_file, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if not os.path.exists(os.path.join(packet_dir, f"{row['sample_token']}.pt")):
                    n_missing += 1
                    continue
                if validate and not validate_reason(row["reason"]):
                    n_bad += 1
                    continue
                rows.append(row)
        if max_samples:
            rows = rows[:max_samples]
        self.rows = rows
        self.stats = dict(kept=len(rows), missing_packet=n_missing, invalid_reason=n_bad)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx) -> Dict:
        row = self.rows[idx]
        pkt = load_packet(os.path.join(self.packet_dir, f"{row['sample_token']}.pt"))
        pred = int(pkt["meta_action"])
        gt = int(row["meta_action"])
        objects = None
        if self.with_objects:
            objects = describe_objects(pkt["agent_xy"], pkt["agent_labels"], pkt["agent_conf"], topn=self.object_topn)
        return {
            "sample_token": row["sample_token"],
            "scene": pkt["scene"].float(),
            "scene_mask": pkt["scene_mask"],
            "scene_type": pkt["scene_type"],
            "traj": pkt["traj"].float(),
            "meta_action": gt if self.meta_source == "gt" else pred,
            "gt_meta_action": gt,
            "pred_meta_action": pred,
            "objects": objects,
            "reason": row["reason"],
        }


class ReasonTextDataset(Dataset):
    """Text route: label jsonl rows + scene sentences (prompt.scene_text_from_info): current speed, route command, GT boxes.

    No packets / driving model needed, so the LM can be trained before the packet hook is in place.
    The GT future trajectory is not in the sentence (with_path=True brings the old format back for an ablation).
    speed: info['ego_status'][6] if the pkl has it, else the label row's "current_speed" (both m/s, same value).
    command: info['gt_ego_fut_cmd'], else the label row's "command".
    pred_meta_action == gt here (there is no 1st-pass trajectory in this source).
    """

    def __init__(self, label_file: str, info_pkl: str, validate: bool = True, max_samples: int = None, object_topn: int = 8,
                 with_path: bool = False, with_map: bool = True, map_info: dict = None, with_accel: bool = False):
        # with_accel: 'accel' (ego_status[0], m/s^2) in the Ego line (A plan, 2026-12-10). Missing -> 'accel unknown'.
        # map_info: raw HD-map distances by token (load_map_info). Given -> 'Map ahead' comes from it with the
        # command rule (map_context_from_raw) instead of the label's GT-cleaned map_context.
        import pickle

        by_token = {}
        for path in [info_pkl] if isinstance(info_pkl, str) else info_pkl:  # several pkls: tokens may sit in train or val
            with open(path, "rb") as f:
                data = pickle.load(f)
            infos = data["infos"] if isinstance(data, dict) else data
            by_token.update({info["token"]: info for info in infos})
        rows, texts, n_missing, n_bad, n_no_speed, n_no_map, n_no_accel = [], {}, 0, 0, 0, 0, 0
        use_raw = with_map and map_info is not None
        with open(label_file, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                info = by_token.get(row["sample_token"])
                if info is None:
                    n_missing += 1
                    continue
                if validate and not validate_reason(row["reason"]):
                    n_bad += 1
                    continue
                speed = row.get("current_speed")
                if info.get("ego_status") is None and speed is None:
                    n_no_speed += 1
                if use_raw:
                    raw = map_info.get(row["sample_token"])
                    n_no_map += raw is None
                    cmd = info["gt_ego_fut_cmd"] if info.get("gt_ego_fut_cmd") is not None else row.get("command")
                    mc = map_context_from_raw(raw, cmd)
                else:
                    n_no_map += with_map and "map_context" not in row
                    mc = row.get("map_context")
                if with_accel:
                    n_no_accel += ego_accel(info.get("ego_status")) != ego_accel(info.get("ego_status"))  # NaN
                texts[row["sample_token"]] = scene_text_from_info(
                    info, speed=speed, command=row.get("command"), topn=object_topn, with_path=with_path,
                    map_context=mc, with_map=with_map, with_accel=with_accel)
                rows.append(row)
        if max_samples:
            rows = rows[:max_samples]
        self.rows, self.texts = rows, texts
        self.stats = dict(kept=len(rows), missing_info=n_missing, invalid_reason=n_bad)
        if n_no_speed:  # labels made before current_speed was carried over: rerun prepare_reason_labels.py
            self.stats["no_speed"] = n_no_speed
        if n_no_map:  # label rows without map_context (rerun prepare_reason_labels.py) / tokens not in map_info
            self.stats["no_map_context"] = n_no_map
        if use_raw:
            self.stats["map_source"] = "map_info"
        if with_accel:  # frames without CAN bus (ego_status all zero) read 'accel unknown'
            self.stats["no_accel"] = n_no_accel

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx) -> Dict:
        row = self.rows[idx]
        meta = int(row["meta_action"])
        return {
            "sample_token": row["sample_token"],
            "text": self.texts[row["sample_token"]],
            "meta_action": meta,
            "gt_meta_action": meta,
            "pred_meta_action": meta,
            "objects": None,
            "reason": row["reason"],
        }


def load_edump(dump_dir: str, split: str = None) -> Dict[str, dict]:
    """model-E dump (tools/feasibility/lang_dump.py, exp/lang-dump) -> {sample_token: frame record}.

    dump_dir = the --out of lang_dump.py (index.json + <split>/<scene>.pkl), or the <split> folder itself.
    """
    import glob
    import pickle

    paths = sorted(glob.glob(os.path.join(dump_dir, split or "", "*.pkl")))
    if not paths and split is None:
        paths = sorted(glob.glob(os.path.join(dump_dir, "*", "*.pkl")))
    out = {}
    for p in paths:
        with open(p, "rb") as f:
            for rec in pickle.load(f):
                out[rec["sample_token"]] = rec
    return out


class EdumpTextDataset(Dataset):
    """Text route on the model-E dump: label jsonl rows + the scene text built from what E really sees
    (its speed, the command, its detections) with the same formatter as the training text.

    rule_meta: MetaActionHead rule on E's plan (plan "B" = after the risk reselection, driven; "A" = before), when
    meta_head is given -> eval compares it with the LM's own action on the same samples (rule vs LM).
    """

    def __init__(self, label_file: str, dump_dir: str, plan: str = "B", split: str = None, validate: bool = True,
                 max_samples: int = None, object_topn: int = 8, with_path: bool = False, meta_head=None,
                 with_map: bool = True, map_info: dict = None, with_accel: bool = False):
        # map_info: as in ReasonTextDataset, looked up by the frame's sample_token (same ego pose), with E's command
        frames = load_edump(dump_dir, split)
        if not frames:
            raise FileNotFoundError(f"no E dump frames (*.pkl) under {dump_dir}")
        rows, texts, rule, n_missing, n_bad, n_no_map = [], {}, {}, 0, 0, 0
        use_raw = with_map and map_info is not None
        with open(label_file, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                rec = frames.get(row["sample_token"])
                if rec is None:
                    n_missing += 1
                    continue
                if validate and not validate_reason(row["reason"]):
                    n_bad += 1
                    continue
                if use_raw:
                    raw = map_info.get(row["sample_token"])
                    n_no_map += raw is None
                    mc = map_context_from_raw(raw, rec["cmd"])
                else:
                    mc = row.get("map_context")
                texts[row["sample_token"]] = scene_text_from_edump(rec, topn=object_topn, plan=plan, with_path=with_path,
                                                                   map_context=mc, with_map=with_map,
                                                                   with_accel=with_accel)
                if meta_head is not None:
                    import numpy as np

                    traj = torch.as_tensor(np.asarray(rec[plan]["traj"], dtype=np.float32))  # [T, 2] positions
                    delta = torch.cat([traj[:1], traj[1:] - traj[:-1]], 0)
                    rule[row["sample_token"]] = int(meta_head(delta[None, None, None])["meta_action"][0, 0, 0])
                rows.append(row)
        if max_samples:
            rows = rows[:max_samples]
        self.rows, self.texts, self.rule = rows, texts, rule
        self.stats = dict(kept=len(rows), missing_frame=n_missing, invalid_reason=n_bad, frames=len(frames), plan=plan)
        if use_raw:
            self.stats.update(map_source="map_info", no_map_context=n_no_map)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx) -> Dict:
        row = self.rows[idx]
        meta = int(row["meta_action"])
        return {
            "sample_token": row["sample_token"],
            "text": self.texts[row["sample_token"]],
            "meta_action": meta,
            "gt_meta_action": meta,
            "pred_meta_action": meta,
            "objects": None,
            "reason": row["reason"],
        }


def collate_fn(items: List[Dict]) -> Dict:
    batch = {k: torch.stack([it[k] for it in items]) for k in ("scene", "scene_mask", "scene_type", "traj") if k in items[0]}
    for k in ("meta_action", "gt_meta_action", "pred_meta_action"):
        batch[k] = torch.tensor([it[k] for it in items], dtype=torch.long)
    for k in ("sample_token", "objects", "reason", "text"):
        if k in items[0]:
            batch[k] = [it[k] for it in items]
    return batch


def move_batch(batch: Dict, device) -> Dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
