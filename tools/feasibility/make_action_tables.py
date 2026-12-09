"""Action tables for feedback_action_eval.py (CPU only).

- val frame order = the built test dataset's data_infos (sorted, != raw pkl order)
- LM actions: work_dirs/language/nogt_8bit_s{0,1,2}/<--lm-file>, field lm_meta (nuScenes val = the LM's
  'test' split: eval_test.jsonl (answer inputs) / eval_test_edump.jsonl (E dump inputs); eval_val.jsonl is train)
  (tag 'lon+lat' in meta_action.py numbering: lat * 4 + lon)
- offline GT action of every frame: MetaActionHead on info gt_ego_fut_trajs (same as gt_meta_action)
- LM speed-confusion P(lm | gt, lm != gt, same lateral) pooled over the 3 seeds -> used to corrupt GT

  PYTHONPATH=. python tools/feasibility/make_action_tables.py --out work_dirs/feedback_ub/action_tables
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np
import torch

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="tools/feasibility/configs/recover_feedback_3090_gt.py")
ap.add_argument("--lang-root", default="/workspace/yujung/DistillDrive/work_dirs/language")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--lm-file", default="eval_test.jsonl", help="LM output on nuScenes val (eval_val.jsonl is a train hold-out)")
ap.add_argument("--tag", default="test")
ap.add_argument("--out", required=True)
args = ap.parse_args()

cfg = C.load_cfg(args.config)
from mmdet.datasets import build_dataset  # noqa: E402

from projects.mmdet3d_plugin.models.motion.meta_action import (  # noqa: E402
    LATERAL_NAMES, LONGITUDINAL_NAMES, MetaActionHead, gt_meta_action)

NL = len(LONGITUDINAL_NAMES)
TAG2IDX = {f"{lon}+{lat}": a * NL + o for a, lat in enumerate(LATERAL_NAMES) for o, lon in enumerate(LONGITUDINAL_NAMES)}
IDX2TAG = {v: k for k, v in TAG2IDX.items()}

t = cfg.data.test
t.test_mode = True
ds = build_dataset(t)
tokens = [i["token"] for i in ds.data_infos]
tok2frame = {tk: f for f, tk in enumerate(tokens)}
n = len(tokens)

# offline GT action, same function / thresholds as the gt feedback mode
_lp = cfg.model.head.motion_plan_head.lang_packet_cfg  # the model's own meta head thresholds
meta_head = MetaActionHead(ego_fut_ts=_lp.ego_fut_ts, ego_fut_mode=_lp.ego_fut_mode, **_lp.meta_action)
trajs = torch.tensor(np.stack([i["gt_ego_fut_trajs"] for i in ds.data_infos]), dtype=torch.float32)
masks = torch.tensor(np.stack([i["gt_ego_fut_masks"] for i in ds.data_infos]), dtype=torch.float32)
gt_idx, gt_valid = gt_meta_action(meta_head, trajs, masks)
gt_idx, gt_valid = gt_idx.tolist(), gt_valid.tolist()

os.makedirs(args.out, exist_ok=True)
report = dict(n_val_frames=n, n_gt_valid=int(sum(gt_valid)), tag_to_meta_idx=TAG2IDX, lm={})
conf = defaultdict(Counter)  # gt -> Counter(lm) over speed-only errors
lat_err = Counter()
for s in args.seeds.split(","):
    p = os.path.join(args.lang_root, f"nogt_8bit_s{s}", args.lm_file)
    rows = [json.loads(l) for l in open(p)]
    table, unmatched, no_pred, label_vs_traj = {}, 0, 0, []
    acc_label, acc_traj = [], []
    for r in rows:
        f = tok2frame.get(r["sample_token"])
        if f is None:
            unmatched += 1
            continue
        if r["lm_meta"] is None:
            no_pred += 1
            continue
        lm, lab = TAG2IDX[r["lm_meta"]], TAG2IDX[r["gt"]]
        table[f] = lm
        acc_label.append(lm == lab)
        if gt_valid[f]:
            label_vs_traj.append(lab == gt_idx[f])
            acc_traj.append(lm == gt_idx[f])
            g = gt_idx[f]
            if lm != g:
                if lm // NL == g // NL:
                    conf[g][lm] += 1
                else:
                    lat_err["lateral"] += 1
            else:
                lat_err["correct"] += 1
    json.dump({str(k): v for k, v in table.items()}, open(os.path.join(args.out, f"lm_{args.tag}_s{s}.json"), "w"))
    report["lm"][f"s{s}"] = dict(
        jsonl_rows=len(rows), matched=len(table) + no_pred, unmatched_tokens=unmatched, no_lm_meta=no_pred,
        val_frames_with_lm_action=len(table), val_frames_without=n - len(table),
        lm_acc_vs_label_gt=float(np.mean(acc_label)), lm_acc_vs_traj_gt=float(np.mean(acc_traj)),
        label_gt_eq_traj_gt=float(np.mean(label_vs_traj)), n_traj_valid=len(acc_traj))
lat_err["speed_only"] = sum(sum(c.values()) for c in conf.values())
report["lm_error_types_pooled"] = dict(lat_err)
report["speed_confusion"] = {IDX2TAG[g]: {IDX2TAG[k]: v for k, v in c.most_common()} for g, c in sorted(conf.items())}
report["gt_hist"] = {IDX2TAG[k]: v for k, v in Counter(g for g, v in zip(gt_idx, gt_valid) if v).most_common()}

# replacement distribution per GT class: LM speed confusion; classes never seen -> uniform over the other speeds
repl = {}
for g in range(len(TAG2IDX)):
    lat = g // NL
    others = [lat * NL + o for o in range(NL) if lat * NL + o != g]
    c = conf.get(g)
    if c and sum(c.values()) > 0:
        w = np.array([c.get(k, 0) for k in others], dtype=float)
    else:
        w = np.ones(len(others))
    repl[g] = dict(cands=others, probs=(w / w.sum()).tolist())
json.dump(dict(gt_idx=gt_idx, gt_valid=gt_valid, tokens=tokens, repl={str(k): v for k, v in repl.items()}),
          open(os.path.join(args.out, f"gt_offline_and_repl_{args.tag}.json"), "w"))
json.dump(report, open(os.path.join(args.out, f"report_{args.tag}.json"), "w"), indent=1)
print(json.dumps(report, indent=1))
