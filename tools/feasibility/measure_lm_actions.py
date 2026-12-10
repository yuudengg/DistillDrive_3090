"""LM meta-action quality on nuScenes val against the GT-trajectory action (CPU only, seconds).

For each LM output file (eval_test.jsonl: sample_token, lm_meta, gt = label action):
  * GT action = MetaActionHead (stage2 lang_packet_cfg thresholds) on the val info gt_ego_fut_trajs,
    frames with a cut-short future left out (= gt_meta_action, same as the feedback gt mode)
  * acc (12-way), longitudinal acc, lateral acc vs that GT, and vs the label GT
  * brake miss = P(LM longitudinal in {accelerate, keep} | GT longitudinal in {decelerate, stop})
  * 4x4 longitudinal confusion (rows GT, cols LM)

  PYTHONPATH=. python tools/feasibility/measure_lm_actions.py \
      --runs base_s0=/workspace/yujung/DistillDrive/work_dirs/language/nogt_8bit_s0/eval_test.jsonl \
             accel_s0=<new eval_test.jsonl> --out work_dirs/feedback_mix/lm_accel/measure.json
"""
import argparse
import json
import os
import pickle

import numpy as np
import torch

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="tools/feasibility/configs/recover_feedback_3090_gt.py")
ap.add_argument("--runs", nargs="+", required=True, help="name=path/to/eval_test.jsonl")
ap.add_argument("--out", default=None)
args = ap.parse_args()

cfg = C.load_cfg(args.config)
from projects.mmdet3d_plugin.models.motion.meta_action import (  # noqa: E402
    LATERAL_NAMES, LONGITUDINAL_NAMES, MetaActionHead, gt_meta_action)

NL = len(LONGITUDINAL_NAMES)
TAG2IDX = {f"{lon}+{lat}": a * NL + o for a, lat in enumerate(LATERAL_NAMES) for o, lon in enumerate(LONGITUDINAL_NAMES)}

with open(cfg.data.test.ann_file, "rb") as f:
    val = pickle.load(f)
val = val["infos"] if isinstance(val, dict) else val
_lp = cfg.model.head.motion_plan_head.lang_packet_cfg
meta_head = MetaActionHead(ego_fut_ts=_lp.ego_fut_ts, ego_fut_mode=_lp.ego_fut_mode, **_lp.meta_action)
trajs = torch.tensor(np.stack([i["gt_ego_fut_trajs"] for i in val]), dtype=torch.float32)
masks = torch.tensor(np.stack([i["gt_ego_fut_masks"] for i in val]), dtype=torch.float32)
g_all, v_all = gt_meta_action(meta_head, trajs, masks)
gt = {i["token"]: int(g) for i, g, v in zip(val, g_all.tolist(), v_all.tolist()) if v}

res = {}
for spec in args.runs:
    name, path = spec.split("=", 1)
    rows = [json.loads(l) for l in open(path)]
    lm, g, lab = [], [], []
    n_rows, n_unmatched, n_nopred = len(rows), 0, 0
    for r in rows:
        if r["sample_token"] not in gt:
            n_unmatched += 1
            continue
        if r.get("lm_meta") is None:
            n_nopred += 1
            continue
        lm.append(TAG2IDX[r["lm_meta"]]); g.append(gt[r["sample_token"]]); lab.append(TAG2IDX[r["gt"]])
    lm, g, lab = map(np.array, (lm, g, lab))
    lon_l, lon_g = lm % NL, g % NL
    slow = lon_g >= 2
    conf = np.zeros((NL, NL), int)
    np.add.at(conf, (lon_g, lon_l), 1)
    res[name] = dict(
        file=path, rows=n_rows, scored=int(len(lm)), not_valid_gt_or_unmatched=n_unmatched, no_lm_meta=n_nopred,
        acc_vs_traj_gt=float((lm == g).mean()), lon_acc=float((lon_l == lon_g).mean()),
        lat_acc=float((lm // NL == g // NL).mean()), acc_vs_label_gt=float((lm == lab).mean()),
        brake_miss=float((lon_l[slow] <= 1).mean()), brake_miss_n=f"{int((lon_l[slow] <= 1).sum())}/{int(slow.sum())}",
        false_brake=float((lon_l[~slow] >= 2).mean()), false_brake_n=f"{int((lon_l[~slow] >= 2).sum())}/{int((~slow).sum())}",
        lon_confusion_rows_gt_cols_lm=conf.tolist(),
    )

print(f"{'run':<12}{'scored':>7}{'acc':>8}{'lon':>8}{'lat':>8}{'vsLabel':>9}{'brake_miss':>18}{'false_brake':>18}")
for k, m in res.items():
    print(f"{k:<12}{m['scored']:>7}{m['acc_vs_traj_gt']:>8.3f}{m['lon_acc']:>8.3f}{m['lat_acc']:>8.3f}{m['acc_vs_label_gt']:>9.3f}"
          f"{m['brake_miss']:>8.3f} ({m['brake_miss_n']:>8}){m['false_brake']:>8.3f} ({m['false_brake_n']:>9})")
    print("    lon confusion (rows GT acc/keep/dec/stop, cols LM):", m["lon_confusion_rows_gt_cols_lm"])
if args.out:
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
