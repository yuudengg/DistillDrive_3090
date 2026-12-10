"""New LM output file -> (a) match check against the val frames + feedback table, (b) action quality next to
the current LM s0-s2 (CPU only).

(a) val frame order = the built test dataset's data_infos (= eval loader order, as make_action_tables.py).
    Reports rows / matched / frames without an LM action, and whether the frames without one are exactly the
    invalid-GT-future frames (true for the current LM files: 900 of 6019).
    Writes <out-dir>/lm_table.json {val frame index: meta_idx} for feedback_combo_eval.py --table.
(b) runs measure_lm_actions.py on base s0/s1/s2 + this file -> <out-dir>/measure.json

  PYTHONPATH=. python tools/feasibility/new_lm_check.py --jsonl NEW/eval_test.jsonl --name accel_s0 \
      --out-dir work_dirs/feedback_mix/new_lm/accel_s0
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--jsonl", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--config", default="tools/feasibility/configs/recover_feedback_3090_gt.py")
ap.add_argument("--base-root", default="/workspace/yujung/DistillDrive/work_dirs/language")
args = ap.parse_args()

cfg = C.load_cfg(args.config)
from mmdet.datasets import build_dataset  # noqa: E402

from projects.mmdet3d_plugin.models.motion.meta_action import (  # noqa: E402
    LATERAL_NAMES, LONGITUDINAL_NAMES, MetaActionHead, gt_meta_action)

NL = len(LONGITUDINAL_NAMES)
TAG2IDX = {f"{lon}+{lat}": a * NL + o for a, lat in enumerate(LATERAL_NAMES) for o, lon in enumerate(LONGITUDINAL_NAMES)}

t = cfg.data.test
t.test_mode = True
ds = build_dataset(t)
tokens = [i["token"] for i in ds.data_infos]
tok2frame = {tk: f for f, tk in enumerate(tokens)}
_lp = cfg.model.head.motion_plan_head.lang_packet_cfg
meta_head = MetaActionHead(ego_fut_ts=_lp.ego_fut_ts, ego_fut_mode=_lp.ego_fut_mode, **_lp.meta_action)
trajs = torch.tensor(np.stack([i["gt_ego_fut_trajs"] for i in ds.data_infos]), dtype=torch.float32)
masks = torch.tensor(np.stack([i["gt_ego_fut_masks"] for i in ds.data_infos]), dtype=torch.float32)
_, gt_valid = gt_meta_action(meta_head, trajs, masks)
invalid = {f for f, v in enumerate(gt_valid.tolist()) if not v}

rows = [json.loads(l) for l in open(args.jsonl)]
missing = [k for k in ("sample_token", "lm_meta", "gt") if rows and k not in rows[0]]
assert not missing, f"{args.jsonl}: fields {missing} missing (need sample_token / lm_meta / gt)"
table, unmatched, no_pred, dup, bad_tag = {}, 0, 0, 0, 0
for r in rows:
    f = tok2frame.get(r["sample_token"])
    if f is None:
        unmatched += 1
        continue
    if r["lm_meta"] is None:
        no_pred += 1
        continue
    if r["lm_meta"] not in TAG2IDX:
        bad_tag += 1
        continue
    dup += f in table
    table[f] = TAG2IDX[r["lm_meta"]]
without = set(range(len(tokens))) - set(table)
match = dict(
    name=args.name, jsonl=args.jsonl, val_frames=len(tokens), jsonl_rows=len(rows),
    rows_not_in_val=unmatched, rows_no_lm_meta=no_pred, rows_bad_tag=bad_tag, duplicate_frames=dup,
    val_frames_with_lm_action=len(table), val_frames_without=len(without),
    invalid_gt_frames=len(invalid), without_equals_invalid_gt=(without == invalid),
    without_and_valid_gt=len(without - invalid),
)
os.makedirs(args.out_dir, exist_ok=True)
json.dump({str(k): v for k, v in sorted(table.items())}, open(os.path.join(args.out_dir, "lm_table.json"), "w"))
json.dump(match, open(os.path.join(args.out_dir, "match.json"), "w"), indent=1)
print("== (a) match")
for k, v in match.items():
    print(f"  {k}: {v}")
if len(table) == 0:
    sys.exit("no val frame has an LM action: wrong file?")

sys.stdout.flush()
print("== (b) action quality vs GT trajectory (current LM s0-s2 next to it)", flush=True)
here = os.path.dirname(os.path.abspath(__file__))
runs = [f"base_s{s}={args.base_root}/nogt_8bit_s{s}/eval_test.jsonl" for s in range(3)] + [f"{args.name}={args.jsonl}"]
subprocess.run([sys.executable, os.path.join(here, "measure_lm_actions.py"), "--config", args.config,
                "--runs", *runs, "--out", os.path.join(args.out_dir, "measure.json")], check=True)
