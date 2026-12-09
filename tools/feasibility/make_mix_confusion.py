"""LM speed-confusion table for action_source="mix" training (CPU only).

Source = the language model's held-out split of nuScenes *train* (eval_val.jsonl, 3 seeds pooled).
nuScenes val (eval_test*.jsonl) must not be used here: the mix-trained model is evaluated on val.

GT action per frame = MetaActionHead on the train info gt_ego_fut_trajs (same function / thresholds as
gt_meta_action at training time); frames with a cut-short GT future are skipped.
Confusion = P(lm | gt, lm != gt, same lateral) pooled over seeds. GT classes never seen with a speed
error -> uniform over the other speeds of the same lateral group.

  PYTHONPATH=. python tools/feasibility/make_mix_confusion.py \
      --out projects/mmdet3d_plugin/models/motion/feedback_mix_confusion.json  (then move *_report.json out)
"""
import argparse
import json
import os
import pickle
from collections import Counter, defaultdict

import numpy as np
import torch

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="tools/feasibility/configs/recover_feedback_3090_gt.py")
ap.add_argument("--lang-root", default="/workspace/yujung/DistillDrive/work_dirs/language")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--lm-file", default="eval_val.jsonl")
ap.add_argument("--out", required=True)
args = ap.parse_args()
assert "test" not in args.lm_file, "mix confusion must come from the train hold-out (eval_val), not nuScenes val"

cfg = C.load_cfg(args.config)
from projects.mmdet3d_plugin.models.motion.meta_action import (  # noqa: E402
    LATERAL_NAMES, LONGITUDINAL_NAMES, MetaActionHead, gt_meta_action)

NL = len(LONGITUDINAL_NAMES)
TAG2IDX = {f"{lon}+{lat}": a * NL + o for a, lat in enumerate(LATERAL_NAMES) for o, lon in enumerate(LONGITUDINAL_NAMES)}
IDX2TAG = {v: k for k, v in TAG2IDX.items()}

with open(cfg.data.train.ann_file, "rb") as f:
    train = pickle.load(f)
train = train["infos"] if isinstance(train, dict) else train
with open(cfg.data.test.ann_file, "rb") as f:
    val = pickle.load(f)
val = val["infos"] if isinstance(val, dict) else val
val_tokens = {i["token"] for i in val}
tok2i = {info["token"]: k for k, info in enumerate(train)}

_lp = cfg.model.head.motion_plan_head.lang_packet_cfg
meta_head = MetaActionHead(ego_fut_ts=_lp.ego_fut_ts, ego_fut_mode=_lp.ego_fut_mode, **_lp.meta_action)

conf = defaultdict(Counter)
report = dict(source=args.lm_file, seeds=args.seeds, per_seed={})
err = Counter()
for s in args.seeds.split(","):
    rows = [json.loads(l) for l in open(os.path.join(args.lang_root, f"nogt_8bit_s{s}", args.lm_file))]
    in_val = sum(r["sample_token"] in val_tokens for r in rows)
    assert in_val == 0, f"s{s}: {in_val} tokens of {args.lm_file} are in nuScenes val"
    idx = [tok2i.get(r["sample_token"]) for r in rows]
    keep = [(r, k) for r, k in zip(rows, idx) if k is not None and r["lm_meta"] is not None]
    trajs = torch.tensor(np.stack([train[k]["gt_ego_fut_trajs"] for _, k in keep]), dtype=torch.float32)
    masks = torch.tensor(np.stack([train[k]["gt_ego_fut_masks"] for _, k in keep]), dtype=torch.float32)
    g_all, v_all = gt_meta_action(meta_head, trajs, masks)
    acc, n_valid, lab_eq = [], 0, []
    for (r, _), g, v in zip(keep, g_all.tolist(), v_all.tolist()):
        if not v:
            continue
        n_valid += 1
        lm = TAG2IDX[r["lm_meta"]]
        lab_eq.append(TAG2IDX[r["gt"]] == g)
        acc.append(lm == g)
        if lm == g:
            err["correct"] += 1
        elif lm // NL == g // NL:
            conf[g][lm] += 1
            err["speed_only"] += 1
        else:
            err["lateral"] += 1
    report["per_seed"][f"s{s}"] = dict(rows=len(rows), in_train=sum(k is not None for k in idx),
                                       in_nusc_val=in_val, used_valid_gt=n_valid,
                                       lm_acc_vs_traj_gt=float(np.mean(acc)),
                                       label_gt_eq_traj_gt=float(np.mean(lab_eq)))
report["error_types_pooled"] = dict(err)
report["speed_confusion_counts"] = {IDX2TAG[g]: {IDX2TAG[k]: v for k, v in c.most_common()} for g, c in sorted(conf.items())}

repl = {}
for g in range(len(TAG2IDX)):
    lat = g // NL
    others = [lat * NL + o for o in range(NL) if lat * NL + o != g]
    c = conf.get(g)
    w = np.array([c.get(k, 0) for k in others], float) if c and sum(c.values()) else np.ones(len(others))
    repl[str(g)] = dict(cands=others, probs=(w / w.sum()).tolist(), n=int(sum(c.values())) if c else 0)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
json.dump(dict(source=f"{args.lm_file} seeds {args.seeds} (nuScenes train hold-out)", repl=repl), open(args.out, "w"), indent=1)
json.dump(report, open(os.path.splitext(args.out)[0] + "_report.json", "w"), indent=1)
print(json.dumps(report, indent=1))
