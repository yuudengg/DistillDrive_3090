"""Speed + CAN-accel classifier actions in place of the LM, to split the accel-LM feedback gain (CPU, ~1 min).

Question: the accel LM (lang/accel-input, --with-accel) lowered the mix-ckpt L2 below the GT-action feedback.
Is that the LM, or just the acceleration it reads? Feed the actions of a classifier that sees only what the LM's
Ego line has (speed, CAN accel) through the same eval, and compare.

  * classifier = HistGradientBoostingClassifier(max_iter=300, random_state=0), as in check_accel.py (lang/accel-input)
  * target     = longitudinal part of the GT-trajectory action (MetaActionHead with the stage2 lang_packet_cfg
                 thresholds, cut-short futures left out) = the yardstick of measure_lm_actions.py
  * inputs     = speed (ego_status[6]) + CAN accel (ego_status[0]); frames without CAN bus (ego_status all zero)
                 read 'accel unknown' in the LM, so they go to a second classifier fitted on speed only
  * fit on the train info pkl, predict on the val info pkl (different scenes)
  * lateral part = copied from the LM output row (the LM lateral is 100% right; only the longitudinal chooser differs)
  * output     = the LM eval_test.jsonl rows with lm_meta replaced (same tokens), so run_new_lm.sh runs on it unchanged

  PYTHONPATH=. python tools/feasibility/accel_classifier_actions.py \
      --train-pkl /workspace/yujung/DistillDrive/work_dirs/lang_export_accel/infos_lang_train.pkl \
      --val-pkl /workspace/yujung/DistillDrive/work_dirs/lang_export_accel/infos_lang_val.pkl \
      --lm-jsonl /workspace/yujung/DistillDrive/work_dirs/language/accel_8bit_s0/eval_test.jsonl \
      --out work_dirs/feedback_mix/clf_accel/eval_test.jsonl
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
ap.add_argument("--train-pkl", required=True)
ap.add_argument("--val-pkl", required=True)
ap.add_argument("--lm-jsonl", required=True, help="LM eval_test.jsonl whose tokens / lateral / label are kept")
ap.add_argument("--out", required=True)
args = ap.parse_args()

cfg = C.load_cfg(args.config)
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from projects.mmdet3d_plugin.models.motion.meta_action import (  # noqa: E402
    LONGITUDINAL_NAMES, MetaActionHead, gt_meta_action)

NL = len(LONGITUDINAL_NAMES)
_lp = cfg.model.head.motion_plan_head.lang_packet_cfg
meta_head = MetaActionHead(ego_fut_ts=_lp.ego_fut_ts, ego_fut_mode=_lp.ego_fut_mode, **_lp.meta_action)


def load(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    infos = d["infos"] if isinstance(d, dict) else d
    es = np.stack([np.asarray(i["ego_status"], np.float32) for i in infos])
    trajs = torch.tensor(np.stack([i["gt_ego_fut_trajs"] for i in infos]), dtype=torch.float32)
    masks = torch.tensor(np.stack([i["gt_ego_fut_masks"] for i in infos]), dtype=torch.float32)
    meta, valid = gt_meta_action(meta_head, trajs, masks)
    return dict(tok=[i["token"] for i in infos], speed=es[:, 6], acc=es[:, 0], can=np.any(es != 0, axis=1),
                y=(meta % NL).numpy(), valid=valid.numpy())


tr, va = load(args.train_pkl), load(args.val_pkl)
both = tr["valid"] & tr["can"]
clf_sa = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(
    np.stack([tr["speed"][both], tr["acc"][both]], 1), tr["y"][both])
clf_s = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(
    tr["speed"][tr["valid"]][:, None], tr["y"][tr["valid"]])
pred = np.where(va["can"], clf_sa.predict(np.stack([va["speed"], va["acc"]], 1)), clf_s.predict(va["speed"][:, None]))
print(f"train fit: speed+accel {int(both.sum())} frames, speed-only {int(tr['valid'].sum())} frames")
print(f"val frames without CAN (speed-only classifier): {int((~va['can']).sum())}/{len(va['tok'])}")
ok = va["valid"] & va["can"]  # check_accel.py's val set
brake = np.isin(va["y"][ok], [2, 3])
print(f"val (valid GT + CAN, = check_accel.py) lon acc {(pred[ok] == va['y'][ok]).mean():.3f}  "
      f"brake->go {np.isin(pred[ok][brake], [0, 1]).mean():.3f}  n {int(ok.sum())}")

lon_by_tok = dict(zip(va["tok"], pred.tolist()))
rows = [json.loads(l) for l in open(args.lm_jsonl)]
n_miss = 0
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, "w") as f:
    for r in rows:
        lat = r["lm_meta"].split("+", 1)[1]
        p = lon_by_tok.get(r["sample_token"])
        if p is None:
            n_miss += 1
            continue
        r = dict(sample_token=r["sample_token"], lm_meta=f"{LONGITUDINAL_NAMES[p]}+{lat}", gt=r["gt"],
                 label=r.get("label"), source="clf_speed_accel")
        f.write(json.dumps(r) + "\n")
print(f"wrote {len(rows) - n_miss} rows ({n_miss} LM tokens not in val pkl) -> {args.out}")
