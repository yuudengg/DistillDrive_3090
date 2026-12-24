"""Speed + CAN accel + HD-map distance classifier: is the LM's edge on braking frames just the map line? (CPU)

The accel LM's input has a 'Map ahead' line built from the label rows' map_context (describe_map:
intersection / stop line (+type) / traffic light (+facing ego) distances, rounded to 1 m). The first classifier
(accel_classifier_actions.py) saw only speed + accel. Here two classifiers are fitted on the SAME frames
(train-split frames that have a label row = what the LM was trained on, valid GT future):
  sa  = speed + accel                       (control: same rows / same missing-value handling as sam)
  sam = speed + accel + map features        (the LM's map line as numbers)
Map features: intersection_dist, stop_line_dist, one-hot stop_line_type (TRAFFIC_LIGHT / PED_CROSSING / STOP_SIGN /
TURN_STOP), traffic_light_dist, traffic_light_facing_me (1/0), map_known (map_context not None). Distances rounded
like describe_map; absent element -> NaN (HistGradientBoosting handles NaN). No CAN (ego_status all zero) ->
accel NaN, the LM's 'accel unknown'. Same target / model / lateral copy as accel_classifier_actions.py.
Test map_context = test_nogt/reasons_val.jsonl, the LM's test input.

  PYTHONPATH=.:tools/feasibility python tools/feasibility/map_classifier_actions.py --out-dir work_dirs/feedback_mix/clf_map
"""
import argparse
import json
import os
import pickle

import numpy as np
import torch

import common as C

DL = "/workspace/yujung/DistillDrive"
ap = argparse.ArgumentParser()
ap.add_argument("--config", default="tools/feasibility/configs/recover_feedback_3090_gt.py")
ap.add_argument("--train-pkl", default=f"{DL}/work_dirs/lang_export_accel/infos_lang_train.pkl")
ap.add_argument("--val-pkl", default=f"{DL}/work_dirs/lang_export_accel/infos_lang_val.pkl")
ap.add_argument("--train-labels", nargs="+", default=[f"{DL}/data/language/v100_nogt/reasons_train.jsonl",
                                                     f"{DL}/data/language/v100_nogt/reasons_val.jsonl"])
ap.add_argument("--test-labels", default=f"{DL}/data/language/test_nogt/reasons_val.jsonl")
ap.add_argument("--lm-jsonl", default="work_dirs/feedback_mix/new_lm/accel_s0/eval_test.jsonl")
ap.add_argument("--out-dir", required=True)
ap.add_argument("--match-lm-brake-rate", action="store_true",
                help="also write *_bal: dec/stop class probabilities scaled by one factor so the classifier predicts "
                     "dec/stop on the same share of test frames as the LM (no GT used) -> compares at equal brake bias")
args = ap.parse_args()

cfg = C.load_cfg(args.config)
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from projects.mmdet3d_plugin.models.motion.meta_action import (  # noqa: E402
    LONGITUDINAL_NAMES, MetaActionHead, gt_meta_action)

NL = len(LONGITUDINAL_NAMES)
_lp = cfg.model.head.motion_plan_head.lang_packet_cfg
mh = MetaActionHead(ego_fut_ts=_lp.ego_fut_ts, ego_fut_mode=_lp.ego_fut_mode, **_lp.meta_action)
SL_TYPES = ("TRAFFIC_LIGHT", "PED_CROSSING", "STOP_SIGN", "TURN_STOP")
MAP_NAMES = ["intersection_dist", "stop_line_dist"] + [f"sl_{t}" for t in SL_TYPES] + \
            ["traffic_light_dist", "traffic_light_facing_me", "map_known"]


def map_feat(mc):
    nan = float("nan")
    if mc is None:
        return [nan] * (len(MAP_NAMES) - 1) + [0.0]
    r = lambda k: float(round(float(mc[k]))) if mc.get(k) is not None else nan  # noqa: E731
    sl = mc.get("stop_line_type") if mc.get("stop_line_dist") is not None else None
    f = mc.get("traffic_light_facing_me") if mc.get("traffic_light_dist") is not None else None
    return [r("intersection_dist"), r("stop_line_dist")] + [float(sl == t) for t in SL_TYPES] + \
           [r("traffic_light_dist"), nan if f is None else float(bool(f)), 1.0]


def labels(paths):
    out = {}
    for p in [paths] if isinstance(paths, str) else paths:
        for line in open(p):
            r = json.loads(line)
            out[r["sample_token"]] = r
    return out


def load(path, lab):
    d = pickle.load(open(path, "rb"))
    infos = d["infos"] if isinstance(d, dict) else d
    keep = [i for i in infos if i["token"] in lab]
    es = np.stack([np.asarray(i["ego_status"], np.float32) for i in keep])
    meta, valid = gt_meta_action(mh, torch.tensor(np.stack([i["gt_ego_fut_trajs"] for i in keep]), dtype=torch.float32),
                                 torch.tensor(np.stack([i["gt_ego_fut_masks"] for i in keep]), dtype=torch.float32))
    can = np.any(es != 0, axis=1)
    sa = np.stack([es[:, 6], np.where(can, es[:, 0], np.nan)], 1)
    mp = np.array([map_feat(lab[i["token"]].get("map_context")) for i in keep], np.float64)
    return dict(tok=[i["token"] for i in keep], sa=sa, sam=np.concatenate([sa, mp], 1), y=(meta % NL).numpy(),
                valid=valid.numpy(), can=can, n_info=len(infos))


tr = load(args.train_pkl, labels(args.train_labels))
va = load(args.val_pkl, labels(args.test_labels))
m = tr["valid"]
print(f"train: {len(tr['tok'])}/{tr['n_info']} info frames have a label row, fit on {int(m.sum())} (valid GT), "
      f"no CAN {int((~tr['can'][m]).sum())}; map_known {int(tr['sam'][m, -1].sum())}")
print(f"test : {len(va['tok'])}/{va['n_info']} val frames have a test label row, no CAN {int((~va['can']).sum())}, "
      f"map_known {int(va['sam'][:, -1].sum())}")
os.makedirs(args.out_dir, exist_ok=True)
rows = [json.loads(line) for line in open(args.lm_jsonl)]
summary = {}
lm_lon = {r["sample_token"]: LONGITUDINAL_NAMES.index(r["lm_meta"].split("+", 1)[0]) for r in rows}
lm_brake_rate = float(np.mean([lm_lon[t] >= 2 for t in va["tok"] if t in lm_lon]))
models = {}
for name in ("sa", "sam"):
    models[name] = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(tr[name][m], tr["y"][m])
variants = [("sa", "sa", None), ("sam", "sam", None)]
if args.match_lm_brake_rate:
    variants += [("sa_bal", "sa", lm_brake_rate), ("sam_bal", "sam", lm_brake_rate)]
for name, feat, rate in variants:
    clf = models[feat]
    pr = clf.predict_proba(va[feat])
    cls = clf.classes_
    if rate is None:
        pred = cls[pr.argmax(1)]
    else:
        lo, hi = 0.05, 20.0
        for _ in range(60):  # bisection on the dec/stop probability factor
            w = (lo * hi) ** 0.5
            q = pr * np.where(cls >= 2, w, 1.0)
            r_ = float((cls[q.argmax(1)] >= 2).mean())
            lo, hi = (w, hi) if r_ < rate else (lo, w)
        pred = cls[q.argmax(1)]
        print(f"[{name}] dec/stop factor {w:.3f}: classifier dec/stop share {r_:.3f} vs LM {rate:.3f}")
    ok = va["valid"]
    brake = np.isin(va["y"][ok], [2, 3])
    acc, miss = float((pred[ok] == va["y"][ok]).mean()), float(np.isin(pred[ok][brake], [0, 1]).mean())
    summary[name] = dict(lon_acc=acc, brake_miss=miss, n=int(ok.sum()))
    print(f"[{name}] test lon acc {acc:.3f}  brake miss {miss:.3f}  n {int(ok.sum())}")
    by_tok = dict(zip(va["tok"], pred.tolist()))
    n_out = 0
    with open(os.path.join(args.out_dir, f"eval_test_{name}.jsonl"), "w") as f:
        for r in rows:
            p = by_tok.get(r["sample_token"])
            if p is None:
                continue
            lat = r["lm_meta"].split("+", 1)[1]
            f.write(json.dumps(dict(sample_token=r["sample_token"], lm_meta=f"{LONGITUDINAL_NAMES[p]}+{lat}", gt=r["gt"],
                                    label=r.get("label"), source=f"clf_{name}")) + "\n")
            n_out += 1
    summary[name]["rows_written"] = n_out
json.dump(dict(summary=summary, map_features=MAP_NAMES), open(os.path.join(args.out_dir, "summary.json"), "w"), indent=1)
