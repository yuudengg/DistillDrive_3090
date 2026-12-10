"""Is the CAN-bus acceleration (ego_status[0]) worth adding to the LM input? CPU, a few minutes, no LM.

The A plan (2026-12-10) adds 'accel' to the Ego line (--with-accel). A check on the v100 labels with the
acceleration taken as the speed difference to the previous frame (0.5 s) gave, for a small classifier:
speed only 0.551 -> speed + accel 0.682, decel/stop read as accelerate/keep 61% -> 25%.
This script measures the same with what the LM really gets, on the team's yardstick:
  * target = GT-trajectory action (MetaActionHead with the stage2 thresholds on gt_ego_fut_trajs, cut futures left out),
    longitudinal part only (the lateral part follows the command)
  * fit on the train pkl, score on the val pkl (different scenes)
  * inputs: speed | speed + CAN accel | speed + speed-difference accel
  * reports accuracy and P(predict accelerate/keep | GT decelerate/stop) (team target <= 30%)
  * corr(CAN accel, speed-difference accel): CAN accel is the one available at run time

    python tools/language/check_accel.py --train-pkl infos_lang_train.pkl --val-pkl infos_lang_val.pkl
Needs scikit-learn (Colab has it).
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _compat import load_meta_action_module  # noqa: E402

STAGE2_META = dict(dt=0.5, lat_thresh=2.0, acc_ratio=1.1, dec_ratio=0.85, num_speed_steps=1)
NL = 4  # accelerate, keep, decelerate, stop


def load(path, meta_head, ma):
    with open(path, "rb") as f:
        data = pickle.load(f)
    infos = data["infos"] if isinstance(data, dict) else data
    infos = sorted(infos, key=lambda i: (i.get("scene_token", ""), i.get("timestamp", 0)))
    es = np.stack([np.asarray(i["ego_status"], np.float32) for i in infos])
    trajs = torch.tensor(np.stack([i["gt_ego_fut_trajs"] for i in infos]), dtype=torch.float32)
    masks = torch.tensor(np.stack([i["gt_ego_fut_masks"] for i in infos]), dtype=torch.float32)
    meta, valid = ma.gt_meta_action(meta_head, trajs, masks)
    lon = (meta % NL).numpy()
    speed, can_acc = es[:, 6], es[:, 0]
    diff_acc = np.full(len(infos), np.nan, np.float32)
    for k in range(1, len(infos)):
        a, b = infos[k - 1], infos[k]
        dt = (b.get("timestamp", 0) - a.get("timestamp", 0)) / 1e6
        if a.get("scene_token") == b.get("scene_token") and 0.3 < dt < 0.7:
            diff_acc[k] = (speed[k] - speed[k - 1]) / dt
    keep = valid.numpy() & np.any(es != 0, axis=1)  # GT future complete and CAN bus present
    return dict(speed=speed[keep], can=can_acc[keep], diff=diff_acc[keep], y=lon[keep], n_all=len(infos))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pkl", required=True)
    ap.add_argument("--val-pkl", required=True)
    args = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingClassifier

    ma = load_meta_action_module()
    head = ma.MetaActionHead(**STAGE2_META)
    tr, va = load(args.train_pkl, head, ma), load(args.val_pkl, head, ma)
    print(f"frames used: train {len(tr['y'])}/{tr['n_all']}  val {len(va['y'])}/{va['n_all']}")
    ok = ~np.isnan(va["diff"])
    print(f"corr(CAN accel, speed-difference accel) on val: {np.corrcoef(va['can'][ok], va['diff'][ok])[0, 1]:.3f}")
    names = ma.LONGITUDINAL_NAMES
    print("val GT longitudinal:", {names[c]: int((va["y"] == c).sum()) for c in range(NL)})
    sets = {"speed only": ["speed"], "speed + CAN accel": ["speed", "can"], "speed + diff accel": ["speed", "diff"]}
    print(f"{'input':22s} {'acc':>6s} {'brake->go':>10s}   (brake->go = P(pred accelerate/keep | GT decelerate/stop))")
    for name, cols in sets.items():
        x_tr = np.stack([tr[c] for c in cols], 1)
        x_va = np.stack([va[c] for c in cols], 1)
        p = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(x_tr, tr["y"]).predict(x_va)
        brake = np.isin(va["y"], [2, 3])
        print(f"{name:22s} {(p == va['y']).mean():6.3f} {np.isin(p[brake], [0, 1]).mean():10.2f}")


if __name__ == "__main__":
    main()
