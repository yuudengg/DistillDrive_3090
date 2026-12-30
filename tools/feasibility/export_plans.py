"""Export per-frame planning trajectories + GT + per-frame collision for teammate analysis (CPU only, read-only inputs).

Models (same val frame order = dataset order of the test loader):
  d_ego        D + ego status seed0, re-eval with outputs saved  (outputs.pkl -> final_planning)
  mixego_off   mix + ego status, feedback off                    (plan.npy, --dump-plan)
  mixego_clf   mix + ego status, classifier action               (plan.npy, --dump-plan)
Writes to --out (new folder): plans_<name>.npy, gt.npz, collision.npz, tokens.json, frames_<name>.json, check.json.
Per-frame collision = planning_eval.PlanningMetric.evaluate_coll on eval_config fut_boxes, same x-flip and same
"all 6 GT steps valid" rule as the official evaluate (checked: aggregate == the run's own eval.log obj_box_col).
"""
import argparse
import json
import os
import re
import shutil

import numpy as np
import torch

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--d-ego", default="/workspace/yujung/DistillDrive_egost_wt/work_dirs/d_egostatus/seed0/eval/run1_dump")
ap.add_argument("--d-ego-config", default="/workspace/yujung/DistillDrive_egost_wt/tools/feasibility/configs/recover_stage2_distribution_layers6_egostatus_eval.py")
ap.add_argument("--mixego", default="/workspace/yujung/DistillDrive_mixego_wt/work_dirs/mix_egostatus/seed0/eval")
ap.add_argument("--config", default="tools/feasibility/configs/recover_feedback_3090_mix_egostatus.py")
ap.add_argument("--mix-off-dump", default="/workspace/yujung/DistillDrive_fbmix_wt/work_dirs/feedback_mix/eval/mix_off_dump")
ap.add_argument("--mix-config", default="/workspace/yujung/DistillDrive_fbmix_wt/tools/feasibility/configs/recover_feedback_3090_mix.py")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

from mmdet.datasets import build_dataloader, build_dataset  # noqa: E402

from projects.mmdet3d_plugin.datasets.evaluation.planning.planning_eval import PlanningMetric  # noqa: E402


def tokens_of(cfg_path):
    c = C.load_cfg(cfg_path)
    t = c.data.test
    t.test_mode = True
    return [i["token"] for i in build_dataset(t).data_infos], c


def log_row(log, key):  # last column of "| key | ... |" = report-style mean over 1s/2s/3s
    for line in open(log, errors="ignore"):
        m = re.match(rf"\|\s*{key}\s*\|(.*)\|\s*$", line)
        if m:
            return [float(v.strip().rstrip("%")) for v in m.group(1).split("|")]
    raise KeyError(key)


def report_style(x):  # [..., 6] -> mean of the running means at 1s / 2s / 3s
    rm = np.cumsum(x, axis=-1) / np.arange(1, 7)
    return (rm[..., 1] + rm[..., 3] + rm[..., 5]) / 3


cfg = C.load_cfg(args.config)
t = cfg.data.test
t.test_mode = True
ds = build_dataset(t)
infos = ds.data_infos
tokens = [i["token"] for i in infos]
N = len(tokens)
chk = dict(n_frames=N)
tok_d, _ = tokens_of(args.d_ego_config)
tok_m, _ = tokens_of(args.mix_config)
chk["same_order_d_ego_config"] = tok_d == tokens
chk["same_order_mix_config(mix_off_dump)"] = tok_m == tokens
chk["mix_off_dump_rows"] = int(np.load(os.path.join(args.mix_off_dump, "plan.npy"), mmap_mode="r").shape[0])

# ---------- plans ----------
import io  # noqa: E402

import mmcv  # noqa: E402

# outputs.pkl holds some CUDA tensors; this export runs without a GPU -> map every storage to CPU
torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu")

res = mmcv.load(os.path.join(args.d_ego, "outputs.pkl"))
plans = {"d_ego": np.stack([r["img_bbox"]["final_planning"].numpy() for r in res]).astype(np.float32)}
del res
src = {"d_ego": os.path.join(args.d_ego, "outputs.pkl")}
logs = {"d_ego": os.path.join(args.d_ego, "eval.log")}
for n, d in (("mixego_off", "off_dump"), ("mixego_clf", "clf_dump")):
    p = os.path.join(args.mixego, d)
    plans[n] = np.load(os.path.join(p, "plan.npy")).astype(np.float32)
    src[n], logs[n] = os.path.join(p, "plan.npy"), os.path.join(p, "eval.log")
    shutil.copy(os.path.join(p, "frames.json"), os.path.join(args.out, f"frames_{n}.json"))
for n, pl in plans.items():
    assert pl.shape == (N, 6, 2), (n, pl.shape)
    np.save(os.path.join(args.out, f"plans_{n}.npy"), pl)
names = list(plans)

# ---------- GT ----------
fut = np.stack([i["gt_ego_fut_trajs"] for i in infos]).astype(np.float32)  # [N, 6, 2] per-step displacement
mask = np.stack([i["gt_ego_fut_masks"] for i in infos]).astype(np.float32)  # [N, 6]
cmd = np.stack([i["gt_ego_fut_cmd"] for i in infos]).astype(np.float32)  # [N, 3] one-hot right/left/straight
np.savez_compressed(os.path.join(args.out, "gt.npz"), gt_ego_fut_trajs=fut, gt_ego_fut_pos=np.cumsum(fut, axis=1),
                    gt_ego_fut_masks=mask, gt_ego_fut_cmd=cmd, cmd_idx=cmd.argmax(-1).astype(np.int64),
                    cmd_names=np.array(["turn right", "turn left", "go straight"]))
json.dump(tokens, open(os.path.join(args.out, "tokens.json"), "w"))

# ---------- per-frame collision (official rule) ----------
eds = build_dataset(cfg.data.test.eval_config)
assert [i["token"] for i in eds.data_infos] == tokens
dl = build_dataloader(eds, samples_per_gpu=1, workers_per_gpu=2, shuffle=False, dist=False)
pm = PlanningMetric()
col = np.zeros((len(names), N, 6), bool)
valid = np.zeros(N, bool)
for i, data in enumerate(dl):
    m = data["gt_ego_fut_masks"][0, :6]
    if not bool(m.all()):
        continue
    valid[i] = True
    gt_traj = data["gt_ego_fut_trajs"][0, :6].cumsum(dim=0)[:, :2].clone()
    gt_traj[:, 0] = -gt_traj[:, 0]
    for r, n in enumerate(names):
        tr = torch.from_numpy(plans[n][i]).clone()
        tr[:, 0] = -tr[:, 0]
        _, box = pm.evaluate_coll(tr[None], gt_traj[None], data["fut_boxes"])
        col[r, i] = box.numpy() > 0
    if i % 1000 == 0:
        print("collision", i, "/", N, flush=True)
colr = report_style(col.astype(np.float64))  # [R, N]
np.savez_compressed(os.path.join(args.out, "collision.npz"), **{f"col_{n}": col[r] for r, n in enumerate(names)},
                    **{f"col_report_style_{n}": colr[r] for r, n in enumerate(names)}, valid=valid)

reported = {"d_ego": 0.194, "mixego_off": 0.174}  # 3-run means in the server report
for r, n in enumerate(names):
    own = log_row(logs[n], "obj_box_col")[6]
    l2own = log_row(logs[n], "L2")[6]
    gtc = np.cumsum(fut.astype(np.float64), axis=1)
    l2 = report_style(np.sqrt(((plans[n].astype(np.float64) - gtc) ** 2).sum(-1)))
    chk[n] = dict(source=src[n], col_pct_from_frames=float(colr[r, valid].mean() * 100), col_pct_this_run_eval_log=own,
                  col_pct_reported_3run_mean=reported.get(n), n_col_frames=int(col[r, valid].any(-1).sum()),
                  L2_from_frames=float(l2[valid].mean()), L2_this_run_eval_log=l2own)
chk["n_valid_frames"] = int(valid.sum())
C.dump_json(chk, os.path.join(args.out, "check.json"))
print(json.dumps(chk, indent=1))
