"""Per-frame planning L2 from --dump-plan runs (plan.npy + frames.json), split by horizon, CPU only.

Same L2 as planning_eval.py: GT = cumsum(gt_ego_fut_trajs), only frames whose 6-step GT future is complete,
per-step point L2 sqrt(dx^2+dy^2); the report's "1s/2s/3s" columns are the running mean over steps
(0.5..1s, 0.5..2s, 0.5..3s) and "avg" = mean of those three. Frame order = built test dataset data_infos.

Saves <out-dir>/per_frame_l2.npz:
  valid [N] bool, step [R, N, 6] point L2 per 0.5s step (NaN if not valid),
  pt_1s/pt_2s/pt_3s [R, N] point L2 at 1s/2s/3s, rep_1s/rep_2s/rep_3s [R, N] report-style running mean,
  trig/used/meta [R, N], gt_lon/lm_lon [N] (from --group run), names [R]
and <out-dir>/summary.md (aggregate check vs report, then breakdowns on triggered / LM!=GT frames).

  PYTHONPATH=.:tools/feasibility python tools/feasibility/per_frame_l2.py --out-dir OUT \
      --run gt=work_dirs/feedback_mix/eval/mix_gt_dump --run accel=.../new_lm/accel_s0/eval_dump \
      --run clf=.../new_lm/clf_accel/eval --group accel
"""
import argparse
import json
import os

import numpy as np

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--run", action="append", required=True, help="name=dir with plan.npy + frames.json")
ap.add_argument("--group", required=True, help="run whose frames.json 'lm' defines LM==GT / confusion groups")
ap.add_argument("--ref", default=None, help="run to diff against (default: first --run)")
ap.add_argument("--out-dir", required=True)
ap.add_argument("--config", default="tools/feasibility/configs/recover_feedback_3090_mix.py")
args = ap.parse_args()

cfg = C.load_cfg(args.config)
from mmdet.datasets import build_dataset  # noqa: E402

from projects.mmdet3d_plugin.models.motion.meta_action import LONGITUDINAL_NAMES  # noqa: E402

NL = len(LONGITUDINAL_NAMES)
t = cfg.data.test
t.test_mode = True
ds = build_dataset(t)
gt = np.cumsum(np.stack([i["gt_ego_fut_trajs"] for i in ds.data_infos]).astype(np.float64), axis=-2)[:, :6, :2]
valid = np.stack([i["gt_ego_fut_masks"] for i in ds.data_infos])[:, :6].astype(bool).all(-1)
N = len(gt)

names, steps, F = [], [], {}
for spec in args.run:
    name, d = spec.split("=", 1)
    plan = np.load(os.path.join(d, "plan.npy")).astype(np.float64)[:, :6, :2]
    fr = json.load(open(os.path.join(d, "frames.json")))
    assert plan.shape[0] == N and len(fr) == N, (name, plan.shape, len(fr), N)
    s = np.sqrt(((plan - gt) ** 2).sum(-1))  # x-flip in planning_eval does not change the distance
    s[~valid] = np.nan
    names.append(name)
    steps.append(s)
    F[name] = fr
step = np.stack(steps)  # [R, N, 6]
run_mean = np.cumsum(step, axis=-1) / np.arange(1, 7)
rep = {"1s": run_mean[..., 1], "2s": run_mean[..., 3], "3s": run_mean[..., 5]}
pt = {"1s": step[..., 1], "2s": step[..., 3], "3s": step[..., 5]}
avg = (rep["1s"] + rep["2s"] + rep["3s"]) / 3

def arr(name, key, default=-1):
    return np.array([f.get(key, default) if f.get(key) is not None else default for f in F[name]])

trig = np.stack([arr(n, "trig", False).astype(bool) for n in names])
used = np.stack([arr(n, "used", False).astype(bool) for n in names])
meta = np.stack([arr(n, "meta") for n in names])
g = F[args.group]
gt_idx, lm_idx = arr(args.group, "gt"), arr(args.group, "lm")
gt_lon = np.where(gt_idx >= 0, gt_idx % NL, -1)
lm_lon = np.where(lm_idx >= 0, lm_idx % NL, -1)

os.makedirs(args.out_dir, exist_ok=True)
np.savez_compressed(os.path.join(args.out_dir, "per_frame_l2.npz"), valid=valid, step=step.astype(np.float32),
                    **{f"pt_{k}": v.astype(np.float32) for k, v in pt.items()},
                    **{f"rep_{k}": v.astype(np.float32) for k, v in rep.items()},
                    avg=avg.astype(np.float32), trig=trig, used=used, meta=meta, gt_lon=gt_lon, lm_lon=lm_lon,
                    names=np.array(names))

ref = names.index(args.ref) if args.ref else 0
L = []
P = L.append

def row(label, m):
    """m: [N] frame mask (combined with valid). report-style 1s/2s/3s/avg per run (+ point L2 in parentheses)."""
    m = m & valid
    cells = []
    for r in range(len(names)):
        cells.append("%.3f / %.3f / %.3f / **%.4f**" % tuple(np.nanmean(x[r][m]) for x in (rep["1s"], rep["2s"], rep["3s"], avg)))
    P(f"| {label} | {m.sum()} | " + " | ".join(cells) + " |")

def head(title):
    P(f"\n### {title}\n")
    P("| frames | n | " + " | ".join(f"{n} (1s/2s/3s/avg)" for n in names) + " |")
    P("|---|---|" + "---|" * len(names))

P(f"# per-frame L2 ({', '.join(names)}); group = {args.group}, ref = {names[ref]}\n")
P(f"valid (complete GT future) frames: {valid.sum()} / {N}. Values = report-style running mean L2 (m).")
head("Aggregate (should match each run's report)")
row("all valid", np.ones(N, bool))
P("\n point L2 at exactly 1s/2s/3s (all valid): " + "; ".join(
    f"{n} %.3f/%.3f/%.3f" % (np.nanmean(pt['1s'][r][valid]), np.nanmean(pt['2s'][r][valid]), np.nanmean(pt['3s'][r][valid]))
    for r, n in enumerate(names)))

gi = names.index(args.group)
head("By trigger (trigger mask of the group run)")
row("triggered", trig[gi])
row("not triggered", ~trig[gi])
row("triggered & group used fb", trig[gi] & used[gi])

has = (gt_lon >= 0) & (lm_lon >= 0) & used[gi]
head(f"By {args.group} longitudinal action vs GT (frames where {args.group} fed back an action)")
row("lon LM == GT", has & (lm_lon == gt_lon))
row("lon LM != GT", has & (lm_lon != gt_lon))
brake = (gt_lon >= 2)
row("GT dec/stop, LM acc/keep (brake miss)", has & brake & (lm_lon <= 1))
row("GT acc/keep, LM dec/stop (false brake)", has & ~brake & (lm_lon >= 2))
head(f"Confusion cells (rows GT lon, LM = {args.group}); only cells with n>=30")
for a in range(NL):
    for b in range(NL):
        m = has & (gt_lon == a) & (lm_lon == b)
        if (m & valid).sum() >= 30:
            row(f"GT {LONGITUDINAL_NAMES[a]} -> LM {LONGITUDINAL_NAMES[b]}", m)

P(f"\n### Per-frame difference vs {names[ref]} (avg L2, valid frames; <0 = better than ref)\n")
P("| run | mean diff | frames better | frames worse | 1s diff | 2s diff | 3s diff |")
P("|---|---|---|---|---|---|---|")
for r, n in enumerate(names):
    if r == ref:
        continue
    d = (avg[r] - avg[ref])[valid]
    P(f"| {n} | %+.4f | {(d < -1e-6).sum()} | {(d > 1e-6).sum()} | %+.4f | %+.4f | %+.4f |" % (
        d.mean(), *[np.nanmean((rep[k][r] - rep[k][ref])[valid]) for k in ("1s", "2s", "3s")]))

open(os.path.join(args.out_dir, "summary.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
