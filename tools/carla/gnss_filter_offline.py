"""Offline check of gnss_filter.GnssKalman on an agent log (distilldrive_agent_log.json). CPU only.
    python tools/carla/gnss_filter_offline.py work_dirs/carla/first_run/distilldrive_agent_log.json
Metrics (raw GNSS vs filtered), no ground-truth pose in the first-run log:
  stationary jitter : per-tick position jump while speed < 0.01 m/s on both ticks
  0.5 s ratio       : |p(t+10) - p(t)| / (mean speed * 0.5 s), speed > 1 m/s
  heading error     : direction of p(t+10) - p(t) vs compass heading, speed > 1 m/s
The filter predicts with speed and compass, so the last two improve partly by construction; with a ground-truth
pose in the log ('gt_xy', DD_LOG_GT_POSE=1) the true position error is reported as well (stopped / moving), after
removing a fixed offset fitted on the raw GNSS: world offset (gps_to_location reference, ~ -177.7 m in x on Town01)
+ antenna mount in the body frame (GNSS sensor at x=-1.4 m).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnss_filter import GnssKalman  # noqa: E402


def metrics(P, S, C, name, gt=None):
    st = (S[1:] < 0.01) & (S[:-1] < 0.01)
    d1 = np.linalg.norm(np.diff(P, axis=0), axis=1)
    d10 = np.linalg.norm(P[10:] - P[:-10], axis=1)
    v10 = (S[10:] + S[:-10]) / 2 * 0.5
    m = v10 > 0.5
    ratio = d10[m] / v10[m]
    mv = P[10:] - P[:-10]
    hd = np.stack([np.sin(C[:-10]), -np.cos(C[:-10])], 1)
    ang = np.degrees(np.abs(np.arctan2(mv[:, 0] * hd[:, 1] - mv[:, 1] * hd[:, 0], (mv * hd).sum(1))))[m]
    out = dict(stat_jump_med=np.median(d1[st]), stat_jump_p95=np.percentile(d1[st], 95),
               ratio_med=np.median(ratio), ratio_p5=np.percentile(ratio, 5), ratio_p95=np.percentile(ratio, 95),
               head_med=np.median(ang), head_p95=np.percentile(ang, 95), n_stat=int(st.sum()), n_move=int(m.sum()))
    if gt is not None:
        e = np.linalg.norm(P - gt, axis=1)
        mv = S > 1
        out.update(gt_stop_med=np.median(e[S < 0.01]), gt_stop_p95=np.percentile(e[S < 0.01], 95),
                   gt_move_med=np.median(e[mv]), gt_move_p95=np.percentile(e[mv], 95), gt_max=e.max())
    print(f"{name:9s} " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in out.items()))
    return out


def fixed_offset(raw, gt, C):
    """Least squares raw - gt = a (world) + b_f * heading + b_s * side (antenna mount). Returns it per tick."""
    h = np.stack([np.sin(C), -np.cos(C)], 1)
    n = np.stack([np.cos(C), np.sin(C)], 1)
    A = np.zeros((2 * len(C), 4))
    A[0::2, 0], A[1::2, 1] = 1, 1
    A[0::2, 2], A[1::2, 2], A[0::2, 3], A[1::2, 3] = h[:, 0], h[:, 1], n[:, 0], n[:, 1]
    a0, a1, bf, bs = np.linalg.lstsq(A, (raw - gt).reshape(-1), rcond=None)[0]
    print(f"fixed offset: world ({a0:.2f}, {a1:.2f}) m, antenna forward {bf:.2f} m side {bs:.2f} m")
    return np.array([a0, a1]) + bf * h + bs * n


def main(path, gnss_std=None, proc_std=None):
    L = json.load(open(path))
    raw = np.array([x["pos"] for x in L], dtype=np.float64)
    S = np.array([x["speed"] for x in L], dtype=np.float64)
    C = np.array([x["compass"] for x in L], dtype=np.float64)
    gt = np.array([x["gt_xy"] for x in L]) if "gt_xy" in L[0] else None
    if gt is not None:
        gt = gt + fixed_offset(raw, gt, C)
    kw = {k: v for k, v in dict(gnss_std=gnss_std, proc_std=proc_std).items() if v is not None}
    kf = GnssKalman(**kw)
    filt = np.array([kf.step(raw[i], S[i], C[i]) for i in range(len(L))])
    print(f"{path}  ticks {len(L)}  filter {kw or 'default'}")
    return metrics(raw, S, C, "raw", gt), metrics(filt, S, C, "filtered", gt)


if __name__ == "__main__":
    main(sys.argv[1])
