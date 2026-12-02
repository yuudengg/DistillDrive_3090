"""Presentation video: 3 front cameras + BEV (det / map / GT / E plan after plan 2) + GT-based language label.
CPU only, reads existing results (E dump + fix1 labels + nuScenes cams). Output -> work_dirs/vis_1202/frames/<scene>/
Usage: python tools/feasibility/lang_dump_video.py scene-0925   (then ffmpeg -framerate 2 -i frames/<scene>/%03d.png ...)
"""
import json, os, pickle, sys, textwrap
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon as MPoly
from PIL import Image

ROOT = "/workspace/yujung/DistillDrive"
OUT = os.path.join(ROOT, "work_dirs/vis_1202")
LABELS = "/workspace/yujung/vl_labels/out/val/labels_v100_yujeong_0_28130_val_fix1.json"
DET_TH, MAP_TH = 0.3, 0.3
CAMS = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"]
CMD = {0: "turn right", 1: "turn left", 2: "go straight"}
EGO_W, EGO_L = 4.084, 1.85  # along heading, across (repo PlanningMetric)
CLS_COLOR = {"vehicle": "#e8743b", "pedestrian": "#d62728", "cyclist": "#bcbd22", "static": "#8c8c8c"}
MAP_STYLE = {0: dict(c="#2ca9b7", lw=1.4), 1: dict(c="#9aa0a6", lw=1.0, ls="--"), 2: dict(c="#333333", lw=1.6)}


def cls_group(lab):
    return "vehicle" if lab <= 4 else "pedestrian" if lab == 8 else "cyclist" if lab in (6, 7) else "static"


def box_corners(c, w, l, yaw):
    h = np.array([np.cos(yaw), np.sin(yaw)]); n = np.array([-np.sin(yaw), np.cos(yaw)])
    return np.stack([c + a * 0.5 * w * h + b * 0.5 * l * n for a, b in [(1, 1), (1, -1), (-1, -1), (-1, 1)]])


def traj0(t):
    return np.vstack([np.zeros((1, 2)), t])


def render(job):
    rec, lab, info, name, k, n, path = job
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor("white")
    # top: cameras
    for i, cam in enumerate(CAMS):
        ax = fig.add_axes([i / 3, 2 / 3, 1 / 3, 1 / 3])
        img = Image.open(os.path.join(ROOT, info["cams"][cam]["data_path"])).resize((640, 360))
        ax.imshow(img); ax.axis("off")
        ax.text(8, 22, cam, color="white", fontsize=11, weight="bold",
                bbox=dict(fc="black", alpha=0.55, lw=0, pad=2))
    # bottom-left: BEV (x right, y forward)
    ax = fig.add_axes([0.035, 0.05, 0.33, 0.58])
    m = rec["map"]
    for v, s, l in zip(m["vectors"], m["scores"], m["labels"]):
        if s >= MAP_TH:
            ax.plot(v[:, 0], v[:, 1], zorder=1, **MAP_STYLE[int(l)])
    d = rec["det"]
    for b, s, l in zip(d["boxes"], d["cls_scores"], d["labels"]):
        if s >= DET_TH:
            col = CLS_COLOR[cls_group(int(l))]
            ax.add_patch(MPoly(box_corners(b[:2], b[3], b[4], b[6]), fill=True, fc=col, alpha=0.25, ec=col, lw=1.3, zorder=3))
    ax.add_patch(MPoly(box_corners(np.array([0, 0.5]), EGO_W, EGO_L, np.pi / 2), fc="none", ec="#1f77b4", lw=1.5, zorder=4))
    g = rec["analysis_gt_only"]
    if g["valid"]:
        gt = traj0(g["gt_traj"][g["gt_mask"]])
        ax.plot(gt[:, 0], gt[:, 1], "-o", c="#2ca02c", lw=1.8, ms=3.5, zorder=9)
    changed = bool(rec["B"]["changed"])
    if changed:
        a = traj0(rec["A"]["traj"])
        ax.plot(a[:, 0], a[:, 1], "--", c="#ff00cc", lw=2.4, zorder=8)
    b = traj0(rec["B"]["traj"])
    ax.plot(b[:, 0], b[:, 1], "-o", c="#1f3fbf", lw=3.2, ms=5, zorder=7)
    ax.set_xlim(-20, 20); ax.set_ylim(-8, 32); ax.set_aspect("equal")
    ax.tick_params(labelsize=8); ax.grid(alpha=0.25)
    ax.set_xlabel("x (m, right)", fontsize=9); ax.set_ylabel("y (m, forward)", fontsize=9)
    ax.set_title("BEV (prediction, lidar frame)", fontsize=11)
    hd = [Line2D([], [], c="#2ca02c", marker="o", lw=2.5, label="GT ego trajectory"),
          Line2D([], [], c="#1f3fbf", marker="o", lw=2.5, label="E plan (after plan 2)"),
          Line2D([], [], c="#ff00cc", ls="--", lw=2.4, label="E plan before plan 2 (only if changed)"),
          Patch(fc=CLS_COLOR["vehicle"], alpha=0.5, label="det: vehicle"),
          Patch(fc=CLS_COLOR["pedestrian"], alpha=0.5, label="det: pedestrian"),
          Patch(fc=CLS_COLOR["cyclist"], alpha=0.5, label="det: (motor)cycle"),
          Patch(fc=CLS_COLOR["static"], alpha=0.5, label="det: barrier / cone"),
          Line2D([], [], c="#2ca9b7", lw=1.4, label="map: ped crossing"),
          Line2D([], [], c="#9aa0a6", ls="--", lw=1.0, label="map: lane divider"),
          Line2D([], [], c="#333333", lw=1.6, label="map: road boundary")]
    fig.legend(handles=hd, loc="lower left", bbox_to_anchor=(0.375, 0.05), fontsize=9.5, frameon=True,
               title=f"det cls score >= {DET_TH}, map score >= {MAP_TH}", title_fontsize=9)
    # bottom-right: text
    sp = float(rec["ego"]["speed"]) if rec["ego"]["can_bus_available"] else float(lab["current_speed"])
    W = 70
    lines = [(f"{name}    frame {k + 1} / {n}", 22, "bold", "black"),
             ("", 8, "normal", "black"),
             (f"Command: {CMD[int(rec['cmd'])]}", 16, "normal", "black"),
             (f"Current speed: {sp:.1f} m/s ({sp * 3.6:.0f} km/h)", 16, "normal", "black"),
             ("", 8, "normal", "black"),
             (f"Action (lateral):        {lab['action_lateral']}", 16, "bold", "#1f3fbf"),
             (f"Action (longitudinal): {lab['action_longitudinal']}", 16, "bold", "#1f3fbf"),
             ("", 8, "normal", "black"),
             ("Reason:", 15, "bold", "black")]
    for r in (lab["reason_lateral"], lab["reason_longitudinal"]):
        for j, t in enumerate(textwrap.wrap(r, W)):
            lines.append((("- " if j == 0 else "  ") + t, 14, "normal", "#222222"))
    if changed:
        lines += [("", 8, "normal", "black"),
                  (f"Plan 2 changed the candidate (mode {rec["A"]["mode"]} -> {rec["B"]["mode"]}; before = dashed)", 14, "bold", "#c0392b")]
    y = 0.625
    for t, fs, wt, c in lines:
        fig.text(0.585, y, t, fontsize=fs, weight=wt, color=c, va="top", family="DejaVu Sans")
        y -= fs / 1080 * 1.75
    fig.text(0.995, 0.008, "Explanation: GT-based label (before language model training)", ha="right", va="bottom",
             fontsize=10, color="#555555", style="italic")
    fig.savefig(path, dpi=100); plt.close(fig)
    return path


def main():
    L = json.load(open(LABELS)); L.pop("_file_meta", None)
    infos = {x["token"]: x for x in pickle.load(open(os.path.join(ROOT, "data/nuscenes/nuscenes_infos_val.pkl"), "rb"))["infos"]}
    tok = {s["name"]: s["token"] for s in json.load(open(os.path.join(ROOT, "data/nuscenes/v1.0-trainval/scene.json")))}
    for name in sys.argv[1:]:
        recs = pickle.load(open(os.path.join(ROOT, "work_dirs/lang_dump/val", tok[name] + ".pkl"), "rb"))
        recs = [r for r in recs if r["sample_token"] in L]      # keyframes with a label (last ~3 s have none)
        fd = os.path.join(OUT, "frames", name); os.makedirs(fd, exist_ok=True)
        jobs = [(r, L[r["sample_token"]], infos[r["sample_token"]], name, k, len(recs), os.path.join(fd, f"{k:03d}.png"))
                for k, r in enumerate(recs)]
        with Pool(16) as p:
            p.map(render, jobs)
        print(name, len(recs), "frames, changed at", [k for k, r in enumerate(recs) if r["B"]["changed"]])


if __name__ == "__main__":
    main()
