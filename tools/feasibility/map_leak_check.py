"""How much does the GT-future-cleaned label map_context matter? (CPU only, no LM / model inference)

The test labels' map_context (data/language/test_nogt/reasons_val.jsonl) = raw HD-map distances of
05_map_extract_val.py (vl_labels/code/val/map_info_val.json, current pose only) minus a label-time cleanup
that uses the GT future (01_generate_labels.py):
  - TURN_STOP stop line dropped when the GT action is straight / lane change
  - STOP_SIGN stop line dropped when the GT future passes it fast ("not mine")
The accel LM and the map classifier read this map_context ("Map ahead" line / features).

(a) frames whose STOP_SIGN was dropped (vs the rest, and the TURN_STOP-dropped frames for reference):
    action accuracy vs GT-trajectory action (12-way and longitudinal), brake miss, and the driving result of
    the mix checkpoint (per-frame L2 and collision, same rule as planning_eval.py) for off / gt / accel_lm / clf.
(b) map_context rebuilt without the GT future: "raw" (stage 1 only) and "cmd" (the teammate's
    map_context_from_raw: TURN_STOP dropped by the route command), written to NEW files; frames that change
    (dict and rendered 'Map ahead' line).
Nothing under data/ is written.

  PYTHONPATH=.:tools/feasibility python tools/feasibility/map_leak_check.py --out-dir work_dirs/feedback_mix/map_leak \
      --prompt-py <copy of r3090/lang/accel-input:projects/mmdet3d_plugin/models/language/prompt.py>
"""
import argparse
import importlib.util
import json
import os
import pickle
from math import comb

import numpy as np
import torch

import common as C

R = "work_dirs/feedback_mix"
ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", required=True)
ap.add_argument("--prompt-py", required=True, help="pure-python prompt.py of the accel LM branch (describe_map)")
ap.add_argument("--labels", default="data/language/test_nogt/reasons_val.jsonl")
ap.add_argument("--raw-map", default="/workspace/yujung/vl_labels/code/val/map_info_val.json")
ap.add_argument("--config", default="tools/feasibility/configs/recover_feedback_3090_mix.py")
ap.add_argument("--pred", action="append", default=None, help="name=eval_test.jsonl (lm_meta per token)")
ap.add_argument("--run", action="append", default=None, help="name=dump dir with plan.npy + frames.json")
args = ap.parse_args()
args.pred = args.pred or [f"accel_lm={R}/new_lm/accel_s0/eval_test.jsonl",
                          f"clf={R}/new_lm/clf_accel_src/eval_test.jsonl",
                          f"clf_sam_bal={R}/clf_map/eval_test_sam_bal.jsonl"]
args.run = args.run or [f"off={R}/eval/mix_off_dump", f"gt={R}/eval/mix_gt_dump",
                        f"accel_lm={R}/new_lm/accel_s0/eval_dump", f"clf={R}/new_lm/clf_accel/eval"]
os.makedirs(args.out_dir, exist_ok=True)

spec = importlib.util.spec_from_file_location("lm_prompt", args.prompt_py)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

cfg = C.load_cfg(args.config)
from mmdet.datasets import build_dataloader, build_dataset  # noqa: E402

from projects.mmdet3d_plugin.datasets.evaluation.planning.planning_eval import PlanningMetric  # noqa: E402
from projects.mmdet3d_plugin.models.motion.meta_action import (  # noqa: E402
    LATERAL_NAMES, LONGITUDINAL_NAMES, MetaActionHead, gt_meta_action)

NL = len(LONGITUDINAL_NAMES)
TAG2IDX = {f"{lon}+{lat}": a * NL + o for a, lat in enumerate(LATERAL_NAMES) for o, lon in enumerate(LONGITUDINAL_NAMES)}

# ---------- (b) map_context: label vs raw vs command rule ----------
rows = [json.loads(line) for line in open(args.labels)]
raw = json.load(open(args.raw_map))
groups = {"stop_sign_dropped": set(), "turn_stop_dropped": set(), "other_change": set()}
out_raw, out_cmd = [], []
n_chg = {"raw": 0, "cmd": 0}
n_line = {"raw": 0, "cmd": 0}
for r in rows:
    t, lab = r["sample_token"], r["map_context"]
    rw = raw.get(t)
    cm = P.map_context_from_raw(rw, r.get("command"))
    if rw is not None and lab != rw:
        dropped = {k for k in rw if k not in lab}
        same_rest = all(lab.get(k) == rw.get(k) for k in lab)
        if dropped == {"stop_line_dist", "stop_line_type"} and same_rest and rw.get("stop_line_type") == "STOP_SIGN":
            groups["stop_sign_dropped"].add(t)
        elif dropped == {"stop_line_dist", "stop_line_type"} and same_rest and rw.get("stop_line_type") == "TURN_STOP":
            groups["turn_stop_dropped"].add(t)
        else:
            groups["other_change"].add(t)
    for name, mc, out in (("raw", rw, out_raw), ("cmd", cm, out_cmd)):
        n_chg[name] += int(mc != lab)
        n_line[name] += int(P.describe_map(mc) != P.describe_map(lab))
        out.append(dict(r, map_context=mc, map_context_source=f"stage1_{name}"))
for name, out in (("raw", out_raw), ("cmd", out_cmd)):
    with open(os.path.join(args.out_dir, f"reasons_val_map_{name}.jsonl"), "w") as f:
        f.writelines(json.dumps(o, ensure_ascii=False) + "\n" for o in out)

# ---------- GT-trajectory action (as lm_vs_clf_agreement.py) ----------
val = pickle.load(open(cfg.data.test.ann_file, "rb"))
val = val["infos"] if isinstance(val, dict) else val
_lp = cfg.model.head.motion_plan_head.lang_packet_cfg
mh = MetaActionHead(ego_fut_ts=_lp.ego_fut_ts, ego_fut_mode=_lp.ego_fut_mode, **_lp.meta_action)
g_all, v_all = gt_meta_action(mh, torch.tensor(np.stack([i["gt_ego_fut_trajs"] for i in val]), dtype=torch.float32),
                              torch.tensor(np.stack([i["gt_ego_fut_masks"] for i in val]), dtype=torch.float32))
gt = {i["token"]: int(g) for i, g, v in zip(val, g_all.tolist(), v_all.tolist()) if v}
preds = {}
for spec_ in args.pred:
    n, p = spec_.split("=", 1)
    preds[n] = {}
    for line in open(p):
        r = json.loads(line)
        if r.get("lm_meta") in TAG2IDX:
            preds[n][r["sample_token"]] = TAG2IDX[r["lm_meta"]]

# ---------- per-frame L2 and collision of the dump runs (planning_eval rule) ----------
t = cfg.data.test
t.test_mode = True
ds = build_dataset(t)
tokens = [i["token"] for i in ds.data_infos]
N = len(tokens)
names, plans = [], []
for spec_ in args.run:
    n, d = spec_.split("=", 1)
    pl = np.load(os.path.join(d, "plan.npy")).astype(np.float32)[:, :6, :2]
    assert pl.shape[0] == N, (n, pl.shape, N)
    names.append(n)
    plans.append(pl)
cache = os.path.join(args.out_dir, "per_frame_col.npz")
if os.path.exists(cache) and list(np.load(cache)["names"]) == names:
    z = np.load(cache)
    col, valid = z["col"], z["valid"]
else:
    ec = cfg.data.test.eval_config
    eds = build_dataset(ec)
    assert [i["token"] for i in eds.data_infos] == tokens
    dl = build_dataloader(eds, samples_per_gpu=1, workers_per_gpu=2, shuffle=False, dist=False)
    pm = PlanningMetric()
    col = np.zeros((len(names), N, 6), bool)
    valid = np.zeros(N, bool)
    for i, data in enumerate(dl):
        mask = data["gt_ego_fut_masks"][0, :6]
        if not bool(mask.all()):
            continue
        valid[i] = True
        gt_traj = data["gt_ego_fut_trajs"][0, :6].cumsum(dim=0)[:, :2].clone()
        gt_traj[:, 0] = -gt_traj[:, 0]
        for r in range(len(names)):
            tr = torch.from_numpy(plans[r][i]).clone()
            tr[:, 0] = -tr[:, 0]
            _, box = pm.evaluate_coll(tr[None], gt_traj[None], data["fut_boxes"])
            col[r, i] = box.numpy() > 0
        if i % 500 == 0:
            print("collision", i, "/", N, flush=True)
    np.savez_compressed(cache, col=col, valid=valid, names=np.array(names), tokens=np.array(tokens))

gtc = np.cumsum(np.stack([i["gt_ego_fut_trajs"] for i in ds.data_infos]).astype(np.float64), axis=-2)[:, :6, :2]
step = np.sqrt(((np.stack(plans).astype(np.float64) - gtc[None]) ** 2).sum(-1))  # [R, N, 6]


def report_style(x):  # [R, N, 6] -> [R, N]: mean of the running means at 1s / 2s / 3s
    rm = np.cumsum(x, axis=-1) / np.arange(1, 7)
    return (rm[..., 1] + rm[..., 3] + rm[..., 5]) / 3


l2 = report_style(step)
colr = report_style(col.astype(np.float64))
tok_idx = {t_: i for i, t_ in enumerate(tokens)}


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n)


label_tokens = [r["sample_token"] for r in rows]
sets = {"stop_sign_dropped": groups["stop_sign_dropped"],
        "turn_stop_dropped": groups["turn_stop_dropped"],
        "rest (no label-time change)": set(label_tokens) - groups["stop_sign_dropped"] - groups["turn_stop_dropped"]
        - groups["other_change"],
        "all test": set(label_tokens)}
res = {"n_label_rows": len(rows), "groups": {k: len(v) for k, v in groups.items()},
       "map_context_changed_vs_label": n_chg, "map_ahead_line_changed_vs_label": n_line, "subsets": {}}
L = [f"# map_context leak check (test {len(rows)} rows)\n",
     "Label-time cleanup (GT future) vs raw stage-1 map: " + ", ".join(f"{k} {len(v)}" for k, v in groups.items()),
     f"Rebuilt without GT future: raw changes {n_chg['raw']} frames ('Map ahead' line {n_line['raw']}), "
     f"command rule changes {n_chg['cmd']} ('Map ahead' line {n_line['cmd']}).\n"]
for sname, S in sets.items():
    ts = [t_ for t_ in label_tokens if t_ in S and t_ in gt]
    sub = {"n_rows": len(S), "n_gt_valid": len(ts), "gt_lon_hist": {LONGITUDINAL_NAMES[o]: int(sum(gt[t_] % NL == o for t_ in ts)) for o in range(NL)}}
    for pn, pd in preds.items():
        tt = [t_ for t_ in ts if t_ in pd]
        acc12 = float(np.mean([pd[t_] == gt[t_] for t_ in tt])) if tt else float("nan")
        acclon = float(np.mean([pd[t_] % NL == gt[t_] % NL for t_ in tt])) if tt else float("nan")
        brk = [t_ for t_ in tt if gt[t_] % NL >= 2]
        miss = sum(pd[t_] % NL <= 1 for t_ in brk)
        go = [t_ for t_ in tt if gt[t_] % NL <= 1]
        fb = sum(pd[t_] % NL >= 2 for t_ in go)
        sub[pn] = {"n": len(tt), "acc12": acc12, "acc_lon": acclon, "brake_miss": f"{miss}/{len(brk)}",
                   "brake_miss_rate": miss / len(brk) if brk else float("nan"),
                   "false_brake": f"{fb}/{len(go)}", "pred_dec_stop_share": float(np.mean([pd[t_] % NL >= 2 for t_ in tt])) if tt else float("nan")}
    idx = np.array([tok_idx[t_] for t_ in label_tokens if t_ in S and t_ in tok_idx], int)
    idx = idx[valid[idx]]
    sub["n_drive_valid"] = int(len(idx))
    for r, rn in enumerate(names):
        sub[f"drive_{rn}"] = {"L2": float(l2[r, idx].mean()) if len(idx) else float("nan"),
                              "col_pct": float(colr[r, idx].mean() * 100) if len(idx) else float("nan"),
                              "frames_any_col": int(col[r, idx].any(-1).sum())}
    res["subsets"][sname] = sub

# LM vs classifier on the STOP_SIGN frames (paired)
for cn in [n for n in preds if n != "accel_lm"]:
    ts = [t_ for t_ in label_tokens if t_ in groups["stop_sign_dropped"] and t_ in gt and t_ in preds["accel_lm"] and t_ in preds[cn]]
    a = [preds["accel_lm"][t_] % NL == gt[t_] % NL for t_ in ts]
    c = [preds[cn][t_] % NL == gt[t_] % NL for t_ in ts]
    b_, c_ = sum(x and not y for x, y in zip(a, c)), sum(y and not x for x, y in zip(a, c))
    res["subsets"]["stop_sign_dropped"][f"lm_vs_{cn}_lon"] = {"B_lm_only": b_, "C_clf_only": c_, "mcnemar_p": mcnemar(b_, c_)}

# aggregate check vs the reports (all valid frames)
res["aggregate_check_all_valid"] = {rn: {"L2": float(l2[r, valid].mean()), "col_pct": float(colr[r, valid].mean() * 100)}
                                    for r, rn in enumerate(names)}
json.dump(res, open(os.path.join(args.out_dir, "summary.json"), "w"), indent=1)

L.append("Aggregate check (all valid frames, should match the reports): " + "; ".join(
    f"{rn} L2 {v['L2']:.4f} col {v['col_pct']:.3f}%" for rn, v in res["aggregate_check_all_valid"].items()))
L.append("\n| subset | n (GT valid / drive valid) | GT dec/stop share | " + " | ".join(
    f"{pn} acc12 / lon / brake miss" for pn in preds) + " |")
L.append("|---|---|---|" + "---|" * len(preds))
for sname, sub in res["subsets"].items():
    h = sub["gt_lon_hist"]
    share = (h["decelerate"] + h["stop"]) / max(1, sub["n_gt_valid"])
    L.append(f"| {sname} | {sub['n_gt_valid']} / {sub['n_drive_valid']} | {share:.3f} | " + " | ".join(
        f"{sub[pn]['acc12']:.3f} / {sub[pn]['acc_lon']:.3f} / {sub[pn]['brake_miss']}" for pn in preds) + " |")
L.append("\n| subset | " + " | ".join(f"{rn} L2 / col% (frames)" for rn in names) + " |")
L.append("|---|" + "---|" * len(names))
for sname, sub in res["subsets"].items():
    L.append(f"| {sname} | " + " | ".join(
        f"{sub[f'drive_{rn}']['L2']:.4f} / {sub[f'drive_{rn}']['col_pct']:.3f}% ({sub[f'drive_{rn}']['frames_any_col']})"
        for rn in names) + " |")
L.append("\nSTOP_SIGN frames, LM vs classifier (longitudinal): " + "; ".join(
    f"{k[6:]}: B {v['B_lm_only']} / C {v['C_clf_only']} (p {v['mcnemar_p']:.2f})"
    for k, v in res["subsets"]["stop_sign_dropped"].items() if k.startswith("lm_vs_")))
L.append("""
## 한계: 라벨 map_context의 정답 미래 정보 유출 (test 기준)

LM("Map ahead" 줄)과 지도 분류기(sam)는 라벨의 map_context를 입력으로 쓴다. 이 값은 HD 지도 원값(1단계, 현재 자세만 사용)에서
라벨을 만들 때 정답 미래 정보로 일부 정지선을 지운 것이다(01_generate_labels.py). train 라벨도 같은 방식이다.

1. **STOP_SIGN 77프레임 (1.5%)**: 정답 미래 궤적이 표지를 2m 넘게 지나가고(`crossed`), 현재 4m/s 초과, 과거 정지 없음이면
   `stop_line_dist`/`stop_line_type`을 지웠다. "표지 없음 = 멈추지 않음"이 새는 방향이며, 77개 중 75개가 정답 가속·유지다.
2. **TURN_STOP 차선 변경 47프레임 (0.9%)**: 정답 횡방향이 직진·차선 변경이면 TURN_STOP을 지웠다. 직진 914개는 주행 명령과 같아
   새 정보가 아니지만, 47개는 정답이 차선 변경이고 명령은 회전이라 명령만으로는 재현되지 않는다(정답 미래 사용).
3. **영향 (위 표)**: 77프레임에서 LM 종방향 정확도 0.688 vs 분류기 0.636(B 7 / C 3, McNemar p 0.34, 유의하지 않음).
   전체 정확도에 대한 기여는 약 0.001, 되먹임 L2 약 0.0002, 충돌은 4개 실행 모두 같은 1프레임이다. 결론에는 영향이 없다고 본다.
4. **정답 없이 만든 대안** (이 폴더, 기존 라벨은 그대로): `reasons_val_map_raw.jsonl`(1단계 원값, 필터 없음, 1,038프레임 변경),
   `reasons_val_map_cmd.jsonl`(명령 규칙 `map_context_from_raw`, 124프레임 변경 = STOP_SIGN 77 + TURN_STOP 47).
   LM 재학습은 하지 않았다. 다음 가속도 LM 시드 학습 때 지도 입력을 1단계 원값으로 바꾸는 것을 팀과 정하기로 했다.""")
open(os.path.join(args.out_dir, "summary.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
