"""mix + measured ego status (feedback off / classifier action / accel LM action) vs D seed0/1, D + ego status and the
mix checkpoint without ego status. L2 1s/2s/3s/avg and collision = the report-style row of each run's eval.log table,
NDS from report.json; rows are means over the available runs (n shown).

Criterion (2026-12-27): mix + ego with feedback (classifier / accel LM) vs D + ego (3-run mean):
  collision at least 0.03 %p lower AND L2 avg within +0.0127 (the D seed0/seed1 gap).

  python tools/feasibility/make_mix_egostatus_report.py   # -> work_dirs/mix_egostatus/table.md
"""
import json
import os
import re

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(R, "work_dirs", "mix_egostatus")
FB = "/workspace/yujung/DistillDrive_fbmix_wt/work_dirs"
UB, MIX = os.path.join(FB, "feedback_ub", "eval"), os.path.join(FB, "feedback_mix")
EGO = "/workspace/yujung/DistillDrive_egost_wt/work_dirs/d_egostatus/seed0/eval"
COL_MARGIN, L2_MARGIN = 0.03, 0.0127


def row(log, key):
    for line in open(log, errors="ignore"):
        m = re.match(rf"\|\s*{key}\s*\|(.*)\|\s*$", line)
        if m:
            return [float(v.strip().rstrip("%")) for v in m.group(1).split("|")]
    raise KeyError(f"{key} not in {log}")


def one(d):
    lg = os.path.join(d, "eval.log")
    if not os.path.exists(lg):  # mix_off_dump: log saved next to the folder
        lg = d.rstrip("/") + ".log"
    l2, col = row(lg, "L2"), row(lg, "obj_box_col")
    rep = json.load(open(os.path.join(d, "report.json")))
    return dict(L2_1s=l2[1], L2_2s=l2[3], L2_3s=l2[5], L2=l2[6], col=col[6], NDS=rep["eval"]["NDS"],
                fb=rep.get("feedback_ratio"))


def mean(dirs):
    runs = [one(d) for d in dirs if os.path.exists(os.path.join(d, "report.json"))]
    if not runs:
        return None
    out = {k: float(np.mean([r[k] for r in runs])) for k in ("L2_1s", "L2_2s", "L2_3s", "L2", "col", "NDS")}
    out.update(n=len(runs), L2_runs=[r["L2"] for r in runs], col_runs=[r["col"] for r in runs],
               fb=runs[0]["fb"])
    return out


ME = os.path.join(OUT, "seed0", "eval")
rows = {
    "D seed0": mean([os.path.join(UB, "D_seed0", f"run{r}") for r in (1, 2, 3)]),
    "D seed1": mean([os.path.join(UB, "D_seed1", f"run{r}") for r in (1, 2, 3)]),
    "D + ego status": mean([os.path.join(EGO, f"run{r}") for r in (1, 2, 3)]),
    "mix + 되먹임 끔": mean([os.path.join(MIX, "eval", d) for d in ("mix_off", "mix_off_dump")]),
    "mix + 분류기 행동": mean([os.path.join(MIX, "new_lm", "clf_accel", d) for d in ("eval", "eval_run2", "eval_run3")]),
    "mix + 가속도 LM 행동": mean([os.path.join(MIX, "new_lm", "accel_s0", d) for d in ("eval", "eval_run2", "eval_run3")]),
    "mix + ego + 되먹임 끔": mean([os.path.join(ME, f"off_run{r}") for r in (1, 2, 3)]),
    "mix + ego + 분류기 행동": mean([os.path.join(ME, f"clf_run{r}") for r in (1, 2, 3)]),
    "mix + ego + 가속도 LM 행동": mean([os.path.join(ME, f"lm_run{r}") for r in (1, 2, 3)]),
}
rows = {k: v for k, v in rows.items() if v is not None}
D0, D1 = rows["D seed0"], rows["D seed1"]
gap_l2, gap_col = abs(D0["L2"] - D1["L2"]), abs(D0["col"] - D1["col"])
EG = rows["D + ego status"]

L = ["| 모델 | 평가 횟수 | 되먹임 적용 | L2 1s | L2 2s | L2 3s | **L2 평균** | 충돌률 | NDS | L2 vs D+ego | 충돌률 vs D+ego |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for name, m in rows.items():
    fb = "-" if m["fb"] is None else f"{m['fb'] * 100:.1f}%"
    dl = "-" if name == "D + ego status" else f"{m['L2'] - EG['L2']:+.4f}"
    dc = "-" if name == "D + ego status" else f"{m['col'] - EG['col']:+.3f}%p"
    L.append(f"| {name} | {m['n']} | {fb} | {m['L2_1s']:.4f} | {m['L2_2s']:.4f} | {m['L2_3s']:.4f} | **{m['L2']:.4f}** | "
             f"{m['col']:.3f}% | {m['NDS']:.4f} | {dl} | {dc} |")
L.append(f"\n시드차 |D0 − D1|: L2 평균 {gap_l2:.4f}, 충돌률 {gap_col:.3f}%p")

L.append(f"\n### 판단: mix + ego 되먹임 vs D + ego (충돌률 {COL_MARGIN:.2f}%p 이상 낮고, L2 +{L2_MARGIN} 이내)\n")
L.append("| 비교 | 충돌률 차 | 충돌 조건 | L2 차 | L2 조건 | 판정 |")
L.append("|---|---|---|---|---|---|")
for name in ("mix + ego + 분류기 행동", "mix + ego + 가속도 LM 행동", "mix + ego + 되먹임 끔"):
    if name not in rows:
        continue
    m = rows[name]
    dc, dl = m["col"] - EG["col"], m["L2"] - EG["L2"]
    ok_c, ok_l = dc <= -COL_MARGIN, dl <= L2_MARGIN
    L.append(f"| {name} vs D + ego | {dc:+.3f}%p | {'✅' if ok_c else '❌'} | {dl:+.4f} | {'✅' if ok_l else '❌'} | "
             f"{'통과' if ok_c and ok_l else '미통과'} |")

L.append("\n### 같은 ckpt 안에서 되먹임 효과 (되먹임 켬 − 끔)\n")
L.append("| ckpt | 행동 | L2 차 | 충돌률 차 |")
L.append("|---|---|---|---|")
for ck, off in (("mix + ego", "mix + ego + 되먹임 끔"), ("mix", "mix + 되먹임 끔")):
    for act in ("분류기 행동", "가속도 LM 행동"):
        on = f"{ck} + {act}"
        if on in rows and off in rows:
            L.append(f"| {ck} | {act} | {rows[on]['L2'] - rows[off]['L2']:+.4f} | {rows[on]['col'] - rows[off]['col']:+.3f}%p |")

L.append("\n### 실행별 값\n")
for name, m in rows.items():
    L.append(f"- {name}: L2 {', '.join(f'{x:.4f}' for x in m['L2_runs'])} / 충돌 {', '.join(f'{x:.3f}%' for x in m['col_runs'])}")
L.append("\n평가: D·D+ego = queue_matmul_eval.py --variant source(matmul 식), tracking 끔. mix·mix+ego = "
         "feedback_action_eval.py(끔) / feedback_combo_eval.py --policy lm(분류기·LM 표, 매칭 안 되면 rule), --queue matmul, "
         "tracking 끔(config). 분류기 = new_lm/clf_accel/lm_table.json, 가속도 LM = new_lm/accel_s0/lm_table.json. "
         "mix + 되먹임 끔은 기존 2회(mix_off, mix_off_dump).")
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "table.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
