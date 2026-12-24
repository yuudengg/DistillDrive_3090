"""D + measured ego status baseline vs D seed0/1 vs mix ckpt (classifier / accel LM feedback).

L2 1s/2s/3s/avg and collision = the report-style row of each run's eval.log table (same as feedback reports);
NDS from report.json. Multi-run rows are means; the D seed gap |D0 - D1| is the significance yardstick.

  python tools/feasibility/make_egostatus_report.py   # -> work_dirs/d_egostatus/table.md
"""
import json
import os
import re

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(R, "work_dirs", "d_egostatus")
FB = "/workspace/yujung/DistillDrive_fbmix_wt/work_dirs"
UB, MIX = os.path.join(FB, "feedback_ub", "eval"), os.path.join(FB, "feedback_mix")


def row(log, key):
    for line in open(log, errors="ignore"):
        m = re.match(rf"\|\s*{key}\s*\|(.*)\|\s*$", line)
        if m:
            return [float(v.strip().rstrip("%")) for v in m.group(1).split("|")]
    raise KeyError(f"{key} not in {log}")


def one(d):
    l2, col = row(os.path.join(d, "eval.log"), "L2"), row(os.path.join(d, "eval.log"), "obj_box_col")
    nds = json.load(open(os.path.join(d, "report.json")))["eval"]["NDS"]
    return dict(L2_1s=l2[1], L2_2s=l2[3], L2_3s=l2[5], L2=l2[6], col=col[6], NDS=nds)


def mean(dirs):
    runs = [one(d) for d in dirs if os.path.exists(os.path.join(d, "report.json"))]
    out = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    out["n"] = len(runs)
    out["L2_runs"] = [r["L2"] for r in runs]
    return out


rows = {
    "D seed0": mean([os.path.join(UB, "D_seed0", f"run{r}") for r in (1, 2, 3)]),
    "D seed1": mean([os.path.join(UB, "D_seed1", f"run{r}") for r in (1, 2, 3)]),
    "D + ego status (CAN 속도·가속도) seed0": mean([os.path.join(OUT, "seed0", "eval", f"run{r}") for r in (1, 2, 3)]),
    "mix ckpt + 분류기 행동": mean([os.path.join(MIX, "new_lm", "clf_accel", "eval")]),
    "mix ckpt + 가속도 LM s0": mean([os.path.join(MIX, "new_lm", "accel_s0", "eval")]),
}
D0, D1 = rows["D seed0"], rows["D seed1"]
gap_l2, gap_col = abs(D0["L2"] - D1["L2"]), abs(D0["col"] - D1["col"])
EG = rows["D + ego status (CAN 속도·가속도) seed0"]

L = ["| 모델 | 평가 횟수 | L2 1s | L2 2s | L2 3s | **L2 평균** | 충돌률 | NDS | L2 vs D seed0 | 충돌률 vs D seed0 |",
     "|---|---|---|---|---|---|---|---|---|---|"]


def mark(dv, gap):
    big = abs(dv) > gap
    return f"{dv:+.4f}{' (시드차보다 큼)' if big else ' (시드차 안)'}"


for name, m in rows.items():
    dl2 = mark(m["L2"] - D0["L2"], gap_l2) if name != "D seed0" else "-"
    dcol = (f"{m['col'] - D0['col']:+.3f}%p{' (시드차보다 큼)' if abs(m['col'] - D0['col']) > gap_col else ' (시드차 안)'}"
            if name != "D seed0" else "-")
    L.append(f"| {name} | {m['n']} | {m['L2_1s']:.4f} | {m['L2_2s']:.4f} | {m['L2_3s']:.4f} | **{m['L2']:.4f}** | "
             f"{m['col']:.3f}% | {m['NDS']:.4f} | {dl2} | {dcol} |")
L.append(f"\n시드차 기준 |D0 − D1|: L2 평균 {gap_l2:.4f}, 충돌률 {gap_col:.3f}%p")
L.append("\n### ego status 기준선 vs mix ckpt 피드백 (차이 > 시드차면 표시)\n")
L.append("| 비교 | L2 평균 차 (ego − 상대) | 충돌률 차 |")
L.append("|---|---|---|")
for name in ("mix ckpt + 분류기 행동", "mix ckpt + 가속도 LM s0", "D seed0", "D seed1"):
    m = rows[name]
    dl, dc = EG["L2"] - m["L2"], EG["col"] - m["col"]
    L.append(f"| ego status vs {name} | {dl:+.4f}{' (시드차보다 큼)' if abs(dl) > gap_l2 else ' (시드차 안)'} | "
             f"{dc:+.3f}%p{' (시드차보다 큼)' if abs(dc) > gap_col else ' (시드차 안)'} |")
L.append(f"\nego status 3회 L2: {', '.join(f'{x:.4f}' for x in EG['L2_runs'])}")
L.append("평가: D·ego status = queue_matmul_eval.py --variant source(이 브랜치 소스 = matmul 식), tracking 끔, 3회 평균. "
         "mix ckpt 행은 각 1회(feedback_combo_eval --queue matmul); 가속도 LM 재실행 1회는 0.6262 (실행 간 흔들림 ~0.002).")
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "table.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
