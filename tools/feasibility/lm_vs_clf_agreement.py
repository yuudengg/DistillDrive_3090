"""Do the accel LM and the speed+accel classifier get the SAME frames right / wrong? (CPU, seconds)

GT = longitudinal action of the GT trajectory (MetaActionHead + gt_meta_action, as measure_lm_actions.py),
frames with a cut-short future excluded. Joined on sample_token. The classifier copies the LM's lateral,
so the comparison is on the longitudinal action (the only part the classifier decides); 12-way is printed too.

  A both right | B LM only right | C classifier only right | D both wrong
  co-error D/(B+C+D), McNemar exact (two-sided binomial on B vs C), same table on brake-miss frames
  (GT decelerate/stop), and the reason labels of B vs C frames (what kind of scene the LM gets that the
  classifier does not).

  PYTHONPATH=.:tools/feasibility python tools/feasibility/lm_vs_clf_agreement.py \
      --lm work_dirs/feedback_mix/new_lm/accel_s0/eval_test.jsonl \
      --clf work_dirs/feedback_mix/new_lm/clf_accel_src/eval_test.jsonl --out-dir work_dirs/feedback_mix/lm_vs_clf
"""
import argparse
import json
import os
import pickle
import re
from collections import Counter
from math import comb

import numpy as np
import torch

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--lm", required=True)
ap.add_argument("--clf", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--config", default="tools/feasibility/configs/recover_feedback_3090_gt.py")
ap.add_argument("--n-examples", type=int, default=12)
args = ap.parse_args()

cfg = C.load_cfg(args.config)
from projects.mmdet3d_plugin.models.motion.meta_action import (  # noqa: E402
    LATERAL_NAMES, LONGITUDINAL_NAMES, MetaActionHead, gt_meta_action)

NL = len(LONGITUDINAL_NAMES)
TAG2IDX = {f"{lon}+{lat}": a * NL + o for a, lat in enumerate(LATERAL_NAMES) for o, lon in enumerate(LONGITUDINAL_NAMES)}
val = pickle.load(open(cfg.data.test.ann_file, "rb"))
val = val["infos"] if isinstance(val, dict) else val
_lp = cfg.model.head.motion_plan_head.lang_packet_cfg
mh = MetaActionHead(ego_fut_ts=_lp.ego_fut_ts, ego_fut_mode=_lp.ego_fut_mode, **_lp.meta_action)
g_all, v_all = gt_meta_action(mh, torch.tensor(np.stack([i["gt_ego_fut_trajs"] for i in val]), dtype=torch.float32),
                              torch.tensor(np.stack([i["gt_ego_fut_masks"] for i in val]), dtype=torch.float32))
gt = {i["token"]: int(g) for i, g, v in zip(val, g_all.tolist(), v_all.tolist()) if v}


def load(p):
    out, bad = {}, 0
    for line in open(p):
        r = json.loads(line)
        if r.get("lm_meta") not in TAG2IDX:
            bad += 1
            continue
        out[r["sample_token"]] = r
    return out, bad


lm, lm_bad = load(args.lm)
cl, cl_bad = load(args.clf)
toks = [t for t in lm if t in cl and t in gt]
excl = dict(lm_rows=len(lm) + lm_bad, lm_parse_fail=lm_bad, clf_rows=len(cl) + cl_bad, clf_parse_fail=cl_bad,
            lm_not_in_clf=sum(t not in cl for t in lm), clf_not_in_lm=sum(t not in lm for t in cl),
            no_valid_gt=sum(t in cl and t not in gt for t in lm), used=len(toks))
G = np.array([gt[t] for t in toks])
L = np.array([TAG2IDX[lm[t]["lm_meta"]] for t in toks])
K = np.array([TAG2IDX[cl[t]["lm_meta"]] for t in toks])
assert (L // NL == K // NL).all(), "classifier lateral should equal the LM lateral"


def mcnemar_exact(b, c):
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def table(mask, lon=True):
    g, l, k = (G % NL, L % NL, K % NL) if lon else (G, L, K)
    g, l, k = g[mask], l[mask], k[mask]
    lr, kr = l == g, k == g
    A, B, Cc, D = int((lr & kr).sum()), int((lr & ~kr).sum()), int((~lr & kr).sum()), int((~lr & ~kr).sum())
    wrong_any = B + Cc + D
    # among frames both wrong: same wrong answer?
    same_wrong = int(((~lr & ~kr) & (l == k)).sum())
    return dict(n=int(mask.sum()), A=A, B=B, C=Cc, D=D, lm_acc=(A + B) / max(1, A + B + Cc + D),
                clf_acc=(A + Cc) / max(1, A + B + Cc + D), co_error=D / max(1, wrong_any),
                lm_wrong_also_clf_wrong=D / max(1, B + D) if False else D / max(1, Cc + D),
                clf_wrong_also_lm_wrong=D / max(1, B + D), both_wrong_same_answer=same_wrong / max(1, D),
                mcnemar_p=mcnemar_exact(B, Cc), action_agree=float((l == k).mean()))


ALL = np.ones(len(toks), bool)
brake = (G % NL) >= 2
res = {"exclusions": excl, "lon_all": table(ALL), "12way_all": table(ALL, lon=False), "lon_gt_dec_stop": table(brake),
       "lon_gt_dec_only": table((G % NL) == 2), "lon_gt_acc_keep": table(~brake)}
# brake-miss definition from the measure script: GT dec/stop, prediction acc/keep
lmiss, kmiss = brake & ((L % NL) <= 1), brake & ((K % NL) <= 1)
res["brake_miss_overlap"] = dict(gt_dec_stop=int(brake.sum()), lm_miss=int(lmiss.sum()), clf_miss=int(kmiss.sum()),
                                 both_miss=int((lmiss & kmiss).sum()), lm_only_miss=int((lmiss & ~kmiss).sum()),
                                 clf_only_miss=int((~lmiss & kmiss).sum()),
                                 mcnemar_p=mcnemar_exact(int((lmiss & ~kmiss).sum()), int((~lmiss & kmiss).sum())))

# reason labels (label text = the GT reason sentence) of B vs C frames: what scene the LM gets right alone
KEYS = [("pedestrian", r"pedestrian"), ("traffic light", r"traffic light|red light|green light|signal"),
        ("vehicle ahead", r"vehicle ahead|car ahead|truck ahead|bus ahead|lead vehicle|vehicle in front|following"),
        ("intersection", r"intersection"), ("stop sign", r"stop sign"), ("crosswalk", r"crosswalk|crossing"),
        ("turn", r"\bturn"), ("unknown reason", r"unknown")]


def reasons(sel):
    c = Counter()
    for t in np.array(toks)[sel]:
        lab = (lm[t].get("label") or "").lower()
        hit = [k for k, p in KEYS if re.search(p, lab)]
        for k in hit or ["(other)"]:
            c[k] += 1
    n = int(sel.sum())
    return {k: f"{v} ({v / max(1, n):.0%})" for k, v in c.most_common()}, n


lr, kr = (L % NL) == (G % NL), (K % NL) == (G % NL)
res["reasons"] = {}
for name, sel in [("A_both_right", lr & kr), ("B_lm_only", lr & ~kr), ("C_clf_only", ~lr & kr), ("D_both_wrong", ~lr & ~kr),
                  ("B_lm_only_on_gt_dec_stop", lr & ~kr & brake), ("C_clf_only_on_gt_dec_stop", ~lr & kr & brake)]:
    r, n = reasons(sel)
    res["reasons"][name] = dict(n=n, **r)

LON = LONGITUDINAL_NAMES
ex = []
rng = np.random.RandomState(0)
for i in rng.permutation(np.where(lr & ~kr & brake)[0])[: args.n_examples]:
    t = toks[i]
    ex.append(dict(token=t, gt=LON[G[i] % NL], lm=LON[L[i] % NL], clf=LON[K[i] % NL],
                   speed=float(val[[j for j, v in enumerate(val) if v["token"] == t][0]]["ego_status"][6]),
                   label=lm[t].get("label"), lm_generated=lm[t].get("generated")))
res["examples_B_on_gt_dec_stop"] = ex

os.makedirs(args.out_dir, exist_ok=True)
json.dump(res, open(os.path.join(args.out_dir, "agreement.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "examples_B_on_gt_dec_stop"}, indent=1, ensure_ascii=False))
for e in ex:
    print(f"- {e['token'][:8]} v={e['speed']:.1f} GT {e['gt']} LM {e['lm']} clf {e['clf']} | label: {e['label']} | LM: {e['lm_generated']}")
