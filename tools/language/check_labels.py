"""Content check of Kaggle reason labels (labels_vXX_*.json) against the GT trajectory and the label's own facts.

    python tools/language/check_labels.py labels_v100_yujeong_0_28130_fix1.json labels_v100_yujeong_0_28130_val_fix1.json \
        --pkl infos_lang_train.pkl infos_lang_val.pkl --out-dir work_dirs/label_check

convert_kaggle_labels.py drops rows whose FORMAT is broken (unknown, you/your, missing field ...).
This script looks for rows whose format is fine but whose CONTENT may be wrong. Nothing is changed or dropped;
it writes a report and a list of candidates for a person to look at.

Outputs (in --out-dir)
  report.md     counts per check, label vs rule confusion, unknown breakdown, examples per check
  issues.csv    one row per flagged sample: token, file, flags, action, rule action, reason, map context

Checks
  rule_lateral       label left/right/straight != MetaActionHead rule on gt_ego_fut_trajs
  rule_longitudinal  label accelerate/keep/decelerate/stop != MetaActionHead rule (start moving = accelerate,
                     stay stopped = stop, the same mapping as convert_kaggle_labels.py)
  no_gt_traj         sample not in the pkl or its future is cut (cannot run the rule)
  unknown_reason     the longitudinal reason is the "unknown" sentence (the row is dropped from training)
  verb_vs_action     the reason's verb (accelerates / keeps / decelerates / stops ...) is a different action
  no_cause           the reason has no cause ("The ego vehicle accelerates.")
  map_ungrounded     the reason names a stop line / traffic light / intersection / crosswalk that map_context lacks
  map_distance       the distance in the reason is more than --dist-tol m away from map_context
  ped_but_go         ped_crossing is set but the action is accelerate / start moving / keep speed
  crosswalk_but_go   crosswalk_stop is set but the action is not stop / stay stopped / decelerate
  cut_in_unmentioned cut_in is set but the reason does not mention it
The rule is the same MetaActionHead code the driving model uses (loaded through _compat.py, no mmcv needed), with the
thresholds of lang_packet_cfg.meta_action in projects/configs/stage2 by default (first vs last step, +10% / -15%).
--acc-ratio 1.2 --dec-ratio 0.8 --num-speed-steps 2 gives the MetaActionHead defaults.
"""
import argparse
import csv
import json
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _compat import load_meta_action_module  # noqa: E402

LATERAL = {"straight": "straight", "turn left": "left", "change lane left": "left",
           "turn right": "right", "change lane right": "right"}
LONGITUDINAL = {"accelerate": "accelerate", "start moving": "accelerate", "keep speed": "keep",
                "decelerate": "decelerate", "stop": "stop", "stay stopped": "stop"}
UNKNOWN = "unknown from the visible scene"
# first verb of "The ego vehicle <verb> ..." -> longitudinal class it describes
VERBS = [(r"accelerat|starts moving|speeds up", "accelerate"), (r"keeps|continues|maintains", "keep"),
         (r"decelerat|slows", "decelerate"), (r"stops|stays stopped|remains stopped", "stop")]
# map element named in a reason -> map_context keys that ground it (any one is enough; crosswalk is checked separately)
# "a stop line ... at a traffic light" is grounded by stop_line_type TRAFFIC_LIGHT, see grounded()
MAP_WORDS = {"stop line": ("stop_line_dist", "tl_stopline_dist"),
             "traffic light": ("traffic_light_dist", "tl_stopline_dist", "tl_paired_dist"),
             "intersection": ("intersection_dist", "traffic_light_dist")}  # "a traffic light at the intersection"
CROSSWALK = re.compile(r"crosswalk|pedestrian crossing|zebra")
NUM = re.compile(r"(\d+(?:\.\d+)?)\s?m\b")
CAUSE = re.compile(r"\b(as|because|due|while|before|toward|towards|to|since|for|behind|after)\b")
CHECKS = ["rule_lateral", "rule_longitudinal", "no_gt_traj", "unknown_reason", "verb_vs_action", "no_cause",
          "map_ungrounded", "map_distance", "ped_but_go", "crosswalk_but_go", "cut_in_unmentioned"]


def load_labels(paths):
    """-> {token: (file name, row)}; a later file wins for the same token, like convert_kaggle_labels.py"""
    out = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        for tok, row in data.items():
            if tok != "_file_meta" and isinstance(row, dict):
                out[tok] = (Path(p).name, row)
    return out


def rule_actions(pkl_paths, tokens, **meta_kwargs):
    """MetaActionHead on the GT future of each token -> {token: (lateral name, longitudinal name)}"""
    ma = load_meta_action_module()
    head = ma.MetaActionHead(**meta_kwargs)
    keep, trajs = [], []
    for p in pkl_paths:
        with open(p, "rb") as f:
            data = pickle.load(f)
        for info in data["infos"] if isinstance(data, dict) else data:
            if info["token"] in tokens and np.asarray(info["gt_ego_fut_masks"]).min() >= 1:
                keep.append(info["token"])
                trajs.append(np.asarray(info["gt_ego_fut_trajs"], dtype=np.float32))
    if not keep:
        return {}
    out = head(torch.from_numpy(np.stack(trajs))[:, None, None])  # [N, 1, 1, T, 2] offsets like plan_reg
    lat, lon = out["lateral"][:, 0, 0].tolist(), out["longitudinal"][:, 0, 0].tolist()
    return {t: (ma.LATERAL_NAMES[a], ma.LONGITUDINAL_NAMES[b]) for t, a, b in zip(keep, lat, lon)}


def reason_verb(reason):
    m = re.match(r"the ego vehicle (\w+(?: \w+)?)", reason.lower())
    if not m:
        return None
    for pat, cls in VERBS:
        if re.match(pat, m.group(1)):
            return cls
    return None


def grounded(word, mc):
    if word == "traffic light" and mc.get("stop_line_type") == "TRAFFIC_LIGHT":
        return True
    return any(mc.get(k) is not None for k in MAP_WORDS[word])


def distance_gaps(low, mc):
    """each "<n>m" in the reason vs the map element named closest before it -> [gap in m] (None when not in map)"""
    gaps = []
    for m in NUM.finditer(low):
        before = low[: m.start()]
        word = max(MAP_WORDS, key=before.rfind)
        if before.rfind(word) < 0 or re.search(r"pedestrian|car|truck|bus|vehicle|cyclist", before[before.rfind(word):]):
            continue  # the number belongs to an object, not a map element
        keys = MAP_WORDS[word] + (("stop_line_dist",) if mc.get("stop_line_type") == "TRAFFIC_LIGHT" else ())
        refs = [mc[k] for k in keys if mc.get(k) is not None]
        if refs:
            gaps.append(min(abs(float(m.group(1)) - float(r)) for r in refs))
    return gaps


def check_row(x, rule, dist_tol):
    """-> list of flags for one label row (rule = (lateral, longitudinal) or None)"""
    flags = []
    lat, lon = LATERAL.get(x.get("action_lateral")), LONGITUDINAL.get(x.get("action_longitudinal"))
    reason = x.get("reason_longitudinal") or ""
    low = reason.lower()
    mc = x.get("map_context") or {}
    if rule is None:
        flags.append("no_gt_traj")
    else:
        if lat != rule[0]:
            flags.append("rule_lateral")
        if lon != rule[1]:
            flags.append("rule_longitudinal")
    if UNKNOWN in low:
        return flags + ["unknown_reason"]  # the other reason checks mean nothing for this sentence
    verb = reason_verb(reason)
    if verb and verb != lon:
        flags.append("verb_vs_action")
    if not CAUSE.search(low):
        flags.append("no_cause")
    if any(w in low and not grounded(w, mc) for w in MAP_WORDS) or (
            CROSSWALK.search(low) and mc.get("stop_line_type") != "PED_CROSSING"
            and not x.get("crosswalk_stop") and not x.get("ped_crossing")):
        flags.append("map_ungrounded")
    if any(g > dist_tol for g in distance_gaps(low, mc)):
        flags.append("map_distance")
    if x.get("ped_crossing") and lon in ("accelerate", "keep"):
        flags.append("ped_but_go")
    if x.get("crosswalk_stop") and lon not in ("stop", "decelerate"):
        flags.append("crosswalk_but_go")
    if x.get("cut_in") and not re.search(r"cut|merg|enter", low):
        flags.append("cut_in_unmentioned")
    return flags


def pct(n, d):
    return f"{100.0 * n / max(d, 1):.1f}%"


def write_report(path, labels, results, rules):
    n = len(labels)
    counts = Counter(f for flags in results.values() for f in flags)
    lines = [f"# Label check report\n", f"- labels: {n} rows from "
             + ", ".join(sorted({fn for fn, _ in labels.values()})), f"- rule ran on {len(rules)} rows\n",
             "## Checks\n", "| check | rows | share |", "|---|---|---|"]
    lines += [f"| {c} | {counts[c]} | {pct(counts[c], n)} |" for c in CHECKS]

    lines += ["\n## Longitudinal: label (rows) vs rule (columns)\n"]
    names = ["accelerate", "keep", "decelerate", "stop"]
    conf = Counter()
    for tok, (_, x) in labels.items():
        if tok in rules and UNKNOWN not in (x.get("reason_longitudinal") or "").lower():
            conf[(x.get("action_longitudinal"), rules[tok][1])] += 1
    lines += ["| label \\ rule | " + " | ".join(names) + " | agree |", "|---" * (len(names) + 2) + "|"]
    for raw in LONGITUDINAL:
        row = [conf[(raw, r)] for r in names]
        lines.append(f"| {raw} | " + " | ".join(map(str, row)) + f" | {pct(conf[(raw, LONGITUDINAL[raw])], sum(row))} |")

    lines += ["\n## Unknown reasons\n", "| by | value | unknown | rows | share |", "|---|---|---|---|---|"]
    for key in ("action_longitudinal", "action_lateral", "city"):
        tot, unk = Counter(), Counter()
        for tok, (_, x) in labels.items():
            tot[x.get(key)] += 1
            unk[x.get(key)] += "unknown_reason" in results[tok]
        lines += [f"| {key} | {v} | {unk[v]} | {tot[v]} | {pct(unk[v], tot[v])} |" for v, _ in tot.most_common()]

    reasons = Counter((x.get("reason_longitudinal") or "") for _, x in labels.values())
    top = sum(c for _, c in reasons.most_common(10))
    lines += ["\n## Reason variety\n", f"- {len(reasons)} different longitudinal reasons for {n} rows; "
              f"the 10 most common cover {pct(top, n)}"]
    mentions = sum(bool(re.search(r"stop line|traffic light|intersection|crosswalk|stop sign|pedestrian crossing",
                                  (x.get("reason_longitudinal") or "").lower())) for _, x in labels.values())
    lines.append(f"- {mentions} rows ({pct(mentions, n)}) name a map element (stop line, traffic light, "
                 "intersection, crosswalk, stop sign); the text route LM input has no map")

    lines += ["\n## Examples (up to 3 per check)\n"]
    for c in CHECKS:
        toks = [t for t, flags in results.items() if c in flags][:3]
        if not toks:
            continue
        lines.append(f"### {c}\n")
        for t in toks:
            fn, x = labels[t]
            rule = rules.get(t)
            lines.append(f"- `{t}` ({fn}) label {x.get('action_lateral')} / {x.get('action_longitudinal')}"
                         f", rule {'-' if rule is None else ' / '.join(rule)}: {x.get('reason_longitudinal')}"
                         f"  map {json.dumps(x.get('map_context') or {})}")
        lines.append("")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="+", help="Kaggle label json file(s)")
    ap.add_argument("--pkl", nargs="+", required=True, help="info pkl(s) with gt_ego_fut_trajs (train and val)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dist-tol", type=float, default=2.0, help="m, allowed gap between reason and map_context")
    # MetaActionHead thresholds, defaults = lang_packet_cfg.meta_action in projects/configs/stage2
    ap.add_argument("--acc-ratio", type=float, default=1.1)
    ap.add_argument("--dec-ratio", type=float, default=0.85)
    ap.add_argument("--num-speed-steps", type=int, default=1)
    ap.add_argument("--stop-speed", type=float, default=0.5)
    args = ap.parse_args()

    labels = load_labels(args.labels)
    rules = rule_actions(args.pkl, set(labels), acc_ratio=args.acc_ratio, dec_ratio=args.dec_ratio,
                         num_speed_steps=args.num_speed_steps, stop_speed=args.stop_speed)
    results = {tok: check_row(x, rules.get(tok), args.dist_tol) for tok, (_, x) in labels.items()}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_report(out_dir / "report.md", labels, results, rules)
    with open(out_dir / "issues.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_token", "scene_token", "file", "flags", "action_lateral", "action_longitudinal",
                    "rule_lateral", "rule_longitudinal", "current_speed", "reason_longitudinal", "map_context"])
        for tok, flags in results.items():
            if not flags:
                continue
            fn, x = labels[tok]
            rule = rules.get(tok) or ("", "")
            w.writerow([tok, x.get("scene_token"), fn, ";".join(flags), x.get("action_lateral"),
                        x.get("action_longitudinal"), rule[0], rule[1], x.get("current_speed"),
                        x.get("reason_longitudinal"), json.dumps(x.get("map_context") or {})])

    counts = Counter(f for flags in results.values() for f in flags)
    flagged = sum(bool(f) for f in results.values())
    print(f"[check] {len(labels)} rows, {flagged} flagged ({pct(flagged, len(labels))}), rule ran on {len(rules)}")
    for c in CHECKS:
        print(f"  {c:20s} {counts[c]:6d}  {pct(counts[c], len(labels))}")
    print(f"[out] {out_dir / 'report.md'}  {out_dir / 'issues.csv'}")


if __name__ == "__main__":
    main()
