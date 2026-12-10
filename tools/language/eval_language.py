"""Evaluate the language head on a validation split.

    python tools/language/eval_language.py --ckpt work_dirs/language/stage2/best --stage 2 \
        --lm Qwen/Qwen1.5-1.8B-Chat --load-8bit --labels data/language/reasons_val.jsonl --packets data/language/packets_val \
        --meta-source pred --out work_dirs/language/stage2/eval_pred.jsonl

Reported
  rougeL        : word-level ROUGE-L F1 against the VLM label (weak proxy: wording can differ and still be right)
  consistency   : does the generated reason mention the action (turn left / slow down ...)?   0..1
                  with --predict-action this is checked against the LM's OWN meta-action (self-consistency);
                  consistency_gt checks the same reason against the GT meta-action
  valid_rate    : fraction passing validate_reason (length, no 'the image', ...)
  meta acc      : accuracy of the 1st-pass trajectory's meta-action vs the GT meta-action
                  (lateral-only and full 12-class)  -> tells you how good the thing the language is conditioned on is
  lm meta acc   : (--predict-action) accuracy of the meta-action the LM itself wrote vs GT, and parse_fail rate
                  lm_meta_macro_acc = mean per-class recall over the GT classes present (majority-class guessing
                  scores 1/#classes here, not the majority share); lm_meta_pred_hist / gt_hist show where it collapses
  text route (--pkl): meta_acc_12 / meta_acc_lateral are left out, the input meta-action IS the GT there
  unknown       : rows whose label reason says "unknown" (labels prepared with --keep-unknown)
                  unknown_recall      = generated also says unknown on those rows (1 - recall = made-up reasons)
                  unknown_false_rate  = generated says unknown although the label gives a reason
  consistency   : judged by an explicit turn / lane change and the first ego verb (prompt.action_consistency);
                  rows where the LM answers unknown are left out (consistency_n = rows judged)
  E dump        : (--edump DIR, --predict-action) the LM input is built from the model-E dump (lang_dump.py on
                  exp/lang-dump): E's speed, command and detections, same formatter as the training text.
                  rule vs LM is then E's plan (--edump-plan, B = after risk reselection) with the stage2 rule thresholds
  rule vs LM    : (--rule-packets DIR, text route + --predict-action) the rule meta-action of the driving model's
                  1st-pass trajectory (packet "meta_action", e.g. the E model's dump) vs the LM's own action,
                  on the same samples:  rule_meta_acc_12 / lm_meta_acc_12_same  (+ macro).  LM higher -> the language
                  feedback knows something the trajectory does not.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _compat import load_language_package  # noqa: E402


def rouge_l(ref: str, hyp: str) -> float:
    a, b = ref.lower().split(), hyp.lower().split()
    if not a or not b:
        return 0.0
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[-1][-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(b), lcs / len(a)
    return 2 * p * r / (p + r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stage", type=int, choices=[1, 2], default=2)
    ap.add_argument("--lm", default="Qwen/Qwen1.5-1.8B-Chat")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--packets", default=None, help="packet dir (embedding route)")
    ap.add_argument("--pkl", nargs="+", default=None, help="nuScenes info pkl(s) (text route; meta acc is then trivially 1.0)")
    ap.add_argument("--no-map", action="store_true",
                    help="text route without the 'Map ahead' line (input before 2026-12-03 evening, ablation)")
    ap.add_argument("--map-info", nargs="+", default=None,
                    help="map_info_{split}.json (05_map_extract_val.py, raw HD-map distances by token): 'Map ahead' "
                         "from these with the command rule instead of the labels' GT-cleaned map_context")
    ap.add_argument("--with-accel", action="store_true",
                    help="text route: 'accel' (ego_status[0], CAN bus forward acceleration m/s^2) in the Ego line "
                         "(A plan, 2026-12-10). Train and evaluate with the same setting")
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta-source", choices=["gt", "pred"], default="pred")
    ap.add_argument("--with-objects", action="store_true")
    ap.add_argument("--lang", choices=["en", "ko"], default="en")
    ap.add_argument("--scene-dim", type=int, default=256)
    ap.add_argument("--traj-steps", type=int, default=6)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--load-8bit", action="store_true")
    ap.add_argument("--predict-action", action="store_true")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--rule-packets", default=None,
                    help="packet dir of a driving model (e.g. E): compare its rule meta-action with the LM's (text route)")
    ap.add_argument("--edump", default=None,
                    help="model-E dump dir (lang_dump.py --out): LM input text from E's speed/command/detections, "
                         "and rule (E's plan) vs LM action on the same samples")
    ap.add_argument("--edump-split", default="val", help="split folder inside --edump")
    ap.add_argument("--edump-plan", choices=["A", "B"], default="B", help="E plan for the rule: B = after risk reselection")
    # rule on E's plan: same values as lang_packet_cfg.meta_action in projects/configs/stage2
    ap.add_argument("--meta-acc-ratio", type=float, default=1.1)
    ap.add_argument("--meta-dec-ratio", type=float, default=0.85)
    ap.add_argument("--meta-speed-steps", type=int, default=1)
    args = ap.parse_args()
    if args.edump and (args.pkl or args.packets or args.rule_packets):
        ap.error("--edump is its own text route: leave out --pkl / --packets / --rule-packets")
    if args.edump and not args.predict_action:
        ap.error("--edump compares the rule with the LM's own action: use it with --predict-action")
    if args.rule_packets and not (args.pkl and args.predict_action):
        ap.error("--rule-packets compares against the LM's own action: use it with --pkl and --predict-action")
    if sum(map(bool, (args.packets, args.pkl, args.edump))) != 1:
        ap.error("give exactly one of --packets (embedding route), --pkl (text route) or --edump (text route on E)")

    if args.map_info and (args.no_map or args.packets):
        ap.error("--map-info fills the 'Map ahead' line of the text routes: use it with --pkl / --edump, without --no-map")

    if args.with_accel and args.packets:
        ap.error("--with-accel is for the text routes: use it with --pkl / --edump")
    # the checkpoint's training args (train_language.py writes <out>/args.json, ckpt = <out>/best or <out>/last):
    # the input format must match, else the LM reads a sentence shape it never saw
    for _p in (Path(args.ckpt) / "args.json", Path(args.ckpt).parent / "args.json"):
        if _p.exists():
            _trained = bool(json.loads(_p.read_text()).get("with_accel", False))
            if _trained != args.with_accel:
                ap.error(f"{_p} says with_accel={_trained} but --with-accel is {'on' if args.with_accel else 'off'}: "
                         "evaluate with the same input format as training")
            break

    lang = load_language_package()
    from importlib import import_module

    ds_mod = import_module(lang.__name__ + ".dataset")
    map_info = lang.load_map_info(args.map_info) if args.map_info else None
    split_meta = import_module(lang.__name__ + ".prompt").split_meta_action  # 12-class -> (lateral, longitudinal)
    if args.pkl:
        ds = lang.ReasonTextDataset(args.labels, args.pkl, validate=False, max_samples=args.max_samples,
                                    with_map=not args.no_map, map_info=map_info, with_accel=args.with_accel)
    elif args.edump:
        from _compat import load_meta_action_module

        rule_head = load_meta_action_module().MetaActionHead(
            acc_ratio=args.meta_acc_ratio, dec_ratio=args.meta_dec_ratio, num_speed_steps=args.meta_speed_steps)
        ds = lang.EdumpTextDataset(args.labels, args.edump, plan=args.edump_plan, split=args.edump_split,
                                   validate=False, max_samples=args.max_samples, meta_head=rule_head,
                                   with_map=not args.no_map, map_info=map_info, with_accel=args.with_accel)
    else:
        ds = lang.ReasonPacketDataset(
            args.labels, args.packets, meta_source=args.meta_source, with_objects=args.with_objects, lang=args.lang,
            validate=False, max_samples=args.max_samples,
        )
    print("[data]", ds.stats)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_language import build_head  # reuse the same construction

    head = build_head(args, lang, corpus_for_tiny=[r["reason"] for r in ds.rows] + list(getattr(ds, "texts", {}).values()))
    head.load(args.ckpt)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.tiny else "cpu")
    if not (args.qlora or args.load_8bit):
        head.to(device)
    if head.projector is not None:
        head.projector.to(device)
    head.eval()

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=lang.collate_fn)
    from collections import Counter, defaultdict

    rows, rl, cons, valid, acc12, acc_lat, lm_acc, parse_fail = [], [], [], [], [], [], [], []
    cons_gt, per_class, pred_hist, gt_hist = [], defaultdict(list), Counter(), Counter()
    unk_hit, unk_false = [], []  # label unknown -> generated unknown? / label known -> generated unknown?
    rule_acc, lm_same, rule_cls, lm_cls, n_no_rule = [], [], defaultdict(list), defaultdict(list), 0
    lm_lat, lm_lon, rule_lat, rule_lon = [], [], [], []  # lateral (left/straight/right) and speed parts apart
    disagree = defaultdict(lambda: [0, 0, 0])  # LM action -> [n where LM != rule, LM right, rule right]

    def parts_ok(pred, gt):
        if pred is None:
            return 0.0, 0.0
        (pl, po), (gl, go) = split_meta(pred), split_meta(gt)
        return float(pl == gl), float(po == go)
    for batch in loader:
        preds = head.generate(ds_mod.move_batch(batch, device), max_new_tokens=args.max_new_tokens)
        for i, text in enumerate(preds):
            meta = int(batch["meta_action"][i])
            gt, pr = int(batch["gt_meta_action"][i]), int(batch["pred_meta_action"][i])
            lm_meta = None
            if args.predict_action:
                res = lang.parse_output(text)  # doc numbering -> back to meta_action.py numbering used here
                lm_meta = None if res.meta_idx is None else lang.to_rls_index(res.meta_idx)
                text = res.reason or ""
                parse_fail.append(float(lm_meta is None))
                lm_acc.append(float(lm_meta == gt))
                la, lo = parts_ok(lm_meta, gt)
                lm_lat.append(la)
                lm_lon.append(lo)
                per_class[gt].append(float(lm_meta == gt))
                pred_hist[lang.action_tag(lm_meta) if lm_meta is not None else "parse_fail"] += 1
                gt_hist[lang.action_tag(gt)] += 1
                meta = gt if lm_meta is None else lm_meta
            label_unknown, gen_unknown = lang.is_unknown_reason(batch["reason"][i]), lang.is_unknown_reason(text)
            (unk_hit if label_unknown else unk_false).append(float(gen_unknown))
            rule_meta = None

            def note_rule(rule_meta, lm_meta=lm_meta, gt=gt):
                ra, ro = parts_ok(rule_meta, gt)
                rule_lat.append(ra)
                rule_lon.append(ro)
                if lm_meta != rule_meta:
                    d = disagree[lang.action_tag(lm_meta) if lm_meta is not None else "parse_fail"]
                    d[0] += 1
                    d[1] += int(lm_meta == gt)
                    d[2] += int(rule_meta == gt)

            if args.edump:
                rule_meta = ds.rule[batch["sample_token"][i]]
                note_rule(rule_meta)
                rule_acc.append(float(rule_meta == gt))
                lm_same.append(float(lm_meta == gt))
                rule_cls[gt].append(float(rule_meta == gt))
                lm_cls[gt].append(float(lm_meta == gt))
            elif args.rule_packets:
                pkt_path = Path(args.rule_packets) / f"{batch['sample_token'][i]}.pt"
                if pkt_path.exists():
                    rule_meta = int(lang.load_packet(str(pkt_path))["meta_action"])
                    note_rule(rule_meta)
                    rule_acc.append(float(rule_meta == gt))
                    lm_same.append(float(lm_meta == gt))
                    rule_cls[gt].append(float(rule_meta == gt))
                    lm_cls[gt].append(float(lm_meta == gt))
                else:
                    n_no_rule += 1
            rl.append(rouge_l(batch["reason"][i], text))
            if not gen_unknown:  # an unknown answer states no action on purpose
                cons.append(lang.action_consistency(text, meta))
                cons_gt.append(lang.action_consistency(text, gt))
            valid.append(float(lang.validate_reason(text)))
            acc12.append(float(gt == pr))
            acc_lat.append(float(gt // 4 == pr // 4))
            rows.append(dict(sample_token=batch["sample_token"][i], meta_used=lang.action_tag(meta), gt=lang.action_tag(gt),
                             pred=lang.action_tag(pr), label=batch["reason"][i], generated=text,
                             lm_meta=None if lm_meta is None else lang.action_tag(lm_meta),
                             rule_meta=None if rule_meta is None else lang.action_tag(rule_meta)))

    def mean(x):
        return sum(x) / max(len(x), 1)

    summary = dict(n=len(rows), rougeL=mean(rl), consistency=mean(cons), consistency_gt=mean(cons_gt),
                   consistency_n=len(cons), valid_rate=mean(valid))
    if args.packets:  # embedding route only: on the text routes pred == gt by construction (always 1.0)
        summary.update(meta_acc_12=mean(acc12), meta_acc_lateral=mean(acc_lat))
    if args.predict_action:
        summary.update(lm_meta_acc_12=mean(lm_acc), lm_meta_macro_acc=mean([mean(v) for v in per_class.values()]),
                       parse_fail_rate=mean(parse_fail),
                       lm_meta_acc_lateral=mean(lm_lat), lm_meta_acc_longitudinal=mean(lm_lon),
                       lm_meta_per_class={lang.action_tag(k): round(mean(v), 4) for k, v in sorted(per_class.items())},
                       lm_meta_pred_hist=dict(pred_hist.most_common()), gt_hist=dict(gt_hist.most_common()))
    summary.update(unknown_label_n=len(unk_hit), unknown_recall=mean(unk_hit) if unk_hit else None,
                   unknown_false_rate=mean(unk_false))
    if args.edump:
        summary.update(edump=args.edump, edump_plan=args.edump_plan, edump_missing_frame=ds.stats["missing_frame"])
    summary.update(with_accel=args.with_accel, no_accel=ds.stats.get("no_accel"))
    if map_info is not None:
        summary.update(map_source="map_info", map_info_missing=ds.stats.get("no_map_context", 0))
    if args.rule_packets or args.edump:
        summary.update(rule_n=len(rule_acc), rule_missing_packet=n_no_rule,
                       rule_meta_acc_12=mean(rule_acc), lm_meta_acc_12_same=mean(lm_same),
                       rule_meta_macro_acc=mean([mean(v) for v in rule_cls.values()]),
                       lm_meta_macro_acc_same=mean([mean(v) for v in lm_cls.values()]),
                       rule_meta_acc_lateral=mean(rule_lat), rule_meta_acc_longitudinal=mean(rule_lon))
        if args.predict_action:
            # where the LM and the rule pick different actions, who is right, by the action the LM picked
            # (the LM's own pick is what a runtime gate could look at; the GT class is not known at runtime)
            n_dis = sum(v[0] for v in disagree.values())
            summary.update(lm_rule_disagree_n=n_dis, lm_rule_disagree_lm_right=sum(v[1] for v in disagree.values()),
                           lm_rule_disagree_rule_right=sum(v[2] for v in disagree.values()),
                           lm_rule_disagree_by_lm_action={k: dict(n=v[0], lm_right=v[1], rule_right=v[2])
                                                          for k, v in sorted(disagree.items(), key=lambda x: -x[1][0])})
    print(json.dumps(summary, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(args.out + ".summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
