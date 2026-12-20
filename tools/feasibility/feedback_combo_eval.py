"""Evaluate a feedback checkpoint (gt or mix config) with an LM + rule combined action (no retraining).

Same procedure as feedback_action_eval.py (repo mode, queue "source", seed 0, full val, batch 1).
Per triggered frame f, with LM = table[f] (eval_test.jsonl lm_meta) and RULE = the rule action
(action_source="rule": meta action of the 1st-pass selected plan):

  frame not in the LM table -> RULE (both policies)
  --policy conservative : longitudinal = slower of LM / RULE (accelerate > keep > decelerate > stop,
                          i.e. the larger index), lateral = driving command (gt_ego_fut_cmd)
  --policy lm_brake_only: LM if LM longitudinal is decelerate or stop, else RULE
  --policy lm           : LM (unmatched frames -> RULE)

meta_idx = lateral * 4 + longitudinal (meta_action.py numbering).
Writes report.json and frames.json (per frame: trig, gt, gt_valid, lm, rule, meta, used, src).
"""
import argparse
import json
import os
import random
import shutil
import time

import numpy as np
import torch

import common as C
from infer_bench import evaluate

NL = 4  # longitudinal classes
DEC, STOP = 2, 3

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--policy", choices=["conservative", "lm_brake_only", "lm"], required=True)
ap.add_argument("--table", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--queue", choices=["source", "matmul"], default="source",
                help="InstanceQueue.prepare_motion: source (this branch, broadcast) or matmul (bit-exact, -10 ms)")
ap.add_argument("--limit", type=int, default=None, help="first N frames, no metrics (smoke test)")
ap.add_argument("--dump-plan", action="store_true",
               help="also save plan.npy = per-frame final_planning [N, T, 2] (ego frame, cumulative), for per-frame L2")
args = ap.parse_args()


def combine(policy, lm, rule, cmd_lat):
    if lm is None:
        return rule, "rule_unmatched"
    if policy == "lm":
        return lm, "lm"
    if policy == "conservative":
        return cmd_lat * NL + max(lm % NL, rule % NL), "conservative"
    if lm % NL in (DEC, STOP):
        return lm, "lm"
    return rule, "rule"


def main():
    from projects.mmdet3d_plugin.models.motion.meta_action import gt_meta_action

    cfg = C.load_cfg(args.config)
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    model, _ = C.build_model(cfg, ckpt=args.ckpt)
    C.apply_precision(model, "repo")
    model.cuda().eval()
    C.set_queue_variant(args.queue)
    head = model.head.motion_plan_head
    assert head.use_feedback and head.action_source in ("gt", "mix"), "expects the gt / mix feedback config"
    head.action_source = "rule"  # orig _feedback_action now returns the rule action

    dataset, loader = C.build_test_loader(cfg, work_dir=args.out_dir)
    n = len(dataset)
    table = {int(k): int(v) for k, v in json.load(open(args.table)).items()}

    frames, state = {}, dict(frame=-1)
    orig_trigger, orig_action = head._trigger, head._feedback_action

    def trigger(plan_cls):
        use = orig_trigger(plan_cls)
        frames[state["frame"]] = dict(trig=bool(use[0]))
        return use

    def feedback_action(use, *a):
        f, metas = state["frame"], a[-1]
        g, v = gt_meta_action(head.lang_packet_builder.meta_head, metas["gt_ego_fut_trajs"], metas.get("gt_ego_fut_masks"))
        rule, u = orig_action(use, *a)
        rule, u = int(rule[0]), bool(u[0])
        cmd_lat = int(metas["gt_ego_fut_cmd"][0].argmax())
        lm = table.get(f)
        m, src = combine(args.policy, lm, rule, cmd_lat)
        frames[f].update(gt=int(g[0]), gt_valid=bool(v[0]), lm=lm, rule=rule, cmd=cmd_lat, meta=m, used=u, src=src)
        dev = use.device
        return torch.tensor([m], dtype=torch.long, device=dev), torch.tensor([u], dtype=torch.bool, device=dev)

    head._trigger = trigger
    head._feedback_action = feedback_action

    import mmcv
    results, t0 = [], time.time()
    prog = mmcv.ProgressBar(args.limit or n)
    with torch.no_grad():
        for i, data in enumerate(loader):
            if args.limit is not None and i >= args.limit:
                break
            state["frame"] = i
            out = model(return_loss=False, rescale=True, **C.to_gpu(data))
            if i in frames and "used" in frames[i]:
                assert bool(out[0]["img_bbox"].get("feedback_used", False)) == frames[i]["used"], i
                assert int(out[0]["img_bbox"]["feedback_meta"]) == frames[i]["meta"], i
            results.extend(out)
            prog.update()

    rec = [frames.get(i, {}) for i in range(len(results))]
    used = [r for r in rec if r.get("used")]
    scored = [r for r in used if r.get("gt_valid")]
    from collections import Counter
    report = dict(
        policy=args.policy, table=args.table, config=args.config, ckpt=args.ckpt, variant=args.queue, mode="repo",
        seed=args.seed, inference_min=(time.time() - t0) / 60, n_frames=len(results),
        n_triggered=sum(r.get("trig", False) for r in rec), n_used=len(used),
        feedback_ratio=len(used) / len(results),
        action_acc_on_used=float(np.mean([r["meta"] == r["gt"] for r in scored])) if scored else None,
        n_used_with_valid_gt=len(scored),
        source_counts=dict(Counter(r["src"] for r in used)),
    )
    json.dump(rec, open(os.path.join(args.out_dir, "frames.json"), "w"))
    if args.dump_plan:
        np.save(os.path.join(args.out_dir, "plan.npy"),
                np.stack([r["img_bbox"]["final_planning"].detach().cpu().numpy() for r in results]).astype(np.float32))
    if args.limit is None:
        summary, full = evaluate(cfg, dataset, results)
        report["eval"] = summary
        C.dump_json(full, os.path.join(args.out_dir, "metrics_full.json"))
        for f in ["results.pkl", "results_nusc.json", "submission_vector.json", "metrics_details.json"]:
            if os.path.exists(os.path.join(args.out_dir, f)):
                os.remove(os.path.join(args.out_dir, f))
        shutil.rmtree(os.path.join(args.out_dir, "plots"), ignore_errors=True)
    print({k: v for k, v in report.items() if k != "eval"}, report.get("eval"))
    C.dump_json(report, os.path.join(args.out_dir, "report.json"))


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork")
    main()
