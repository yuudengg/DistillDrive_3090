"""Evaluate one feedback checkpoint with a different action fed to the adaLN 2nd pass (no retraining).

Same procedure as queue_matmul_eval.py (repo mode, queue variant "source", seed 0, full val, batch 1,
metrics via infer_bench.evaluate); only the action given to the triggered samples changes:

  --action off          use_feedback=False (1st pass only)
  --action rule         action_source="rule" (meta action of the 1st-pass selected plan)
  --action gt            runtime GT action (= gt mode; frames with an invalid GT future -> no feedback)
  --action table --table T.json    {val frame index: meta_idx}; frames not in T -> no feedback
  --action noisy --acc A --repl R.json   runtime GT action, replaced with prob. 1-A by another *speed*
                        action of the same lateral group, drawn from R's per-class LM confusion.
                        Frames with an invalid GT future -> no feedback (as in the gt mode).
                        Per-frame uniforms come from np.random.default_rng(--noise-seed), so the
                        flipped set at A=0.9 is a subset of the one at A=0.8, etc.

Val frame index = position in the test dataset's data_infos (= loader order, batch 1, no shuffle).
Writes report.json (metrics, feedback stats, action accuracy vs runtime GT) and frames.json.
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

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--action", choices=["off", "rule", "gt", "table", "noisy"], required=True)
ap.add_argument("--table", default=None)
ap.add_argument("--acc", type=float, default=None)
ap.add_argument("--repl", default=None)
ap.add_argument("--noise-seed", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--queue", choices=["source", "matmul"], default="source",
                help="InstanceQueue.prepare_motion: source (this branch, broadcast) or matmul (bit-exact, -10 ms)")
ap.add_argument("--limit", type=int, default=None, help="first N frames, no metrics (smoke test)")
ap.add_argument("--dump-plan", action="store_true",
               help="also save plan.npy = per-frame final_planning [N, T, 2] (ego frame, cumulative), for per-frame L2")
args = ap.parse_args()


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
    # gt config, or the mix config (identical except action_source; mix trains with mixed actions)
    assert head.use_feedback and head.action_source in ("gt", "mix"), "expects the gt / mix feedback config"

    dataset, loader = C.build_test_loader(cfg, work_dir=args.out_dir)
    n = len(dataset)
    table = None
    if args.action == "table":
        table = {int(k): int(v) for k, v in json.load(open(args.table)).items()}
    if args.action == "noisy":
        assert args.acc is not None and args.repl
        repl = {int(k): v for k, v in json.load(open(args.repl))["repl"].items()}
        rng = np.random.default_rng(args.noise_seed)
        u_flip, u_pick = rng.random(n), rng.random(n)

    frames = {}  # frame -> record
    state = dict(frame=-1)
    orig_trigger, orig_action = head._trigger, head._feedback_action

    def trigger(plan_cls):
        use = orig_trigger(plan_cls)
        frames[state["frame"]] = dict(trig=bool(use[0]))
        return use

    def feedback_action(use, *a):
        f, metas = state["frame"], a[-1]
        g, v = gt_meta_action(head.lang_packet_builder.meta_head, metas["gt_ego_fut_trajs"], metas.get("gt_ego_fut_masks"))
        g, v = int(g[0]), bool(v[0])
        if args.action == "rule":
            m, u = orig_action(use, *a)
            m, u = int(m[0]), bool(u[0])
        elif args.action == "table":
            m = table.get(f)
            u = bool(use[0]) and m is not None
            m = 0 if m is None else m
        else:  # gt / noisy
            u, m = bool(use[0]) and v, g
            if args.action == "noisy" and v and u_flip[f] < 1.0 - args.acc:
                c = repl[g]
                m = int(c["cands"][min(np.searchsorted(np.cumsum(c["probs"]), u_pick[f], side="right"), len(c["cands"]) - 1)])
        frames[f].update(gt=g, gt_valid=v, meta=m, used=u)
        dev = use.device
        return torch.tensor([m], dtype=torch.long, device=dev), torch.tensor([u], dtype=torch.bool, device=dev)

    if args.action == "off":
        head.use_feedback = False
    else:
        if args.action == "rule":
            head.action_source = "rule"  # orig _feedback_action dispatches on this
        head._trigger = trigger
        head._feedback_action = feedback_action

    results = []
    t0 = time.time()
    import mmcv
    prog = mmcv.ProgressBar(args.limit or n)
    with torch.no_grad():
        for i, data in enumerate(loader):
            if args.limit is not None and i >= args.limit:
                break
            state["frame"] = i
            out = model(return_loss=False, rescale=True, **C.to_gpu(data))
            # the decoder's own record must agree with ours
            if args.action != "off" and i in frames and "used" in frames[i]:
                assert bool(out[0]["img_bbox"].get("feedback_used", False)) == frames[i]["used"], i
            results.extend(out)
            prog.update()

    rec = [frames.get(i, {}) for i in range(len(results))]
    used = [r for r in rec if r.get("used")]
    scored = [r for r in used if r.get("gt_valid")]
    report = dict(
        action=args.action, table=args.table, acc_target=args.acc, noise_seed=args.noise_seed,
        config=args.config, ckpt=args.ckpt, variant=args.queue, mode="repo", seed=args.seed,
        inference_min=(time.time() - t0) / 60, n_frames=len(results),
        n_triggered=sum(r.get("trig", False) for r in rec), n_used=len(used),
        feedback_ratio=len(used) / len(results),
        action_acc_on_used=(float(np.mean([r["meta"] == r["gt"] for r in scored])) if scored else None),
        n_used_with_valid_gt=len(scored),
    )
    if args.action == "noisy":
        valid = [r for r in rec if r.get("gt_valid") and "meta" in r]
        report["action_acc_on_triggered_valid"] = float(np.mean([r["meta"] == r["gt"] for r in valid])) if valid else None
        report["lateral_kept"] = all(r["meta"] // 4 == r["gt"] // 4 for r in valid)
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
