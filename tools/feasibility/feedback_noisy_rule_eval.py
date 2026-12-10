"""GT action corrupted to a target accuracy (as feedback_action_eval.py --action noisy), but frames with an
invalid (cut-short) GT future get the RULE action instead of no feedback (no retraining).

Corruption is identical to feedback_action_eval.py noisy mode: per-frame uniforms u_flip, u_pick from
np.random.default_rng(--noise-seed) (length = val frames, indexed by val frame), flip if u_flip < 1 - acc,
replacement drawn from --repl's per-class speed confusion (same lateral). Same eval procedure
(repo mode, seed 0, full val, batch 1, --queue). Writes report.json / frames.json (+ src: gt / noisy / rule_invalid).

  PYTHONPATH=. python tools/feasibility/feedback_noisy_rule_eval.py --config C --ckpt K --out-dir O \
      --acc 0.8 --repl .../gt_offline_and_repl_test.json --noise-seed 0 --queue matmul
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
ap.add_argument("--acc", type=float, required=True)
ap.add_argument("--repl", required=True)
ap.add_argument("--noise-seed", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--queue", choices=["source", "matmul"], default="source",
                help="InstanceQueue.prepare_motion: source (this branch, broadcast) or matmul (bit-exact, -10 ms)")
ap.add_argument("--limit", type=int, default=None, help="first N frames, no metrics (smoke test)")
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
    if True:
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
        if not v:  # invalid GT future -> rule (head.action_source = "rule" below)
            m, u = orig_action(use, *a)
            m, u, src = int(m[0]), bool(u[0]), "rule_invalid"
        else:
            u, m, src = bool(use[0]), g, "gt"
            if u_flip[f] < 1.0 - args.acc:
                c = repl[g]
                m = int(c["cands"][min(np.searchsorted(np.cumsum(c["probs"]), u_pick[f], side="right"), len(c["cands"]) - 1)])
                src = "noisy"
        frames[f].update(gt=g, gt_valid=v, meta=m, used=u, src=src)
        dev = use.device
        return torch.tensor([m], dtype=torch.long, device=dev), torch.tensor([u], dtype=torch.bool, device=dev)

    head.action_source = "rule"  # orig _feedback_action (used for invalid-GT frames) returns the rule action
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
            if i in frames and "used" in frames[i]:
                assert bool(out[0]["img_bbox"].get("feedback_used", False)) == frames[i]["used"], i
            results.extend(out)
            prog.update()

    rec = [frames.get(i, {}) for i in range(len(results))]
    used = [r for r in rec if r.get("used")]
    scored = [r for r in used if r.get("gt_valid")]
    report = dict(
        action="noisy_rule_invalid", repl=args.repl, acc_target=args.acc, noise_seed=args.noise_seed,
        config=args.config, ckpt=args.ckpt, variant=args.queue, mode="repo", seed=args.seed,
        inference_min=(time.time() - t0) / 60, n_frames=len(results),
        n_triggered=sum(r.get("trig", False) for r in rec), n_used=len(used),
        feedback_ratio=len(used) / len(results),
        action_acc_on_used=(float(np.mean([r["meta"] == r["gt"] for r in scored])) if scored else None),
        n_used_with_valid_gt=len(scored),
    )
    from collections import Counter
    report["source_counts"] = dict(Counter(r["src"] for r in used))
    if True:
        valid = [r for r in rec if r.get("gt_valid") and "meta" in r]
        report["action_acc_on_triggered_valid"] = float(np.mean([r["meta"] == r["gt"] for r in valid])) if valid else None
        report["lateral_kept"] = all(r["meta"] // 4 == r["gt"] // 4 for r in valid)
    json.dump(rec, open(os.path.join(args.out_dir, "frames.json"), "w"))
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
