"""Latency of the feedback (adaLN 2nd pass) model, split by pass.

Protocol as infer_bench.bench: batch 1, repo mode, queue "source", 10 warmup + N timed
consecutive val frames, torch.cuda.synchronize() around each forward, H2D copy not timed.

Runs on one checkpoint:
  on   : feedback enabled (as trained / evaluated)            -> total latency
  off  : same weights, use_feedback=False (1st pass only)       -> total latency
  split: feedback enabled, with synchronize() timers inside the head (separate run so the
         extra syncs do not touch the totals above):
           pass1_refine : _refine_once(cond=None)
           fb_decide    : _trigger + _feedback_action (gt meta action) + adaln(meta_idx)
           pass2_refine : _refine_once(cond=...)
           frame_total  : whole forward
         pass1 (= everything up to and incl. the 1st refine) = frame_total - fb_decide - pass2_refine - select
"""
import argparse
import random
import time

import numpy as np
import torch

import common as C
from infer_bench import bench

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--iters", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--queue", default="source", choices=["source", "matmul", "original"])
args = ap.parse_args()


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def timed(fn, store, key):
    def wrapped(*a, **k):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = fn(*a, **k)
        torch.cuda.synchronize(); store.setdefault(key, []).append((time.perf_counter() - t0) * 1000)
        return out
    return wrapped


def stats(x):
    x = np.array(x)
    return dict(n=int(len(x)), mean=float(x.mean()), std=float(x.std()), median=float(np.median(x))) if len(x) else dict(n=0)


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork")
    cfg = C.load_cfg(args.config)
    C.set_queue_variant(args.queue)
    assert cfg.model.head.motion_plan_head.language_module.enabled, "config must have the feedback enabled"
    _, loader = C.build_test_loader(cfg)
    samples = C.prefetch(loader, args.warmup + args.iters)
    rep = dict(config=args.config, ckpt=args.ckpt, mode="repo", queue=args.queue,
               warmup=args.warmup, iters=args.iters)

    # each setting starts from a fresh model state: rebuild to clear temporal caches
    def fresh(use_feedback):
        m, _ = C.build_model(cfg, args.ckpt)
        C.apply_precision(m, "repo")
        m.cuda().eval()
        m.head.motion_plan_head.use_feedback = use_feedback
        return m

    model = None
    for name, fb in [("on", True), ("off", False), ("on_repeat", True), ("off_repeat", False)]:
        del model; torch.cuda.empty_cache()
        model = fresh(fb); seed_all(args.seed)
        rep[name] = bench(model, samples, args.warmup)
        print(name, rep[name]["latency_ms_mean"], flush=True)

    # split run
    del model; torch.cuda.empty_cache()
    model = fresh(True); seed_all(args.seed)
    head = model.head.motion_plan_head
    cur = {}
    orig_refine, orig_trigger, orig_action, orig_adaln_fwd = head._refine_once, head._trigger, head._feedback_action, head.adaln.forward

    def refine(*a, cond=None, **k):
        return timed(orig_refine, cur, "pass1_refine" if cond is None else "pass2_refine")(*a, cond=cond, **k)

    head._refine_once = refine
    head._trigger = timed(orig_trigger, cur, "fb_decide")
    head._feedback_action = timed(orig_action, cur, "fb_decide")
    head.adaln.forward = timed(orig_adaln_fwd, cur, "fb_decide")
    frames = []
    with torch.no_grad():
        for i, data in enumerate(samples):
            data = C.to_gpu(data)
            cur.clear()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = model(return_loss=False, rescale=True, **data)
            torch.cuda.synchronize(); tot = (time.perf_counter() - t0) * 1000
            if i < args.warmup:
                continue
            used = bool(out[0]["img_bbox"].get("feedback_used", False))
            frames.append(dict(total=tot, used=used, **{k: sum(v) for k, v in cur.items()}))
    used = [f for f in frames if f["used"]]
    unused = [f for f in frames if not f["used"]]
    sel = lambda fs, k: [f.get(k, 0.0) for f in fs]
    rep["split"] = dict(
        n_frames=len(frames), n_feedback=len(used),
        frame_total_all=stats(sel(frames, "total")),
        frame_total_feedback=stats(sel(used, "total")),
        frame_total_no_feedback=stats(sel(unused, "total")),
        pass1_refine=stats(sel(frames, "pass1_refine")),
        fb_decide_feedback_frames=stats(sel(used, "fb_decide")),
        fb_decide_no_feedback_frames=stats(sel(unused, "fb_decide")),
        pass2_refine=stats(sel(used, "pass2_refine")),
        pass1_upto_refine_feedback_frames=stats([f["total"] - f.get("fb_decide", 0) - f.get("pass2_refine", 0) for f in used]),
    )
    print(rep["split"])
    C.dump_json(rep, args.out)
