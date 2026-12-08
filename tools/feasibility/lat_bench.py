"""Latency of a given config/ckpt with the infer_bench protocol (batch 1, repo mode,
10 warmup + 100 timed consecutive val frames), written to --out (json)."""
import argparse
import random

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

if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork")
    cfg = C.load_cfg(args.config)
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    C.set_queue_variant(args.queue)
    model, _ = C.build_model(cfg, args.ckpt)
    C.apply_precision(model, "repo")
    model.cuda().eval()
    _, loader = C.build_test_loader(cfg)
    samples = C.prefetch(loader, args.warmup + args.iters)
    rep = dict(config=args.config, ckpt=args.ckpt, mode="repo", queue=args.queue, bench=bench(model, samples, args.warmup))
    print(rep["bench"])
    C.dump_json(rep, args.out)
