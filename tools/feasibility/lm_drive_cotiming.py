"""Accel LM (Qwen1.5-1.8B 8bit + LoRA) and the mix driving model on ONE GPU, in one process: peak memory and
per-frame latency. Protocol as infer_bench.bench / feedback_latency.py: batch 1, repo precision, queue "matmul"
(same as the formal feedback latency), 10 warmup + N timed consecutive val frames, synchronize around each forward.

Settings (each on a freshly built driving model, the same LM instance attached; repeated --repeats times):
  off         feedback off (1st pass only)
  drive_rule  feedback on, rule action (no LM)                      = "driving only" with the 2nd pass
  lm_action   feedback on, accel LM generates only the action line  ("Meta-action: <name>"), max_new_tokens = K
  lm_full     feedback on, accel LM generates action + reason       (max_new_tokens 80 as eval_language.py)
The LM is called only on triggered frames (max plan confidence < 0.5), as in the model.

LM input = the driving model's own packet (its detections, CAN speed / accel, command); the 'Map ahead' line gets the
stage-1 HD-map distances of the frame (vl_labels map_info_val.json: current ego pose + map only, no GT future),
the input planned for the next accel-LM training. Memory: torch peak allocated / reserved of the process (driving +
LM) and the device-wide used memory (total - free, includes CUDA context and other processes), sampled per frame.

  source work_dirs/language/bnb_env.sh-equivalent env; PYTHONPATH=.:tools/feasibility python \
      tools/feasibility/lm_drive_cotiming.py --out work_dirs/lm_drive_cotiming/cotiming.json
"""
import argparse
import json
import random
import time

import numpy as np
import torch

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="tools/feasibility/configs/recover_feedback_3090_mix.py")
ap.add_argument("--ckpt", default="/workspace/yujung/DistillDrive_fbmix_wt/work_dirs/feedback_mix/seed0/iter_21096.pth")
ap.add_argument("--lm-ckpt", default="/workspace/yujung/DistillDrive/work_dirs/language/accel_8bit_s0/last")
ap.add_argument("--lm-path", default="Qwen/Qwen1.5-1.8B-Chat")
ap.add_argument("--map-info", default="/workspace/yujung/vl_labels/code/val/map_info_val.json")
ap.add_argument("--out", required=True)
ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--iters", type=int, default=100)
ap.add_argument("--repeats", type=int, default=2)
ap.add_argument("--full-tokens", type=int, default=80)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--queue", default="matmul", choices=["source", "matmul", "original"])
ap.add_argument("--lm-precision", default="8bit", choices=["8bit", "fp16"],
                help="8bit = bitsandbytes int8 (team default); fp16 = same base + LoRA, no quantization, float16")
args = ap.parse_args()
MB = 2 ** 20


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def stats(x):
    x = np.asarray(x, float)
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), mean=float(x.mean()), std=float(x.std()), median=float(np.median(x)),
                p90=float(np.percentile(x, 90)), p99=float(np.percentile(x, 99)), max=float(x.max()))


def load_lm(precision, ckpt, lm_path, max_new_tokens):
    """8bit: the team path (HFLanguageModule load_in_8bit). fp16: the same base model + the same LoRA / projector
    weights in float16 on the GPU (HFLanguageModule's own unquantized path would use bfloat16)."""
    from projects.mmdet3d_plugin.models.language import language_module as LMmod
    if precision == "8bit":
        return LMmod.HFLanguageModule(ckpt_dir=ckpt, lm_path=lm_path, load_in_8bit=True, max_new_tokens=max_new_tokens)
    import os
    from projects.mmdet3d_plugin.models.language.language_head import LanguageHead
    cfg = json.load(open(os.path.join(ckpt, "language_head.json")))
    head = LanguageHead.from_pretrained(lm_path, torch_dtype=torch.float16, **cfg).load(ckpt).cuda()
    return LMmod.HFLanguageModule(head=head, max_new_tokens=max_new_tokens,
                                  with_accel=LMmod.HFLanguageModule._trained_with_accel(ckpt))


def device_used_mb():
    f, t = torch.cuda.mem_get_info()
    return (t - f) / MB


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork")
    cfg = C.load_cfg(args.config)
    C.set_queue_variant(args.queue)
    mp = cfg.model.head.motion_plan_head
    assert mp.language_module.enabled
    mp.language_module.action_source = "rule"  # LM attached below, once, so every setting shares it
    ds, loader = C.build_test_loader(cfg)
    n = args.warmup + args.iters
    samples = C.prefetch(loader, n)
    tokens = [ds.data_infos[i]["token"] for i in range(n)]
    raw_map = json.load(open(args.map_info))

    torch.cuda.synchronize()
    rep = dict(config=args.config, ckpt=args.ckpt, lm_ckpt=args.lm_ckpt, lm_precision=args.lm_precision,
               queue=args.queue, mode="repo",
               warmup=args.warmup, iters=args.iters, repeats=args.repeats,
               device_used_before_MB=device_used_mb(), device_total_MB=torch.cuda.mem_get_info()[1] / MB)

    # ---------- LM (loaded once) ----------
    from projects.mmdet3d_plugin.models.language import language_module as LMmod
    from projects.mmdet3d_plugin.models.language.output_parser import format_target

    torch.cuda.reset_peak_memory_stats()
    a0 = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    lm = load_lm(args.lm_precision, args.lm_ckpt, args.lm_path, args.full_tokens)
    torch.cuda.synchronize()
    rep["lm_load_s"] = time.perf_counter() - t0
    rep["lm_param_dtypes"] = sorted({str(p.dtype) for p in lm.head.lm.parameters()})
    # the 8bit HF load leaves torch's default dtype at float16 -> the driving model built afterwards would get
    # fp16 parameters (dtype error in the det head). Restore float32 (the driving model's own precision setup).
    rep["default_dtype_after_lm_load"] = str(torch.get_default_dtype())
    torch.set_default_dtype(torch.float32)
    rep["lm_static_alloc_MB"] = (torch.cuda.memory_allocated() - a0) / MB
    rep["lm_with_accel"] = lm.with_accel
    rep["device_used_after_lm_MB"] = device_used_mb()
    tok = lm.head.tokenizer
    # action line incl. its newline, longest over the 12 actions ("Meta-action: <name>\n"), +2 tokens margin for
    # in-context tokenization; checked below: same action as the full generation, LM parse fallbacks counted
    k_action = max(len(tok(format_target(m, "x").split("\n")[0] + "\n", add_special_tokens=False)["input_ids"])
                   for m in range(12)) + 2
    rep["action_max_new_tokens"] = k_action

    def fresh():
        m, _ = C.build_model(cfg, args.ckpt)
        C.apply_precision(m, "repo")
        m.cuda().eval()
        return m

    cur = {"tok": None}
    lm_calls = []
    orig_infer = lm.infer_batch

    def infer_timed(scene_inputs):
        for x in scene_inputs:  # stage-1 HD-map distances of this frame (no GT future)
            x["map_context"] = raw_map.get(cur["tok"])
        torch.cuda.synchronize(); s = time.perf_counter()
        out = orig_infer(scene_inputs)
        torch.cuda.synchronize()
        lm_calls.append(dict(ms=(time.perf_counter() - s) * 1000, n=len(scene_inputs),
                             meta=[o[0] for o in out], reason_words=[len((o[1] or "").split()) for o in out]))
        return out

    lm.infer_batch = infer_timed

    def run(name, rpt):
        model = fresh()
        head = model.head.motion_plan_head
        if name == "off":
            head.use_feedback = False
        elif name == "drive_rule":
            head.action_source = "rule"
        else:
            head.action_source = "lm"
            head.language_model = lm
            lm.max_new_tokens = k_action if name == "lm_action" else args.full_tokens
        lm.num_fallback = 0
        lm_calls.clear()
        seed_all(args.seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        frames, dev_max = [], device_used_mb()
        with torch.no_grad():
            for i, data in enumerate(samples):
                cur["tok"] = tokens[i]
                data = C.to_gpu(data)
                nc = len(lm_calls)
                torch.cuda.synchronize(); s = time.perf_counter()
                out = model(return_loss=False, rescale=True, **data)
                torch.cuda.synchronize(); tot = (time.perf_counter() - s) * 1000
                dev_max = max(dev_max, device_used_mb())
                if i < args.warmup:
                    continue
                ib = out[0]["img_bbox"]
                lm_ms = sum(c["ms"] for c in lm_calls[nc:])
                new = lm_calls[nc:]
                frames.append(dict(i=i, total=tot, lm_ms=lm_ms, lm_called=bool(new),
                                   used=bool(ib.get("feedback_used", False)),
                                   meta=new[-1]["meta"][0] if new else None,
                                   reason_words=new[-1]["reason_words"][0] if new else None))
        tots = [f["total"] for f in frames]
        called = [f for f in frames if f["lm_called"]]
        r = dict(
            latency_all=stats(tots), fps=1000.0 / float(np.mean(tots)),
            latency_lm_frames=stats([f["total"] for f in called]),
            latency_no_lm_frames=stats([f["total"] for f in frames if not f["lm_called"]]),
            lm_call_ms=stats([f["lm_ms"] for f in called]),
            n_frames=len(frames), n_lm_called=len(called), n_used=sum(f["used"] for f in frames),
            lm_fallback=lm.num_fallback, over_500ms=int(sum(t > 500 for t in tots)),
            peak_allocated_MB=torch.cuda.max_memory_allocated() / MB,
            peak_reserved_MB=torch.cuda.max_memory_reserved() / MB,
            device_used_max_MB=dev_max,
            metas=[f["meta"] for f in frames],
            reason_words=stats([f["reason_words"] for f in called]) if called else None,
        )
        print(name, rpt, "mean %.1f ms, p90 %.1f, lm frames %d, peak alloc %.0f MB, device %.0f MB" % (
            r["latency_all"]["mean"], r["latency_all"]["p90"], r["n_lm_called"], r["peak_allocated_MB"], dev_max), flush=True)
        del model, head
        torch.cuda.empty_cache()
        return r

    for rpt in range(args.repeats):
        for name in ["off", "drive_rule", "lm_action", "lm_full"]:
            rep.setdefault(name, []).append(run(name, rpt))
            C.dump_json(rep, args.out)

    # same actions with the short generation? (greedy: the action line is a prefix of the full output)
    a, f = rep["lm_action"][0]["metas"], rep["lm_full"][0]["metas"]
    rep["action_vs_full_same_meta"] = float(np.mean([x == y for x, y in zip(a, f)]))
    C.dump_json(rep, args.out)
