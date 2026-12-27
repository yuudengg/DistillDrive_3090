"""Accel LM fp16 vs 8bit on the SAME inputs: how often the meta-action (and the whole output text) agrees.

1) The mix driving model runs N consecutive val frames (batch 1, repo precision, queue matmul) with feedback on and
   a recorder in place of the LM: on triggered frames it stores the packet the LM would get (with the stage-1 HD-map
   'Map ahead' distances, as lm_drive_cotiming.py) and returns the rule action, so the inputs do not depend on either LM.
2) The same stored inputs go, one per call (batch 1, as online), to the 8bit LM and then to the fp16 LM
   (lm_drive_cotiming.load_lm), greedy, max_new_tokens 80 (the action line is a prefix of the greedy output).

  source work_dirs/language/bnb_env.sh; PYTHONPATH=.:tools/feasibility python \
      tools/feasibility/lm_precision_agreement.py --out work_dirs/lm_drive_cotiming/precision_agreement.json
"""
import argparse
import copy
import json
import sys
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
ap.add_argument("--frames", type=int, default=1000)
ap.add_argument("--tokens", type=int, default=80)
ap.add_argument("--queue", default="matmul", choices=["source", "matmul", "original"])
args = ap.parse_args()


def cpu_copy(x):
    return {k: (v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in x.items()}


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork")
    sys.argv = [sys.argv[0], "--out", args.out]  # lm_drive_cotiming parses its own args at import
    from lm_drive_cotiming import load_lm
    from projects.mmdet3d_plugin.models.language.language_module import _rule_meta

    cfg = C.load_cfg(args.config)
    C.set_queue_variant(args.queue)
    mp = cfg.model.head.motion_plan_head
    assert mp.language_module.enabled
    mp.language_module.action_source = "rule"
    ds, loader = C.build_test_loader(cfg)
    raw_map = json.load(open(args.map_info))

    # ---------- 1) inputs from the driving model ----------
    model, _ = C.build_model(cfg, args.ckpt)
    C.apply_precision(model, "repo")
    model.cuda().eval()
    head = model.head.motion_plan_head
    cur, inputs = {"tok": None, "i": None}, []

    class Recorder:
        num_fallback = 0

        def infer_batch(self, scene_inputs):
            out = []
            for x in scene_inputs:
                y = cpu_copy(x)
                y["map_context"] = raw_map.get(cur["tok"])
                inputs.append(dict(frame=cur["i"], token=cur["tok"], x=y))
                out.append((_rule_meta(x), None))
            return out

    head.action_source = "lm"
    head.language_model = Recorder()
    t0 = time.perf_counter()
    with torch.no_grad():
        for i, data in enumerate(loader):
            if i >= args.frames:
                break
            cur["i"], cur["tok"] = i, ds.data_infos[i]["token"]
            model(return_loss=False, rescale=True, **C.to_gpu(data))
    rep = dict(config=args.config, ckpt=args.ckpt, lm_ckpt=args.lm_ckpt, queue=args.queue, frames=args.frames,
               n_inputs=len(inputs), collect_min=(time.perf_counter() - t0) / 60, tokens=args.tokens)
    print("collected", len(inputs), "LM inputs from", args.frames, "frames", flush=True)
    del model, head
    torch.cuda.empty_cache()

    # ---------- 2) same inputs -> 8bit, then fp16 ----------
    res = {}
    for prec in ("8bit", "fp16"):
        lm = load_lm(prec, args.lm_ckpt, args.lm_path, args.tokens)
        torch.set_default_dtype(torch.float32)
        lm.num_fallback = 0
        metas, texts, ms = [], [], []
        with torch.no_grad():
            for r in inputs:
                torch.cuda.synchronize(); s = time.perf_counter()
                (m, reason), = lm.infer_batch([r["x"]])
                torch.cuda.synchronize(); ms.append((time.perf_counter() - s) * 1000)
                p = lm.last_parse[0]
                metas.append(int(m) if m is not None else None)
                texts.append(dict(meta_parsed=p.meta_idx, reason=reason))
        res[prec] = dict(metas=metas, texts=texts, fallback=lm.num_fallback, call_ms_mean=float(np.mean(ms)),
                         param_dtypes=sorted({str(q.dtype) for q in lm.head.lm.parameters()}))
        print(prec, "done, fallback", lm.num_fallback, "mean call %.0f ms" % np.mean(ms), flush=True)
        del lm
        torch.cuda.empty_cache()

    a, b = res["8bit"]["metas"], res["fp16"]["metas"]
    same = [x == y for x, y in zip(a, b)]
    lon = lambda m: None if m is None else m % 4  # meta_idx = lat*4 + lon
    lat = lambda m: None if m is None else m // 4
    rep.update(
        same_meta=float(np.mean(same)), n_same=int(sum(same)), n=len(same),
        same_lon=float(np.mean([lon(x) == lon(y) for x, y in zip(a, b)])),
        same_lat=float(np.mean([lat(x) == lat(y) for x, y in zip(a, b)])),
        same_reason=float(np.mean([p["reason"] == q["reason"] for p, q in zip(res["8bit"]["texts"], res["fp16"]["texts"])])),
        fallback_8bit=res["8bit"]["fallback"], fallback_fp16=res["fp16"]["fallback"],
        call_ms_mean_8bit=res["8bit"]["call_ms_mean"], call_ms_mean_fp16=res["fp16"]["call_ms_mean"],
        param_dtypes_8bit=res["8bit"]["param_dtypes"], param_dtypes_fp16=res["fp16"]["param_dtypes"],
        diffs=[dict(frame=inputs[k]["frame"], token=inputs[k]["token"], meta_8bit=a[k], meta_fp16=b[k],
                    reason_8bit=res["8bit"]["texts"][k]["reason"], reason_fp16=res["fp16"]["texts"][k]["reason"])
               for k in range(len(same)) if not same[k]],
        meta_8bit=a, meta_fp16=b,
    )
    C.dump_json(rep, args.out)
    print("same meta %.2f%% (%d/%d), same lon %.2f%%, same reason %.2f%%" % (
        100 * rep["same_meta"], rep["n_same"], rep["n"], 100 * rep["same_lon"], 100 * rep["same_reason"]), flush=True)
