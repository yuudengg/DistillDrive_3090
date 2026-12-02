"""CARLA+E 동시 실행 시험 (E 쪽). DistillDrive venv(torch1.13/cu116)에서 실행.
E(det6_map4, iter_21096)를 repo 모드로 올려서, 모델이 준비되면 신호 파일을 만들고
--duration 동안 반복 추론하며 지연/메모리를 기록한다. 입력은 nuScenes val 전처리를 그대로 씀
(실제 CARLA 이미지를 쓰지 않음 — 속도/메모리 시험이 목적).
"""
import argparse
import json
import subprocess
import sys
import time

sys.path.insert(0, "tools/feasibility")
import torch
import common as C


def gpu_mem_mb():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return int(out.decode().strip().splitlines()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, required=True, help="동시 측정 구간 길이(초)")
    ap.add_argument("--ready-file", required=True, help="모델 준비되면 생성할 신호 파일")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="tools/feasibility/configs/stage2_distribution_det6_map4.py")
    ap.add_argument("--ckpt", default="work_dirs/recover_stage2_distribution_det6_map4/iter_21096.pth")
    args = ap.parse_args()

    cfg = C.load_cfg(args.config)
    C.set_queue_variant("matmul")
    model, _ = C.build_model(cfg, args.ckpt)
    C.apply_precision(model, "repo")
    model.cuda().eval()
    _, loader = C.build_test_loader(cfg)
    samples = C.prefetch(loader, 20)

    # 짧은 워밍업(동시구간 밖)
    with torch.no_grad():
        for i in range(5):
            data = C.to_gpu(samples[i % len(samples)])
            model(return_loss=False, rescale=True, **data)
    torch.cuda.synchronize()

    mem_e_alone = gpu_mem_mb()
    print(f"[E] 워밍업 끝, E만 올라간 GPU 메모리: {mem_e_alone} MB", flush=True)

    # CARLA 쪽에 준비됐다고 신호
    open(args.ready_file, "w").write("ready\n")
    print("[E] ready 신호 보냄, 동시구간 시작", flush=True)

    torch.cuda.reset_peak_memory_stats()
    lat_ms = []
    t_end = time.perf_counter() + args.duration
    i = 0
    with torch.no_grad():
        while time.perf_counter() < t_end:
            data = C.to_gpu(samples[i % len(samples)])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(return_loss=False, rescale=True, **data)
            torch.cuda.synchronize()
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            i += 1

    mem_concurrent_peak = torch.cuda.max_memory_allocated() / C.MB
    mem_concurrent_now = gpu_mem_mb()
    import numpy as np
    lat = np.array(lat_ms)
    result = {
        "mem_e_alone_mb": mem_e_alone,
        "n_infer_in_window": len(lat),
        "latency_ms_mean": float(lat.mean()),
        "latency_ms_median": float(np.median(lat)),
        "latency_ms_p90": float(np.percentile(lat, 90)),
        "peak_allocated_mb_during_concurrent": float(mem_concurrent_peak),
        "nvidia_smi_mem_mb_at_end_of_concurrent": mem_concurrent_now,
    }
    json.dump(result, open(args.out, "w"), indent=2)
    print(f"[E] 끝. {result}", flush=True)


if __name__ == "__main__":
    main()
