"""CARLA+E 동시 실행 시험 (CARLA 쪽). carla015(Python3.7) 환경에서 실행.
Town01 로드 + 6카메라 부착 후 혼자 틱(solo) -> E 쪽 ready 신호 기다림 -> 같이 틱(concurrent).
smoke_test.py의 카메라 설정을 그대로 재사용.
"""
import argparse
import json
import os
import queue
import subprocess
import time

import carla

IMG_W, IMG_H = 1600, 900
CAMERA_RIG = [
    ("CAM_FRONT", 0.0), ("CAM_FRONT_LEFT", -55.0), ("CAM_FRONT_RIGHT", 55.0),
    ("CAM_BACK", 180.0), ("CAM_BACK_LEFT", -110.0), ("CAM_BACK_RIGHT", 110.0),
]
CAM_TRANSFORMS = {
    "CAM_FRONT": carla.Transform(carla.Location(x=1.5, z=1.5), carla.Rotation(yaw=0)),
    "CAM_FRONT_LEFT": carla.Transform(carla.Location(x=1.0, y=-0.6, z=1.5), carla.Rotation(yaw=-55)),
    "CAM_FRONT_RIGHT": carla.Transform(carla.Location(x=1.0, y=0.6, z=1.5), carla.Rotation(yaw=55)),
    "CAM_BACK": carla.Transform(carla.Location(x=-1.5, z=1.5), carla.Rotation(yaw=180)),
    "CAM_BACK_LEFT": carla.Transform(carla.Location(x=-0.8, y=-0.6, z=1.5), carla.Rotation(yaw=-110)),
    "CAM_BACK_RIGHT": carla.Transform(carla.Location(x=-0.8, y=0.6, z=1.5), carla.Rotation(yaw=110)),
}


def gpu_mem_mb():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return int(out.decode().strip().splitlines()[0])


def tick_and_collect(world, cam_queues, n):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        world.tick()
        for q in cam_queues.values():
            q.get(timeout=10.0)
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--ready-file", required=True, help="E가 준비되면 생기는 파일")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(30.0)
    result = {"gpu_mem_carla_only_mb": gpu_mem_mb()}

    world = client.load_world("Town01")
    time.sleep(2.0)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    bp_lib = world.get_blueprint_library()
    vehicle = world.spawn_actor(bp_lib.find("vehicle.tesla.model3"), world.get_map().get_spawn_points()[0])
    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(IMG_W))
    cam_bp.set_attribute("image_size_y", str(IMG_H))

    cameras, cam_queues = {}, {}
    for name, _ in CAMERA_RIG:
        cam = world.spawn_actor(cam_bp, CAM_TRANSFORMS[name], attach_to=vehicle)
        q = queue.Queue()
        cam.listen(q.put)
        cameras[name] = cam
        cam_queues[name] = q

    tick_and_collect(world, cam_queues, 10)  # warmup
    result["gpu_mem_carla_plus_6cam_mb"] = gpu_mem_mb()

    n_solo = int(args.duration / 0.05)
    solo_times = tick_and_collect(world, cam_queues, n_solo)
    result["tick_ms_solo_mean"] = sum(solo_times) / len(solo_times)

    print("[CARLA] solo 구간 끝, E ready 신호 기다림...", flush=True)
    t_wait0 = time.time()
    while not os.path.exists(args.ready_file):
        time.sleep(0.2)
        if time.time() - t_wait0 > 180:
            raise TimeoutError("E ready 신호를 180초 안에 못 받음")
    print("[CARLA] E ready 받음, 동시 구간 시작", flush=True)

    result["gpu_mem_at_concurrent_start_mb"] = gpu_mem_mb()
    n_concurrent = int(args.duration / 0.05)
    concurrent_times = tick_and_collect(world, cam_queues, n_concurrent)
    result["tick_ms_concurrent_mean"] = sum(concurrent_times) / len(concurrent_times)
    result["gpu_mem_concurrent_end_mb"] = gpu_mem_mb()

    for cam in cameras.values():
        cam.stop()
        cam.destroy()
    vehicle.destroy()
    settings.synchronous_mode = False
    world.apply_settings(settings)

    json.dump(result, open(args.out, "w"), indent=2)
    print(f"[CARLA] 끝. {result}", flush=True)


if __name__ == "__main__":
    main()
