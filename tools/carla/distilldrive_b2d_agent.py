"""DistillDrive agent for Bench2Drive (CARLA leaderboard). First run 2026-12-03 (PORTING_PLAN.md 16).

Based on Bench2DriveZoo/team_code/vad_b2d_agent.py (sensors, calibration, GPS/compass -> pose, route planner,
PID). What differs from VAD (decisions in PORTING_PLAN.md section 9, provisional):
  * command: CARLA RoadOption (6 kinds + VOID) -> DistillDrive 3 commands (0 right / 1 left / 2 straight),
    the same mapping must be used when the B2D training infos are built (CMD_MAP below).
  * inference every INFER_EVERY ticks (10 ticks = 0.5 s at 20 Hz, = the 2 Hz the model was trained at);
    between inferences the PID follows the last trajectory.
  * the trajectory = the mode chosen for the current command among the 18 candidates (3 commands x 6 modes),
    i.e. the decoder's `final_planning`. It is already cumulative (decoder.py:134 cumsum); to_positions() only
    cumsums when it is handed raw per-step offsets.
  * plan 2 (risk re-selection) has an on/off switch (PLAN2) and a hook (select_plan2) but no implementation.

Run (later, not tested): leaderboard with  --agent tools/carla/distilldrive_b2d_agent.py
                                           --agent-config "<config.py>+<checkpoint.pth>"
Remaining checks before the first run (see PORTING_PLAN.md 14-15):
  * env: carla 0.9.15 has a py3.8 wheel on PyPI; it imports together with the DistillDrive model in
    /workspace/yujung/envs/dd_carla38 (checked 2026-12-03, CPU only). The leaderboard / scenario_runner
    requirements (py-trees 0.8.3, networkx 2.2, ...) are NOT installed there yet.
    Bench2DriveZoo ships its own package named `mmcv`, so it must NOT be on sys.path.
  * nuScenes weights see nuScenes camera layout / lidar origin; numbers mean little until trained on B2D data.
"""
import importlib.util
import math
import time
import os
import sys
from pathlib import Path

import carla
import numpy as np
import torch
from pyquaternion import Quaternion

from leaderboard.autoagents import autonomous_agent

REPO = Path(__file__).resolve().parents[2]  # DistillDrive root
ZOO = Path(os.environ.get("B2D_ZOO", "/workspace/yujung/Bench2DriveZoo"))

# ---------------------------------------------------------------------------------------------------------
# switches (environment variables so the leaderboard command line does not change)
# ---------------------------------------------------------------------------------------------------------
INFER_EVERY = int(os.environ.get("DD_INFER_EVERY", 10))  # ticks between model calls (20 Hz sim -> 0.5 s)
PLAN2 = os.environ.get("DD_PLAN2", "0") == "1"           # plan 2 (risk re-selection) on/off
HOLD_MODE = os.environ.get("DD_HOLD_MODE", "raw")        # raw: reuse last traj as is | ego_compensated
JPEG_QUALITY = int(os.environ.get("DD_JPEG_QUALITY", 20))  # 0 = off. 20 = Zoo VAD (vad_b2d_agent.py:277-282)
SAVE_PATH = os.environ.get("SAVE_PATH")
GNSS_FILTER = os.environ.get("DD_GNSS_FILTER", "0") == "1"  # Kalman: speed+compass predict, GNSS correct (17)
PROFILE = os.environ.get("DD_PROFILE", "0") == "1"          # per-stage inference timing with cuda sync (18)
FAST_PREP = os.environ.get("DD_FAST_PREP", "1") == "1"    # 6 cameras in threads, bit-identical to the pipeline
LOG_GT_POSE = os.environ.get("DD_LOG_GT_POSE", "0") == "1"  # log the true ego xy (log only, never used to drive)

CAMS = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
# ^ order of the nuScenes info pkl (DistillDrive training). VAD uses another order; projection_mat follows CAMS.

# CARLA RoadOption value -> DistillDrive command (nuscenes_converter.py:387-392: 0 right, 1 left, 2 straight)
#   VOID=-1, LEFT=1, RIGHT=2, STRAIGHT=3, LANEFOLLOW=4, CHANGELANELEFT=5, CHANGELANERIGHT=6
CMD_MAP = {-1: 2, 1: 1, 2: 0, 3: 2, 4: 2, 5: 1, 6: 0}

# lidar2img of the B2D camera rig, copied from vad_b2d_agent.py:106-131 (B2D lidar frame: x right, y forward)
LIDAR2IMG = {
    "CAM_FRONT": [[1.14251841e+03, 8.00000000e+02, 0.0, -9.52000000e+02],
                  [0.0, 4.50000000e+02, -1.14251841e+03, -8.09704417e+02],
                  [0.0, 1.0, 0.0, -1.19000000e+00], [0.0, 0.0, 0.0, 1.0]],
    "CAM_FRONT_LEFT": [[6.03961325e-14, 1.39475744e+03, 0.0, -9.20539908e+02],
                       [-3.68618420e+02, 2.58109396e+02, -1.14251841e+03, -6.47296750e+02],
                       [-8.19152044e-01, 5.73576436e-01, 0.0, -8.29094072e-01], [0.0, 0.0, 0.0, 1.0]],
    "CAM_FRONT_RIGHT": [[1.31064327e+03, -4.77035138e+02, 0.0, -4.06010608e+02],
                        [3.68618420e+02, 2.58109396e+02, -1.14251841e+03, -6.47296750e+02],
                        [8.19152044e-01, 5.73576436e-01, 0.0, -8.29094072e-01], [0.0, 0.0, 0.0, 1.0]],
    "CAM_BACK": [[-5.60166031e+02, -8.00000000e+02, 0.0, -1.28800000e+03],
                 [5.51091060e-14, -4.50000000e+02, -5.60166031e+02, -8.58939847e+02],
                 [1.22464680e-16, -1.0, 0.0, -1.61000000e+00], [0.0, 0.0, 0.0, 1.0]],
    "CAM_BACK_LEFT": [[-1.14251841e+03, 8.00000000e+02, 0.0, -6.84385123e+02],
                      [-4.22861679e+02, -1.53909064e+02, -1.14251841e+03, -4.96004706e+02],
                      [-9.39692621e-01, -3.42020143e-01, 0.0, -4.92889531e-01], [0.0, 0.0, 0.0, 1.0]],
    "CAM_BACK_RIGHT": [[3.60989788e+02, -1.34723223e+03, 0.0, -1.04238127e+02],
                       [4.22861679e+02, -1.53909064e+02, -1.14251841e+03, -4.96004706e+02],
                       [9.39692621e-01, -3.42020143e-01, 0.0, -4.92889531e-01], [0.0, 0.0, 0.0, 1.0]],
}
LIDAR2EGO = np.array([[0.0, 1.0, 0.0, -0.39], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.84], [0.0, 0.0, 0.0, 1.0]])
# ^ vad_b2d_agent.py:162-165. lidar +x -> ego -y (right), lidar +y -> ego +x (forward)

# test-time resize/crop of DistillDrive (config data_aug_conf + nuscenes_3d_dataset.py:233 test branch)
H, W, FH, FW = 900, 1600, 256, 704
_RESIZE = max(FH / H, FW / W)
_NEW_W, _NEW_H = int(W * _RESIZE), int(H * _RESIZE)
AUG_CONFIG = dict(resize=_RESIZE, resize_dims=(_NEW_W, _NEW_H),
                  crop=(int(max(0, _NEW_W - FW) / 2), _NEW_H - FH, int(max(0, _NEW_W - FW) / 2) + FW, _NEW_H),
                  flip=False, rotate=0, rotate_3d=0)


def get_entry_point():
    return "DistillDriveAgent"


def _load_pid_class():
    """Import Bench2DriveZoo/team_code/pid_controller.py by file path (numpy only), so the Zoo's own
    `mmcv` package never lands on sys.path next to the real mmcv DistillDrive needs."""
    spec = importlib.util.spec_from_file_location("b2d_pid_controller", ZOO / "team_code" / "pid_controller.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PIDController


def _load_route_planner_class():
    spec = importlib.util.spec_from_file_location("b2d_planner", ZOO / "team_code" / "planner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.RoutePlanner


def to_positions(traj, is_delta):
    """[T, 2] trajectory -> cumulative positions [T, 2] (origin excluded), what PIDController.control_pid takes.

    is_delta True  : per-step offsets (raw head output 'prediction', nuscenes_converter.py:394) -> cumsum
    is_delta False : already positions (decoder 'planning' / 'final_planning', decoder.py:134) -> unchanged
    Never cumsum twice: positions cumsummed again grow quadratically (a 6 m/step car would 'plan' 126 m in 3 s).
    """
    traj = np.asarray(traj, dtype=np.float64).reshape(-1, 2)
    return np.cumsum(traj, axis=0) if is_delta else traj


def jpeg_roundtrip(img_bgr, quality):
    """Encode + decode as JPEG (quality 0 = unchanged). BGR in, BGR out.
    Zoo VAD converts to RGB first and then calls cv2.imencode (vad_b2d_agent.py:279-282), i.e. it encodes an RGB
    array as if it were BGR; here the array stays BGR, which is how a jpg file on disk is encoded/decoded."""
    if quality <= 0:
        return img_bgr
    import cv2
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img_bgr


def select_plan2(result, cmd):
    """Plan 2 (risk re-selection) hook. NOT implemented: returns None so the caller keeps final_planning.

    To fill in: the same rule as tools/feasibility/reselect_v3.choose (variant "v2", det score >= 0.1,
    tau = 0.25 m) on branch exp/lang-dump / risk-score/training-free, applied to the 6 modes of `cmd` in
    result['planning'] [3, 6, 6, 2] (positions) with result['planning_score'], the detections and the motion
    forecasts of the same result. Must return positions [6, 2] in the same lidar frame, or None.
    """
    return None


class DistillDriveAgent(autonomous_agent.AutonomousAgent):
    # ------------------------------------------------------------------ setup
    def setup(self, path_to_conf_file):
        self.track = autonomous_agent.Track.SENSORS
        self.config_path, self.ckpt_path = path_to_conf_file.split("+")[:2]
        self.step = -1
        self.initialized = False
        self.pid = _load_pid_class()()
        self.last_traj = None        # [6, 2] positions in the lidar frame of the inference tick
        self.last_T_global = None    # lidar2global at that tick (for HOLD_MODE=ego_compensated)
        self.last_cmd = 2
        self.log = []
        self.kf = None
        if GNSS_FILTER:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from gnss_filter import GnssKalman
            self.kf = GnssKalman()
        self._build_model()

    def _build_model(self):
        """Same as tools/feasibility/common.py build_model(deploy=True) + apply_precision("repo") on exp/lang-dump,
        which built E for lang_dump / risk_eval:
          * with_distillation=False: the teacher (head.distillation_head.*) is only used by the KD loss
          * strict=False: a layer-reduced config (det6_map4) has no head.<det|map>_head.layers.<i> for the
            dropped layers; every other unexpected key is an error, and nothing may be missing
          * fp16: wrap_fp16_model when the config has fp16 (tools/test.py does the same)
        The config's relative paths (plan anchors data/kmeans/..., _base_) need the DistillDrive root as cwd,
        so the build runs there and the leaderboard's cwd is restored afterwards."""
        import copy
        import re
        from mmcv import Config
        from mmcv.runner import wrap_fp16_model
        from mmdet.models import build_detector  # as tools/test.py:22 (mmdet3d is not installed)
        from mmdet.datasets.pipelines import Compose

        sys.path.insert(0, str(REPO))
        cwd = os.getcwd()
        os.chdir(REPO)
        try:
            cfg = Config.fromfile(self.config_path)
            importlib.import_module("projects.mmdet3d_plugin")
            model_cfg = copy.deepcopy(cfg.model)
            model_cfg.head.task_config.with_distillation = False
            model_cfg.train_cfg = None
            model = build_detector(model_cfg, test_cfg=cfg.get("test_cfg"))
            sd = torch.load(self.ckpt_path, map_location="cpu")["state_dict"]
            res = model.load_state_dict(sd, strict=False)
            assert not res.missing_keys, f"missing keys: {res.missing_keys[:10]}"
            n_layers = {h: len(getattr(model.head, h).layers) for h in ("det_head", "map_head")}

            def allowed(k):
                m = re.match(r"head\.(det_head|map_head)\.layers\.(\d+)\.", k)
                return k.startswith("head.distillation_head.") or (m is not None and int(m.group(2)) >= n_layers[m.group(1)])

            bad = [k for k in res.unexpected_keys if not allowed(k)]
            assert not bad, f"unexpected keys: {bad[:10]}"
            if cfg.get("fp16") is not None:
                wrap_fp16_model(model)
            self.model = model.cuda().eval()
            # test pipeline minus file loading and GT-only steps (no GT in closed loop). Keys the model reads at
            # test time: img, projection_mat, image_wh, timestamp, img_metas{T_global, T_global_inv, timestamp},
            # gt_ego_fut_cmd (decoder.py:170). ego_status / gt_* / focal are only read by losses or the depth
            # branch in training (PORTING_PLAN 14).
            keep = ("ResizeCropFlipImage", "NormalizeMultiviewImage", "NuScenesSparse4DAdaptor")
            steps = [dict(p) for p in cfg.test_pipeline if p["type"] in keep]
            steps.append(dict(type="Collect", keys=["img", "timestamp", "projection_mat", "image_wh", "gt_ego_fut_cmd"],
                              meta_keys=["T_global", "T_global_inv", "timestamp"]))
            self.pipeline = Compose(steps)
            # DD_FAST_PREP: JPEG + ResizeCropFlipImage + NormalizeMultiviewImage per camera in a thread pool
            # (cv2 / PIL resize / cv2 normalize release the GIL), then the remaining steps. Same functions on the
            # same uint8 input, so the result is bit-identical (PORTING_PLAN 18.2). cv2 / torch resize are not
            # used: they differ from PIL bicubic by up to 49 / 1 grey levels.
            from concurrent.futures import ThreadPoolExecutor
            from projects.mmdet3d_plugin.datasets.pipelines.augment import ResizeCropFlipImage
            norm = next(p for p in steps if p["type"] == "NormalizeMultiviewImage")
            self._norm = (np.array(norm["mean"], np.float32), np.array(norm["std"], np.float32), norm["to_rgb"])
            self._rcf = ResizeCropFlipImage()
            self.pipeline_tail = Compose([p for p in steps if p["type"] not in ("ResizeCropFlipImage", "NormalizeMultiviewImage")])
            self._pool = ThreadPoolExecutor(len(CAMS))
        finally:
            os.chdir(cwd)

    def _init(self):
        """Reference lat/lon of the route (GPS -> CARLA xy), ported from vad_b2d_agent.py:173-194.

        Solves for (lat_ref, lon_ref) so that gps_to_location() maps the first route point's GNSS reading onto its
        CARLA world location (self._global_plan = GNSS route, self._global_plan_world_coord = world route, both
        set by the leaderboard). Falls back to (0, 0) as VAD does if the solver fails."""
        from scipy.optimize import fsolve

        try:
            locx = self._global_plan_world_coord[0][0].location.x
            locy = self._global_plan_world_coord[0][0].location.y
            lon, lat = self._global_plan[0][0]["lon"], self._global_plan[0][0]["lat"]
            R = 6378137.0

            def equations(v):
                x, y = v
                eq1 = lon * math.cos(x * math.pi / 180) - (locx * x * 180) / (math.pi * R) - math.cos(x * math.pi / 180) * y
                eq2 = (math.log(math.tan((lat + 90) * math.pi / 360)) * R * math.cos(x * math.pi / 180) + locy
                       - math.cos(x * math.pi / 180) * R * math.log(math.tan((90 + x) * math.pi / 360)))
                return [eq1, eq2]

            sol = fsolve(equations, [0, 0])
            self.lat_ref, self.lon_ref = float(sol[0]), float(sol[1])
        except Exception as e:  # noqa: BLE001  (same as VAD: log and continue)
            print(e, flush=True)
            self.lat_ref, self.lon_ref = 0.0, 0.0
        RoutePlanner = _load_route_planner_class()
        self._route_planner = RoutePlanner(4.0, 50.0, lat_ref=self.lat_ref, lon_ref=self.lon_ref)
        self._route_planner.set_route(self._global_plan, True)
        self.initialized = True

    def sensors(self):
        """Same rig as vad_b2d_agent.py:196-273 (6 x 1600x900 cameras, IMU, GNSS, speedometer)."""
        cam = lambda cid, x, y, yaw, fov=70: dict(type="sensor.camera.rgb", x=x, y=y, z=1.60, roll=0.0, pitch=0.0,
                                                   yaw=yaw, width=W, height=H, fov=fov, id=cid)
        return [
            cam("CAM_FRONT", 0.80, 0.0, 0.0), cam("CAM_FRONT_LEFT", 0.27, -0.55, -55.0),
            cam("CAM_FRONT_RIGHT", 0.27, 0.55, 55.0), cam("CAM_BACK", -2.0, 0.0, 180.0, fov=110),
            cam("CAM_BACK_LEFT", -0.32, -0.55, -110.0), cam("CAM_BACK_RIGHT", -0.32, 0.55, 110.0),
            dict(type="sensor.other.imu", x=-1.4, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0, sensor_tick=0.05, id="IMU"),
            dict(type="sensor.other.gnss", x=-1.4, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0, sensor_tick=0.01, id="GPS"),
            dict(type="sensor.speedometer", reading_frequency=20, id="SPEED"),
        ]

    # ------------------------------------------------------------------ pose / command
    def gps_to_location(self, gps):
        """vad_b2d_agent.py:452-462 unchanged."""
        R = 6378137.0
        lat, lon = gps
        scale = math.cos(self.lat_ref * math.pi / 180.0)
        my = math.log(math.tan((lat + 90) * math.pi / 360.0)) * (R * scale)
        mx = (lon * (math.pi * R * scale)) / 180.0
        y = scale * R * math.log(math.tan((90.0 + self.lat_ref) * math.pi / 360.0)) - my
        x = mx - scale * self.lon_ref * math.pi * R / 180.0
        return np.array([x, y])

    def _pose(self, input_data):
        """-> pos (right-handed world xy), raw compass, speed, lidar2global (4x4). As vad_b2d_agent.py:336-379."""
        gps = input_data["GPS"][1][:2]
        speed = float(input_data["SPEED"][1]["speed"])
        compass = input_data["IMU"][1][-1]
        compass = 0.0 if math.isnan(compass) else compass
        pos = self.gps_to_location(gps)
        self._raw_pos = pos
        if self.kf is not None:
            pos = self.kf.step(pos, speed, compass)
        ego_theta = -compass + np.pi / 2
        ego2world = np.eye(4)
        ego2world[:3, :3] = Quaternion(axis=[0, 0, 1], radians=ego_theta).rotation_matrix
        ego2world[:2, 3] = [pos[0], -pos[1]]  # left-handed CARLA y -> right-handed
        return pos, compass, speed, ego2world @ LIDAR2EGO

    def _command(self, pos, compass):
        """-> DistillDrive command (0/1/2), raw RoadOption, target point in the lidar frame for the PID."""
        near_node, near_command = self._route_planner.run_step(pos)
        raw = int(getattr(near_command, "value", near_command))
        cmd = CMD_MAP.get(raw, 2)
        d = np.array([near_node[0] - pos[0], -near_node[1] + pos[1]])  # vad_b2d_agent.py:371 (world, y flipped)
        rot = np.array([[np.cos(compass), -np.sin(compass)], [np.sin(compass), np.cos(compass)]])
        return cmd, raw, rot @ d                                         # vad_b2d_agent.py:372-373

    # ------------------------------------------------------------------ model
    def _tick(self, name):
        """DD_PROFILE: close the current stage (cuda sync, so GPU work is charged to the stage that queued it)."""
        if PROFILE:
            torch.cuda.synchronize()
            t = time.perf_counter()
            self._prof[name] = (t - self._prof_t) * 1000.0
            self._prof_t = t

    def _prep_cam(self, bgra):
        """One camera of DD_FAST_PREP: JPEG round trip -> ResizeCropFlipImage._img_transform -> imnormalize.
        The pipeline path casts the JPEG output to float32 and ResizeCropFlipImage casts it back with np.uint8,
        which is exact for uint8 values, so starting from uint8 here gives the same pixels."""
        import mmcv
        img = jpeg_roundtrip(np.ascontiguousarray(bgra[:, :, :3]), JPEG_QUALITY)
        img, mat = self._rcf._img_transform(img, AUG_CONFIG)
        return mmcv.imnormalize(img, *self._norm), mat

    def _infer(self, input_data, cmd, T_global):
        if PROFILE:
            self._prof, self._prof_t = {}, time.perf_counter()
        # CARLA gives BGRA. Keep BGR: training read images with mmcv.imread (BGR, loading.py:61) and
        # NormalizeMultiviewImage(to_rgb=True) flips to RGB itself. (VAD converts to RGB because its pipeline differs.)
        # JPEG round trip like Zoo VAD (quality 20) so closed-loop images look like the jpg training images.
        # Recheck the real compression of the B2D training images once the data is downloaded (PORTING_PLAN 8.7).
        onehot = np.zeros(3, dtype=np.float32)
        onehot[cmd] = 1
        results = dict(lidar2img=[np.array(LIDAR2IMG[c]) for c in CAMS], lidar2global=T_global,
                       timestamp=self.step / 20.0, aug_config=dict(AUG_CONFIG), gt_ego_fut_cmd=onehot)
        if FAST_PREP:
            out = list(self._pool.map(lambda c: self._prep_cam(input_data[c][1]), CAMS))
            results["img"] = [o[0] for o in out]
            results["lidar2img"] = [o[1] @ l2i for o, l2i in zip(out, results["lidar2img"])]
            results["img_shape"] = [o[0].shape[:2] for o in out]
            self._tick("jpeg_pipeline_par")
            data = self.pipeline_tail(results)
            self._tick("pipeline_tail")
        else:
            results["img"] = [jpeg_roundtrip(np.ascontiguousarray(input_data[c][1][:, :, :3]), JPEG_QUALITY)
                              .astype(np.float32) for c in CAMS]
            self._tick("jpeg")
            data = self.pipeline(results)
            self._tick("pipeline")
        from mmcv.parallel import collate, scatter
        data = scatter(collate([data], samples_per_gpu=1), [torch.cuda.current_device()])[0]
        self._tick("collate_scatter")
        out = self.model(return_loss=False, rescale=True, **data)[0]["img_bbox"]
        self._tick("model")
        # final_planning: mode with the best (collision-rescored, use_rescore=True) score among the 6 modes of
        # cmd (decoder.py:170 selects by data['gt_ego_fut_cmd']), already cumsummed (decoder.py:134).
        traj = to_positions(out["final_planning"].numpy(), is_delta=False)
        if PLAN2:
            alt = select_plan2(out, cmd)
            if alt is not None:
                traj = to_positions(alt, is_delta=False)
        self._tick("post")
        return traj

    def _held_traj(self, T_global):
        """Trajectory for a tick between inferences."""
        if HOLD_MODE == "ego_compensated" and self.last_T_global is not None:
            # move the stored points (lidar frame at inference time) into the current lidar frame
            pts = np.concatenate([self.last_traj, np.zeros((len(self.last_traj), 1)), np.ones((len(self.last_traj), 1))], 1)
            cur = (np.linalg.inv(T_global) @ self.last_T_global @ pts.T).T[:, :2]
            ahead = cur[cur[:, 1] > 0.5]  # drop points already passed
            return ahead if len(ahead) >= 4 else cur[-4:]  # control_pid reads waypoints[3] (pid_controller.py:99)
        return self.last_traj  # decision: reuse the last trajectory as is

    # ------------------------------------------------------------------ main loop
    @torch.no_grad()
    def run_step(self, input_data, timestamp):
        if not self.initialized:
            self._init()
        self.step += 1
        pos, compass, speed, T_global = self._pose(input_data)
        cmd, raw_cmd, target = self._command(pos, compass)

        inferred, t_infer_ms, prof = False, None, None
        if self.last_traj is None or self.step % INFER_EVERY == 0:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            self.last_traj = self._infer(input_data, cmd, T_global)
            torch.cuda.synchronize()
            t_infer_ms = (time.perf_counter() - t0) * 1000.0
            prof = dict(self._prof) if PROFILE else None
            self.last_T_global, self.last_cmd, inferred = T_global, cmd, True
        traj = self._held_traj(T_global)

        steer, throttle, brake, meta = self.pid.control_pid(traj, np.float64(speed), target)
        if brake < 0.05:  # post-processing of vad_b2d_agent.py:397-405
            brake = 0.0
        if throttle > brake:
            brake = 0.0
        control = carla.VehicleControl()
        control.steer = float(np.clip(steer, -1, 1))
        control.throttle = float(np.clip(throttle, 0, 0.75))
        control.brake = float(np.clip(brake, 0, 1))
        self.log.append(dict(step=self.step, wall=time.time(), inferred=inferred, t_infer_ms=t_infer_ms, cmd=cmd,
                             raw_cmd=raw_cmd, speed=speed, pos=[float(pos[0]), float(pos[1])], compass=float(compass),
                             lidar_xy=T_global[:2, 3].tolist(), target=np.asarray(target).tolist(),
                             traj=traj.tolist(), steer=control.steer, throttle=control.throttle, brake=control.brake))
        if self.kf is not None:
            self.log[-1]["raw_pos"] = [float(self._raw_pos[0]), float(self._raw_pos[1])]
        if prof is not None:
            self.log[-1]["prof_ms"] = prof
        if LOG_GT_POSE:
            from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
            loc = CarlaDataProvider.get_hero_actor().get_location()
            self.log[-1]["gt_xy"] = [loc.x, loc.y]  # CARLA world (left-handed), same frame as pos
        return control

    def destroy(self):
        if SAVE_PATH:
            import json
            Path(SAVE_PATH).mkdir(parents=True, exist_ok=True)
            json.dump(self.log, open(Path(SAVE_PATH) / "distilldrive_agent_log.json", "w"))
        del self.model
        torch.cuda.empty_cache()
