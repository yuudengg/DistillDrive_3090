#!/bin/bash
# CARLA 첫 실행 (PORTING_PLAN 15절): Town01 route 28035, E seed 0
# 실행: setsid nohup bash tools/carla/run_first.sh > work_dirs/carla/first_run/run.log 2>&1 &  (결과는 work_dirs/carla/first_run/)
# 다른 실행: RUN_NAME=profile_run DD_PROFILE=1 DD_LOG_GT_POSE=1 setsid nohup bash tools/carla/run_first.sh > work_dirs/carla/profile_run/run.log 2>&1 &
# 경로는 worktree /workspace/yujung/DistillDrive_carla_wt 기준 절대 경로. route xml = bench2drive220.xml의 route 28035만 남긴 것
cd /workspace/yujung/Bench2Drive
export CARLA_ROOT=/workspace/simulator/CARLA/0.9.15
export PYTHONPATH=/workspace/yujung/DistillDrive_carla_wt:$CARLA_ROOT/PythonAPI:$CARLA_ROOT/PythonAPI/carla:leaderboard:leaderboard/team_code:scenario_runner
export SCENARIO_RUNNER_ROOT=scenario_runner LEADERBOARD_ROOT=leaderboard CHALLENGE_TRACK_CODENAME=SENSORS
export IS_BENCH2DRIVE=True SAVE_PATH=/workspace/yujung/DistillDrive_carla_wt/work_dirs/carla/${RUN_NAME:-first_run}
export DD_INFER_EVERY=10 DD_PLAN2=0 DD_JPEG_QUALITY=20 DD_HOLD_MODE=raw
export DD_GNSS_FILTER=${DD_GNSS_FILTER:-0} DD_PROFILE=${DD_PROFILE:-0} DD_LOG_GT_POSE=${DD_LOG_GT_POSE:-0} DD_FAST_PREP=${DD_FAST_PREP:-1}
echo "RUN $SAVE_PATH GNSS_FILTER=$DD_GNSS_FILTER PROFILE=$DD_PROFILE LOG_GT_POSE=$DD_LOG_GT_POSE FAST_PREP=$DD_FAST_PREP"
mkdir -p $SAVE_PATH
# GPU per-process memory sampler (1 s)
( while true; do echo "$(date +%s.%N),$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits | tr '\n' ';')" >> /workspace/yujung/DistillDrive_carla_wt/work_dirs/carla/${RUN_NAME:-first_run}/gpu_apps.csv; sleep 1; done ) &
SAMPLER=$!
date; echo START
CUDA_VISIBLE_DEVICES=0 /workspace/yujung/envs/dd_carla38/bin/python leaderboard/leaderboard/leaderboard_evaluator.py \
  --routes=/workspace/yujung/DistillDrive_carla_wt/tools/carla/routes/route_28035.xml --repetitions=1 --track=SENSORS \
  --checkpoint=/workspace/yujung/DistillDrive_carla_wt/work_dirs/carla/${RUN_NAME:-first_run}/result.json --agent=/workspace/yujung/DistillDrive_carla_wt/tools/carla/distilldrive_b2d_agent.py \
  --agent-config="/workspace/yujung/DistillDrive_carla_wt/tools/carla/configs/e_det6_map4.py+/workspace/yujung/DistillDrive/work_dirs/recover_stage2_distribution_det6_map4/iter_21096.pth" \
  --debug=0 --resume=False --port=2000 --traffic-manager-port=8000 --gpu-rank=0
RC=$?
kill $SAMPLER
date; echo "EVALUATOR EXIT $RC"
