# mix + 측정 ego status(CAN) 입력 (2026-12-27). mix(recover_feedback_3090_mix.py)를 그대로 상속하고
# planning head에 ego_status_input 하나만 켠다 (D+ego 기준선 recover_stage2_distribution_layers6_egostatus.py와 같은 값):
# CAN 속도 ego_status[6] + CAN 가속도 ego_status[0] (+ CAN 유무 플래그) -> MLP(마지막 층 0 초기화) -> 디코더 ego 쿼리에 더함.
# 학습 조건은 mix와 같음: 배치 4 x 누적 12, 7032 x 3 = 21,096 iter, lr 1e-4, seed 0 --deterministic, tracking 끔.
#   bash tools/dist_train.sh tools/feasibility/configs/recover_feedback_3090_mix_egostatus.py 1 \
#       --deterministic --no-validate --work-dir work_dirs/mix_egostatus/seed0
_base_ = ["./recover_feedback_3090_mix.py"]
model = dict(head=dict(motion_plan_head=dict(ego_status_input=dict(speed_idx=6, accel_idx=0))))
