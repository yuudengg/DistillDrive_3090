# D + 측정 ego status(CAN) 입력 기준선 (2026-12-24). D(recover_stage2_distribution_layers6.py)를 그대로 상속하고
# planning head에 ego_status_input 하나만 켠다: CAN 속도 ego_status[6] + CAN 가속도 ego_status[0] (+ CAN 유무 플래그)
# -> MLP -> 디코더 ego 쿼리에 더함 (motion_planning_head.py _ego_status_vec). 가속도 LM·분류기와 같은 입력 값.
# 학습 조건은 D와 같음: 배치 4 x 누적 12, 7032 x 3 = 21,096 iter, lr 1e-4, seed 0 --deterministic, tracking 끔.
#   bash tools/dist_train.sh tools/feasibility/configs/recover_stage2_distribution_layers6_egostatus.py 1 \
#       --deterministic --no-validate --work-dir work_dirs/d_egostatus/seed0
_base_ = ["./recover_stage2_distribution_layers6.py"]

model = dict(head=dict(motion_plan_head=dict(ego_status_input=dict(speed_idx=6, accel_idx=0))))
resume_from = None  # D config의 resume_from은 D 자신의 work_dir를 가리킴 (지금은 없어서 None) -> 같은 값으로 고정
