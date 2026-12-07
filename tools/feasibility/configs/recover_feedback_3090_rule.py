# 되먹임 상한 실험 S2: 1차 궤적 규칙 행동(패킷 meta_action) — 3090 단일 GPU판.
# recover_feedback_rule.py(팀원 config, 수정 안 함)를 그대로 상속하고, 학습 조건만 D 대조군
# (recovery/layers4: tools/feasibility/configs/recover_stage2_distribution_layers6.py, stage2 base 단일 GPU 설정)과 같게 맞춤.
#   배치 4 x 누적 12 = 실효 48, workers 4, lr 1e-4, 7032 x 3 iter(3에폭), 학습 중 평가 없음, 평가 tracking 끔
# 이 브랜치의 stage2 base는 8-GPU 원본(배치 6, workers 6, 누적 없음, tracking 켬)이라 그대로 쓰면 D와 조건이 달라짐.
# 누적(cumulative_iters)은 mmdet_train.py의 GradientCumulativeFp16OptimizerHook 분기가 있어야 적용됨(같은 커밋에서 추가).
# 시드마다 --work-dir를 따로 줄 것(자동 resume 없음).
_base_ = ["./recover_feedback_rule.py"]

data = dict(samples_per_gpu=4, workers_per_gpu=4)
optimizer = dict(lr=1e-4)
optimizer_config = dict(cumulative_iters=12, grad_clip=dict(max_norm=25, norm_type=2))
runner = dict(type="IterBasedRunner", max_iters=7032 * 3)
checkpoint_config = dict(interval=7032)
evaluation = dict(interval=7032 * 3 + 1, eval_mode=dict(with_tracking=False))  # base가 evaluation 안에 eval_mode를 복사해 둬서 여기서도 끔
eval_mode = dict(with_tracking=False)
# 되먹임이 한 샘플도 안 걸린 배치에서는 adaln 파라미터에 grad가 없어 DDP가 멈춤.
# find_unused_parameters는 backbone with_cp와 충돌 → 0을 곱한 항으로 손실에 묶음 (수치 영향 없음, mmdet_train.py)
ddp_zero_loss_params = ["motion_plan_head.adaln"]
