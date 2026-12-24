# ego status 기준선 평가용: 학습 config 그대로, tracking 평가만 끔 (D 평가 config eval_stage2_notrack.py와 같은 두 줄)
_base_ = ["./recover_stage2_distribution_layers6_egostatus.py"]
evaluation = dict(eval_mode=dict(with_tracking=False))
eval_mode = dict(with_tracking=False)
