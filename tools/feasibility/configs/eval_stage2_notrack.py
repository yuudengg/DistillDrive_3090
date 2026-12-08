# D(6층) 체크포인트 재평가용: stage2 config 그대로, tracking 평가만 끔
_base_ = ["../../../projects/configs/stage2/distilldrive_stage2_distribution.py"]
evaluation = dict(eval_mode=dict(with_tracking=False))
eval_mode = dict(with_tracking=False)
