# A' 실험: 되먹임 행동을 섞어서 학습 (action_source="mix"). recover_feedback_3090_gt.py와 action_source만 다름.
# 학습 중 트리거된 샘플마다 gt 40% / rule 30% / 틀리게 섞은 gt(정확도 ~0.6) 20% / 끔 10%
# (비율·혼동 분포: projects/mmdet3d_plugin/models/motion/meta_action.py MIX_*, feedback_mix_confusion.json = eval_val(train 홀드아웃) 3시드).
# 평가(eval)에서 mix는 rule로 동작. 다른 행동으로 평가하려면 feedback_action_eval.py를 쓸 것.
# iter마다 뽑힌 개수: 로그의 fbmix_* 와 work_dir/feedback_mix_iter.jsonl (mmdet_train.py가 mix일 때 자동 기록)
_base_ = ["./recover_feedback_3090_gt.py"]
model = dict(head=dict(motion_plan_head=dict(language_module=dict(action_source="mix"))))
