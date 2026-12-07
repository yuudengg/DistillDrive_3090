# Feedback upper-bound experiment: S3, GT action (GT future trajectory -> MetaActionHead) into adaLN. Future info: upper bound only
# Results: planning_eval as usual; each result in the --out pkl also has feedback_used / feedback_meta
# (enabled=True only). To feed every sample instead of only uncertain ones, set trigger_threshold=1.0.
_base_ = ["./_feedback_recover_base.py"]
model = dict(
    head=dict(
        motion_plan_head=dict(
            language_module=dict(enabled=True, action_source="gt", trigger_threshold=0.5),
        )
    )
)
# seeds share this config: give each run its own --work-dir (no auto resume, it would pick up another seed)
