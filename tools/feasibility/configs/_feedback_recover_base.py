# Feedback upper-bound experiment (S1 none / S2 rule / S3 gt): shared settings.
# Same recovery fine-tuning as the D control (recovery/layers4: recover_stage2_distribution_layers6.py):
# 6-layer decoder, from the stage2 checkpoint, 3 epochs, lr 1e-4, no in-training eval.
# Only language_module differs between the three configs (enabled / action_source).
_base_ = ["../../../projects/configs/stage2/distilldrive_stage2_distribution.py"]

# base config re-assigns load_from to stage1_soap.pth on its last line -> must override
load_from = "checkpoint/distilldrive_stage2_distribution.pth"
# base computes checkpoint_config from checkpoint_epoch_interval at its own parse time -> set directly
checkpoint_config = dict(interval=7032)
runner = dict(type="IterBasedRunner", max_iters=7032 * 3)
optimizer = dict(lr=1e-4)
# skip in-training eval (~48min): interval > max_iters so EvalHook never fires; run tools/test.py afterwards
evaluation = dict(interval=7032 * 3 + 1)
