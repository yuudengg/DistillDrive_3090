# 36-iter smoke of the ego status baseline: errors, optimizer step every 12 iters, ego values actually fed.
_base_ = ["./recover_stage2_distribution_layers6_egostatus.py"]
custom_imports = dict(imports=["tools.feasibility.egostatus_smoke_hook"], allow_failed_imports=False)
custom_hooks = [dict(type="EgoStatusSmokeHook", priority="LOWEST")]
runner = dict(type="IterBasedRunner", max_iters=36)
checkpoint_config = dict(interval=1000)
log_config = dict(interval=1)
