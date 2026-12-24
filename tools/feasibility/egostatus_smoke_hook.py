"""36-iter smoke check for ego_status_input: per iter, logs the ego vector fed to the planning head
(speed / accel / has_can stats) and whether ego_status_encoder weights changed (optimizer step every 12 iters)."""
import torch
from mmcv.runner import HOOKS, Hook


@HOOKS.register_module()
class EgoStatusSmokeHook(Hook):
    def before_run(self, runner):
        m = runner.model.module if hasattr(runner.model, "module") else runner.model
        self.enc = m.head.motion_plan_head.ego_status_encoder
        self.last = [p.detach().clone() for p in self.enc.parameters()]
        self.vec = None
        self.enc[0].register_forward_hook(lambda mod, inp, out: setattr(self, "vec", inp[0].detach().float()))
        runner.logger.info(f"[egosmoke] start: last-layer |w| = {self.enc[-1].weight.abs().sum().item():.3e} (0 = zero init)")

    def after_train_iter(self, runner):
        now = [p.detach().clone() for p in self.enc.parameters()]
        changed = any(not torch.equal(a, b) for a, b in zip(self.last, now))
        self.last = now
        v = self.vec
        msg = "no ego vec seen" if v is None else (
            f"speed {v[:, 0].tolist()} accel {[round(x, 3) for x in v[:, 1].tolist()]} has_can {v[:, 2].tolist()}")
        runner.logger.info(f"[egosmoke] iter {runner.iter + 1}: params changed={changed} | last |w| "
                           f"{self.enc[-1].weight.abs().sum().item():.3e} | {msg}")
