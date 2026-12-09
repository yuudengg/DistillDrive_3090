import json
import os

import numpy as np
import torch

from mmcv.runner.base_module import BaseModule
from mmcv.cnn.bricks.registry import (
    PLUGIN_LAYERS,
)

# lateral order follows gt_ego_fut_cmd / plan_anchor groups: 0 right, 1 left, 2 straight
LATERAL_NAMES = ("right", "left", "straight")
LONGITUDINAL_NAMES = ("accelerate", "keep", "decelerate", "stop")
NUM_META_ACTIONS = len(LATERAL_NAMES) * len(LONGITUDINAL_NAMES) # 12


@PLUGIN_LAYERS.register_module()
class MetaActionHead(BaseModule):
    """Rule-based meta-action extraction from planned trajectories (no learnable params).

    meta_action = lateral * 4 + longitudinal, e.g. left(1) + decelerate(2) -> 6.
    The lateral rule is the same one used to build gt_ego_fut_cmd in
    tools/data_converter/nuscenes_converter.py (final x >= 2m right, <= -2m left).
    """

    def __init__(
        self,
        ego_fut_ts=6,
        ego_fut_mode=6,
        dt=0.5,
        lat_thresh=2.0,
        acc_ratio=1.2,
        dec_ratio=0.8,
        stop_speed=0.5,
        num_speed_steps=2,
    ):
        super(MetaActionHead, self).__init__()
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.dt = dt # seconds between trajectory points
        self.lat_thresh = lat_thresh # m, final lateral offset to count as a turn
        self.acc_ratio = acc_ratio # late speed > early speed * acc_ratio -> accelerate
        self.dec_ratio = dec_ratio # late speed < early speed * dec_ratio -> decelerate
        self.stop_speed = stop_speed # m/s, late speed below this -> stop
        self.num_speed_steps = num_speed_steps # steps averaged for early / late speed

    @torch.no_grad()
    def forward(self, plan_reg, plan_cls=None, cmd=None):
        """
        Args:
            plan_reg: [B, 1, 3 * ME, T, 2], per-step offsets (as output by refine)
            plan_cls: [B, 1, 3 * ME], optional, used to pick the selected mode
            cmd: [B, 3] one-hot gt_ego_fut_cmd, optional, used to pick the selected mode
        Returns:
            dict with per-mode lateral / longitudinal / meta_action [B, 1, 3 * ME]
            and, if plan_cls and cmd are given, selected_mode / selected_meta_action [B]
        """
        plan_reg = plan_reg.detach()
        positions = plan_reg.cumsum(dim=-2) # [B, 1, M, T, 2]

        # =========== lateral: final x offset ===========
        final_x = positions[..., -1, 0] # [B, 1, M]
        lateral = torch.full_like(final_x, 2, dtype=torch.long) # straight
        lateral[final_x >= self.lat_thresh] = 0 # right
        lateral[final_x <= -self.lat_thresh] = 1 # left

        # =========== longitudinal: early vs late speed ===========
        speed = plan_reg.norm(dim=-1) / self.dt # [B, 1, M, T]
        k = self.num_speed_steps
        early_speed = speed[..., :k].mean(dim=-1) # [B, 1, M]
        late_speed = speed[..., -k:].mean(dim=-1) # [B, 1, M]
        longitudinal = torch.full_like(lateral, 1) # keep
        longitudinal[late_speed > early_speed * self.acc_ratio] = 0 # accelerate
        longitudinal[late_speed < early_speed * self.dec_ratio] = 2 # decelerate
        longitudinal[late_speed < self.stop_speed] = 3 # stop has priority

        meta_action = lateral * len(LONGITUDINAL_NAMES) + longitudinal # [B, 1, M]
        output = {
            "lateral": lateral,
            "longitudinal": longitudinal,
            "meta_action": meta_action,
        }

        # =========== selected mode: cmd group + best score (decoder.select without rescore) ===========
        if plan_cls is not None and cmd is not None:
            bs = plan_cls.shape[0]
            bs_indices = torch.arange(bs, device=plan_cls.device)
            cmd_idx = cmd.argmax(dim=-1) # [B]
            cls = plan_cls.detach().reshape(bs, 3, self.ego_fut_mode) # [B, 3, ME]
            mode_idx = cls[bs_indices, cmd_idx].argmax(dim=-1) # [B]
            selected_mode = cmd_idx * self.ego_fut_mode + mode_idx # [B]
            output["selected_mode"] = selected_mode
            output["selected_meta_action"] = meta_action[bs_indices, 0, selected_mode] # [B]
        return output

    @staticmethod
    def to_text(meta_action):
        """meta_action index (int) -> 'decelerate+left'"""
        meta_action = int(meta_action)
        lateral = meta_action // len(LONGITUDINAL_NAMES)
        longitudinal = meta_action % len(LONGITUDINAL_NAMES)
        return f"{LONGITUDINAL_NAMES[longitudinal]}+{LATERAL_NAMES[lateral]}"


FEEDBACK_ACTION_SOURCES = ("lm", "rule", "gt", "mix")

# ============ action_source="mix" (training only; A' experiment) ============
# Per triggered sample, draw which action is fed to the 2nd pass:
#   gt    = GT future action                       (invalid GT future -> rule)
#   rule  = rule action of the 1st-pass plan
#   noisy = GT with the speed swapped w.p. MIX_FLIP (same lateral), swap drawn from the LM speed
#           confusion of the language model's *train* hold-out split (feedback_mix_confusion.json,
#           made by tools/feasibility/make_mix_confusion.py; never from nuScenes val)
#                                                  (invalid GT future -> rule)
#   off   = no 2nd pass for this sample
MIX_KINDS = ("gt", "rule", "noisy", "off")
MIX_PROBS = (0.4, 0.3, 0.2, 0.1)
MIX_FLIP = 0.4  # noisy accuracy ~ 0.6
MIX_CONFUSION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feedback_mix_confusion.json")
# per-iter counters (also the log_vars keys, prefixed "fbmix_"):
#   trig = triggered samples, gt/rule/noisy/off = drawn kind, gt2rule = gt/noisy drawn but GT invalid -> rule,
#   flip = noisy samples whose speed was actually swapped
MIX_STAT_KEYS = ("trig",) + MIX_KINDS + ("gt2rule", "flip")


class FeedbackMixSampler:
    """Draws the mix kind / noisy swap with its own numpy Generator (does not touch torch / numpy global RNG)."""

    def __init__(self, seed, confusion_file=MIX_CONFUSION_FILE, probs=MIX_PROBS, flip=MIX_FLIP):
        with open(confusion_file) as f:
            repl = json.load(f)["repl"]
        self.cands = {int(k): v["cands"] for k, v in repl.items()}
        self.cum = {int(k): np.cumsum(v["probs"]) for k, v in repl.items()}
        self.probs = np.asarray(probs, float)
        assert abs(self.probs.sum() - 1) < 1e-6
        self.flip = flip
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def __call__(self, use, gt_idx, gt_valid, rule_idx):
        """use / gt_valid [B] bool, gt_idx / rule_idx [B] long (any device).
        Returns meta_idx [B] long, use [B] bool, kind [B] long (-1 = not triggered), stats dict (python ints)."""
        dev = use.device
        use_l, gv = use.tolist(), gt_valid.tolist()
        g, r = gt_idx.tolist(), rule_idx.tolist()
        bs = len(use_l)
        # draw for every sample (fixed number of draws per batch -> sequence does not depend on the trigger)
        kind = self.rng.choice(len(MIX_KINDS), size=bs, p=self.probs)
        u_flip, u_pick = self.rng.random(bs), self.rng.random(bs)
        meta, out_use, kinds = [0] * bs, list(use_l), [-1] * bs
        st = dict.fromkeys(MIX_STAT_KEYS, 0)
        for b in range(bs):
            if not use_l[b]:
                continue
            k = MIX_KINDS[kind[b]]
            kinds[b] = int(kind[b])
            st["trig"] += 1
            st[k] += 1
            if k == "off":
                out_use[b] = False
            elif k == "rule" or not gv[b]:
                meta[b] = r[b]
                st["gt2rule"] += int(k != "rule")
            elif k == "gt":
                meta[b] = g[b]
            else:  # noisy
                m = g[b]
                if u_flip[b] < self.flip:
                    c = self.cands[m]
                    m = int(c[min(int(np.searchsorted(self.cum[m], u_pick[b], side="right")), len(c) - 1)])
                    st["flip"] += 1
                meta[b] = m
        return (torch.tensor(meta, dtype=torch.long, device=dev), torch.tensor(out_use, dtype=torch.bool, device=dev),
                torch.tensor(kinds, dtype=torch.long, device=dev), st)


@torch.no_grad()
def gt_meta_action(meta_head, gt_ego_fut_trajs, gt_ego_fut_masks=None):
    """Meta-action of the GT future trajectory (feedback upper-bound experiment, action_source="gt").

    Uses the same MetaActionHead (same thresholds) as the 1st-pass rule action, so "gt" vs "rule"
    differs only in where the trajectory comes from. GT future = future information: experiment only.

    Args:
        meta_head: MetaActionHead
        gt_ego_fut_trajs: [B, T, 2] per-step offsets (metas["gt_ego_fut_trajs"]), tensor or list of [T, 2]
        gt_ego_fut_masks: [B, T] (1 = valid step), optional
    Returns:
        meta_action [B] long, valid [B] bool. A frame whose future is cut short (any mask 0) is not valid:
        the missing steps are 0 offsets and would read as "stop".
    """
    trajs = gt_ego_fut_trajs
    if not torch.is_tensor(trajs):
        trajs = torch.stack([torch.as_tensor(t) for t in trajs])
    trajs = trajs.float()
    bs, ts = trajs.shape[:2]
    meta = meta_head(trajs.reshape(bs, 1, 1, ts, 2))["meta_action"][:, 0, 0].long()  # [B]
    if gt_ego_fut_masks is None:
        valid = torch.ones(bs, dtype=torch.bool, device=trajs.device)
    else:
        masks = gt_ego_fut_masks
        if not torch.is_tensor(masks):
            masks = torch.stack([torch.as_tensor(m) for m in masks])
        valid = (masks.reshape(bs, -1) > 0).all(dim=-1).to(trajs.device)
    return meta, valid
