"""CPU tests for the feedback upper-bound experiment (language_module.action_source = lm / rule / gt).

    pytest tests/language/test_feedback_action.py -q

  * gt_meta_action: GT future offsets -> the same MetaActionHead rule as the 1st-pass action
  * a frame whose future is cut short (mask 0) is not used (its missing steps would read as "stop")
  * list inputs (un-collated metas) give the same result
  * rule and gt share the packet builder's MetaActionHead, so they use the same thresholds
"""
import torch

from test_language_pipeline import ROOT, ma

STAGE2_META = dict(dt=0.5, lat_thresh=2.0, acc_ratio=1.1, dec_ratio=0.85, num_speed_steps=1)


def idx(lon, lat):
    return ma.LATERAL_NAMES.index(lat) * len(ma.LONGITUDINAL_NAMES) + ma.LONGITUDINAL_NAMES.index(lon)


def make_gt():
    """[4, 6, 2] per-step offsets (x right, y forward), dt 0.5 s."""
    keep = torch.tensor([[0.0, 2.5]] * 6)  # 5 m/s constant
    slow = torch.tensor([[0.0, 2.5 - 0.4 * t] for t in range(6)])  # 5 -> 1 m/s
    left = torch.tensor([[-0.6, 2.5]] * 6)  # final x = -3.6 m
    stop = torch.tensor([[0.0, 0.1]] * 6)  # 0.2 m/s
    return torch.stack([keep, slow, left, stop])


def test_gt_meta_action_matches_rule():
    head = ma.MetaActionHead(**STAGE2_META)
    meta, valid = ma.gt_meta_action(head, make_gt(), torch.ones(4, 6))
    assert meta.tolist() == [idx("keep", "straight"), idx("decelerate", "straight"),
                             idx("keep", "left"), idx("stop", "straight")]
    assert valid.all()


def test_cut_future_is_not_used():
    head = ma.MetaActionHead(**STAGE2_META)
    gt = make_gt()
    masks = torch.ones(4, 6)
    masks[0, 3:] = 0
    gt[0, 3:] = 0  # how the converter fills missing steps -> the rule alone would say "stop"
    meta, valid = ma.gt_meta_action(head, gt, masks)
    assert meta[0].item() == idx("stop", "straight")
    assert valid.tolist() == [False, True, True, True]


def test_list_inputs_and_no_mask():
    head = ma.MetaActionHead(**STAGE2_META)
    gt = make_gt()
    a, va = ma.gt_meta_action(head, gt)
    b, vb = ma.gt_meta_action(head, list(gt), [m for m in torch.ones(4, 6)])
    assert a.tolist() == b.tolist() and va.all() and vb.all()


def test_rule_and_gt_share_the_packet_thresholds():
    """The head (needs mmcv, not importable here) must take both actions from the packet builder's
    MetaActionHead (lang_packet_cfg.meta_action thresholds), so S2 vs S3 differ only in the trajectory."""
    src = (ROOT / "projects/mmdet3d_plugin/models/motion/motion_planning_head.py").read_text()
    assert "gt_meta_action(\n                self.lang_packet_builder.meta_head," in src
    assert 'return packet["meta_action"]' in src
    assert set(ma.FEEDBACK_ACTION_SOURCES) == {"lm", "rule", "gt"}
