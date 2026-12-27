"""CPU tests for the acceleration in the LM text input (A plan, 2026-12-10, --with-accel).

    pytest tests/language/test_accel_input.py -q

  * accel=None keeps the old sentence byte for byte (models trained before still read the same input)
  * ego_status[0] -> 'accel +x.x m/s2'; no CAN bus (all zero) / NaN -> 'accel unknown'
  * training text (info), packet text (runtime) and E dump text give the same Ego line for the same frame
  * the runtime module takes the format from the checkpoint's args.json
"""
import json
import math
from importlib import import_module

import torch

from test_language_pipeline import lang

prompt = import_module(lang.__name__ + ".prompt")
lm_mod = import_module(lang.__name__ + ".language_module")

ES = [-1.26, 0.1, 9.8, 0, 0, 0.02, 4.2, 0.0, 0.0, 0.1]  # accel xyz, rot rate xyz, vel xyz, steer


def info(es=ES):
    return dict(ego_status=es, gt_ego_fut_cmd=[0, 0, 1], gt_boxes=[[10.0, 3.0]], gt_names=["car"], valid_flag=[True])


def test_old_format_unchanged():
    old = prompt.describe_scene([[10.0, 3.0]], ["car"], speed=4.2, command=2)
    assert prompt.describe_scene([[10.0, 3.0]], ["car"], speed=4.2, command=2, accel=None) == old
    assert "accel" not in prompt.scene_text_from_info(info())
    assert old.splitlines()[0] == "Ego: speed 4.2 m/s, command go straight"


def test_accel_line():
    t = prompt.scene_text_from_info(info(), with_accel=True)
    assert t.splitlines()[0] == "Ego: speed 4.2 m/s, accel -1.3 m/s2, command go straight"
    assert "accel +0.0 m/s2" in prompt.describe_scene(speed=3.0, command=2, accel=-0.01)  # no '-0.0'
    assert "accel +0.8 m/s2" in prompt.describe_scene(speed=3.0, command=2, accel=0.8)


def test_missing_accel_is_unknown():
    assert "accel unknown" in prompt.scene_text_from_info(info([0.0] * 10), with_accel=True)  # no CAN bus
    no_es = info()
    no_es.pop("ego_status")
    assert "accel unknown" in prompt.scene_text_from_info(no_es, speed=3.0, with_accel=True)
    assert math.isnan(prompt.ego_accel(None)) and prompt.ego_accel(ES) == -1.26


def test_same_ego_line_for_train_runtime_and_edump():
    train = prompt.scene_text_from_info(info(), with_accel=True).splitlines()[0]
    pkt = dict(agent_xy=torch.zeros(0, 2), agent_labels=torch.zeros(0, dtype=torch.long), agent_conf=torch.zeros(0),
               speed=torch.tensor(4.2), accel=torch.tensor(-1.26), command=torch.tensor(2))
    runtime = prompt.scene_text_from_packet(pkt, with_accel=True).splitlines()[0]
    rec = dict(det=dict(boxes=[], labels=[], cls_scores=[]), ego=dict(speed=4.2, ego_status=ES), cmd=2)
    edump = prompt.scene_text_from_edump(rec, with_accel=True).splitlines()[0]
    assert train == runtime == edump
    assert "accel" not in prompt.scene_text_from_packet(pkt)  # old LM: old format


def test_runtime_format_from_checkpoint(tmp_path):
    out = tmp_path / "run"
    (out / "best").mkdir(parents=True)
    (out / "args.json").write_text(json.dumps(dict(with_accel=True)))
    assert lm_mod.HFLanguageModule._trained_with_accel(str(out / "best")) is True
    (out / "args.json").write_text(json.dumps(dict(no_map=False)))  # trained before the option
    assert lm_mod.HFLanguageModule._trained_with_accel(str(out / "best")) is False
    assert lm_mod.HFLanguageModule._trained_with_accel(None) is False
