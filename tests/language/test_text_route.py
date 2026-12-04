"""CPU tests for the text route (scene as a sentence, LoRA only):
  * GT info pkl and driving-model packet produce the same sentence format
  * a text-mode head learns 'Meta-action / Reason' and LanguageModule builds the text from A's packet dicts
  * train_language.py --pkl runs end to end (stage 2 only, no projector in the checkpoint)

    pytest tests/language -q
"""
import json
import pickle
import subprocess
import sys

import numpy as np
import pytest
import torch

from test_language_pipeline import REASONS, ROOT, lang, load_meta_action_module, make_builder, make_inputs, tiny

pytest.importorskip("peft")
TOOLS = ROOT / "tools" / "language"
METAS_RLS = [6, 5, 9, 11]
MAPS = [{"intersection_dist": 3.9, "stop_line_dist": 5.5, "stop_line_type": "PED_CROSSING"}, {},
        {"traffic_light_dist": 8.1, "traffic_light_facing_me": True}, {"stop_line_dist": 2.5, "stop_line_type": "STOP_SIGN"}]


def make_info(i):
    deltas = np.tile(np.array([[0.3 * (i - 1.5), 1.0 + i]], dtype=np.float32), (6, 1))
    boxes = np.zeros((3, 9), dtype=np.float32)
    boxes[:, :2] = [[3.0, 10.0 + i], [-2.0, 5.0], [1.0, 1.0]]
    cmd = np.eye(3, dtype=np.float32)[i % 3]  # 0 right, 1 left, 2 straight
    return dict(token=f"tok{i}", gt_ego_fut_trajs=deltas, gt_boxes=boxes, gt_ego_fut_cmd=cmd,
                gt_names=np.array(["car", "pedestrian", "ignore"]), valid_flag=np.array([True, i % 2 == 0, True]))


@pytest.fixture(scope="module")
def text_data(tmp_path_factory):
    d = tmp_path_factory.mktemp("text")
    with open(d / "infos.pkl", "wb") as f:
        pickle.dump(dict(infos=[make_info(i) for i in range(4)]), f)
    with open(d / "labels.jsonl", "w") as f:
        for i, m in enumerate(METAS_RLS):
            f.write(json.dumps(dict(sample_token=f"tok{i}", meta_action=m, reason=REASONS[i], current_speed=2.0 * i,
                               map_context=MAPS[i])) + "\n")
    return d


def test_scene_text_from_info_and_packet():
    text = lang.scene_text_from_info(make_info(1), speed=4.16)
    assert text == "Ego: speed 4.2 m/s, command turn left\nMap ahead: unknown\nNearby objects: car 11m ahead, 3m right"
    # map line from the label's map_context, distances rounded like the reasons ("intersection 4m ahead")
    mtext = lang.scene_text_from_info(make_info(1), speed=4.16, map_context=MAPS[0])
    assert "\nMap ahead: intersection 4m; stop line 6m (pedestrian crossing)\n" in mtext
    assert lang.describe_map({}) == "none" and lang.describe_map(MAPS[2]) == "traffic light 8m (facing ego)"
    assert lang.describe_map(MAPS[3]) == "stop line 2m (stop sign)"
    assert "Map ahead" not in lang.scene_text_from_info(make_info(1), speed=4.16, with_map=False)  # ablation
    assert "Planned path" not in text  # the GT future is not part of the input any more
    assert "pedestrian" not in text and "ignore" not in text  # invalid box / non-detection class dropped
    # ego_status in a regenerated pkl wins over the label speed; no speed at all -> unknown
    assert lang.scene_text_from_info(dict(make_info(1), ego_status=np.arange(10.0)), speed=4.16).startswith("Ego: speed 6.0 m/s")
    assert lang.scene_text_from_info(make_info(2)).startswith("Ego: speed unknown, command go straight")
    # old format only on request (ablation)
    old = lang.scene_text_from_info(make_info(1), speed=4.16, with_path=True)
    assert old.startswith("Planned path (x right, y forward, m, every 0.5s): (-0.2,2.0)") and "(-0.9,12.0)" in old

    inp = make_inputs(seed=1)
    pkt = make_builder()(**inp, ego_speed=torch.tensor([4.16, 0.0, 9.0]))
    one = {k: v[0] for k, v in pkt.items()}
    ptext = lang.scene_text_from_packet(one)
    assert ptext.startswith("Ego: speed 4.2 m/s, command turn right\nMap ahead: unknown\nNearby objects: ")
    assert "Planned path" not in ptext
    # packets dumped before speed / command existed still give a sentence
    old_pkt = {k: v for k, v in one.items() if k not in ("speed", "command")}
    assert lang.scene_text_from_packet(old_pkt).startswith("Ego: speed unknown, command unknown")


def test_map_context_from_raw_command_rule(text_data, tmp_path):
    turn = {"stop_line_dist": 4.2, "stop_line_type": "TURN_STOP", "intersection_dist": 9.0}
    # straight command: the turn-only stop line is not ego's -> dropped (no GT future needed)
    assert lang.map_context_from_raw(turn, np.eye(3)[2]) == {"intersection_dist": 9.0}
    assert lang.map_context_from_raw(turn, "go straight") == {"intersection_dist": 9.0}
    # turning (or unknown command) keeps it; STOP signs are always kept (their label rule needs the future)
    assert lang.map_context_from_raw(turn, 1) == turn and lang.map_context_from_raw(turn, None) == turn
    stop = {"stop_line_dist": 2.5, "stop_line_type": "STOP_SIGN"}
    assert lang.map_context_from_raw(stop, 2) == stop
    assert lang.map_context_from_raw(None, 2) is None and lang.map_context_from_raw({}, 2) == {}
    assert turn["stop_line_type"] == "TURN_STOP"  # input not changed in place

    # dataset: map_info replaces the label's (GT-cleaned) map_context; tok1's label has {} but the raw map has a sign
    raw = {"tok0": turn, "tok1": stop, "tok2": dict(turn)}  # tok3 not in the map file -> 'unknown'
    (tmp_path / "map_info_val.json").write_text(json.dumps(raw))
    mi = lang.load_map_info([str(tmp_path / "map_info_val.json")])
    ds = lang.ReasonTextDataset(str(text_data / "labels.jsonl"), str(text_data / "infos.pkl"), map_info=mi)
    assert ds.stats["map_source"] == "map_info" and ds.stats["no_map_context"] == 1
    assert "Map ahead: intersection 9m; stop line 4m (turn stop)\n" in ds.texts["tok0"]  # pkl command: turn right
    assert "Map ahead: stop line 2m (stop sign)\n" in ds.texts["tok1"]
    assert "Map ahead: intersection 9m\n" in ds.texts["tok2"]  # pkl command straight -> TURN_STOP dropped
    assert "Map ahead: unknown\n" in ds.texts["tok3"]
    # without map_info nothing changes (label map_context)
    assert "Map ahead: none" in lang.ReasonTextDataset(str(text_data / "labels.jsonl"), str(text_data / "infos.pkl")).texts["tok1"]


def test_text_head_learns_and_module_builds_text_from_packets(text_data):
    ds = lang.ReasonTextDataset(str(text_data / "labels.jsonl"), str(text_data / "infos.pkl"))
    assert ds.stats == dict(kept=4, missing_info=0, invalid_reason=0)
    assert ds.texts["tok3"].startswith("Ego: speed 6.0 m/s, command turn right")  # label speed + pkl command
    assert "Map ahead: stop line 2m (stop sign)" in ds.texts["tok3"] and "Map ahead: none" in ds.texts["tok1"]
    targets = [lang.format_target(m, r) for m, r in zip(METAS_RLS, REASONS)]
    lm, tok = tiny.build_tiny_lm_and_tokenizer((REASONS + targets + list(ds.texts.values()) + ["Driving scene:"]) * 4)
    torch.manual_seed(0)
    head = lang.LanguageHead(lm, tok, predict_action=True, input_mode="text")
    assert head.projector is None
    for p in head.lm.parameters():
        p.requires_grad_(True)
    batch = lang.collate_fn([ds[i] for i in range(4)])
    assert "scene" not in batch and len(batch["text"]) == 4
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3)
    for _ in range(200):
        opt.zero_grad()
        head(batch)["loss"].backward()
        opt.step()

    module = lang.LanguageModule(head=head, max_new_tokens=48)
    module.infer_batch([dict(text=t) for t in batch["text"]])
    parsed = [p.meta_idx for p in module.last_parse]
    assert sum(m == e for m, e in zip(parsed, METAS_RLS)) >= 3, [p.error for p in module.last_parse]

    seen = []
    head.generate = lambda b, **kw: seen.extend(b["text"]) or ["garbage"] * len(b["text"])
    pkt = make_builder()(**make_inputs(seed=2))
    res = module.infer_batch([{k: v[i] for k, v in pkt.items()} for i in range(2)])  # A's split_packet dicts
    assert all(t.startswith("Ego: speed unknown, command ") for t in seen)  # make_inputs gives no speed
    assert [m for m, _ in res] == [int(pkt["meta_action"][i]) for i in range(2)]  # unparsable -> rule fallback


def test_train_script_text_route(text_data, tmp_path):
    run = dict(cwd=str(ROOT), capture_output=True, text=True)
    base = [sys.executable, str(TOOLS / "train_language.py"), "--tiny", "--predict-action",
            "--labels", str(text_data / "labels.jsonl"), "--pkl", str(text_data / "infos.pkl"),
            "--max-steps", "2", "--batch-size", "2", "--workers", "0", "--log-every", "1"]
    r = subprocess.run(base + ["--stage", "1", "--out", str(tmp_path / "s1")], **run)
    assert r.returncode != 0 and "--stage 2" in r.stderr
    r = subprocess.run(base + ["--stage", "2", "--out", str(tmp_path / "ck")], **run)
    assert r.returncode == 0, r.stderr
    (tmp_path / "mi.json").write_text(json.dumps({"tok0": {"intersection_dist": 3.0}}))
    r = subprocess.run(base + ["--stage", "2", "--map-info", str(tmp_path / "mi.json"), "--out", str(tmp_path / "ckm")], **run)
    assert r.returncode == 0, r.stderr
    assert "'map_source': 'map_info'" in r.stdout
    r = subprocess.run(base + ["--stage", "2", "--map-info", str(tmp_path / "mi.json"), "--no-map",
                               "--out", str(tmp_path / "x")], **run)
    assert r.returncode != 0 and "--map-info" in r.stderr
    ck = tmp_path / "ck" / "last"
    assert json.loads((ck / "language_head.json").read_text())["input_mode"] == "text"
    assert (ck / "lora.pt").exists() and not (ck / "projector.pt").exists()

    # eval: unknown metrics + rule meta-action of a driving model's packets vs the LM's own action (proposal 5)
    rule = tmp_path / "rule_packets"
    rule.mkdir()
    for i, m in enumerate(METAS_RLS[:3]):  # tok3 has no packet -> counted as missing
        torch.save({"meta_action": torch.tensor(m if i else (m + 1) % 12)}, rule / f"tok{i}.pt")
    ev = [sys.executable, str(TOOLS / "eval_language.py"), "--tiny", "--predict-action", "--stage", "2", "--ckpt", str(ck),
          "--labels", str(text_data / "labels.jsonl"), "--pkl", str(text_data / "infos.pkl"), "--batch-size", "2",
          "--max-new-tokens", "4", "--out", str(tmp_path / "ev.jsonl")]
    r = subprocess.run(ev + ["--rule-packets", str(rule)], **run)
    assert r.returncode == 0, r.stderr
    summ = json.loads((tmp_path / "ev.jsonl.summary.json").read_text())
    assert summ["rule_n"] == 3 and summ["rule_missing_packet"] == 1
    assert abs(summ["rule_meta_acc_12"] - 2 / 3) < 1e-6  # tok0 wrong on purpose
    assert summ["unknown_label_n"] == 0 and summ["unknown_recall"] is None
    r = subprocess.run([a for a in ev if a != "--predict-action"] + ["--rule-packets", str(rule)], **run)
    assert r.returncode != 0 and "--rule-packets" in r.stderr

    # E dump route: LM input from model E's speed / command / detections, rule on E's plan B vs the LM
    dump = tmp_path / "edump"
    (dump / "val").mkdir(parents=True)
    recs = []
    for i in range(3):  # tok3 has no frame -> missing_frame
        boxes = np.zeros((4, 10), dtype=np.float32)
        boxes[:, :2] = [[3.0, 10.0 + i], [-2.0, 5.0], [1.0, 1.0], [0.0, 30.0]]
        straight = np.stack([np.zeros(6), np.arange(1, 7) * (1.0 + i)], 1).astype(np.float32)
        recs.append(dict(sample_token=f"tok{i}", scene_token="sc0", cmd=i % 3, ego=dict(speed=2.0 * i, can_bus_available=True),
                         det=dict(boxes=boxes, labels=np.array([0, 8, 0, 0]), cls_scores=np.array([0.9, 0.8, 0.1, 0.9])),
                         A=dict(traj=straight), B=dict(traj=straight), plan=dict(traj=np.zeros((18, 6, 2)))))
    with open(dump / "val" / "sc0.pkl", "wb") as f:
        pickle.dump(recs, f)
    ds = lang.EdumpTextDataset(str(text_data / "labels.jsonl"), str(dump), split="val",
                               meta_head=load_meta_action_module().MetaActionHead())
    assert ds.stats["kept"] == 3 and ds.stats["missing_frame"] == 1
    assert ds[1]["text"].startswith("Ego: speed 2.0 m/s, command turn left\nMap ahead: none")  # label map_context
    assert "Planned path" not in ds[1]["text"] and "pedestrian" in ds[1]["text"]
    assert set(ds.rule) == {"tok0", "tok1", "tok2"} and all(m // 4 == 2 for m in ds.rule.values())  # straight plans
    evd = [a for a in ev if a not in ("--pkl", str(text_data / "infos.pkl"))]
    r = subprocess.run(evd + ["--edump", str(dump), "--out", str(tmp_path / "ed.jsonl")], **run)
    assert r.returncode == 0, r.stderr
    summ = json.loads((tmp_path / "ed.jsonl.summary.json").read_text())
    assert summ["n"] == 3 and summ["rule_n"] == 3 and summ["edump_plan"] == "B" and summ["edump_missing_frame"] == 1
    assert 0.0 <= summ["rule_meta_acc_lateral"] <= 1.0 and 0.0 <= summ["lm_meta_acc_longitudinal"] <= 1.0
    dis = summ["lm_rule_disagree_by_lm_action"]
    assert summ["lm_rule_disagree_n"] == sum(v["n"] for v in dis.values()) <= 3
    assert summ["lm_rule_disagree_lm_right"] + summ["lm_rule_disagree_rule_right"] <= summ["lm_rule_disagree_n"]
    r = subprocess.run(ev + ["--edump", str(dump)], **run)
    assert r.returncode != 0 and "--edump" in r.stderr
    # --map-info on the E dump route: looked up by sample_token, E's command decides TURN_STOP
    (tmp_path / "map_info_val.json").write_text(json.dumps(
        {"tok1": {"stop_line_dist": 2.5, "stop_line_type": "STOP_SIGN"},
         "tok2": {"stop_line_dist": 4.2, "stop_line_type": "TURN_STOP"}}))
    mi = lang.load_map_info(str(tmp_path / "map_info_val.json"))
    ds = lang.EdumpTextDataset(str(text_data / "labels.jsonl"), str(dump), split="val", map_info=mi)
    assert ds.stats["map_source"] == "map_info" and ds.stats["no_map_context"] == 1  # tok0 not in the file
    assert "Map ahead: stop line 2m (stop sign)" in ds[1]["text"] and "Map ahead: none" in ds[2]["text"]  # cmd 2
    assert "Map ahead: unknown" in ds[0]["text"]
    r = subprocess.run(evd + ["--edump", str(dump), "--map-info", str(tmp_path / "map_info_val.json"),
                              "--out", str(tmp_path / "edm.jsonl")], **run)
    assert r.returncode == 0, r.stderr
    summ = json.loads((tmp_path / "edm.jsonl.summary.json").read_text())
    assert summ["map_source"] == "map_info" and summ["map_info_missing"] == 1
    r = subprocess.run(evd + ["--edump", str(dump), "--map-info", str(tmp_path / "map_info_val.json"), "--no-map",
                              "--out", str(tmp_path / "x.jsonl")], **run)
    assert r.returncode != 0 and "--map-info" in r.stderr
