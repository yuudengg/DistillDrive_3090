"""Prompt / label-text utilities for the language branch (pure python, no torch needed).

The 12 meta-actions follow models/motion/meta_action.py:
    meta_action = lateral * 4 + longitudinal
    lateral      : 0 right, 1 left, 2 straight
    longitudinal : 0 accelerate, 1 keep, 2 decelerate, 3 stop
(tests/language/test_language_pipeline.py checks that these tables stay in sync.)
"""
import re
from typing import Optional, Sequence, Tuple

LATERAL_NAMES = ("right", "left", "straight")
LONGITUDINAL_NAMES = ("accelerate", "keep", "decelerate", "stop")
NUM_META_ACTIONS = len(LATERAL_NAMES) * len(LONGITUDINAL_NAMES)  # 12

# nuScenes detection classes in SparseDrive order
CLASS_NAMES = (
    "car", "truck", "construction_vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
)

_LAT_PHRASE = {
    "en": {"right": "turn right", "left": "turn left", "straight": "go straight"},
    "ko": {"right": "우회전", "left": "좌회전", "straight": "직진"},
}
_LON_PHRASE = {
    "en": {
        "accelerate": "while speeding up",
        "keep": "at a steady speed",
        "decelerate": "while slowing down",
        "stop": "and come to a stop",
    },
    "ko": {"accelerate": "가속", "keep": "속도 유지", "decelerate": "감속", "stop": "정지"},
}
_HEADERS = {
    "en": dict(prefix="Driving scene tokens:", objects="Nearby objects", action="Planned meta-action", reason="Reason:"),
    "ko": dict(prefix="Driving scene tokens:", objects="주변 객체", action="계획된 행동", reason="근거:"),
}

PROMPT_PREFIX = _HEADERS["en"]["prefix"]  # same in every language (scene tokens follow it)


# ----------------------------------------------------------------------------------
# meta-action <-> text
# ----------------------------------------------------------------------------------
def split_meta_action(meta_action: int) -> Tuple[int, int]:
    meta_action = int(meta_action)
    if not 0 <= meta_action < NUM_META_ACTIONS:
        raise ValueError(f"meta_action must be in [0, {NUM_META_ACTIONS}), got {meta_action}")
    return meta_action // len(LONGITUDINAL_NAMES), meta_action % len(LONGITUDINAL_NAMES)


def action_tag(meta_action: int) -> str:
    """6 -> 'decelerate+left' (same string as MetaActionHead.to_text)."""
    lat, lon = split_meta_action(meta_action)
    return f"{LONGITUDINAL_NAMES[lon]}+{LATERAL_NAMES[lat]}"


def action_phrase(meta_action: int, lang: str = "en") -> str:
    """6 -> 'turn left while slowing down' / '좌회전 + 감속'."""
    lat, lon = split_meta_action(meta_action)
    lat_name, lon_name = LATERAL_NAMES[lat], LONGITUDINAL_NAMES[lon]
    if lang == "ko":
        return f"{_LAT_PHRASE['ko'][lat_name]} + {_LON_PHRASE['ko'][lon_name]}"
    return f"{_LAT_PHRASE['en'][lat_name]} {_LON_PHRASE['en'][lon_name]}"


# ----------------------------------------------------------------------------------
# prompt for the language model (text around the scene tokens)
# ----------------------------------------------------------------------------------
def build_prompt_suffix(meta_action: Optional[int], objects: Optional[str] = None, lang: str = "en") -> str:
    """Text placed AFTER the scene tokens.

    meta_action given -> ends with the reason header (the model writes only the reason).
    meta_action None  -> ends with a newline; the model writes output_parser.format_target(...) itself.
    """
    h = _HEADERS[lang]
    text = ""
    if objects:
        text += f"\n{h['objects']}: {objects}"
    if meta_action is None:
        return text + "\n"
    text += f"\n{h['action']}: {action_tag(meta_action)} ({action_phrase(meta_action, lang)})"
    text += f"\n{h['reason']}"
    return text


def build_target(reason: str) -> str:
    return " " + reason.strip()


# ----------------------------------------------------------------------------------
# optional: textual object list from detected agents (ablation lever, off by default)
# ----------------------------------------------------------------------------------
def _to_list(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    return list(x) if isinstance(x, (list, tuple)) else x  # plain scalar (E dump cmd is an int)


def describe_objects(
    xy: Sequence,
    labels: Sequence,
    conf: Sequence,
    topn: int = 5,
    max_dist: float = 40.0,
    min_conf: float = 0.3,
) -> Optional[str]:
    """'car 12m ahead, 3m left; pedestrian 5m ahead, 2m right'.

    ASSUMPTION: xy is in the nuScenes LiDAR ego frame (x = right, y = forward), the same frame in which
    MetaActionHead treats x >= 2m as a right turn. Check once on a real sample.
    """
    xy, labels, conf = _to_list(xy), _to_list(labels), _to_list(conf)
    items = []
    for (x, y), lab, c in zip(xy, labels, conf):
        if c < min_conf:
            continue
        dist = (x * x + y * y) ** 0.5
        if dist > max_dist:
            continue
        name = (lab if isinstance(lab, str) else CLASS_NAMES[int(lab)]).replace("_", " ")
        fwd = "ahead" if y >= 0 else "behind"
        side = "right" if x >= 0 else "left"
        items.append((dist, f"{name} {abs(round(y))}m {fwd}, {abs(round(x))}m {side}"))
    items.sort(key=lambda t: t[0])
    if not items:
        return None
    return "; ".join(text for _, text in items[:topn])


# ----------------------------------------------------------------------------------
# text route: the whole scene as text (LM input instead of projected scene tokens)
# ----------------------------------------------------------------------------------
TEXT_PREFIX = "Driving scene:"

# gt_ego_fut_cmd one-hot order (nuscenes_converter.py): 0 right, 1 left, 2 straight
COMMAND_NAMES = ("turn right", "turn left", "go straight")
_COMMAND_IDS = {"turn right": 0, "right": 0, "turn left": 1, "left": 1, "straight": 2, "go straight": 2}


def command_index(cmd) -> Optional[int]:
    """gt_ego_fut_cmd one-hot [3] / index / label string ('turn left') -> 0 right, 1 left, 2 straight (None if unknown)."""
    if cmd is None:
        return None
    if isinstance(cmd, str):
        return _COMMAND_IDS.get(cmd.strip().lower())
    vals = _to_list(cmd)
    if isinstance(vals, list):
        if len(vals) == 1:
            vals = vals[0]
        elif len(vals) == 3:
            return int(max(range(3), key=lambda i: float(vals[i]))) if max(float(v) for v in vals) > 0 else None
        else:
            return None
    i = int(vals)
    return i if 0 <= i < len(COMMAND_NAMES) else None


_STOP_LINE_TYPES = {"TRAFFIC_LIGHT": "traffic light", "PED_CROSSING": "pedestrian crossing",
                    "STOP_SIGN": "stop sign", "TURN_STOP": "turn stop"}


def describe_map(map_context) -> str:
    """label 'map_context' (HD map along the ego route) -> 'intersection 4m; stop line 6m (pedestrian crossing); ...'

    The reasons name these elements with distances ("an intersection 4m ahead"), rounded the same way (round()).
    None = no map available -> 'unknown'; {} = nothing on the route in range -> 'none'.
    """
    if map_context is None:
        return "unknown"
    mc, parts = map_context, []
    if mc.get("intersection_dist") is not None:
        parts.append(f"intersection {round(float(mc['intersection_dist']))}m")
    if mc.get("stop_line_dist") is not None:
        kind = _STOP_LINE_TYPES.get(mc.get("stop_line_type"))
        parts.append(f"stop line {round(float(mc['stop_line_dist']))}m" + (f" ({kind})" if kind else ""))
    if mc.get("traffic_light_dist") is not None:
        facing = mc.get("traffic_light_facing_me")
        parts.append(f"traffic light {round(float(mc['traffic_light_dist']))}m"
                     + ("" if facing is None else " (facing ego)" if facing else " (not facing ego)"))
    return "; ".join(parts) or "none"


def map_context_from_raw(raw, command=None):
    """Raw HD-map distances of one sample (map_info_{split}.json of 05_map_extract_val.py: current ego pose + map only)
    -> the 'map_context' for the input, cleaned WITHOUT the GT future, so training, evaluation and the driving model
    can build the same 'Map ahead' line.

    The labels' own map_context was cleaned with the GT future (TURN_STOP dropped when the GT action is straight /
    lane change, STOP signs dropped when the GT future passes them fast): that leaks the answer a little.
    Here only the route command is used: command straight -> TURN_STOP (turn-only stop line) is not ego's, drop it.
    The STOP-sign rule needs the future motion, so it is not applied.
    raw None (sample not in the map file) -> None ('unknown'); {} -> {} ('none').
    """
    if raw is None:
        return None
    mc = dict(raw)
    if mc.get("stop_line_type") == "TURN_STOP" and command_index(command) == 2:
        mc.pop("stop_line_dist", None)
        mc.pop("stop_line_type", None)
    return mc


def load_map_info(paths) -> dict:
    """map_info_{split}.json file(s) (token -> raw distances) -> one dict."""
    import json

    out = {}
    for p in [paths] if isinstance(paths, str) else paths:
        with open(p, "r", encoding="utf-8") as f:
            out.update(json.load(f))
    return out


def describe_scene(xy: Sequence = (), labels: Sequence = (), conf: Optional[Sequence] = None, topn: int = 8,
                   speed: Optional[float] = None, command=None, traj: Optional[Sequence] = None,
                   map_context=None, with_map: bool = True, accel: Optional[float] = None) -> str:
    """'Ego: speed 4.2 m/s, command turn left\nMap ahead: intersection 4m\nNearby objects: car 12m ahead, 3m left; ...'

    One formatter for both sources so training text (GT pkl + label) and inference text (driving-model packet) match.
    The future trajectory is NOT part of the input any more (2026-12-03): the GT future made the action a copy of the
    input. The LM decides the action from what is known NOW: current speed, route command and the objects around.
    speed: m/s (ego_status[6]); None / NaN -> 'unknown'.  command: see command_index.
    labels: class ids or class names. conf None = all detections kept (GT boxes).
    traj: [T, 2] positions, only for the old input format (ablation); leave None.
    map_context: label 'map_context' dict (see describe_map). with_map=False drops the line (input without map).
    accel: forward acceleration m/s^2 (ego_status[0], CAN bus, ego frame), A plan (2026-12-10). None -> not in the
           text at all (the format of the models trained before); NaN -> 'accel unknown'.
           'Ego: speed 4.2 m/s, accel -1.3 m/s2, command go straight'
    """
    lines = []
    if traj is not None:
        pts = " ".join(f"({x:.1f},{y:.1f})" for x, y in _to_list(traj))
        lines.append(f"Planned path (x right, y forward, m, every 0.5s): {pts}")
    speed = None if speed is None else float(speed)
    speed_txt = "unknown" if speed is None or speed != speed else f"{max(speed, 0.0):.1f} m/s"
    ci = command_index(command)
    accel_txt = ""
    if accel is not None:
        accel = float(accel)
        accel_txt = ", accel unknown" if accel != accel else f", accel {round(accel, 1) + 0.0:+.1f} m/s2"
    lines.append(f"Ego: speed {speed_txt}{accel_txt}, command {COMMAND_NAMES[ci] if ci is not None else 'unknown'}")
    if with_map:
        lines.append(f"Map ahead: {describe_map(map_context)}")
    labels = _to_list(labels)
    conf = [1.0] * len(labels) if conf is None else conf
    objects = describe_objects(xy, labels, conf, topn=topn) if labels else None
    lines.append(f"{_HEADERS['en']['objects']}: {objects or 'none'}")
    return "\n".join(lines)


def scene_text_from_info(info: dict, speed: Optional[float] = None, command=None, topn: int = 8,
                         with_path: bool = False, map_context=None, with_map: bool = True,
                         with_accel: bool = False) -> str:
    """Training text from a nuScenes info dict (GT boxes), no driving model needed.

    speed: m/s. Taken from info['ego_status'][6] when the pkl has it, else the caller passes it
           (label 'current_speed' = the same ego_status[6], in m/s).
    command: info['gt_ego_fut_cmd'] when present (the same command the driving model gets), else the given one.
    map_context: the label row's 'map_context' (the pkl has no map distances).
    with_accel: add the acceleration ego_status[0] (NaN 'unknown' when the pkl has no ego_status).
    """
    accel = None
    if with_accel:
        accel = ego_accel(info.get("ego_status"))
    if info.get("ego_status") is not None:
        speed = float(_to_list(info["ego_status"])[6])
    if info.get("gt_ego_fut_cmd") is not None:
        command = info["gt_ego_fut_cmd"]
    traj = None
    if with_path:
        traj, x, y = [], 0.0, 0.0
        for dx, dy in _to_list(info["gt_ego_fut_trajs"]):  # per-step offsets (nuscenes_converter.py)
            x, y = x + dx, y + dy
            traj.append((x, y))
    valid = _to_list(info.get("valid_flag", [True] * len(info["gt_names"])))
    boxes, names = _to_list(info["gt_boxes"]), _to_list(info["gt_names"])
    keep = [i for i, v in enumerate(valid) if v and names[i] in CLASS_NAMES]
    return describe_scene([boxes[i][:2] for i in keep], [names[i] for i in keep], topn=topn,
                          speed=speed, command=command, traj=traj, map_context=map_context, with_map=with_map,
                          accel=accel)


def ego_accel(ego_status) -> float:
    """Forward acceleration m/s^2 = ego_status[0] (nuscenes_converter.get_ego_status: CAN bus pose 'accel', ego frame,
    x forward). NaN when missing or when the scene has no CAN bus (ego_status all zero)."""
    if ego_status is None:
        return float("nan")
    es = [float(v) for v in _to_list(ego_status)]
    if not es or not any(es):
        return float("nan")
    return es[0]


def scene_text_from_packet(pkt: dict, topn: int = 8, with_path: bool = False, with_map: bool = True,
                           with_accel: bool = False) -> str:
    """Inference text from one packet (split_packet output): speed / command / map / detected agents.

    Packets dumped before 2026-12-03 have no 'speed' / 'command' -> 'unknown' (re-dump them).
    'map_context' is not filled by the driving model yet (its map head has no intersection / stop line / traffic
    light): until an HD map lookup puts it in the packet, the line reads 'Map ahead: unknown'.
    """
    return describe_scene(pkt["agent_xy"], pkt["agent_labels"], pkt["agent_conf"], topn=topn,
                          speed=pkt.get("speed"), command=pkt.get("command"),
                          traj=pkt["traj"] if with_path else None, map_context=pkt.get("map_context"), with_map=with_map,
                          accel=pkt.get("accel", float("nan")) if with_accel else None)


def scene_text_from_edump(rec: dict, topn: int = 8, plan: str = "B", with_path: bool = False, map_context=None,
                          with_map: bool = True, with_accel: bool = False) -> str:
    """Text from one frame of the model-E dump (tools/feasibility/lang_dump.py on exp/lang-dump), same format as
    the training text: E's current speed (ego.speed = ego_status[6]), the command and E's detections.

    plan ("B" = after the risk reselection, "A" = before) only matters with with_path=True (old input format).
    map_context: the dump has no map distances; the caller passes the label row's (same sample, same ego pose, so
    it equals an HD map lookup at E's localized pose).
    """
    det = rec["det"]
    return describe_scene([b[:2] for b in _to_list(det["boxes"])], _to_list(det["labels"]), _to_list(det["cls_scores"]),
                          topn=topn, speed=rec["ego"]["speed"], command=rec["cmd"],
                          traj=rec[plan]["traj"] if with_path else None, map_context=map_context, with_map=with_map,
                          accel=ego_accel(rec["ego"].get("ego_status")) if with_accel else None)


# ----------------------------------------------------------------------------------
# label generation prompt (for the offline vision-language model, e.g. Qwen2.5-VL)
# ----------------------------------------------------------------------------------
def build_label_prompt(meta_action: int, lang: str = "en", max_words: int = 30) -> str:
    phrase = action_phrase(meta_action, lang)
    if lang == "ko":
        return (
            "당신은 숙련된 운전 교관입니다. 차량 전방 카메라 영상을 보고 있습니다.\n"
            f"운전자는 곧 다음 행동을 합니다: {phrase}.\n"
            f"이 행동이 왜 적절한지 {max_words}단어 이내의 한 문장으로 설명하세요. "
            "영상에서 분명히 보이는 것(신호등, 다른 차량, 보행자, 차선, 도로 구조)만 언급하고, "
            "카메라나 영상이라는 말은 쓰지 말며, 보이지 않는 객체를 지어내지 마세요. "
            "바로 이유부터 시작하세요."
        )
    return (
        "You are an experienced driving instructor looking at the front camera image of a car.\n"
        f"The driver is about to: {phrase}.\n"
        f"In ONE sentence of at most {max_words} words, explain why this action is appropriate. "
        "Mention only things that are clearly visible (traffic lights, other vehicles, pedestrians, "
        "lane markings, road layout). Do not mention the camera or the image, and do not invent objects. "
        "Start directly with the reason."
    )


# ----------------------------------------------------------------------------------
# label cleaning / validation / consistency
# ----------------------------------------------------------------------------------
_BANNED = ("the image", "this image", "the camera", "the picture", "the photo", "i cannot", "i can't", "sorry", "as an ai")


def clean_reason(text: str) -> str:
    text = re.sub(r"^\s*(reason|근거)\s*[:：]\s*", "", text.strip(), flags=re.IGNORECASE)
    text = text.strip().strip('"').strip("'")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def validate_reason(reason: str, min_words: int = 4, max_words: int = 60) -> bool:
    reason = reason.strip()
    n = len(reason.split())
    if not (min_words <= n <= max_words):
        return False
    low = reason.lower()
    return not any(b in low for b in _BANNED)


UNKNOWN_REASON = "The reason for the action is unknown from the visible scene."  # the label VLM's fixed sentence


def is_unknown_reason(reason: str) -> bool:
    """True if the reason is the 'no visible cause' answer (the lateral route sentence may come before it)."""
    return "unknown from the visible scene" in (reason or "").lower()


# consistency: what the reason says the EGO does, not words that happen to appear in an object description.
# lateral: only an explicit turn / lane change counts ("a car 3m left" or "ahead" do not);
#          straight = no turn / lane change mentioned.
_TURN = {
    "right": re.compile(r"\b(right turn|turns? right|turning right|lane change to the right|"
                        r"chang(?:e|es|ing) lanes? to the right|(?:changes?|changing|moves?|moving|merges?|merging) (?:in)?to the right lane|우회전)"),
    "left": re.compile(r"\b(left turn|turns? left|turning left|lane change to the left|"
                       r"chang(?:e|es|ing) lanes? to the left|(?:changes?|changing|moves?|moving|merges?|merging) (?:in)?to the left lane|좌회전)"),
}
# longitudinal: the ego verb. "stop line" / "stop sign" are places, not the action, so they are not 'stop'.
_LON_VERB = {
    "accelerate": re.compile(r"\b(accelerat\w*|speeds? up|speeding up|starts? moving|starting to move|가속|출발)"),
    "keep": re.compile(r"\b(keeps?|keeping|maintains?|maintaining|continues? at|steady speed|constant speed|"
                       r"same speed|유지)"),
    "decelerate": re.compile(r"\b(decelerat\w*|slows?|slowing|brak\w*|감속)"),
    "stop": re.compile(r"\b(stops?(?! line| sign)|stopped|stopping|halts?|comes? to a stop|coming to a stop|정지|멈)"),
}


def reason_lateral(reason: str) -> str:
    low = (reason or "").lower()
    hits = [(m.start(), name) for name, pat in _TURN.items() for m in [pat.search(low)] if m]
    return min(hits)[1] if hits else "straight"


def reason_longitudinal(reason: str) -> Optional[str]:
    """first ego verb in the reason -> accelerate / keep / decelerate / stop (None if there is none)."""
    low = (reason or "").lower()
    hits = [(m.start(), name) for name, pat in _LON_VERB.items() for m in [pat.search(low)] if m]
    return min(hits)[1] if hits else None


def action_consistency(reason: str, meta_action: int) -> float:
    """Soft metric in {0, 0.5, 1}: does the reason describe the lateral / longitudinal part of the action?

    lateral: the turn / lane change the reason states (none = straight) equals the action's lateral part.
    longitudinal: the first ego verb equals the action's longitudinal part (no verb = wrong).
    Callers should leave unknown reasons out (is_unknown_reason): they state no action on purpose.
    """
    lat, lon = split_meta_action(meta_action)
    lat_ok = reason_lateral(reason) == LATERAL_NAMES[lat]
    lon_ok = reason_longitudinal(reason) == LONGITUDINAL_NAMES[lon]
    return (float(lat_ok) + float(lon_ok)) / 2.0
