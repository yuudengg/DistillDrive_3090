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
    return x.tolist() if hasattr(x, "tolist") else list(x)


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


def describe_scene(xy: Sequence = (), labels: Sequence = (), conf: Optional[Sequence] = None, topn: int = 8,
                   speed: Optional[float] = None, command=None, traj: Optional[Sequence] = None) -> str:
    """'Ego: speed 4.2 m/s, command turn left\nNearby objects: car 12m ahead, 3m left; ...'

    One formatter for both sources so training text (GT pkl + label) and inference text (driving-model packet) match.
    The future trajectory is NOT part of the input any more (2026-12-03): the GT future made the action a copy of the
    input. The LM decides the action from what is known NOW: current speed, route command and the objects around.
    speed: m/s (ego_status[6]); None / NaN -> 'unknown'.  command: see command_index.
    labels: class ids or class names. conf None = all detections kept (GT boxes).
    traj: [T, 2] positions, only for the old input format (ablation); leave None.
    """
    lines = []
    if traj is not None:
        pts = " ".join(f"({x:.1f},{y:.1f})" for x, y in _to_list(traj))
        lines.append(f"Planned path (x right, y forward, m, every 0.5s): {pts}")
    speed = None if speed is None else float(speed)
    speed_txt = "unknown" if speed is None or speed != speed else f"{max(speed, 0.0):.1f} m/s"
    ci = command_index(command)
    lines.append(f"Ego: speed {speed_txt}, command {COMMAND_NAMES[ci] if ci is not None else 'unknown'}")
    labels = _to_list(labels)
    conf = [1.0] * len(labels) if conf is None else conf
    objects = describe_objects(xy, labels, conf, topn=topn) if labels else None
    lines.append(f"{_HEADERS['en']['objects']}: {objects or 'none'}")
    return "\n".join(lines)


def scene_text_from_info(info: dict, speed: Optional[float] = None, command=None, topn: int = 8,
                         with_path: bool = False) -> str:
    """Training text from a nuScenes info dict (GT boxes), no driving model needed.

    speed: m/s. Taken from info['ego_status'][6] when the pkl has it, else the caller passes it
           (label 'current_speed' = the same ego_status[6], in m/s).
    command: info['gt_ego_fut_cmd'] when present (the same command the driving model gets), else the given one.
    """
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
                          speed=speed, command=command, traj=traj)


def scene_text_from_packet(pkt: dict, topn: int = 8, with_path: bool = False) -> str:
    """Inference text from one packet (split_packet output): speed / command / detected agents.

    Packets dumped before 2026-12-03 have no 'speed' / 'command' -> 'unknown' (re-dump them).
    """
    return describe_scene(pkt["agent_xy"], pkt["agent_labels"], pkt["agent_conf"], topn=topn,
                          speed=pkt.get("speed"), command=pkt.get("command"),
                          traj=pkt["traj"] if with_path else None)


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


_LAT_KEYS = {
    "right": ("right",),
    "left": ("left",),
    # no "ahead": object descriptions ("car 10m ahead") made almost every reason count as going straight
    "straight": ("straight", "forward", "continue", "proceed", "직진"),
}
_LON_KEYS = {
    "accelerate": ("accelerat", "speed up", "speeding up", "faster", "가속"),
    "keep": ("steady", "constant", "maintain", "keep", "same speed", "유지"),
    "decelerate": ("slow", "decelerat", "brak", "reduc", "감속"),
    "stop": ("stop", "halt", "wait", "yield", "정지", "멈"),
}


def action_consistency(reason: str, meta_action: int) -> float:
    """Soft metric in {0, 0.5, 1}: does the reason mention the lateral / longitudinal part of the action?"""
    lat, lon = split_meta_action(meta_action)
    low = reason.lower()
    lat_ok = any(k in low for k in _LAT_KEYS[LATERAL_NAMES[lat]])
    lon_ok = any(k in low for k in _LON_KEYS[LONGITUDINAL_NAMES[lon]])
    return (float(lat_ok) + float(lon_ok)) / 2.0
