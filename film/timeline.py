"""The 60-second cut: which scene owns which frames."""
import importlib

FPS = 24
OVERLAP = 6  # frames rendered past each side of a cut, for the transition

_ORDER = [
    # name, module, class, seconds
    ("face", "scene_face", "Face", 12.0),
    ("mouth", "scene_mouth", "Mouth", 8.0),
    ("esophagus", "scene_esophagus", "Esophagus", 4.5),
    ("cross", "scene_esophagus", "CrossSection", 5.5),
    ("stomach", "scene_stomach", "Stomach", 10.0),
    ("villi", "scene_intestine", "Villi", 5.5),
    ("micro", "scene_intestine", "Micro", 4.5),
    ("colon", "scene_intestine", "Colon", 3.0),
    ("return", "scene_face", "Return", 7.0),
]

SEGMENTS, _start = {}, 0
for _name, _mod, _cls, _sec in _ORDER:
    SEGMENTS[_name] = {"module": _mod, "class": _cls, "start": _start, "length": int(round(_sec * FPS))}
    _start += SEGMENTS[_name]["length"]
TOTAL = _start


def frames_of(name):
    """Global frame numbers to render for a segment, including transition handles."""
    s = SEGMENTS[name]
    lo = s["start"] - (OVERLAP if s["start"] > 0 else 0)
    hi = s["start"] + s["length"] + (OVERLAP if s["start"] + s["length"] < TOTAL else 0)
    return list(range(lo, hi))


def make_scene(name):
    s = SEGMENTS[name]
    return getattr(importlib.import_module(s["module"]), s["class"])()
