"""Scene 1 (chew, bubble, pop, swallow) and scene 6b (relief, pullback)."""
import math

from mathutils import Vector

from character import Character, studio
from common import area, camera, keys, look, reset, smooth, vlerp

POP = 8.2


def blink(t, times):
    return max([0.0] + [math.sin(math.pi * (t - b) / 0.2) for b in times if 0 <= t - b <= 0.2])


class Face:
    duration = 12.0

    def __init__(self):
        reset()
        self.ch = Character()
        studio()
        self.cam = camera(80, fstop=3.2)

    def update(self, t):
        ch = self.ch
        chewing = 1 - smooth(3.9, 4.4, t)
        beat = max(0.0, math.sin(math.tau * 1.6 * t)) ** 2
        big = smooth(1.6, 1.9, t) * (1 - smooth(2.5, 2.8, t))  # a couple of open chews show the gum
        p = {
            "open": chewing * (0.02 + (0.13 + 0.2 * big) * beat),
            "jaw": chewing * 0.0042 * math.sin(math.tau * 0.8 * t),
            "press": chewing * 0.22 * (1 - beat),
            "cheek": chewing * 0.22 * max(0.0, math.sin(math.tau * 0.8 * t)),
            "smile": keys(t, [(0, 0.3), (3.8, 0.35), (4.6, 0.0)]),
            "wide": 0.18,
            "blink": blink(t, [1.2, 3.3, 6.3, 10.9]),
            "breathe": math.sin(t * 1.9),
            "yaw": 0.07 * math.sin(t * 0.8) * (1 - smooth(8.0, 8.3, t)) * (1 - smooth(10.0, 11.0, t)),
            "roll": 0.035 * math.sin(t * 1.3) * (1 - smooth(10.0, 11.0, t)),
            "pitch": 0.02 * math.sin(t * 2.1) * chewing,
            "gulp": -1.0,
        }
        # blowing
        blow = smooth(4.0, 4.7, t) * (1 - smooth(POP - 0.02, POP + 0.02, t))
        grow = smooth(4.7, POP, t)
        p["purse"] = 0.55 * blow
        p["protrude"] = 0.55 * blow
        p["open"] += 0.10 * blow
        p["cheek"] += blow * (0.55 - 0.25 * grow)
        p["gaze_z"] = -0.2 * blow * smooth(5.0, 6.0, t)
        p["wide"] += 0.35 * grow * blow
        p["browup"] = 0.45 * grow * blow
        radius = 0.006 + 0.047 * grow + 0.0025 * math.sin(t * 9) * blow if t > 4.6 else 0.0
        if t >= POP:
            radius = 0.0
            shock = smooth(POP, POP + 0.12, t)
            gasp = shock * (1 - smooth(9.0, 9.12, t))
            shut = smooth(9.0, 9.12, t) * (1 - smooth(10.2, 10.6, t))
            worry = smooth(10.3, 10.9, t)
            p["open"] = 0.62 * gasp + 0.12 * worry + 0.9 * smooth(10.9, 11.8, t)
            p["wide"] = 0.18 + 0.82 * shock - 0.3 * worry
            p["browup"] = 1.0 * shock - 0.25 * worry
            p["press"] = 0.55 * shut
            p["pitch"] = -0.09 * shock * (1 - smooth(9.2, 9.8, t)) + 0.05 * shut
            p["blink"] = max(p["blink"], blink(t, [9.55]))
            if 9.3 <= t <= 10.5:
                p["gulp"] = (t - 9.3) / 1.2
        ch.pose(p)
        ch.set_bubble(radius, wobble=0.012, t=t)
        ch.set_shreds(t - POP if t >= POP else -1.0, 0.053, suck=smooth(8.6, 9.05, t))
        ch.gum.hide_render = t > 9.05

        mouth = Vector((0, -0.14, 0.627))
        loc = vlerp((0.13, -1.55, 0.70), (0.05, -1.18, 0.675), smooth(0, 3.8, t))
        tgt = vlerp((0, -0.08, 0.622), (0, -0.09, 0.645), smooth(0, 3.8, t))
        loc = loc.lerp(Vector((-0.2, -1.1, 0.66)), smooth(4.4, 7.8, t))
        punch = smooth(POP, POP + 0.15, t)
        loc = loc.lerp(Vector((-0.06, -0.98, 0.665)), punch)
        gulp = smooth(9.15, 9.6, t)
        loc = loc.lerp(Vector((0.46, -0.78, 0.585)), gulp)
        tgt = tgt.lerp(Vector((0, -0.09, 0.60)), gulp)
        dive = smooth(10.7, 12.25, t)
        if dive > 0:  # straight into the open mouth
            close = mouth + Vector((0, -0.075, 0))
            k = dive ** 1.6
            loc = loc.lerp(close, k)
            tgt = tgt.lerp(mouth + Vector((0, 0.05, -0.004)), smooth(10.7, 11.5, t))
        shake = 0.004 * math.exp(-(t - POP) * 7) if t >= POP else 0.0
        loc += Vector((math.sin(t * 71) * shake, 0, math.cos(t * 83) * shake))
        eyes = Vector((0, -0.13, 0.665))
        focus = (eyes.lerp(mouth, smooth(4.6, 6.0, t)) - loc).length
        look(self.cam, loc, tgt, focus=focus)


class Return:
    duration = 7.0

    def __init__(self):
        reset()
        self.ch = Character()
        studio()
        self.cam = camera(68, fstop=3.0)
        area("body", (0.5, -1.5, 0.35), (0, 0, 0.3), 7, (1.0, 0.86, 0.78), 1.0)
        self.ch.set_shreds(-1.0, 0.0)
        self.ch.gum.hide_render = True

    def update(self, t):
        calm = smooth(0.4, 1.6, t)
        laugh = smooth(3.0, 3.4, t) * (1 - smooth(4.4, 4.9, t))
        p = {
            "open": 0.35 * (1 - smooth(0.0, 0.9, t)) + 0.16 * laugh * (0.6 + 0.4 * abs(math.sin(t * 11))),
            "smile": 0.75 * calm,
            "wide": 0.2,
            "browup": 0.5 * smooth(1.8, 2.4, t) * (1 - smooth(3.2, 3.8, t)) + 0.25 * smooth(5.2, 6.0, t),
            "blink": blink(t, [1.1, 2.7, 5.0]),
            "breathe": math.sin(t * 1.7) + 1.5 * smooth(0.8, 1.6, t) * (1 - smooth(1.8, 2.8, t)),
            "yaw": 0.09 * math.sin(t * 1.5) * calm * (1 - smooth(4.8, 5.6, t)),
            "roll": 0.07 * smooth(3.0, 3.6, t) * (1 - smooth(4.6, 5.4, t)),
            "pitch": 0.06 * math.sin(max(0, t - 5.4) * 5.5) * (1 - smooth(6.3, 6.8, t)),
        }
        self.ch.pose(p)
        self.ch.set_bubble(0.0)
        mouth = Vector((0, -0.14, 0.627))
        k = smooth(-0.3, 5.6, t)
        k = k * k * (1.6 - 0.6 * k)
        loc = vlerp(mouth + Vector((0, -0.17, 0.004)), (0.27, -1.85, 0.75), k)
        tgt = mouth.lerp(Vector((0, -0.03, 0.50)), smooth(0.0, 4.5, t))
        eyes = Vector((0, -0.13, 0.67))
        look(self.cam, loc, tgt, focus=(eyes - loc).length)
