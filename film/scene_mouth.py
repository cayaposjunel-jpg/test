"""Scene 2: into the mouth, over the tongue, down the throat."""
import math
import random

import numpy as np
from mathutils import Vector, noise

from common import (TAU, area, camera, clamp01, glass, grid_faces, ico, keys, look, lumpy, make_gum,
                    material, mesh_obj, point, reset, set_coords, smooth, tube_along, world)

RB = 2.6
S_BEND = 7.6
ARC = RB * math.pi / 2


def path(s):
    """Centre line, side and up vectors: forward, then curving down into the throat."""
    side = Vector((1, 0, 0))
    if s <= S_BEND:
        return Vector((0, s - 0.6, 0)), side, Vector((0, 0, 1))
    a = min(s - S_BEND, ARC) / RB
    p = Vector((0, S_BEND - 0.6 + RB * math.sin(a), -RB * (1 - math.cos(a))))
    if s > S_BEND + ARC:
        p.z -= s - S_BEND - ARC
    return p, side, Vector((0, math.sin(a), math.cos(a)))


def radii(s):
    xs = [-0.6, 0, 3, 5.2, 6.5, 8.0, 10.0, 12, 20]
    rx = np.interp(s, xs, [3.25, 3.35, 3.25, 2.7, 1.9, 2.0, 1.35, 1.1, 1.05])
    rz = np.interp(s, xs, [2.5, 2.6, 2.5, 2.0, 1.6, 1.75, 1.3, 1.1, 1.05])
    return float(rx), float(rz)


def arch(q, z):
    return Vector((2.55 * q, 0.15 + 2.7 * q * q, z))


class Mouth:
    duration = 8.0

    def __init__(self):
        reset()
        world((0.02, 0.002, 0.003), 1.0)
        self.rnd = random.Random(4)
        self._cavity()
        self._tongue()
        self._teeth()
        self._lips()
        self._back()
        self._saliva()
        self.gum = make_gum(0.62)
        self.cam = camera(22, fstop=0.35)
        self.l_front = point("front", (0.6, 0.9, 1.2), 75, (1.0, 0.82, 0.72), 0.5)
        self.l_back = point("back", (-0.5, 6.0, 0.4), 55, (1.0, 0.45, 0.35), 0.4)
        self.l_cam = point("camlight", (0, -3, 0.5), 30, (1.0, 0.88, 0.8), 0.8)
        area("outside", (-3, -7, 3), (0, 0, 0), 260, (0.85, 0.9, 1.0), 2.0)

    def _cavity(self):
        mat = material("mouthwall", (0.36, 0.035, 0.045), rough=0.27, sss=0.35, sss_scale=0.3, coat=0.7,
                       bump=0.35, bump_scale=7.0, color2=(0.55, 0.11, 0.11), vary_scale=1.1)
        nu, nv = 200, 330
        verts = []
        for j in range(nv + 1):
            s = -0.5 + 19.5 * j / nv
            c, side, up = path(s)
            rx, rz = radii(s)
            for i in range(nu):
                th = TAU * i / nu
                ct, st = math.cos(th), math.sin(th)
                d = 1 + 0.05 * noise.fractal(Vector((ct * 2.5, st * 2.5, s * 0.9)), 1.0, 2.0, 3)
                if st > 0.45 and s < 4.2:  # palate ridges
                    d -= 0.055 * max(0.0, math.sin(s * 6.0 + abs(ct) * 3)) ** 3 * smooth(0.45, 0.7, st)
                    d -= 0.03 * math.exp(-(ct / 0.04) ** 2)
                fold = smooth(9.5, 11.5, s)
                if fold:
                    d -= fold * 0.22 * (1 - abs(math.sin(th * 4 + noise.noise(Vector((s * 0.5, ct, st)))))) ** 1.5
                verts.append(c + side * (ct * rx * d) + up * (st * rz * d))
        mesh_obj("cavity", verts, grid_faces(nu, nv), mat)

    def _tongue(self):
        mat = material("tongue", (0.50, 0.085, 0.095), rough=0.36, sss=0.4, sss_scale=0.3, coat=0.45,
                       bump=0.55, bump_scale=11.0, bump_dist=0.12, color2=(0.62, 0.17, 0.18), vary_scale=2.2)
        nu, nv = 170, 240
        base, self.ts, self.tu = [], np.zeros((nu * (nv + 1))), np.zeros(nu * (nv + 1))
        for j in range(nv + 1):
            v = j / nv
            s = 1.05 + 7.0 * v
            half = 2.25 * math.sqrt(max(0.0, 1 - ((v - 0.56) / 0.6) ** 2)) + 0.02
            tip = math.sqrt(clamp01(v / 0.16))
            for i in range(nu):
                u = i / (nu - 1) * 2 - 1
                dome = math.sqrt(max(0.0, 1 - abs(u) ** 2.4))
                z = -2.62 + (1.12 * dome) * (0.35 + 0.65 * tip)
                z -= 0.17 * math.exp(-(u / 0.07) ** 2) * dome
                d, _ = noise.voronoi(Vector((u * 14, v * 46, 0.2)))
                z += 0.085 * max(0.0, 0.55 - d[0]) * dome
                z -= smooth(0.72, 1.0, v) * 1.4
                base.append((u * half, s - 0.6, z))
                self.ts[j * nu + i] = s
                self.tu[j * nu + i] = u
        self.tbase = np.array(base, np.float32)
        self.tongue = mesh_obj("tongue", base, grid_faces(nu, nv, wrap=False), mat)

    def _tooth(self, name, w, d, h, kind, mat):
        base, faces = ico(4)
        v = np.sign(base) * np.abs(base) ** np.array([0.48, 0.55, 0.42], np.float32)
        low = np.clip(-v[:, 2], 0, 1)  # the biting end is -z
        if kind == "canine":
            v[:, 0] *= 1 - 0.55 * low ** 2
            v[:, 2] -= 0.25 * low * (1 - np.abs(v[:, 0]))
        elif kind == "incisor":
            v[:, 1] *= 1 - 0.6 * low
        else:
            v[:, 2] -= 0.16 * low * np.cos(v[:, 0] * 4.2) * np.cos(v[:, 1] * 4.2)
        v[:, 0] *= 1 - 0.12 * np.clip(v[:, 2], 0, 1)
        return mesh_obj(name, v * np.array([w / 2, d / 2, h / 2], np.float32), faces, mat)

    def _teeth(self):
        enamel = material("enamel", (0.76, 0.70, 0.56), rough=0.14, sss=0.35, sss_scale=0.15, coat=0.7,
                          bump=0.08, bump_scale=14, color2=(0.82, 0.78, 0.66), vary_scale=2.5)
        gums = material("gingiva", (0.55, 0.11, 0.13), rough=0.3, sss=0.3, sss_scale=0.2, coat=0.6,
                        bump=0.25, bump_scale=9)
        fine = [arch(-1 + 2 * i / 800, 0) for i in range(801)]
        dist = [0.0]
        for a, b in zip(fine, fine[1:]):
            dist.append(dist[-1] + (b - a).length)
        kinds = [("molar", 0.68, 0.72, 0.62), ("molar", 0.68, 0.72, 0.66), ("premolar", 0.48, 0.58, 0.72),
                 ("premolar", 0.48, 0.55, 0.76), ("canine", 0.46, 0.45, 1.02), ("incisor", 0.46, 0.34, 0.86),
                 ("incisor", 0.56, 0.34, 0.98)]
        kinds = kinds + kinds[::-1]
        total = sum(k[1] for k in kinds)
        for upper in (True, False):
            z = 1.95 if upper else -1.95
            acc = 0.0
            for n, (kind, w, d, h) in enumerate(kinds):
                mid = (acc + w / 2) / total * dist[-1]
                acc += w
                i = min(799, max(1, int(np.searchsorted(dist, mid))))
                q = -1 + 2 * i / 800
                tan = (fine[i + 1] - fine[i - 1]).normalized()
                o = self._tooth("tooth%d%d" % (upper, n), w * dist[-1] / total * 0.97, d, h * (1 if upper else 0.85),
                                "molar" if kind == "premolar" else kind, enamel)
                o.location = arch(q, z - (0.08 if upper else -0.08) * self.rnd.random())
                o.rotation_euler = (0 if upper else math.pi, 0, math.atan2(tan.y, tan.x))
            zg = z + (0.46 if upper else -0.42)
            pts = [arch(-1.06 + 2.12 * i / 90, zg) for i in range(91)]
            tube_along("gumline%d" % upper, pts, lambda u: 0.44 + 0.05 * abs(math.sin(u * 14 * math.pi)), gums, sides=20)

    def _lips(self):
        lip = material("lip", (0.34, 0.07, 0.08), rough=0.34, sss=0.45, sss_scale=0.3, coat=0.35,
                       bump=0.3, bump_scale=10, color2=(0.42, 0.11, 0.11), vary_scale=2.0)
        skin = material("faceskin", (0.43, 0.205, 0.118), rough=0.5, sss=0.3, sss_scale=0.2, bump=0.3,
                        bump_scale=12)
        def ring(k, y):
            out = []
            for i in range(160):
                a = TAU * i / 160
                bow = 0.16 * math.exp(-((a - math.pi / 2) / 0.22) ** 2)
                out.append(Vector((3.55 * k * math.cos(a), y + 0.55 * math.cos(a) ** 2,
                                   (2.95 * math.sin(a) - bow) * k)))
            return out
        tube_along("lips", ring(1.0, -1.0), 0.62, lip, sides=28, closed=True)
        verts = []
        steps = [(1.1, -0.75), (1.4, -0.9), (2.0, -0.55), (3.2, 0.1)]
        for k, y in steps:
            verts += ring(k, y)
        faces = []
        for j in range(len(steps) - 1):
            for i in range(160):
                a, b = j * 160 + i, j * 160 + (i + 1) % 160
                faces.append((a, a + 160, b + 160, b))
        mesh_obj("cheeks", verts, faces, skin)

    def _back(self):
        soft = material("uvula", (0.52, 0.07, 0.085), rough=0.24, sss=0.5, sss_scale=0.35, coat=0.8,
                        bump=0.2, bump_scale=9)
        base, faces = ico(5)
        v = base.copy()
        t = np.clip((1 - v[:, 2]) / 2, 0, 1)  # 0 at the top, 1 at the tip
        r = 0.2 + 0.22 * np.exp(-((t - 0.78) / 0.2) ** 2)
        co = np.stack([v[:, 0] * r, v[:, 1] * r, -t * 1.15], axis=1)
        self.uvula = mesh_obj("uvula", co, faces, soft)
        s = 6.3
        c, side, up = path(s)
        rx, rz = radii(s)
        self.uvula.location = c + up * (rz * 0.98)
        for sgn in (-1, 1):
            pts = []
            for i in range(30):
                a = math.radians(-35 + 115 * i / 29)
                pts.append(c + side * (sgn * rx * 0.93 * math.cos(a)) + up * (rz * 0.93 * math.sin(a)))
            tube_along("pillar%d" % sgn, pts, lambda u: 0.2 + 0.1 * math.sin(math.pi * u), soft, sides=16)
            tonsil = lumpy("tonsil%d" % sgn, 0.42, soft, sub=4, amp=0.3, freq=2.4, seed=8 + sgn, stretch=(0.6, 0.8, 1.2))
            tonsil.location = c + side * (sgn * rx * 0.9) + up * -0.25 + Vector((0, 0.3, 0))

    def _saliva(self):
        water = glass("saliva", (1.0, 0.96, 0.94), ior=1.33)
        self.strands = []
        for k, (q, sag, rad) in enumerate([(-0.55, 0.25, 0.035), (-0.3, -0.2, 0.022), (0.42, 0.3, 0.04),
                                           (0.68, -0.15, 0.028)]):
            top, bot = arch(q, 1.55), arch(q + 0.04 * sag, -1.55)
            pts = []
            for i in range(24):
                u = i / 23
                p = top.lerp(bot, u)
                p.x += sag * math.sin(math.pi * u)
                pts.append(p)
            self.strands.append(tube_along("strand%d" % k, pts, lambda u, r=rad: r * (0.45 + 2.2 * (u - 0.5) ** 2 * 2), water, sides=8))
        base, faces = ico(3)
        for i in range(110):
            u, s = self.rnd.uniform(-0.8, 0.8), self.rnd.uniform(0.9, 6.0)
            r = self.rnd.uniform(0.025, 0.085)
            o = mesh_obj("drop%d" % i, base * r, faces, water)
            o.location = (u * 2.0, s - 0.6, -2.62 + 1.12 * math.sqrt(max(0, 1 - abs(u) ** 2.4)) + r * 0.3)
            o.scale.z = 0.55

    def update(self, t):
        sg = keys(t, [(-0.3, 1.7), (1.4, 1.9), (3.0, 3.6), (4.6, 5.7), (5.6, 7.4), (6.8, 9.8), (8.3, 13.0)])
        v = self.tbase.copy()
        wave = 0.6 * np.exp(-((self.ts - (sg - 0.9)) / 0.75) ** 2) * (1 - smooth(5.8, 6.6, t))
        v[:, 2] += wave * np.sqrt(np.clip(1 - np.abs(self.tu) ** 2.4, 0, 1))
        v[:, 2] += 0.035 * np.sin(self.ts * 3 - t * 6) * (1 - self.tu ** 2)
        set_coords(self.tongue, v)

        c, _, up = path(sg)
        floor = -2.62 + 1.12 + 0.48
        lift = floor + 0.55 * math.exp(-0.9) if sg < 6 else floor
        height = lift * (1 - smooth(5.6, 8.0, sg))
        self.gum.location = c + up * height
        self.gum.rotation_euler = (-t * 0.9 - sg * 0.5, 0.25 * math.sin(t * 2), t * 0.35)
        squeeze = math.exp(-((sg - 8.6) / 1.0) ** 2)
        shrink = 1 - 0.22 * smooth(6.0, 9.0, sg)
        self.gum.scale = (shrink * (1 - 0.1 * squeeze), shrink * (1 + 0.28 * squeeze), shrink * (1 - 0.1 * squeeze))

        for k, s in enumerate(self.strands):
            s.scale.x = 1 + 0.12 * math.sin(t * 2.3 + k * 1.7)
            s.hide_render = k in (1, 2) and t > 1.0 + 0.2 * k
        self.uvula.rotation_euler = (0.18 * math.sin(t * 4.1) + 0.5 * smooth(5.2, 6.0, t), 0.12 * math.sin(t * 3.3), 0)

        cs = keys(t, [(-0.3, -5.6), (0.3, -4.6), (1.9, -0.5), (3.4, 1.0), (4.8, 3.2), (6.0, 5.4), (7.0, 7.5), (8.3, 10.6)])
        cc, _, cup = path(cs)
        if cs < -0.6:
            cc = Vector((0, cs - 0.6, 0))
        high = keys(t, [(0, 0.15), (2.0, 0.75), (4.2, 0.45), (5.0, -0.15), (6.5, -0.1), (8, 0)])
        eye = cc + cup * high + Vector((0.18 * math.sin(t * 0.9), 0, 0))
        aim_at = self.gum.location + Vector((0, 0, 0.05))
        look(self.cam, eye, aim_at, roll=0.05 * math.sin(t * 0.8), focus=max(0.8, (aim_at - eye).length))
        self.l_cam.location = eye + cup * 0.6 + Vector((0.7, -0.2, 0))
        self.l_back.location = path(min(14.0, sg + 2.2))[0] + Vector((-0.4, 0, 0.2))
        self.l_front.location = path(max(0.6, sg - 1.2))[0] + Vector((0.8, 0, 1.0 * (1 - smooth(5, 8, sg))))
