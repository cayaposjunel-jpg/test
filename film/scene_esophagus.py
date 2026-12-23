"""Scene 3: peristalsis, first from inside, then as an anatomical cutaway."""
import math
import random

import numpy as np
from mathutils import Vector, noise

from common import (TAU, area, camera, grid_faces, ico, keys, look, make_gum, material, mesh_obj,
                    point, reset, set_coords, smooth, world)


class Esophagus:
    duration = 4.5

    def __init__(self):
        reset()
        world((0.015, 0.001, 0.002), 1.0)
        mat = material("esoph", (0.44, 0.055, 0.065), rough=0.26, sss=0.35, sss_scale=0.35, coat=0.75,
                       bump=0.35, bump_scale=6.0, color2=(0.66, 0.18, 0.16), vary_scale=0.9)
        nu, nv = 180, 460
        self.y = np.repeat(np.linspace(-6, 40, nv + 1), nu)
        self.th = np.tile(np.arange(nu) * TAU / nu, nv + 1)
        warp = np.empty(len(self.y))
        fine = np.empty(len(self.y))
        for i in range(len(self.y)):
            c, s, y = math.cos(self.th[i]), math.sin(self.th[i]), self.y[i]
            warp[i] = noise.fractal(Vector((c * 1.3, s * 1.3, y * 0.22)), 1.0, 2.0, 3)
            fine[i] = noise.fractal(Vector((c * 4.0, s * 4.0, y * 1.2)), 1.0, 2.0, 3)
        self.fold = (1 - np.abs(np.sin(self.th * 4 + warp * 2.4))) ** 1.7
        self.fine = fine
        self.wall = mesh_obj("wall", np.zeros((len(self.y), 3)), grid_faces(nu, nv), mat)

        self.gum = make_gum(0.95)
        drop = material("mucus", (1.0, 0.85, 0.8), rough=0.03, trans=1.0, ior=1.3)
        base, faces = ico(3)
        rnd = random.Random(8)
        self.drops = []
        for i in range(90):
            r = rnd.uniform(0.02, 0.09)
            o = mesh_obj("d%d" % i, base * r * 0.8, faces, drop)
            self.drops.append((o, rnd.uniform(-4, 34), rnd.uniform(0, TAU), rnd.uniform(0.6, 1.7), rnd.uniform(0.3, 1.5)))
        self.cam = camera(22, fstop=0.4)
        self.l_near = point("near", (0, 0, 0), 90, (1.0, 0.85, 0.76), 0.5)
        self.l_far = point("far", (0, 0, 0), 260, (1.0, 0.42, 0.3), 0.6)
        self.l_mid = point("mid", (0, 0, 0), 75, (1.0, 0.72, 0.62), 0.4)
        self.update(0.0)

    def update(self, t):
        ring = 3.0 + 3.4 * t
        gum_y = ring + 1.75 + 0.15 * math.sin(t * 6)
        y = self.y
        squeeze = 0.43 * np.exp(-((y - ring) / 0.95) ** 2) + 0.3 * np.exp(-((y - ring + 8.5) / 1.3) ** 2)
        open_ahead = 0.12 * np.exp(-((y - gum_y) / 1.4) ** 2)
        folds = self.fold * (0.17 + 0.16 * squeeze)
        muscle = 0.035 * np.sin(y * 5.2) * squeeze
        r = 2.25 * (1 - squeeze + open_ahead - folds + 0.035 * self.fine + muscle)
        bend = 0.5 * np.sin(y * 0.11)
        co = np.stack([r * np.cos(self.th) + bend, y, r * np.sin(self.th)], axis=1)
        set_coords(self.wall, co)

        def centre(yy):
            return Vector((0.5 * math.sin(yy * 0.11), yy, 0))

        self.gum.location = centre(gum_y) + Vector((0, 0, -0.12))
        wob = 0.1 * math.sin(t * 7)
        self.gum.scale = (0.95 - wob * 0.5, 1.15 + wob, 0.95 - wob * 0.5)
        self.gum.rotation_euler = (t * 1.4, 0.3 * math.sin(t * 2), t * 0.8)
        for o, dy, a, rr, sp in self.drops:
            yy = dy + sp * t * 2.2
            local = 1 - 0.43 * math.exp(-((yy - ring) / 0.95) ** 2)
            o.location = centre(yy) + Vector((math.cos(a) * rr, 0, math.sin(a) * rr)) * local
        cam_y = keys(t, [(-0.3, -1.2), (4.8, 16.4)])
        eye = centre(cam_y) + Vector((0.5 * math.sin(t * 0.9), 0, 0.45 * math.cos(t * 0.7)))
        look(self.cam, eye, self.gum.location, roll=0.16 * math.sin(t * 0.6))
        self.l_near.location = eye + Vector((-0.5, 0.6, 0.7))
        self.l_mid.location = centre(gum_y - 1.1) + Vector((0.7, 0, 0.6))
        self.l_far.location = centre(gum_y + 3.6) + Vector((-0.3, 0, 0.5))


# ---------------------------------------------------------------- cutaway
# thickness of each wall layer, its colour, roughness
LAYERS = [
    ("mucosa", 0.34, (0.62, 0.15, 0.17), 0.3),
    ("submucosa", 0.36, (0.78, 0.44, 0.30), 0.4),
    ("circular", 0.56, (0.36, 0.028, 0.03), 0.36),
    ("longitudinal", 0.36, (0.52, 0.085, 0.055), 0.36),
    ("adventitia", 0.14, (0.80, 0.62, 0.42), 0.55),
]


class CrossSection:
    duration = 5.5

    def __init__(self):
        reset()
        world((0.006, 0.012, 0.024), 1.0)
        self.nz, self.na = 520, 72
        self.z = np.linspace(-13, 13, self.nz)
        self.a = np.linspace(0, math.pi, self.na)  # the back half of the tube
        rnd = np.random.default_rng(2)
        mats = {}
        for name, _, color, rough in LAYERS:
            mats[name] = material(name, color, rough=rough, sss=0.3, sss_scale=0.25, coat=0.35,
                                  bump=0.6, bump_scale=7.0, vcol=False,
                                  color2=tuple(min(1, c * 1.45) for c in color), vary_scale=2.6)

        # inner lining, seen from inside
        lining = material("lining", (0.55, 0.10, 0.11), rough=0.22, sss=0.35, sss_scale=0.3, coat=0.8,
                          bump=0.3, bump_scale=5.0, color2=(0.70, 0.20, 0.18), vary_scale=1.2)
        faces = grid_faces(self.na, self.nz - 1, wrap=False)
        self.inner = mesh_obj("inner", np.zeros((self.na * self.nz, 3)), faces, lining)
        # the two cut faces of every layer
        self.ns = 7
        cut_faces = grid_faces(self.ns, self.nz - 1, wrap=False)
        self.cuts = []
        for name, *_ in LAYERS:
            pair = []
            for side in (1, -1):
                o = mesh_obj("%s%d" % (name, side), np.zeros((self.ns * self.nz, 3)), cut_faces, mats[name], False)
                pair.append((o, side))
            self.cuts.append(pair)
        # muscle bundles sitting on the cut faces
        base, f = ico(2)
        bundle = material("bundle", (0.62, 0.11, 0.08), rough=0.3, sss=0.3, sss_scale=0.1, coat=0.5)
        fibre = material("fibre", (0.72, 0.17, 0.10), rough=0.35, sss=0.3, sss_scale=0.1, coat=0.4)
        vessel_r = material("artery", (0.5, 0.012, 0.01), rough=0.15, coat=0.8, sss=0.2, sss_scale=0.1)
        vessel_b = material("vein", (0.04, 0.06, 0.32), rough=0.15, coat=0.8, sss=0.2, sss_scale=0.1)
        self.dots = []
        for side in (1, -1):
            for i in range(300):  # circular muscle, cut across: round bundles
                o = mesh_obj("c%d_%d" % (side, i), base * rnd.uniform(0.055, 0.085), f, bundle)
                self.dots.append((o, side, rnd.uniform(-13, 13), 2, rnd.uniform(0.1, 0.9)))
            for i in range(200):  # longitudinal muscle: fibres running along the tube
                o = mesh_obj("l%d_%d" % (side, i), base * np.array([0.045, 0.045, 0.24], np.float32), f, fibre)
                self.dots.append((o, side, rnd.uniform(-13, 13), 3, rnd.uniform(0.12, 0.88)))
            for i in range(60):  # vessels in the submucosa
                o = mesh_obj("v%d_%d" % (side, i), base * rnd.uniform(0.05, 0.13), f, vessel_r if i % 2 else vessel_b)
                self.dots.append((o, side, rnd.uniform(-13, 13), 1, rnd.uniform(0.2, 0.8)))

        self.gum = make_gum(1.3)
        glow = material("speck", (0.2, 0.4, 0.8), emit=(0.35, 0.6, 1.0), emit_strength=2.5)
        r2 = random.Random(5)
        self.specks = []
        for i in range(170):
            o = mesh_obj("s%d" % i, base * r2.uniform(0.012, 0.05), f, glow)
            p = Vector((r2.uniform(-11, 11), r2.uniform(5, 14), r2.uniform(-14, 14)))
            self.specks.append((o, p))
        self.cam = camera(55, fstop=0.45)
        area("key", (-9, -12, 8), (0, 0, 0), 2600, (1.0, 0.88, 0.8), 5)
        area("fill", (11, -10, -4), (0, 0, 0), 800, (0.66, 0.78, 1.0), 6)
        area("rim", (6, 7, 7), (0, 0, 0), 2200, (0.45, 0.65, 1.0), 3)
        area("rim2", (-7, 6, -6), (0, 0, 0), 1200, (1.0, 0.45, 0.3), 3)
        self.update(0.0)

    def profile(self, t):
        z = self.z
        ring = 4.4 - 1.75 * t
        gum_z = ring - 1.95
        squeeze = np.exp(-((z - ring) / 0.9) ** 2)
        bulge = np.exp(-((z - gum_z) / 1.15) ** 2)
        inner = 1.25 - 1.0 * squeeze + 0.72 * bulge + 0.07 * np.sin(z * 2.3 + 1.0)
        thick = np.tile(np.array([l[1] for l in LAYERS])[:, None], (1, self.nz))
        thick[2] *= 1 + 1.15 * squeeze - 0.28 * bulge
        thick[0] *= 1 + 0.45 * squeeze - 0.2 * bulge
        thick[3] *= 1 + 0.2 * squeeze - 0.15 * bulge
        bounds = np.vstack([inner, inner + np.cumsum(thick, axis=0)])
        return ring, gum_z, inner, bounds

    def update(self, t):
        ring, gum_z, inner, bounds = self.profile(t)
        z, a = self.z, self.a
        folds = 1 - 0.09 * (1 - np.abs(np.sin(a * 7 + 0.6))) ** 2
        fold_amt = 1 + (folds - 1)[None, :] * np.sin(a)[None, :]
        r = inner[:, None] * fold_amt
        co = np.stack([r * np.cos(a), r * np.sin(a), np.tile(z[:, None], (1, self.na))], axis=2)
        set_coords(self.inner, co.reshape(-1, 3))
        u = np.linspace(0, 1, self.ns)
        for k, pair in enumerate(self.cuts):
            rr = bounds[k][:, None] + (bounds[k + 1] - bounds[k])[:, None] * u[None, :]
            dome = -0.09 * np.sin(math.pi * u)[None, :] * np.ones((self.nz, 1))
            for o, side in pair:
                co = np.stack([side * rr, dome, np.tile(z[:, None], (1, self.ns))], axis=2)
                set_coords(o, co.reshape(-1, 3))
        drift = {1: 0.0, 2: 0.0, 3: 0.0}
        for o, side, dz, layer, u_ in self.dots:
            i = min(self.nz - 1, max(0, int((dz + 13) / 26 * (self.nz - 1))))
            x = bounds[layer][i] + (bounds[layer + 1][i] - bounds[layer][i]) * u_
            o.location = (side * x, -0.09 - 0.02, dz + drift[layer])

        self.gum.location = (0, 0.25, gum_z)
        self.gum.scale = (0.98, 0.98, 1.18)
        self.gum.rotation_euler = (0.25 * math.sin(t * 2), t * 0.9, 0.2)
        for o, p in self.specks:
            o.location = p + Vector((0.3 * math.sin(t + p.z), 0, 0.35 * t))
        dist = keys(t, [(-0.3, 30.0), (2.2, 22.0), (5.8, 17.5)])
        swing = keys(t, [(-0.3, -0.42), (2.6, 0.0), (5.8, 0.2)])
        tgt = Vector((0, 0.2, gum_z + 0.9))
        eye = tgt + Vector((math.sin(swing) * dist, -math.cos(swing) * dist, 2.0))
        look(self.cam, eye, tgt)
