"""Scene 4: the gum floats in the stomach while the food around it breaks down."""
import math
import random

import bpy
import numpy as np
from mathutils import Vector, noise

from common import (TAU, area, camera, grid_faces, ico, keys, look, lumpy, make_gum, material,
                    mesh_obj, reset, set_coords, smooth, world)

FLUID_Z = -2.15


class Stomach:
    duration = 10.0

    def __init__(self):
        reset()
        world((0.03, 0.004, 0.004), 1.0)
        bpy.context.scene.view_settings.exposure = -0.3
        self.rnd = random.Random(7)
        self._wall()
        self._fluid()
        self.gum = make_gum(1.55)
        self._food()
        self._bubbles()
        self.cam = camera(30, fstop=0.45)
        area("key", (-3.8, -4.2, 4.6), (0, 0.2, -1.5), 600, (1.0, 0.86, 0.74), 2.2)
        area("rim", (3.6, 4.6, 2.6), (0, 0, -1.2), 760, (1.0, 0.45, 0.3), 1.6, glossy=False)
        area("top", (0.5, 1.0, 9.0), (0, 2.5, 0), 1100, (1.0, 0.58, 0.42), 3.5, glossy=False)
        area("fill", (4.5, -5.0, 0.5), (0, 0, -1.2), 130, (0.55, 0.65, 1.0), 3.0)
        area("gloss", (-1.0, 5.0, 3.0), (0, 1.0, -2.1), 90, (1.0, 0.75, 0.45), 1.0)
        self.update(0.0)

    def _wall(self):
        mat = material("mucosa", (0.42, 0.055, 0.05), rough=0.3, sss=0.35, sss_scale=0.5, coat=0.7,
                       bump=0.45, bump_scale=5.0, bump_dist=0.12, color2=(0.62, 0.17, 0.12), vary_scale=0.55)
        nu, nv = 460, 300
        base, direction, up = [], [], []
        for j in range(nv + 1):
            phi = math.pi * (0.015 + 0.97 * j / nv)
            for i in range(nu):
                th = TAU * i / nu
                d = Vector((math.sin(phi) * math.cos(th), math.sin(phi) * math.sin(th), math.cos(phi)))
                warp = noise.fractal(d * 2.2, 1.0, 2.0, 4)
                warp2 = noise.fractal(d * 3.7 + Vector((4, 1, 9)), 1.0, 2.0, 3)
                ridge = (1 - abs(math.sin(th * 9 + warp * 4.2 + phi * 2.0))) ** 1.6
                fine = (1 - abs(math.sin(th * 23 + warp2 * 6 - phi * 5))) ** 3
                r = 9.0 * (1.0 - 0.17 * ridge - 0.035 * fine - 0.045 * warp2)
                base.append((d.x * r, d.y * r * 1.15, d.z * r * 1.45 + 2.0))
        self.wbase = np.array(base, np.float32)
        self.wall = mesh_obj("wall", base, grid_faces(nu, nv), mat)

    def _fluid(self):
        mat = material("acid", (0.90, 0.60, 0.11), rough=0.035, trans=0.9, ior=1.34, bump=0.14,
                       bump_scale=3.2, object_space=True)
        n = 300
        xs = np.linspace(-11, 11, n + 1)
        X, Y = np.meshgrid(xs, xs)
        self.fx, self.fy = X.ravel().astype(np.float32), Y.ravel().astype(np.float32)
        ripple = np.array([noise.fractal(Vector((x * 0.55, y * 0.55, 0.3)), 1.0, 2.0, 4)
                           for x, y in zip(self.fx, self.fy)], np.float32)
        self.ripple = ripple
        faces = []
        for j in range(n):
            for i in range(n):
                a = j * (n + 1) + i
                faces.append((a, a + 1, a + n + 2, a + n + 1))
        self.fluid = mesh_obj("fluid", np.zeros((len(self.fx), 3)), faces, mat)
        bed = material("bed", (0.55, 0.20, 0.03), rough=0.5, color2=(0.85, 0.48, 0.06), vary_scale=0.8,
                       emit=(0.55, 0.22, 0.02), emit_strength=0.28)
        mesh_obj("bed", [(-12, -12, -3.5), (12, -12, -3.5), (12, 12, -3.5), (-12, 12, -3.5)], [(0, 1, 2, 3)], bed)

    def wave(self, x, y, t):
        """Height of the fluid: churning waves plus a swirl around the gum."""
        dx, dy = x, y - 0.2
        d = np.hypot(dx, dy)
        ang = np.arctan2(dy, dx)
        swirl = 0.13 * np.sin(d * 4.2 - ang * 3 - t * 5.0) * np.exp(-d * 0.32)
        churn = 0.11 * np.sin(x * 0.9 + t * 2.1) * np.cos(y * 0.7 - t * 1.6)
        return swirl + churn

    def height(self, x, y, t):
        n = noise.fractal(Vector((x * 0.55, y * 0.55, 0.3)), 1.0, 2.0, 4)
        return FLUID_Z + float(self.wave(x, y, t)) + 0.2 * n

    def _food(self):
        cols = [(0.75, 0.45, 0.13), (0.28, 0.33, 0.06), (0.55, 0.2, 0.05), (0.85, 0.68, 0.38)]
        mats = [material("food%d" % i, c, rough=0.45, sss=0.3, sss_scale=0.1, coat=0.3, bump=0.5,
                         bump_scale=14, object_space=True) for i, c in enumerate(cols)]
        rnd = self.rnd
        # crumbs drifting around the swirl
        self.crumbs = []
        for k in range(170):
            rr, a = rnd.uniform(2.25, 7.0), rnd.uniform(0, TAU)
            s = rnd.uniform(0.04, 0.17)
            o = lumpy("f%d" % k, s, mats[k % 4], sub=2, amp=0.45, seed=200 + k,
                      stretch=(1, rnd.uniform(0.6, 1.3), rnd.uniform(0.4, 0.9)))
            self.crumbs.append((o, rr, a, rnd.uniform(0.5, 1.4), s, rnd.random()))
        # bigger pieces that break apart, one after another
        self.chunks = []
        spots = [(-2.7, -1.4), (2.6, -0.6), (-2.4, 2.2), (2.9, 2.6), (0.9, -2.6), (-4.0, 0.6)]
        for k, (x, y) in enumerate(spots):
            when = 1.6 + k * 1.15
            whole = lumpy("chunk%d" % k, 0.52, mats[k % 4], sub=4, amp=0.4, freq=1.6, seed=300 + k,
                          stretch=(1.1, 0.9, 0.75))
            bits = []
            for j in range(16):
                o = lumpy("bit%d_%d" % (k, j), rnd.uniform(0.08, 0.2), mats[k % 4], sub=2, amp=0.5,
                          seed=400 + k * 20 + j)
                a = rnd.uniform(0, TAU)
                bits.append((o, Vector((math.cos(a), math.sin(a), 0)) * rnd.uniform(0.25, 1.4), rnd.uniform(-3, 3)))
            self.chunks.append((whole, bits, x, y, when))
        self.motes = []
        for k in range(70):
            o = lumpy("m%d" % k, rnd.uniform(0.012, 0.045), mats[k % 4], sub=1, seed=600 + k)
            p = Vector((rnd.uniform(-5, 5), rnd.uniform(-4, 6), rnd.uniform(FLUID_Z + 0.7, 4.5)))
            self.motes.append((o, p, rnd.random() * TAU))

    def _bubbles(self):
        mat = material("bubble", (1.0, 0.9, 0.72), rough=0.02, trans=1.0, ior=1.18)
        base, faces = ico(4)
        rnd = self.rnd
        self.bubbles = []
        for k in range(120):
            s = rnd.choice([0.05, 0.07, 0.09, 0.12, 0.2]) * rnd.uniform(0.7, 1.2)
            o = mesh_obj("b%d" % k, base * s, faces, mat)
            if k < 55:  # foam swirling around the gum
                rr, a = rnd.uniform(1.75, 2.6), rnd.uniform(0, TAU)
            else:
                rr, a = rnd.uniform(2.4, 7.0), rnd.uniform(0, TAU)
            self.bubbles.append((o, rr, a, s, rnd.uniform(1.4, 4.0), rnd.random(), rnd.random() < 0.3))

    def update(self, t):
        x, y, z = self.wbase[:, 0], self.wbase[:, 1], self.wbase[:, 2]
        squeeze = (0.085 * np.exp(-((z - (7.0 - ((t * 2.6) % 13))) / 1.8) ** 2)
                   + 0.02 * np.sin(z * 0.8 - t * 3.0))
        co = np.stack([x * (1 - squeeze), y * (1 - squeeze), z], axis=1)
        set_coords(self.wall, co)

        fz = FLUID_Z + self.wave(self.fx, self.fy, t) + 0.2 * self.ripple
        set_coords(self.fluid, np.stack([self.fx, self.fy, fz], axis=1))

        bob = 0.14 * math.sin(t * 2.1)
        self.gum.location = (0.16 * math.sin(t * 0.8), 0.2, FLUID_Z + 0.72 + bob + 1.9 * (1 - smooth(-0.25, 0.7, t)) ** 2)
        self.gum.rotation_euler = (0.18 + 0.12 * math.sin(t * 1.3), -0.22 + 0.1 * math.sin(t * 1.9), 0.5 + t * 0.22)
        for o, rr, a, speed, s, ph in self.crumbs:
            ang = a + t * speed * 0.9 / rr
            px, py = rr * math.cos(ang), 0.2 + rr * math.sin(ang)
            o.location = (px, py, self.height(px, py, t) + 0.02 * math.sin(t * 3 + ph * 9))
            o.rotation_euler = (t * speed, ph * 6, t * 0.5)
            k = 1 - 0.55 * smooth(1.0, 10.0, t) * ph  # slowly dissolving
            o.scale = (k, k * 0.9, k * 0.7)
        for whole, bits, cx, cy, when in self.chunks:
            gone = smooth(when, when + 0.5, t)
            whole.hide_render = gone >= 0.98
            drift = Vector((-cy, cx, 0)) * (0.035 * t)
            base = Vector((cx, cy, 0)) + drift
            whole.location = (base.x, base.y, self.height(base.x, base.y, t) + 0.12)
            whole.rotation_euler = (0.3 * math.sin(t + cx), 0.3 * math.cos(t + cy), t * 0.4)
            whole.scale = (1 - gone,) * 3
            age = max(0.0, t - when)
            for o, d, spin in bits:
                o.hide_render = age <= 0
                if age <= 0:
                    continue
                p = base + d * (1 - math.exp(-age * 1.6)) * 1.1
                o.location = (p.x, p.y, self.height(p.x, p.y, t) + 0.05 + 0.5 * math.exp(-age * 3) * min(1, age * 6))
                o.rotation_euler = (spin * age, spin, age)
                k = max(0.15, 1 - age * 0.13) * smooth(0, 0.25, age)
                o.scale = (k, k, k * 0.7)
        for o, p, ph in self.motes:
            o.location = p + Vector((0.25 * math.sin(t * 0.9 + ph), 0.2 * math.cos(t * 0.7 + ph), 0.2 * math.sin(t * 1.1 + ph)))
        for o, rr, a, s, period, ph, rises in self.bubbles:
            cyc = (t / period + ph) % 1.0
            ang = a + t * 1.5 / rr
            px, py = rr * math.cos(ang) * 1.05, 0.2 + rr * math.sin(ang) * 0.85
            h = self.height(px, py, t)
            if rises:
                zz = h - 0.3 + cyc * 3.2
                size = 0.5 + 0.7 * cyc
            else:
                zz = h + s * 0.45 * min(1, cyc * 4)
                size = smooth(0, 0.3, cyc) * (1 - smooth(0.93, 1.0, cyc))
            o.location = (px, py, zz)
            o.scale = (max(0.001, size),) * 3

        swing = keys(t, [(-0.3, -0.55), (4.0, 0.0), (10.3, 0.55)])
        dist = keys(t, [(-0.3, 9.4), (3.0, 7.6), (7.0, 6.9), (10.3, 5.6)])
        high = keys(t, [(-0.3, 3.4), (3.5, 2.2), (7.0, 2.9), (10.3, 1.9)])
        tgt = Vector((0, 0.2, keys(t, [(0, -0.3), (3.0, -0.8), (10, -1.05)])))
        eye = tgt + Vector((math.sin(swing) * dist, -math.cos(swing) * dist, high))
        look(self.cam, eye, tgt, focus=(self.gum.location - eye).length - 0.9)
