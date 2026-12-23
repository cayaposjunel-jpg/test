"""Scene 5 (villi tunnel, microscopic absorption) and scene 6a (large intestine)."""
import math
import random

import bpy
import numpy as np
from mathutils import Vector, noise

from common import (TAU, area, camera, emission, grid_faces, ico, keys, link, look, make_gum,
                    material, mesh_obj, point, reset, set_coords, smooth, tube_along, world)


def revolve(name, profile, sides, mat, bumps=0.0, bump_freq=6.0):
    """Solid of revolution about z from (radius, z) pairs."""
    verts = []
    for r, z in profile:
        for i in range(sides):
            a = TAU * i / sides
            p = Vector((r * math.cos(a), r * math.sin(a), z))
            k = 1.0
            if bumps and r > 0.02:
                d, _ = noise.voronoi(p * bump_freq)
                k += bumps * (d[1] - d[0])
            verts.append((p.x * k, p.y * k, p.z))
    return mesh_obj(name, verts, grid_faces(sides, len(profile) - 1), mat)


def villus_profile(radius, height, rings):
    prof = []
    for j in range(rings + 1):
        u = j / rings
        z = u * height
        cap = height - radius
        if z <= cap:
            r = radius * (1.12 - 0.22 * math.sin(math.pi * min(1, z / cap)) * 0.8)
        else:
            r0 = radius * 1.12
            r = r0 * math.sqrt(max(0.0, 1 - ((z - cap) / radius) ** 2))
        prof.append((max(r, 0.004), z))
    return prof


class Villi:
    duration = 5.5

    def __init__(self):
        reset()
        bpy.context.scene.view_settings.exposure = -0.1
        world((0.02, 0.002, 0.004), 1.0)
        mat = material("villus", (0.66, 0.17, 0.17), rough=0.34, sss=0.45, sss_scale=0.18, coat=0.5,
                       bump=0.4, bump_scale=22.0, bump_dist=0.04, color2=(0.85, 0.36, 0.30), vary_scale=0.7)
        rnd = random.Random(13)
        proto = []
        for k in range(4):
            o = revolve("villus_proto%d" % k, villus_profile(0.17 + 0.012 * k, 0.95 + 0.1 * k, 16), 14, mat,
                        bumps=0.09, bump_freq=9.0)
            proto.append(o.data)
            bpy.data.objects.remove(o)
        self.villi = []
        row, y = 0, -4.0
        while y < 34.0:
            n = 40
            for i in range(n):
                th = TAU * (i + 0.5 * (row % 2) + rnd.uniform(-0.22, 0.22)) / n
                o = link(bpy.data.objects.new("v", proto[rnd.randrange(4)]))
                self.villi.append((o, th, y + rnd.uniform(-0.13, 0.13), rnd.uniform(0.85, 1.25),
                                   rnd.uniform(0, TAU)))
            row += 1
            y += 0.39
        nu, nv = 120, 200
        self.wy = np.repeat(np.linspace(-7, 40, nv + 1), nu)
        self.wth = np.tile(np.arange(nu) * TAU / nu, nv + 1)
        wall = material("base", (0.45, 0.06, 0.08), rough=0.4, sss=0.3, sss_scale=0.3, coat=0.4,
                        bump=0.5, bump_scale=8.0)
        self.wall = mesh_obj("wall", np.zeros((len(self.wy), 3)), grid_faces(nu, nv), wall)

        self.gum = make_gum(0.9)
        base, faces = ico(2)
        cols = [(1.0, 0.72, 0.12), (0.35, 1.0, 0.35), (0.2, 0.7, 1.0), (1.0, 0.35, 0.1)]
        mats = [emission("nut%d" % i, c, 3.2) for i, c in enumerate(cols)]
        self.nutrients = []
        for i in range(260):
            o = mesh_obj("n%d" % i, base * rnd.uniform(0.022, 0.06), faces, mats[i % 4])
            self.nutrients.append((o, rnd.uniform(-1, 30), rnd.uniform(0, TAU), rnd.uniform(1.6, 3.2), rnd.random()))
        self.cam = camera(21, fstop=0.35)
        self.l_near = point("near", (0, 0, 0), 120, (1.0, 0.86, 0.78), 0.6)
        self.l_mid = point("mid", (0, 0, 0), 100, (1.0, 0.70, 0.58), 0.5)
        self.l_far = point("far", (0, 0, 0), 320, (1.0, 0.42, 0.32), 0.7)
        self.update(0.0)

    def squeeze(self, y, t):
        a = 2.0 + 2.7 * t
        return 0.34 * np.exp(-((y - a) / 1.3) ** 2) + 0.16 * np.exp(-((y - a - 9.5) / 1.6) ** 2)

    def update(self, t):
        gum_y = 4.1 + 2.7 * t
        sq = self.squeeze(self.wy, t)
        r = 3.15 * (1 - sq) * (1 + 0.05 * np.sin(self.wy * 2.1 + self.wth * 3))
        set_coords(self.wall, np.stack([r * np.cos(self.wth), self.wy, r * np.sin(self.wth)], axis=1))
        ys = np.array([v[2] for v in self.villi])
        sqv = self.squeeze(ys, t)
        for (o, th, y, size, ph), s in zip(self.villi, sqv):
            rad = 3.15 * (1 - s) * (1 + 0.05 * math.sin(y * 2.1 + th * 3))
            c, sn = math.cos(th), math.sin(th)
            o.location = (rad * c, y, rad * sn)
            sway = 0.2 * math.sin(t * 3.2 + ph + y)
            lean = 0.16 * math.sin(t * 2.3 + ph * 2) + s * 0.7
            inward = Vector((-c, lean, -sn)) + Vector((-sn, 0, c)) * sway
            o.rotation_euler = inward.to_track_quat("Z", "Y").to_euler()
            o.scale = (1, 1, size)
        self.gum.location = (0.12 * math.sin(t * 3), gum_y, -0.35 + 0.08 * math.sin(t * 4.4))
        self.gum.rotation_euler = (t * 0.9, 0.25 * math.sin(t), t * 0.6)
        for o, ny, a, speed, ph in self.nutrients:
            cyc = (t / speed + ph) % 1.0
            yy = ny + t * 1.4
            rr = 0.55 + 1.75 * cyc ** 1.5
            o.location = (rr * math.cos(a + cyc), yy, rr * math.sin(a + cyc))
            k = smooth(0, 0.2, cyc) * (1 - smooth(0.8, 1.0, cyc))
            o.scale = (max(0.001, k),) * 3
        cam_y = keys(t, [(-0.3, -1.7), (5.8, 14.6)])
        eye = Vector((0.45 * math.sin(t * 0.7), cam_y, 0.55 + 0.2 * math.cos(t * 0.9)))
        look(self.cam, eye, self.gum.location + Vector((0, 0.8, 0.1)), roll=0.22 * math.sin(t * 0.5),
             focus=(self.gum.location - eye).length - 0.5)
        self.l_near.location = eye + Vector((-0.4, 0.4, 0.5))
        self.l_mid.location = (0.6, gum_y - 1.5, 0.9)
        self.l_far.location = (-0.3, gum_y + 4.5, 0.4)


class Micro:
    """Close on the villus tips: brush border, capillaries, nutrients moving into the blood."""
    duration = 4.5

    def __init__(self):
        reset()
        bpy.context.scene.view_settings.exposure = -0.05
        world((0.014, 0.006, 0.022), 1.0)
        rnd = random.Random(31)
        clear = self._tissue("shell", (0.92, 0.33, 0.36), 0.30)
        solid = material("villus_bg", (0.62, 0.14, 0.2), rough=0.4, sss=0.4, sss_scale=0.3, coat=0.4,
                         bump=0.7, bump_scale=6.0, bump_dist=0.12, color2=(0.8, 0.3, 0.32), vary_scale=0.8)
        blood = material("capillary", (0.55, 0.012, 0.015), rough=0.22, coat=0.7, sss=0.2, sss_scale=0.1,
                         emit=(0.5, 0.01, 0.01), emit_strength=0.25)
        vein = material("venule", (0.06, 0.07, 0.45), rough=0.22, coat=0.7, emit=(0.02, 0.04, 0.4), emit_strength=0.3)
        lymph = material("lacteal", (0.9, 0.75, 0.25), rough=0.25, coat=0.6, emit=(0.8, 0.6, 0.1), emit_strength=0.35)
        # (x, y, base z, radius, height, open view)
        layout = [(-0.35, 0.0, -7.0, 1.25, 8.2, True), (2.45, 1.1, -7.4, 1.1, 7.2, True),
                  (-3.0, 1.7, -7.2, 1.1, 7.8, True), (0.9, 4.2, -7.0, 1.25, 8.8, False),
                  (-2.1, 5.6, -7.0, 1.2, 7.4, False), (4.3, 5.0, -7.0, 1.3, 8.0, False),
                  (-4.8, 7.5, -7.0, 1.3, 9.0, False), (2.4, 8.5, -7.0, 1.4, 7.6, False),
                  (-0.8, 10.0, -7.0, 1.5, 9.4, False), (6.2, 9.5, -7.0, 1.4, 9.0, False)]
        self.loops = []
        for n, (x, y, z, r, h, see) in enumerate(layout):
            o = revolve("villus%d" % n, villus_profile(r, h, 110 if see else 70), 96 if see else 64,
                        clear if see else solid, bumps=0.07 if see else 0.1, bump_freq=4.2)
            o.location = (x, y, z)
            if not see:
                continue
            base = Vector((x, y, z))
            for k in range(5):  # capillary loops: up one side (artery), down the other (vein)
                a = TAU * k / 5 + n
                pts = []
                for i in range(60):
                    u = i / 59
                    up = 1 - abs(2 * u - 1)
                    zz = 0.3 + (h - 0.75) * min(1.0, up * 1.12)
                    spread = 0.66 * r * (1 if up < 0.8 else max(0.12, math.cos((up - 0.8) / 0.2 * math.pi / 2)))
                    aa = a + (0 if u < 0.5 else 1.05) + 0.22 * math.sin(zz * 3.1 + k)
                    pts.append(base + Vector((math.cos(aa) * spread, math.sin(aa) * spread, zz)))
                half = tube_along("cap%d_%d" % (n, k), pts[:31], 0.055, blood, sides=8)
                tube_along("ven%d_%d" % (n, k), pts[30:], 0.055, vein, sides=8)
                self.loops.append(pts)
            tube_along("lacteal%d" % n, [base + Vector((0.05 * math.sin(i), 0, i / 20 * (h - 1.3))) for i in range(21)],
                       lambda u: 0.2 - 0.07 * u, lymph, sides=12)
        self._brush_border(layout[:3])

        base_v, faces = ico(3)
        cell = material("rbc", (0.6, 0.01, 0.01), rough=0.3, emit=(0.8, 0.02, 0.01), emit_strength=0.5)
        self.rbcs = []
        for i in range(240):
            o = mesh_obj("rbc%d" % i, base_v * np.array([0.085, 0.085, 0.04], np.float32), faces, cell)
            self.rbcs.append((o, rnd.randrange(len(self.loops)), rnd.random()))
        cols = [(1.0, 0.70, 0.10), (0.35, 1.0, 0.45), (0.25, 0.75, 1.0)]
        mats = [emission("mol%d" % i, c, 4.5) for i, c in enumerate(cols)]
        self.molecules = []
        for i in range(150):
            parts = []
            for j in range(rnd.choice([1, 2, 3, 3])):  # little sugar / amino clusters
                o = mesh_obj("mol%d_%d" % (i, j), base_v * 0.055, faces, mats[i % 3])
                parts.append((o, Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1))).normalized() * 0.08))
            villus = rnd.choice([0, 0, 0, 1, 2])
            x, y, z, r, h, _ = layout[villus]
            a = rnd.uniform(math.pi * 0.95, math.pi * 2.05)  # mostly the side facing us
            zz = z + rnd.uniform(h - 4.6, h - 0.4)
            normal = Vector((math.cos(a), math.sin(a), 0))
            surface = Vector((x, y, zz)) + normal * r
            start = surface + normal * rnd.uniform(1.2, 3.5) + Vector((rnd.uniform(-1, 1), 0, rnd.uniform(0.2, 2.0)))
            inside = Vector((x, y, zz)) + normal * r * 0.62
            self.molecules.append((parts, start, surface, inside, rnd.random(), rnd.uniform(2.4, 3.8)))
        mote = material("mote", (0.5, 0.3, 0.6), emit=(0.55, 0.35, 0.9), emit_strength=1.6)
        self.motes = []
        for i in range(160):
            o = mesh_obj("mo%d" % i, base_v * rnd.uniform(0.012, 0.05), faces, mote)
            self.motes.append((o, Vector((rnd.uniform(-9, 9), rnd.uniform(-5, 14), rnd.uniform(-7, 7)))))
        self.cam = camera(50, fstop=0.28)
        area("key", (-6, -8, 5), (0, 0, -1), 900, (1.0, 0.84, 0.78), 3)
        area("fill", (8, -6, -3), (0, 0, -2), 250, (0.6, 0.7, 1.0), 4)
        area("back", (2, 6, 5), (0, 0, -1), 1400, (0.75, 0.45, 1.0), 2.5)
        area("back2", (-7, 9, 0), (0, 2, -2), 900, (1.0, 0.42, 0.35), 3)
        self.glow = point("inside", (-0.35, 0.3, -1.2), 60, (1.0, 0.45, 0.3), 0.6)
        self.update(0.0)

    def _tissue(self, name, color, alpha):
        """See-through epithelium: clearer face-on, denser at the rim."""
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*color, 1)
        b.inputs["Roughness"].default_value = 0.22
        b.inputs["Coat Weight"].default_value = 0.7
        b.inputs["Emission Color"].default_value = (0.5, 0.08, 0.12, 1)
        b.inputs["Emission Strength"].default_value = 0.12
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.42
        rng = nt.nodes.new("ShaderNodeMapRange")
        rng.inputs["To Min"].default_value = alpha
        rng.inputs["To Max"].default_value = 0.93
        nt.links.new(lw.outputs["Facing"], rng.inputs["Value"])
        nt.links.new(rng.outputs[0], b.inputs["Alpha"])
        return m

    def _brush_border(self, layout):
        rnd = np.random.default_rng(6)
        pts = []
        for x, y, z, r, h, _ in layout:
            n = 16000
            u = rnd.random(n)
            a = rnd.random(n) * TAU
            zz = h * (0.3 + 0.7 * u)
            cap = h - r
            prof = np.array(villus_profile(r, h, 200))
            rad = np.interp(zz, prof[:, 1], prof[:, 0])
            normal = np.stack([np.cos(a), np.sin(a), np.clip((zz - cap) / r, 0, 1) * 1.6], axis=1)
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            root = np.stack([x + rad * np.cos(a), y + rad * np.sin(a), z + zz], axis=1)
            tip = root + normal * rnd.uniform(0.09, 0.15, n)[:, None]
            pts.append(np.stack([root, (root + tip) / 2, tip], axis=1))
        pts = np.concatenate(pts).astype(np.float32)
        cv = bpy.data.hair_curves.new("microvilli")
        cv.add_curves([3] * len(pts))
        cv.attributes["position"].data.foreach_set("vector", pts.ravel())
        rad = cv.attributes.get("radius") or cv.attributes.new("radius", "FLOAT", "POINT")
        rad.data.foreach_set("value", np.tile(np.array([0.012, 0.011, 0.007], np.float32), len(pts)))
        cv.materials.append(material("mv", (0.95, 0.55, 0.55), rough=0.35, emit=(0.6, 0.18, 0.22), emit_strength=0.3))
        link(bpy.data.objects.new("microvilli", cv))

    def update(self, t):
        for o, loop, ph in self.rbcs:
            pts = self.loops[loop]
            f = ((ph + t * 0.16) % 1.0) * (len(pts) - 1)
            i = int(f)
            a, b = pts[i], pts[min(len(pts) - 1, i + 1)]
            o.location = a.lerp(b, f - i) + Vector((0, -0.04, 0))
            o.rotation_euler = (b - a).to_track_quat("Z", "Y").to_euler()
        for parts, start, surface, inside, ph, period in self.molecules:
            cyc = (ph + t / period) % 1.0
            if cyc < 0.65:
                p = start.lerp(surface, smooth(0, 0.65, cyc))
                k = smooth(0, 0.15, cyc)
            else:
                p = surface.lerp(inside, smooth(0.65, 1.0, cyc))
                k = 1 - smooth(0.85, 1.0, cyc)
            p = p + Vector((0.1 * math.sin(t * 4 + ph * 20), 0, 0.1 * math.cos(t * 3 + ph * 17))) * (1 - cyc)
            for j, (o, off) in enumerate(parts):
                o.location = p + Vector((off.x * math.cos(t * 3) - off.z * math.sin(t * 3), off.y,
                                         off.x * math.sin(t * 3) + off.z * math.cos(t * 3)))
                o.scale = (max(0.001, k),) * 3
        for o, p in self.motes:
            o.location = p + Vector((0.3 * math.sin(t * 0.8 + p.x), 0, 0.2 * t + 0.3 * math.cos(t + p.y)))
        k = smooth(-0.3, 4.8, t)
        tgt = Vector((0, 0.3, -0.7)).lerp(Vector((-0.3, 0, -0.9)), k)
        eye = Vector((2.6, -14.5, 1.6)).lerp(Vector((-1.6, -9.6, 0.4)), k)
        look(self.cam, eye, tgt, focus=(Vector((-0.35, -1.0, -0.9)) - eye).length)
        self.glow.data.energy = 60 + 30 * math.sin(t * 5.5)


class Colon:
    duration = 3.0

    def __init__(self):
        reset()
        bpy.context.scene.view_settings.exposure = -0.1
        world((0.02, 0.004, 0.004), 1.0)
        mat = material("colon", (0.55, 0.17, 0.12), rough=0.3, sss=0.35, sss_scale=0.4, coat=0.65,
                       bump=0.45, bump_scale=4.5, color2=(0.76, 0.37, 0.24), vary_scale=0.6)
        nu, nv = 200, 520
        verts = []
        for j in range(nv + 1):
            y = -5 + 45 * j / nv
            for i in range(nu):
                th = TAU * i / nu
                c, s = math.cos(th), math.sin(th)
                w = noise.fractal(Vector((c * 1.4, s * 1.4, y * 0.35)), 1.0, 2.0, 3)
                # three bands of muscle gather the wall into pouches
                band = max(0.0, math.cos(1.5 * (th - math.pi / 2))) ** 0 * abs(math.sin(1.5 * (th - 0.5))) ** 0.25
                pouch = abs(math.sin(math.pi * (y + 0.5 * w) / 3.1)) ** 0.45
                r = 2.7 * (0.76 + 0.3 * pouch * band + 0.07 * (1 - band) + 0.035 * w)
                verts.append((r * c, y, r * s))
        mesh_obj("wall", verts, grid_faces(nu, nv), mat)
        self.gum = make_gum(0.9)
        base, faces = ico(2)
        rnd = random.Random(44)
        mote = material("fleck", (0.5, 0.3, 0.1), rough=0.3, coat=0.6)
        self.motes = []
        for i in range(90):
            o = mesh_obj("f%d" % i, base * rnd.uniform(0.02, 0.09), faces, mote)
            self.motes.append((o, rnd.uniform(-2, 26), rnd.uniform(0, TAU), rnd.uniform(0.7, 2.0)))
        light = mesh_obj("exit", ico(4)[0] * 1.5, ico(4)[1], emission("exitlight", (1.0, 0.9, 0.82), 14.0))
        self.exit = light
        self.cam = camera(21, fstop=0.4)
        self.l_near = point("near", (0, 0, 0), 110, (1.0, 0.86, 0.76), 0.5)
        self.l_mid = point("mid", (0, 0, 0), 90, (1.0, 0.68, 0.5), 0.4)
        self.l_far = point("far", (0, 0, 0), 500, (1.0, 0.75, 0.6), 1.0)
        self.update(0.0)

    def update(self, t):
        gum_y = 4.0 + 1.7 * t + 3.2 * max(0.0, t - 2.0) ** 2 * 3
        self.gum.location = (0.15 * math.sin(t * 2.6), gum_y, -0.5 + 0.1 * math.sin(t * 5))
        self.gum.rotation_euler = (t * 1.1, 0.2 * math.sin(t * 2), t * 0.7)
        for o, y, a, r in self.motes:
            o.location = (r * math.cos(a + t * 0.2), y + t * 1.5, r * math.sin(a + t * 0.2))
        cam_y = 0.0 + 1.8 * t + 9.0 * max(0.0, t - 1.9) ** 2
        eye = Vector((0.3 * math.sin(t), cam_y, 0.5))
        look(self.cam, eye, self.gum.location + Vector((0, 0.5, 0.1)), roll=0.12 * t,
             focus=max(1.0, (self.gum.location - eye).length))
        self.exit.location = (0, max(24.0, cam_y + 7) - 0.0, 0)
        self.l_near.location = eye + Vector((-0.5, 0.5, 0.6))
        self.l_mid.location = (0.5, gum_y - 1.2, 0.9)
        self.l_far.location = (0, self.exit.location.y - 2.5, 0.3)
