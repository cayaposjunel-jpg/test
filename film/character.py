"""The gum chewer: CC0 MakeHuman head and shoulders with expression morphs."""
import math
import os
import random

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from common import (area, gum_material, ico, link, lumpy, material, mesh_obj, set_colors,
                    set_coords, smooth, world, emission)

HERE = os.path.dirname(os.path.abspath(__file__))
NECK = Vector((0.0, 0.0, 0.56))
LIPS = Vector((0.0, -0.146, 0.629))
HEAD_C = np.array([0.0, -0.035, 0.70])


def hairline(p):
    az = np.degrees(np.arctan2(np.abs(p[:, 0]), -(p[:, 1] - HEAD_C[1])))
    return np.interp(az, [0, 35, 52, 68, 85, 105, 130, 180],
                     [0.764, 0.763, 0.746, 0.712, 0.704, 0.694, 0.662, 0.645])


MORPHS = ["open", "purse", "protrude", "press", "smile", "wide", "blink", "browup", "cheek"]


def smooth_np(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def quads(a):
    return [[int(i) for i in f if i >= 0] for f in a]


class Part:
    """A sub-mesh of the base mesh; remembers which base verts it uses."""

    def __init__(self, name, faces, verts, mat, subsurf=0):
        used = sorted({i for f in faces for i in f})
        remap = {v: n for n, v in enumerate(used)}
        self.index = np.array(used)
        self.faces = [[remap[i] for i in f] for f in faces]
        self.obj = mesh_obj(name, verts[self.index], self.faces, mat)
        if subsurf:
            m = self.obj.modifiers.new("sub", "SUBSURF")
            m.levels = m.render_levels = subsurf


class Character:
    def __init__(self):
        d = np.load(os.path.join(HERE, "character.npz"))
        self.base = d["verts"].copy()
        rest = d["verts"].copy()  # before the arms are lowered: used to cut the clothes
        self.morph = {k: d["m_" + k].copy() for k in MORPHS}
        self._arms_down(d)
        v = self.base
        self.masks = {k: d["k_" + k] for k in ["lips", "face", "eyelids", "ears", "inside_mouth"]}
        self.head_w = smooth_np(0.515, 0.6, v[:, 2]).astype(np.float32)
        # jaw weight: whatever the mouth-open morph moves
        mag = np.linalg.norm(self.morph["open"], axis=1)
        self.jaw_w = (mag / mag.max()).astype(np.float32)

        skin = material("skin", (0.45, 0.22, 0.13), rough=0.5, sss=0.3, sss_scale=0.01, coat=0.04,
                        bump=0.35, bump_scale=520.0, bump_dist=0.0012, vcol=True)
        body_faces = quads(d["f_body"])
        self.body = Part("body", body_faces, v, skin, subsurf=2)
        set_colors(self.body.obj, self._skin_colors()[self.body.index])

        collar = lambda p: 0.522 + 0.045 * smooth_np(-0.09, 0.03, p[:, 1])
        self.collar = collar
        sleeve = np.abs(rest[:, 0]) < 0.285  # short sleeves
        below = (v[:, 2] < collar(v)) & sleeve & (rest[:, 2] > 0.06)
        hem, cuff = 0.055, 0.285
        inside = sleeve & (rest[:, 2] > hem)
        shirt_faces = [f for f in body_faces
                       if any(below[i] for i in f) and any(inside[i] for i in f) and f[0] >= 0]
        # pull the ragged outer vertices back onto straight sleeve and hem lines
        trim = {}
        for f in shirt_faces:
            edges = list(zip(f, f[1:] + f[:1]))
            pairs = edges + [(b, a) for a, b in edges] + [(a, b) for a in f for b in f]
            for o, i in pairs:  # edges first, then the quad diagonals
                    if inside[o] or not inside[i] or o in trim:
                        continue
                    k = 1.0
                    if not sleeve[o]:
                        k = min(k, (cuff - abs(rest[i, 0])) / (abs(rest[o, 0]) - abs(rest[i, 0]) + 1e-9))
                    if rest[o, 2] <= hem:
                        k = min(k, (rest[i, 2] - hem) / (rest[i, 2] - rest[o, 2] + 1e-9))
                    trim[o] = (i, float(min(1.0, max(0.0, k))))
        self.trim_o = np.array(list(trim))
        self.trim_i = np.array([trim[o][0] for o in trim])
        self.trim_k = np.array([trim[o][1] for o in trim], np.float32)[:, None]
        legs = (rest[:, 2] < 0.09) & (np.abs(rest[:, 0]) < 0.24)
        jeans = material("jeans", (0.012, 0.018, 0.033), rough=0.8, bump=0.5, bump_scale=700.0,
                         bump_dist=0.001)
        self.pants = Part("pants", [f for f in body_faces if all(legs[i] for i in f)], v, jeans, subsurf=1)
        belt = self.pants.obj.modifiers.new("off", "DISPLACE")
        belt.strength, belt.mid_level, belt.direction = 0.004, 0.0, "NORMAL"
        shirt = material("shirt", (0.012, 0.085, 0.11), rough=0.85, bump=0.6, bump_scale=900.0,
                         bump_dist=0.001)
        self.shirt = Part("shirt", shirt_faces, v, shirt, subsurf=2)
        offs = self.shirt.obj.modifiers.new("off", "DISPLACE")
        offs.strength, offs.mid_level, offs.direction = 0.008, 0.0, "NORMAL"

        ivory = material("tooth", (0.72, 0.66, 0.52), rough=0.18, sss=0.3, sss_scale=0.004, coat=0.6)
        tongue = material("tongue_c", (0.42, 0.06, 0.07), rough=0.3, sss=0.4, sss_scale=0.008, coat=0.5)
        lash = material("lash", (0.012, 0.007, 0.005), rough=0.7)
        lash.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = 0.42
        self.teeth = Part("teeth", quads(d["f_teeth"]), v, ivory, subsurf=1)
        self.tongue = Part("tongue", quads(d["f_tongue"]), v, tongue, subsurf=1)
        self.lashes = Part("lashes", quads(d["f_lashes"]), v, lash)
        self.parts = [self.body, self.shirt, self.pants, self.teeth, self.tongue, self.lashes]

        self._neckband(shirt, body_faces)

        self.head = link(bpy.data.objects.new("head_pivot", None))
        self.head.location = NECK
        self._eyes(d)
        self._hair(body_faces)
        self._brows()
        self._gum()

    def _neckband(self, mat, body_faces):
        v = self.base
        bvh = BVHTree.FromPolygons([Vector(p.tolist()) for p in v], body_faces)
        ring = []
        for i in range(96):
            a = math.tau * i / 96
            d = Vector((math.sin(a), -math.cos(a), 0))
            z = 0.53
            hit = None
            for _ in range(3):
                hit = bvh.ray_cast(Vector((0, -0.01, z)), d)[0]
                z = float(self.collar(np.array([[hit.x, hit.y, hit.z]]))[0])
            ring.append(Vector((hit.x, hit.y, z)) + d * 0.0065)
        for _ in range(4):
            ring = [(ring[i - 1] + ring[i] * 2 + ring[(i + 1) % 96]) / 4 for i in range(96)]
        verts, faces = [], []
        k = 12
        for i, c in enumerate(ring):
            tan = (ring[(i + 1) % 96] - ring[i - 1]).normalized()
            out = Vector((c.x, c.y + 0.01, 0)).normalized()
            up = tan.cross(out).normalized()
            out = up.cross(tan).normalized()
            for j in range(k):
                b = math.tau * j / k
                verts.append(c + out * math.cos(b) * 0.0055 + up * math.sin(b) * 0.009)
        for i in range(96):
            for j in range(k):
                a, b = i * k + j, i * k + (j + 1) % k
                c, d = ((i + 1) % 96) * k + j, ((i + 1) % 96) * k + (j + 1) % k
                faces.append((a, c, d, b))
        mesh_obj("neckband", verts, faces, mat)

    # ---------- set up ----------
    def _arms_down(self, d):
        for side, sign in (("l", 1), ("r", -1)):
            pivot = d["shoulder_" + side]
            x = self.base[:, 0] * sign
            w = smooth_np(0.13, 0.24, x) * (self.base[:, 2] < 0.56)
            ang = sign * math.radians(34) * w
            rel = self.base - pivot
            c, s = np.cos(ang), np.sin(ang)
            nx = rel[:, 0] * c + rel[:, 2] * s
            nz = -rel[:, 0] * s + rel[:, 2] * c
            self.base[:, 0] = np.where(w > 0, nx + pivot[0], self.base[:, 0])
            self.base[:, 2] = np.where(w > 0, nz + pivot[2], self.base[:, 2])

    def _skin_colors(self):
        v = self.base
        col = np.tile(np.array([0.43, 0.205, 0.118], np.float32), (len(v), 1))

        def blend(mask, rgb, amt=1.0):
            m = np.clip(mask * amt, 0, 1)[:, None]
            col[:] = col * (1 - m) + np.array(rgb, np.float32) * m

        rnd = np.random.default_rng(3)
        col *= (1 + rnd.normal(0, 0.025, len(v)))[:, None]
        for x in (-0.042, 0.042):  # blush
            dist = np.linalg.norm(v - np.array([x, -0.122, 0.665]), axis=1)
            blend(np.exp(-(dist / 0.022) ** 2), [0.50, 0.15, 0.10], 0.55)
        nose = np.linalg.norm(v - np.array([0, -0.152, 0.668]), axis=1)
        blend(np.exp(-(nose / 0.016) ** 2), [0.48, 0.16, 0.10], 0.4)
        blend(self.masks["ears"], [0.45, 0.14, 0.09], 0.6)
        blend(self.masks["eyelids"], [0.30, 0.12, 0.08], 0.5)
        blend(self.masks["lips"], [0.34, 0.085, 0.085], 0.95)
        blend(self.masks["inside_mouth"], [0.16, 0.02, 0.025], 1.0)
        scalp = smooth_np(-0.002, 0.006, v[:, 2] - hairline(v)) * (np.linalg.norm(v - HEAD_C, axis=1) < 0.17)
        blend(scalp * (1 - self.masks["ears"]), [0.022, 0.012, 0.008], 0.92)
        return np.clip(col, 0, 1)

    def _eyes(self, d):
        self.eyes = []
        eye = material("eyeball", (0.6, 0.55, 0.52), rough=0.06, coat=1.0, sss=0.1, sss_scale=0.003,
                       vcol=True)
        for key in ("f_eye_l", "f_eye_r"):
            ids = sorted({i for f in quads(d[key]) for i in f})
            c = Vector(self.base[ids].mean(axis=0).tolist())
            base, faces = ico(6)
            ang = np.degrees(np.arccos(np.clip(-base[:, 1], -1, 1)))
            col = np.tile(np.array([0.62, 0.57, 0.54], np.float32), (len(base), 1))
            col[ang < 27] = (0.035, 0.012, 0.004)
            col[ang < 23] = (0.13, 0.045, 0.012)
            streak = (np.sin(np.arctan2(base[:, 2], base[:, 0]) * 38) > 0.3) & (ang < 22) & (ang > 12)
            col[streak] = (0.20, 0.08, 0.02)
            col[ang < 11.5] = (0.002, 0.001, 0.001)
            o = mesh_obj(key, base * 0.0142, faces, eye)
            set_colors(o, col)
            o.parent = self.head
            o.location = c - NECK
            self.eyes.append(o)

    def _strands(self, name, pts, radius, mat):
        """pts: (n_strands, n_points, 3) array."""
        n, k = pts.shape[:2]
        cv = bpy.data.hair_curves.new(name)
        cv.add_curves([k] * n)
        cv.attributes["position"].data.foreach_set("vector", pts.astype(np.float32).ravel())
        rad = cv.attributes.get("radius") or cv.attributes.new("radius", "FLOAT", "POINT")
        taper = np.tile(np.linspace(1.0, 0.25, k) * radius, n).astype(np.float32)
        rad.data.foreach_set("value", taper)
        cv.materials.append(mat)
        o = link(bpy.data.objects.new(name, cv))
        o.parent = self.head
        o.location = -NECK
        return o

    def _hair_material(self):
        m = bpy.data.materials.new("hair")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        h = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
        h.parametrization = "COLOR"
        h.inputs["Color"].default_value = (0.009, 0.005, 0.003, 1)
        h.inputs["Roughness"].default_value = 0.3
        nt.links.new(h.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
        return m

    def _hair(self, body_faces):
        v = self.base
        tris = []
        for f in body_faces:
            for k in range(1, len(f) - 1):
                tris.append((f[0], f[k], f[k + 1]))
        tris = np.array(tris)
        cen = v[tris].mean(axis=1)
        tris = tris[cen[:, 2] > 0.63]
        a, b, c = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
        cr = np.cross(b - a, c - a)
        areas = np.linalg.norm(cr, axis=1)
        nrm = cr / (areas[:, None] + 1e-12)
        rnd = np.random.default_rng(11)
        pick = rnd.choice(len(tris), 220000, p=areas / areas.sum())
        r1, r2 = np.sqrt(rnd.random(len(pick))), rnd.random(len(pick))
        p = a[pick] * (1 - r1)[:, None] + b[pick] * (r1 * (1 - r2))[:, None] + c[pick] * (r1 * r2)[:, None]
        n = nrm[pick]
        head_c = HEAD_C
        n = np.where((np.sum(n * (p - head_c), axis=1) < 0)[:, None], -n, n)
        line = hairline(p) + rnd.normal(0, 0.0022, len(p))
        keep = (p[:, 2] > line) & (np.linalg.norm(p - head_c, axis=1) < 0.17)
        ears = self.masks["ears"][tris[pick, 0]] > 0.3
        keep &= ~ears
        p, n = p[keep][:60000], n[keep][:60000]
        m = len(p)
        top = smooth_np(0.745, 0.79, p[:, 2])
        # flow: swept forward and to one side on top, downward at the sides and back
        flow_top = np.tile(np.array([0.75, -0.65, 0.0]), (m, 1))
        flow_side = np.tile(np.array([0.0, 0.18, -1.0]), (m, 1))
        flow = flow_side * (1 - top[:, None]) + flow_top * top[:, None]
        flow += rnd.normal(0, 0.16, (m, 3))
        flow -= n * np.sum(flow * n, axis=1)[:, None]
        flow /= np.linalg.norm(flow, axis=1)[:, None] + 1e-9
        length = (0.011 + 0.027 * top) * rnd.uniform(0.75, 1.2, m)
        lift = (0.12 + 0.24 * top) * rnd.uniform(0.6, 1.3, m)
        k = 6
        s = np.linspace(0, 1, k)[None, :, None]
        pts = (p[:, None, :] + flow[:, None, :] * s * length[:, None, None]
               + n[:, None, :] * (np.sin(s * 2.0) * length[:, None, None] * lift[:, None, None]))
        pts += rnd.normal(0, 0.0007, (m, k, 3)) * s
        self.hair = self._strands("hair", pts, 0.00018, self._hair_material())

    def _brows(self):
        ids = self.body.index
        verts = self.base[ids]
        bvh = BVHTree.FromPolygons([Vector(p.tolist()) for p in verts], self.body.faces)
        rnd = random.Random(5)
        pts, near = [], []
        for side in (-1, 1):
            for _ in range(700):
                u = rnd.random()
                x = side * (0.0095 + 0.043 * u + rnd.gauss(0, 0.001))
                z = 0.7185 + 0.0062 * math.sin(math.pi * min(1, u * 0.85)) + rnd.gauss(0, 0.0019) * (1.2 - u * 0.6)
                hit = bvh.ray_cast(Vector((x, -0.5, z)), Vector((0, 1, 0)))[0]
                if hit is None:
                    continue
                d = Vector((side * (0.35 + u), -0.12, 0.75 - 1.1 * u)).normalized()
                ln = 0.0075 * rnd.uniform(0.6, 1.2)
                pts.append([tuple(hit + d * (ln * s) + Vector((0, -0.0006 - 0.0006 * s, 0))) for s in (0, 0.33, 0.66, 1)])
                near.append(int(ids[np.argmin(np.sum((verts - np.array(hit)) ** 2, axis=1))]))
        self.brow_pts = np.array(pts, np.float32)
        self.brow_near = np.array(near)
        self.brows = self._strands("brows", self.brow_pts, 0.00012, self._hair_material())

    def _gum(self):
        mat = gum_material(0.012)
        self.gum = lumpy("mouth_gum", 0.0085, mat, sub=4, amp=0.3, seed=4, crease=0.1, stretch=(1.2, 0.8, 0.6))
        self.gum.parent = self.head
        self.gum.location = Vector((0.004, -0.128, 0.628)) - NECK
        # bubble: thin pink film, clearer in the middle than at the rim
        m = bpy.data.materials.new("bubble")
        m.use_nodes = True
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (0.92, 0.17, 0.42, 1)
        b.inputs["Roughness"].default_value = 0.09
        b.inputs["Coat Weight"].default_value = 1.0
        b.inputs["Subsurface Weight"].default_value = 0.0
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        tr.inputs["Color"].default_value = (1.0, 0.52, 0.68, 1)
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.35
        rng = nt.nodes.new("ShaderNodeMapRange")
        rng.inputs["To Min"].default_value = 0.42
        rng.inputs["To Max"].default_value = 0.96
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(lw.outputs["Facing"], rng.inputs["Value"])
        nt.links.new(rng.outputs[0], mix.inputs["Fac"])
        nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(b.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
        base, faces = ico(5)
        self.bubble_base = base
        self.bubble = mesh_obj("bubble", base, faces, m)
        self.bubble.parent = self.head
        self.shreds = []
        rnd = random.Random(9)
        for i in range(34):
            o = lumpy("shred%d" % i, rnd.uniform(0.004, 0.011), mat, sub=2, amp=0.8, freq=2.3, seed=100 + i,
                      stretch=(1.4, 0.35, 0.9))
            o.parent = self.head
            u, w = rnd.uniform(-1, 1), rnd.uniform(0, math.tau)
            d = Vector((math.sqrt(1 - u * u) * math.cos(w), -abs(math.sqrt(1 - u * u) * math.sin(w)) * 0.6, u))
            self.shreds.append((o, d, rnd.uniform(0.6, 1.4), rnd.uniform(-9, 9), rnd.uniform(-9, 9)))
        self.set_bubble(0.0)
        self.set_shreds(-1.0, 0.0)

    # ---------- per frame ----------
    def set_bubble(self, radius, wobble=0.0, t=0.0):
        self.bubble.hide_render = radius <= 0.0015
        if radius <= 0.0015:
            return
        b = self.bubble_base
        wob = 1 + wobble * np.sin(b[:, 0] * 4 + t * 17) * np.sin(b[:, 2] * 3 - t * 13)
        co = b * (radius * wob)[:, None]
        co[:, 2] *= 0.95
        back = smooth_np(0.4, 1.0, b[:, 1])  # pinch toward the lips
        co[:, 0] *= 1 - 0.55 * back
        co[:, 2] *= 1 - 0.55 * back
        set_coords(self.bubble, co)
        self.bubble.location = Vector((0, -0.146 - radius * 0.9, 0.628 - radius * 0.08)) - NECK

    def set_shreds(self, age, radius, suck=0.0):
        """age: seconds since the pop (< 0 hides). suck: 0..1 pulled back into the mouth."""
        center = Vector((0, -0.146 - radius * 0.9, 0.625)) - NECK
        mouth = Vector((0, -0.125, 0.625)) - NECK
        for o, d, speed, sx, sz in self.shreds:
            o.hide_render = age < 0 or suck > 0.97
            if o.hide_render:
                continue
            a = min(age, 0.5)
            p = center + d * (radius * 0.8 + speed * 0.16 * (1 - math.exp(-a * 6))) + Vector((0, 0, -0.11 * a * a))
            o.location = p.lerp(mouth, suck)
            o.rotation_euler = (sx * a, 0.3, sz * a)
            o.scale = (1 - suck * 0.9,) * 3

    def pose(self, p):
        """p: dict of morph weights plus jaw, gulp, pitch, yaw, roll, gaze_x, gaze_z, breathe."""
        v = self.base.copy()
        for k in MORPHS:
            w = p.get(k, 0.0)
            if w:
                v += self.morph[k] * w
        jaw = p.get("jaw", 0.0)
        if jaw:
            v[:, 0] += self.jaw_w * jaw
        g = p.get("gulp", -1.0)
        if 0 <= g <= 1:  # a swallow travelling down the throat
            z = 0.588 - 0.085 * g
            d2 = v[:, 0] ** 2 + (v[:, 2] - z) ** 2 * 3.0
            front = smooth_np(-0.02, -0.06, -(-v[:, 1])) if False else (v[:, 1] < -0.03)
            bulge = np.exp(-d2 / 0.00045) * front * math.sin(math.pi * min(1, g * 0.9 + 0.05))
            v[:, 1] -= 0.0135 * bulge
        br = p.get("breathe", 0.0)
        chest = np.exp(-((v[:, 2] - 0.40) / 0.09) ** 2)
        v[:, 1] -= chest * br * 0.004
        v[self.teeth.index, 1] -= 0.0035  # keep the teeth visible behind the lips
        rot = Matrix.Rotation(p.get("yaw", 0), 3, "Z") @ Matrix.Rotation(p.get("pitch", 0), 3, "X") \
            @ Matrix.Rotation(p.get("roll", 0), 3, "Y")
        R = np.array(rot, np.float32)
        neck = np.array(NECK, np.float32)
        turned = (v - neck) @ R.T + neck
        v = v + (turned - v) * self.head_w[:, None]
        trimmed = v.copy()
        a, b = v[self.trim_i], v[self.trim_o]
        trimmed[self.trim_o] = a + (b - a) * self.trim_k
        for part in self.parts:
            co = v[part.index]
            if part is self.shirt:
                rest = self.base[part.index]
                co = trimmed[part.index]
                co[:, 2] = np.minimum(co[:, 2], self.collar(rest))
            set_coords(part.obj, co)
        self.head.rotation_euler = rot.to_euler()
        gx, gz = p.get("gaze_x", 0.0), p.get("gaze_z", 0.0)
        for eye in self.eyes:
            eye.rotation_euler = (-gz, 0, gx)
        delta = (self.morph["browup"][self.brow_near] * p.get("browup", 0.0)
                 + self.morph["wide"][self.brow_near] * p.get("wide", 0.0))
        pts = self.brow_pts + delta[:, None, :]
        self.brows.data.attributes["position"].data.foreach_set("vector", pts.astype(np.float32).ravel())
        self.brows.data.update_tag()


def studio():
    """Evening room: dark gradient, warm bokeh lamps, three-point light."""
    world((0.010, 0.017, 0.028), 1.0)
    rnd = random.Random(21)
    colors = [(1.0, 0.55, 0.2), (1.0, 0.72, 0.4), (0.3, 0.6, 1.0), (1.0, 0.35, 0.45)]
    mats = [emission("bokeh%d" % i, c, 7.0) for i, c in enumerate(colors)]
    base, faces = ico(2)
    for i in range(46):
        s = rnd.uniform(0.012, 0.03)
        o = mesh_obj("bk%d" % i, base * s, faces, mats[rnd.choice([0, 0, 1, 1, 2, 3])])
        o.location = (rnd.uniform(-1.3, 1.3), rnd.uniform(2.2, 4.0), rnd.uniform(0.0, 1.7))
    wall = material("room", (0.018, 0.028, 0.04), rough=0.9)
    mesh_obj("backwall", [(-5, 4.5, -2), (5, 4.5, -2), (5, 4.5, 4), (-5, 4.5, 4)], [(0, 1, 2, 3)], wall)
    area("key", (-0.75, -0.85, 1.15), (0, 0, 0.65), 11, (1.0, 0.87, 0.76), 0.55)
    area("fill", (0.9, -0.8, 0.7), (0, 0, 0.62), 3.2, (0.62, 0.74, 1.0), 0.9)
    area("rim_r", (0.62, 0.45, 1.05), (0, 0, 0.68), 14, (0.45, 0.66, 1.0), 0.25)
    area("rim_l", (-0.65, 0.42, 0.85), (0, 0, 0.64), 9, (1.0, 0.55, 0.3), 0.25)
    area("wallwash", (0.0, 3.0, 2.6), (0, 4.5, 0.8), 22, (0.35, 0.55, 0.8), 1.5)
