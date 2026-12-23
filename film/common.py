"""Shared Blender helpers. Everything animates as a pure function of time."""
import math
import random

import bmesh
import bpy
import numpy as np
from mathutils import Vector, noise

TAU = math.tau


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def clamp01(x):
    return min(1.0, max(0.0, x))


def smooth(a, b, x):
    """Smoothstep from 0 (x <= a) to 1 (x >= b)."""
    t = clamp01((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def vlerp(a, b, t):
    return Vector(a).lerp(Vector(b), t)


def keys(t, pts):
    """Smooth keyframe interpolation: pts = [(time, value), ...]."""
    if t <= pts[0][0]:
        return pts[0][1]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if t <= t1:
            return lerp(v0, v1, smooth(t0, t1, t))
    return pts[-1][1]


def mesh_obj(name, verts, faces, mat=None, smooth_shade=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [list(f) for f in faces])
    if smooth_shade:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    if mat:
        me.materials.append(mat)
    me.update()
    return link(bpy.data.objects.new(name, me))


def set_coords(obj, arr):
    obj.data.vertices.foreach_set("co", np.asarray(arr, np.float32).ravel())
    obj.data.update()


def set_colors(obj, rgb, name="col"):
    """Per-vertex linear colour."""
    attr = obj.data.attributes.get(name) or obj.data.attributes.new(name, "FLOAT_COLOR", "POINT")
    rgba = np.ones((len(obj.data.vertices), 4), np.float32)
    rgba[:, :3] = rgb
    attr.data.foreach_set("color", rgba.ravel())


def material(name, color, rough=0.4, sss=0.0, sss_scale=0.3, coat=0.0, trans=0.0,
             ior=1.45, bump=0.0, bump_scale=8.0, bump_dist=0.1, color2=None,
             vary_scale=1.5, emit=None, emit_strength=0.0, vcol=False,
             sss_radius=(1.0, 0.35, 0.2), object_space=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]

    def setv(k, v):
        if k in b.inputs:
            b.inputs[k].default_value = v

    setv("Base Color", (*color, 1))
    setv("Roughness", rough)
    setv("IOR", ior)
    setv("Subsurface Weight", sss)
    setv("Subsurface Scale", sss_scale)
    setv("Subsurface Radius", sss_radius)
    setv("Coat Weight", coat)
    setv("Coat Roughness", 0.07)
    setv("Transmission Weight", trans)
    if emit:
        setv("Emission Color", (*emit, 1))
        setv("Emission Strength", emit_strength)
    if object_space:
        coords = nt.nodes.new("ShaderNodeTexCoord").outputs["Object"]
    else:
        coords = nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"]

    def noise_node(scale, detail):
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        nt.links.new(coords, n.inputs["Vector"])
        return n.outputs["Fac"]

    if color2:
        r = nt.nodes.new("ShaderNodeValToRGB")
        r.color_ramp.elements[0].position = 0.38
        r.color_ramp.elements[0].color = (*color, 1)
        r.color_ramp.elements[1].position = 0.66
        r.color_ramp.elements[1].color = (*color2, 1)
        nt.links.new(noise_node(vary_scale, 5), r.inputs["Fac"])
        nt.links.new(r.outputs["Color"], b.inputs["Base Color"])
    if vcol:
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_name = "col"
        nt.links.new(a.outputs["Color"], b.inputs["Base Color"])
    if bump:
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump
        bp.inputs["Distance"].default_value = bump_dist
        nt.links.new(noise_node(bump_scale, 3), bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def emission(name, color, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (*color, 1)
    e.inputs["Strength"].default_value = strength
    nt.links.new(e.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


_ico = {}


def ico(sub):
    if sub not in _ico:
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0)
        bm.verts.ensure_lookup_table()
        v = np.array([p.co[:] for p in bm.verts], np.float32)
        f = [[p.index for p in face.verts] for face in bm.faces]
        bm.free()
        _ico[sub] = (v, f)
    return _ico[sub]


def fbm(p, octaves=4):
    return noise.fractal(Vector(p), 1.0, 2.0, octaves)


def lumpy_coords(sub, amp, freq, offset=(0, 0, 0), crease=0.0):
    """A unit sphere pushed around by noise; good for gum, food, cells."""
    base, faces = ico(sub)
    off = Vector(offset)
    out = np.empty_like(base)
    for i, p in enumerate(base):
        q = Vector(p.tolist())
        lump = noise.fractal(q * freq + off, 1.0, 2.0, 3)
        r = 1.0 + amp * lump
        if crease:
            fold = noise.noise(Vector((q.x * 1.6 + lump, q.y * 1.6, q.z * 3.4)) + off)
            r -= crease * (1 - min(1.0, abs(fold) * 3.5)) ** 2
        out[i] = p * r
    return out, faces


def lumpy(name, size, mat, sub=3, amp=0.4, freq=1.7, seed=0, crease=0.0, stretch=(1, 1, 1)):
    rnd = random.Random(seed)
    v, f = lumpy_coords(sub, amp, freq, (rnd.random() * 20, rnd.random() * 20, rnd.random() * 20), crease)
    return mesh_obj(name, v * size * np.array(stretch, np.float32), f, mat)


def gum_material(scale=1.0):
    """Chewed pink bubble gum. `scale` = object size in scene units."""
    return material("gum", (0.93, 0.12, 0.37), rough=0.2, sss=0.5, sss_scale=0.28 * scale, coat=0.8,
                    bump=0.25, bump_scale=6.0 / scale, bump_dist=0.08 * scale,
                    color2=(1.0, 0.26, 0.50), vary_scale=1.3 / scale, object_space=True)


def grid_faces(nu, nv, wrap=True):
    faces = []
    for j in range(nv):
        for i in range(nu if wrap else nu - 1):
            a = j * nu + i
            b = j * nu + (i + 1) % nu
            faces.append((a, b, b + nu, a + nu))
    return faces


def area(name, loc, target, energy, color, size, glossy=True):
    l = bpy.data.lights.new(name, "AREA")
    l.energy, l.color, l.size = energy, color, size
    o = link(bpy.data.objects.new(name, l))
    o.visible_camera = False
    o.visible_glossy = glossy
    o.visible_transmission = False
    aim(o, loc, target)
    return o


def point(name, loc, energy, color, size=0.3):
    l = bpy.data.lights.new(name, "POINT")
    l.energy, l.color, l.shadow_soft_size = energy, color, size
    o = link(bpy.data.objects.new(name, l))
    o.visible_camera = False
    o.visible_transmission = False
    o.location = loc
    return o


def aim(obj, loc, target, roll=0.0):
    obj.location = Vector(loc)
    q = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y")
    e = q.to_euler()
    if roll:
        from mathutils import Matrix
        e = (q.to_matrix() @ Matrix.Rotation(roll, 3, "Z")).to_euler()
    obj.rotation_euler = e


def camera(lens, fstop=None):
    cam = bpy.data.cameras.new("cam")
    cam.lens = lens
    cam.clip_start = 0.01
    if fstop:
        cam.dof.use_dof = True
        cam.dof.aperture_fstop = fstop
    o = link(bpy.data.objects.new("cam", cam))
    bpy.context.scene.camera = o
    return o


def look(cam, loc, target, roll=0.0, focus=None):
    aim(cam, loc, target, roll)
    if cam.data.dof.use_dof:
        cam.data.dof.focus_distance = focus if focus is not None else (Vector(target) - Vector(loc)).length


def world(color, strength=1.0):
    w = bpy.data.worlds.new("w")
    bpy.context.scene.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*color, 1)
    bg.inputs["Strength"].default_value = strength
    return bg


def make_gum(size, sub=6):
    """The same chewed wad in every scene."""
    return lumpy("gumwad", size, gum_material(size), sub=sub, amp=0.34, freq=1.25, seed=3,
                 crease=0.11, stretch=(1.12, 0.92, 0.82))


def tube_along(name, pts, radius, mat, sides=12, closed=False):
    """A tube through a list of points; radius may be a number or a function of 0..1."""
    pts = [Vector(p) for p in pts]
    n = len(pts)
    verts, faces = [], []
    ref = Vector((0.31, 0.17, 0.94)).normalized()
    for i, c in enumerate(pts):
        a = pts[(i - 1) % n] if closed else pts[max(0, i - 1)]
        b = pts[(i + 1) % n] if closed else pts[min(n - 1, i + 1)]
        tan = (b - a).normalized()
        u = tan.cross(ref).normalized()
        w = tan.cross(u)
        r = radius(i / max(1, n - 1)) if callable(radius) else radius
        for j in range(sides):
            ang = TAU * j / sides
            verts.append(c + (u * math.cos(ang) + w * math.sin(ang)) * r)
    for i in range(n if closed else n - 1):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            c2, d = ((i + 1) % n) * sides + j, ((i + 1) % n) * sides + (j + 1) % sides
            faces.append((a, c2, d, b))
    return mesh_obj(name, verts, faces, mat)


def glass(name, color=(1, 1, 1), ior=1.33, rough=0.03):
    return material(name, color, rough=rough, trans=1.0, ior=ior)
