"""Turn the CC0 MakeHuman base mesh (from the mpfb2 repo) into one small npz.

Run once:  python3 build_character_data.py <mpfb data dir> <out.npz>
Coordinates come out Blender style (z up, face toward -y), in metres.
"""
import gzip
import sys

import numpy as np
from PIL import Image

data, out = sys.argv[1], sys.argv[2]

verts, uvs, groups, cur = [], [], {}, None
vert_uv = {}
for line in open(data + "/3dobjs/base.obj"):
    if line.startswith("v "):
        verts.append([float(x) for x in line.split()[1:4]])
    elif line.startswith("vt "):
        uvs.append([float(x) for x in line.split()[1:3]])
    elif line.startswith("g "):
        cur = line.split()[1]
    elif line.startswith("f "):
        face = []
        for tok in line.split()[1:]:
            parts = tok.split("/")
            v = int(parts[0]) - 1
            face.append(v)
            if len(parts) > 1 and parts[1]:
                vert_uv.setdefault(v, int(parts[1]) - 1)
        groups.setdefault(cur, []).append(face)
verts = np.array(verts)


def target(path):
    delta = np.zeros_like(verts)
    for line in gzip.open(data + "/targets/" + path + ".target.gz", "rt"):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        delta[int(p[0])] = [float(x) for x in p[1:4]]
    return delta


base = verts + target("macrodetails/asian-male-young")
base += target("macrodetails/universal-male-young-averagemuscle-averageweight")

exp = "expression/units/asian/"
morphs = {
    "open": [exp + "mouth-open"],
    "purse": [exp + "mouth-pursing"],
    "protrude": [exp + "mouth-protusion"],
    "press": [exp + "mouth-compression"],
    "smile": [exp + "mouth-corner-puller"],
    "wide": [exp + "eye-left-opened-up", exp + "eye-right-opened-up"],
    "blink": [exp + "eye-left-closure", exp + "eye-right-closure"],
    "browup": [exp + "eyebrows-left-up", exp + "eyebrows-right-up",
               exp + "eyebrows-left-inner-up", exp + "eyebrows-right-inner-up"],
    "cheek": ["cheek/l-cheek-volume-incr", "cheek/r-cheek-volume-incr"],
}


def convert(a):
    return np.stack([a[:, 0], -a[:, 2], a[:, 1]], axis=1) * 0.1


save = {"verts": convert(base).astype(np.float32)}
for name, files in morphs.items():
    save["m_" + name] = convert(sum(target(f) for f in files)).astype(np.float32)

for mask in ["lips", "face", "eyelids", "ears", "inside-mouth"]:
    im = np.asarray(Image.open(data + "/textures/mpfb_%s.jpg" % mask).convert("L"), np.float32) / 255
    h, w = im.shape
    values = np.zeros(len(verts), np.float32)
    for v, t in vert_uv.items():
        u, vv = uvs[t]
        values[v] = im[min(h - 1, int((1 - vv) * h)), min(w - 1, int(u * w))]
    save["k_" + mask.replace("-", "_")] = values


def flat(faces):
    return np.array([f if len(f) == 4 else f + [-1] for f in faces], np.int32)


parts = {
    "body": ["body"],
    "teeth": ["helper-upper-teeth", "helper-lower-teeth"],
    "tongue": ["helper-tongue"],
    "lashes": ["helper-l-eyelashes-1", "helper-l-eyelashes-2",
               "helper-r-eyelashes-1", "helper-r-eyelashes-2"],
    "eye_l": ["helper-l-eye"],
    "eye_r": ["helper-r-eye"],
}
for name, names in parts.items():
    save["f_" + name] = flat([f for n in names for f in groups[n]])


def center(group):
    ids = sorted({v for f in groups[group] for v in f})
    return convert(base[ids]).mean(axis=0)


for side in "lr":
    save["shoulder_" + side] = center("joint-%s-shoulder" % side).astype(np.float32)

np.savez_compressed(out, **save)
v = save["verts"][sorted({i for f in groups["body"] for i in f})]
print("body bounds", v.min(0).round(3), v.max(0).round(3))
for side in ("l", "r"):
    pts = save["verts"][sorted({i for f in groups["helper-%s-eye" % side] for i in f})]
    print("eye", side, pts.mean(0).round(4), "size", (pts.max(0) - pts.min(0)).round(4))
lips = save["verts"][save["k_lips"] > 0.5]
print("lips", len(lips), lips.mean(0).round(4), lips.min(0).round(4), lips.max(0).round(4))
print("shoulders", save["shoulder_l"].round(3), save["shoulder_r"].round(3))
