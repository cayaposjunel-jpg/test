"""Timing check: render the middle frame of one segment at final settings.

python3 smoke.py <index> <out_dir> <scale> <samples>
"""
import json
import os
import sys
import time

import bpy

from render import setup
from timeline import FPS, SEGMENTS, make_scene

name = list(SEGMENTS)[int(sys.argv[1])]
out, scale, samples = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
os.makedirs(out, exist_ok=True)
seg = SEGMENTS[name]
t0 = time.time()
scene = make_scene(name)
setup(samples, scale)
build = time.time() - t0
times = []
for k, f in enumerate((seg["length"] // 2, seg["length"] // 2 + 1)):
    t1 = time.time()
    scene.update(f / FPS)
    bpy.context.scene.render.filepath = os.path.abspath(os.path.join(out, "%s_%d.jpg" % (name, k)))
    bpy.ops.render.render(write_still=True)
    times.append(round(time.time() - t1, 1))
os.remove(os.path.join(out, "%s_1.jpg" % name))
json.dump({"segment": name, "frames": seg["length"], "build": round(build, 1), "seconds": times},
          open(os.path.join(out, "%s.json" % name), "w"))
print(name, times)
