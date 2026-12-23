"""Render frames of one segment.

python3 render.py <segment> <out_dir> <part> <parts> [scale%] [samples]

Renders every `parts`-th frame starting at `part`, so parallel jobs share the load.
"""
import json
import os
import sys
import time

import bpy

from timeline import FPS, SEGMENTS, frames_of, make_scene


def setup(samples, scale):
    s = bpy.context.scene
    r = s.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y, r.resolution_percentage = 1080, 1920, scale
    r.image_settings.file_format = "PNG" if scale < 100 else "JPEG"
    if scale >= 100:
        r.image_settings.quality = 94
    r.use_persistent_data = True
    c = s.cycles
    c.device = "CPU"
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.04
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.max_bounces = 6
    c.diffuse_bounces = 2
    c.glossy_bounces = 3
    c.transmission_bounces = 5
    c.transparent_max_bounces = 8
    c.sample_clamp_indirect = 6.0
    c.caustics_reflective = False
    c.caustics_refractive = False
    s.view_settings.view_transform = "AgX"
    try:
        s.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        pass


def main():
    name, out, part, parts = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    scale = int(sys.argv[5]) if len(sys.argv) > 5 else 100
    samples = int(sys.argv[6]) if len(sys.argv) > 6 else 20
    seg = SEGMENTS[name]
    frames = frames_of(name)[part::parts]
    os.makedirs(os.path.join(out, name), exist_ok=True)
    scene = make_scene(name)
    setup(samples, scale)
    times = []
    for f in frames:
        t0 = time.time()
        scene.update((f - seg["start"]) / FPS)
        bpy.context.scene.render.filepath = os.path.abspath(os.path.join(out, name, "%05d.jpg" % f))
        bpy.ops.render.render(write_still=True)
        times.append(time.time() - t0)
        print("frame", f, "%.1fs" % times[-1], flush=True)
    with open(os.path.join(out, name, "times_%d.json" % part), "w") as fh:
        json.dump({"frames": len(times), "seconds": sum(times)}, fh)


if __name__ == "__main__":
    main()
