"""Join rendered frames: transitions, glow, vignette, grain, sound.

python3 assemble.py <frames_dir> <sound.wav> <out.mp4>
"""
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageFilter

from timeline import FPS, OVERLAP, SEGMENTS, TOTAL

W, H = 1080, 1920
FLASH_INTO = "return"  # this cut goes through white light


def smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def load(frames, seg, f):
    im = Image.open(os.path.join(frames, seg, "%05d.jpg" % f)).convert("RGB")
    return im if im.size == (W, H) else im.resize((W, H), Image.LANCZOS)


def zoom(im, k):
    if k <= 1.001:
        return im
    w, h = W / k, H / k
    return im.resize((W, H), Image.BILINEAR, box=((W - w) / 2, (H - h) / 2, (W + w) / 2, (H + h) / 2))


def rush(im, scale, amount):
    """Zoom with radial motion blur."""
    steps = 6 if amount > 0.02 else 1
    acc = np.zeros((H, W, 3), np.float32)
    for i in range(steps):
        acc += np.asarray(zoom(im, scale * (1 + amount * i / max(1, steps - 1))), np.float32)
    return acc / steps


yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
r2 = ((xx - W / 2) / (W * 0.82)) ** 2 + ((yy - H / 2) / (H * 0.66)) ** 2
VIGNETTE = (1 - 0.30 * np.clip(r2, 0, 1) ** 1.2).astype(np.float32)[..., None]
rng = np.random.default_rng(1)
GRAIN = [(rng.standard_normal((H // 2, W // 2)).astype(np.float32) * 1.6).repeat(2, 0).repeat(2, 1)[..., None]
         for _ in range(8)]


def finish(a, f):
    """a: float32 HxWx3 0..255."""
    small = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BILINEAR)
    bright = np.clip((np.asarray(small, np.float32) - 190) * 1.9, 0, 255).astype(np.uint8)
    glow = Image.fromarray(bright).filter(ImageFilter.GaussianBlur(9)).resize((W, H), Image.BILINEAR)
    g = np.asarray(glow, np.float32)
    a = 255 - (255 - a) * (1 - g / 255 * 0.45)  # screen blend
    a = a * VIGNETTE + GRAIN[f % 8]
    a *= smooth((f + 1) / 12) * smooth((TOTAL - f) / 20)
    return np.clip(a, 0, 255).astype(np.uint8)


def frame(frames, f, names):
    cur = next(n for n in names if SEGMENTS[n]["start"] <= f < SEGMENTS[n]["start"] + SEGMENTS[n]["length"])
    i = names.index(cur)
    s = SEGMENTS[cur]
    end = s["start"] + s["length"]
    pair = None
    if i > 0 and f < s["start"] + OVERLAP:
        pair = (names[i - 1], cur, s["start"])
    elif i < len(names) - 1 and f >= end - OVERLAP:
        pair = (cur, names[i + 1], end)
    if not pair:
        return np.asarray(load(frames, cur, f), np.float32)
    a_name, b_name, cut = pair
    u = (f - (cut - OVERLAP) + 0.5) / (2 * OVERLAP)
    k = smooth(u)
    bell = math.sin(math.pi * u)
    a = rush(load(frames, a_name, f), 1 + 0.28 * k, 0.16 * bell)
    b = rush(load(frames, b_name, f), 1.16 - 0.16 * k, 0.12 * bell)
    mix = a * (1 - k) + b * k
    if b_name == FLASH_INTO:
        white = bell ** 2.2
        mix = mix * (1 - white) + 255 * white
    return mix


def main():
    frames, sound, out = sys.argv[1], sys.argv[2], sys.argv[3]
    names = list(SEGMENTS)
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H),
         "-r", str(FPS), "-i", "-", "-i", sound, "-map", "0:v", "-map", "1:a",
         "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-maxrate", "9M", "-bufsize", "18M",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", out],
        stdin=subprocess.PIPE)
    for f in range(TOTAL):
        enc.stdin.write(finish(frame(frames, f, names), f).tobytes())
        if f % 120 == 0:
            print("assembled", f, "/", TOTAL, flush=True)
    enc.stdin.close()
    if enc.wait():
        sys.exit("ffmpeg failed")


if __name__ == "__main__":
    main()
