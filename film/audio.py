"""Synthesize the whole 60 s sound track (no samples, no downloads).

python3 audio.py out.wav
"""
import sys
import wave

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR = 48000
DUR = 60.0
N = int(SR * DUR)
rng = np.random.default_rng(12)
dry = np.zeros((N, 2))
wet = np.zeros((N, 2))  # send to reverb


def tt(d):
    return np.arange(int(d * SR)) / SR


def noise(d):
    return rng.standard_normal(int(d * SR))


def filt(x, lo=None, hi=None, order=2):
    if lo and hi:
        sos = butter(order, [lo, hi], "bandpass", fs=SR, output="sos")
    elif lo:
        sos = butter(order, lo, "highpass", fs=SR, output="sos")
    else:
        sos = butter(order, hi, "lowpass", fs=SR, output="sos")
    return sosfilt(sos, x)


def env(d, attack=0.01, release=0.1):
    t = tt(d)
    return np.minimum(1, t / max(attack, 1e-4)) * np.minimum(1, (d - t) / max(release, 1e-4)).clip(0)


def add(x, at, gain=1.0, pan=0.0, verb=0.15):
    i = int(at * SR)
    if i < 0:
        x, i = x[-i:], 0
    n = min(len(x), N - i)
    if n <= 0:
        return
    st = np.stack([x[:n] * np.sqrt((1 - pan) / 2), x[:n] * np.sqrt((1 + pan) / 2)], axis=1) * gain * 1.414
    dry[i:i + n] += st
    wet[i:i + n] += st * verb


def glide(f0, f1, d):
    f = np.geomspace(f0, f1, int(d * SR))
    return np.sin(2 * np.pi * np.cumsum(f) / SR)


def bubble(f, d=0.07):
    t = tt(d)
    return np.sin(2 * np.pi * (f * t + f * 2.6 * t * t)) * np.exp(-t * 38) * np.minimum(1, t * 900)


def squelch(d=0.16, lo=300, hi=2600):
    t = tt(d)
    x = filt(noise(d), lo, hi)
    grain = filt(np.abs(noise(d)), hi=55)
    x *= np.clip(grain * 3 - 1.2, 0, None) + 0.25
    return x * np.exp(-t * 17) * np.minimum(1, t * 120)


def whoosh(d, peak=0.75, lo=200, hi=3500):
    t = tt(d)
    x = noise(d)
    bands = [filt(x, lo, lo * 3), filt(x, lo * 3, lo * 8), filt(x, lo * 8, min(hi * 3, 14000))]
    u = t / d
    mix = bands[0] * (1 - u) + bands[1] * np.sin(np.pi * u) * 1.2 + bands[2] * u * 0.7
    shape = np.where(u < peak, (u / peak) ** 2.5, np.clip((1 - u) / (1 - peak), 0, 1) ** 1.6)
    return mix * shape


def impact(d=1.4, f=62):
    t = tt(d)
    boom = glide(f * 1.9, f * 0.55, d) * np.exp(-t * 3.4)
    hit = filt(noise(d), hi=900) * np.exp(-t * 22) * 0.6
    return (boom + hit) * np.minimum(1, t * 400)


def heartbeat(at, gain):
    for offset, f, g in ((0.0, 55, 1.0), (0.24, 68, 0.62)):
        t = tt(0.32)
        x = np.sin(2 * np.pi * f * t * (1 - 0.35 * t)) * np.exp(-t * 17) * np.minimum(1, t * 180)
        add(x + filt(noise(0.32), hi=120) * np.exp(-t * 30) * 0.8, at + offset, gain * g, verb=0.08)


def pad(freqs, at, d, gain, bright=1200, attack=1.2, release=1.5):
    t = tt(d)
    for k, f in enumerate(freqs):
        for det, pan in ((-0.22, -0.6), (0.19, 0.6)):
            ph = rng.random() * 6.28
            x = sum(np.sin(2 * np.pi * (f + det) * h * t + ph * h) / h ** 1.7 for h in range(1, 6))
            x *= 0.75 + 0.25 * np.sin(2 * np.pi * (0.11 + 0.03 * k) * t + ph)
            add(filt(x, hi=bright) * env(d, attack, release), at, gain / len(freqs), pan, verb=0.5)


def bed(at, d, gain, lo, hi, rate=0.6, depth=0.5):
    """Slowly breathing filtered noise: room tone, body rumble, liquid slosh."""
    for pan in (-0.7, 0.7):
        t = tt(d)
        x = filt(noise(d), lo, hi)
        x /= np.abs(x).std() * 3 + 1e-9
        x *= 1 - depth + depth * (0.5 + 0.5 * np.sin(2 * np.pi * rate * t + rng.random() * 6))
        add(x * env(d, 0.3, 0.4), at, gain, pan, verb=0.1)


def gurgle(at, gain, size=1.0):
    pos = at
    for _ in range(rng.integers(5, 13)):
        add(bubble(rng.uniform(110, 420) / size, 0.11), pos, gain * rng.uniform(0.4, 1), rng.uniform(-0.6, 0.6), 0.35)
        pos += rng.uniform(0.025, 0.09)


def growl(at, d, gain):
    t = tt(d)
    f = 70 + 25 * np.sin(2 * np.pi * 2.3 * t) + 18 * filt(noise(d), hi=8) * 10
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.5 * filt(noise(d), 80, 350)
    x *= 0.6 + 0.4 * np.sin(2 * np.pi * 11 * t)
    add(x * env(d, 0.15, 0.3), at, gain, rng.uniform(-0.3, 0.3), 0.3)


def gulp(at, gain=1.0):
    d = 0.22
    t = tt(d)
    a = glide(310, 95, d) * np.exp(-t * 11) + squelch(d, 180, 1400) * 0.8
    add(a * env(d, 0.012, 0.05), at, 0.75 * gain, verb=0.12)
    d = 0.3
    t = tt(d)
    b = glide(120, 260, d) * np.exp(-t * 13) + glide(70, 50, d) * np.exp(-t * 8)
    add(b * env(d, 0.008, 0.08), at + 0.23, 0.6 * gain, verb=0.15)
    add(squelch(0.25, 150, 900), at + 0.42, 0.35 * gain)


# ---------------- music bed ----------------
pad([220.0, 277.2, 329.6], 0.0, 8.6, 0.05, 1500, 0.8, 0.5)
pad([110.0, 116.5, 164.8], 9.2, 3.4, 0.11, 900, 1.8, 0.5)     # tension
pad([73.4, 110.0, 146.8], 12.0, 12.5, 0.085, 700)
pad([65.4, 98.0, 155.6], 24.3, 6.0, 0.09, 800)
pad([58.3, 87.3, 130.8], 30.0, 10.2, 0.085, 650)
pad([146.8, 220.0, 293.7, 329.6], 40.0, 10.2, 0.075, 2600)
pad([55.0, 82.4, 110.0], 49.8, 3.4, 0.10, 700, 0.6, 0.4)
pad([174.6, 220.0, 261.6, 329.6], 53.0, 7.0, 0.11, 2200, 1.0, 2.5)

# ---------------- scene 1: chew, bubble, pop, swallow ----------------
bed(0.0, 12.0, 0.012, 100, 900, 0.2, 0.3)
for k in range(7):  # mouth closing on each chew
    at = 0.156 + 0.625 * k + 0.13
    if at < 3.95:
        add(squelch(0.19, 350, 3000), at, 0.55, rng.uniform(-0.1, 0.1), 0.08)
        add(squelch(0.1, 900, 5000), at + 0.2, 0.22, 0.05, 0.08)
for at in (4.05, 4.3, 4.52):
    add(squelch(0.14, 500, 3500), at, 0.3)
d = 3.5  # blowing: breath plus stretching film
t = tt(d)
u = t / d
breath = filt(noise(d), 500, 2600) * (0.35 + 0.65 * u) * (0.85 + 0.15 * np.sin(2 * np.pi * 5 * t))
add(breath * env(d, 0.25, 0.05), 4.7, 0.085, verb=0.1)
f = np.geomspace(240, 760, len(t)) * (1 + 0.02 * np.sin(2 * np.pi * 9 * t))
squeak = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.3 * np.sin(4 * np.pi * np.cumsum(f) / SR)
rub = np.clip(filt(np.abs(noise(d)), hi=14) * 2.5 - 1.6, 0, 1)
add(squeak * rub * u * env(d, 0.3, 0.05), 4.7, 0.10, verb=0.15)
t = tt(0.25)  # POP
pop = filt(noise(0.25), 700, 9000) * np.exp(-t * 55) + glide(900, 140, 0.25) * np.exp(-t * 40)
add(pop * np.minimum(1, t * 3000), 8.2, 1.25, verb=0.3)
for at in (8.27, 8.34, 8.45, 8.66, 8.8):
    add(squelch(0.09, 1200, 7000), at, 0.28, rng.uniform(-0.6, 0.6))
d = 0.55  # startled gasp
t = tt(d)
add(filt(noise(d), 700, 3800) * np.sin(np.pi * t / d) ** 2 * (t / d), 8.45, 0.35)
add(squelch(0.1, 250, 2000), 9.02, 0.8)
gulp(9.42, 1.25)
for at, g in ((10.45, 0.55), (11.1, 0.75), (11.65, 0.9)):
    heartbeat(at, g)

# ---------------- transitions ----------------
for at, g in ((12.0, 1.0), (20.0, 0.7), (24.5, 0.6), (30.0, 0.95), (40.0, 0.8), (45.5, 0.6), (50.0, 0.7)):
    add(whoosh(1.15, 0.8), at - 0.9, 0.3 * g, verb=0.3)
    add(impact(), at, 0.42 * g, verb=0.35)
add(whoosh(2.0, 0.93, 150, 4500), 51.15, 0.5, verb=0.3)
add(impact(2.2, 52), 53.02, 0.5, verb=0.6)

# ---------------- inside the body ----------------
beat = 12.45
while beat < 52.6:
    heartbeat(beat, 0.5 if 40 <= beat < 50 else 0.62)
    beat += 0.9
bed(12.0, 41.0, 0.028, 30, 160, 0.35, 0.5)

# mouth
for _ in range(46):
    add(squelch(rng.uniform(0.05, 0.15), 500, 4200), rng.uniform(12.2, 18.6), rng.uniform(0.08, 0.3),
        rng.uniform(-0.7, 0.7), 0.3)
for at in (13.1, 14.4, 15.6, 16.7):
    add(filt(squelch(0.5, 150, 1500), hi=1100), at, 0.6, verb=0.3)
gulp(17.6, 0.95)

# esophagus: each squeeze is a slow wet swell
for at in (20.35, 21.55, 22.75, 23.9, 25.1, 26.45, 27.8, 29.0):
    d = 0.9
    t = tt(d)
    swell = filt(noise(d), 90, 700) * np.sin(np.pi * t / d) ** 2 + glide(95, 55, d) * np.sin(np.pi * t / d) ** 3 * 0.8
    add(swell, at, 0.22, rng.uniform(-0.2, 0.2), 0.25)
    add(squelch(0.3, 250, 1800), at + 0.35, 0.28, rng.uniform(-0.3, 0.3), 0.3)

# stomach: slosh, bubbles, growls
bed(30.0, 10.0, 0.04, 180, 1100, 0.75, 0.8)
for _ in range(230):
    add(bubble(rng.uniform(240, 1300), rng.uniform(0.05, 0.1)), rng.uniform(30.1, 39.8),
        rng.uniform(0.03, 0.15), rng.uniform(-0.9, 0.9), 0.3)
for at in (30.5, 31.9, 33.3, 34.6, 36.2, 37.4, 38.8):
    gurgle(at, 0.3, rng.uniform(0.9, 1.7))
for at in (31.2, 35.1, 38.0):
    growl(at, 1.1, 0.12)
for k in range(6):  # food breaking apart
    add(squelch(0.22, 600, 4000), 31.6 + 1.15 * k, 0.34, rng.uniform(-0.5, 0.5), 0.3)

# intestines
for at in (40.6, 42.1, 43.7, 44.9):
    add(filt(squelch(0.55, 150, 1600), hi=1200), at, 0.5, rng.uniform(-0.3, 0.3), 0.3)
    gurgle(at + 0.5, 0.14, 1.3)
scale = [587.3, 659.3, 880.0, 987.8, 1174.7, 1318.5]
for _ in range(34):  # nutrients sparkling into the tissue
    f = scale[rng.integers(len(scale))] * (2 if rng.random() < 0.3 else 1)
    t = tt(0.5)
    ping = (np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * f * 2.76 * t)) * np.exp(-t * 11) * np.minimum(1, t * 500)
    at = rng.uniform(40.3, 49.6)
    add(ping, at, 0.028 if at < 45.5 else 0.05, rng.uniform(-0.8, 0.8), 0.9)
bed(45.5, 4.6, 0.012, 2500, 7000, 0.45, 0.9)
for _ in range(60):
    add(bubble(rng.uniform(900, 2600), 0.05), rng.uniform(45.6, 49.9), rng.uniform(0.02, 0.06), rng.uniform(-0.9, 0.9), 0.6)

# large intestine
gurgle(50.4, 0.3, 1.9)
growl(50.9, 1.3, 0.16)

# ---------------- back outside ----------------
bed(53.0, 7.0, 0.012, 100, 900, 0.2, 0.3)
d = 1.1  # relieved sigh
t = tt(d)
add(filt(noise(d), 350, 2200) * np.sin(np.pi * t / d) ** 1.5 * np.exp(-t * 0.9), 53.9, 0.16)
for k, at in enumerate((56.1, 56.27, 56.44, 56.63)):  # small laugh
    t = tt(0.13)
    f0 = 165 - 9 * k
    voice = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 14))
    voice = filt(voice, 450, 1100) + 0.5 * filt(voice, 1100, 2300) + 0.6 * filt(noise(0.13), 900, 3000)
    add(voice * env(0.13, 0.02, 0.07), at, 0.07 * (1 - 0.12 * k), verb=0.15)
for k, f in enumerate((659.3, 830.6, 987.8)):
    t = tt(2.2)
    add(np.sin(2 * np.pi * f * t) * np.exp(-t * 2.6) * np.minimum(1, t * 200), 57.6 + 0.14 * k, 0.05, -0.3 + 0.3 * k, 0.8)

# ---------------- reverb and master ----------------
ir_t = tt(1.7)
mix = dry.copy()
for ch in range(2):
    ir = filt(noise(1.7), 120, 5200) * np.exp(-ir_t * 3.6)
    ir /= np.sqrt(np.sum(ir ** 2))
    mix[:, ch] += fftconvolve(wet[:, ch], ir)[:N] * 0.7
mix = filt(mix.T, lo=28).T
level = np.percentile(np.abs(mix), 99.5)
mix = np.tanh(mix / level * 0.85) * 0.62  # headroom for AAC peaks
fade = np.minimum(1, np.minimum(tt(DUR) / 0.25, (DUR - tt(DUR)) / 0.9)).clip(0)
mix *= fade[:, None]

with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix * 32767).astype(np.int16).tobytes())
rms = np.sqrt(np.mean(mix ** 2))
print("peak %.2f  rms %.1f dB" % (np.abs(mix).max(), 20 * np.log10(rms)))
for a, b in ((0, 8), (8, 12), (12, 20), (20, 30), (30, 40), (40, 50), (50, 53), (53, 60)):
    print("%02d-%02ds rms %.1f dB" % (a, b, 20 * np.log10(np.sqrt(np.mean(mix[a * SR:b * SR] ** 2)) + 1e-9)))
