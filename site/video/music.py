"""Original lo-fi background track for the Anvil demo, synthesized from scratch (no samples, no licence issues).
75 BPM, Fmaj9 - Em7 - Dm9 - Cmaj9: soft electric piano, warm pad, round bass, brushed drums, light vinyl crackle."""
import numpy as np
from scipy.signal import butter, sosfilt
from scipy.io import wavfile

SR = 44100
DUR = 345.0                      # video length, seconds
BPM = 75; BEAT = 60 / BPM; BAR = 4 * BEAT
rng = np.random.default_rng(7)
N = int(DUR * SR)
t_all = np.arange(N) / SR

def hz(m): return 440 * 2 ** ((m - 69) / 12)
def lp(x, f, o=2): return sosfilt(butter(o, f, "low", fs=SR, output="sos"), x)
def hp(x, f, o=2): return sosfilt(butter(o, f, "high", fs=SR, output="sos"), x)
def bp(x, lo, hi): return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)

CHORDS = [(53, 57, 60, 64, 67), (52, 55, 59, 62, 67), (50, 53, 57, 60, 64), (48, 52, 55, 59, 62)]
ROOTS = [41, 40, 38, 36]
PENTA = [60, 62, 64, 67, 69, 72, 74, 76]

keys, pad, bass, kick, snare, hats, lead = (np.zeros(N) for _ in range(7))

def add(buf, start, sig):
    i = int(start * SR)
    if i >= N: return
    j = min(N, i + len(sig)); buf[i:j] += sig[: j - i]

def epiano(m, dur, vel):
    t = np.arange(int(dur * SR)) / SR; f = hz(m)
    env = np.exp(-t * 1.6) * (1 - np.exp(-t * 300))
    tone = np.sin(2 * np.pi * f * t + 0.9 * np.exp(-t * 3) * np.sin(2 * np.pi * f * t))   # light FM bell
    tone += 0.35 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 4) + 0.12 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-t * 6)
    tone += 0.10 * np.sin(2 * np.pi * 7.1 * f * t) * np.exp(-t * 40)                       # tine attack
    return vel * env * tone * (1 + 0.08 * np.sin(2 * np.pi * 4.5 * t))                      # soft tremolo

def pad_note(m, dur):
    t = np.arange(int(dur * SR)) / SR; f = hz(m)
    env = np.minimum(1, t / 1.2) * np.minimum(1, (dur - t) / 1.2)
    s = sum(np.sin(2 * np.pi * f * (1 + d) * t + p) for d, p in ((-0.003, 0), (0.0, 1.3), (0.004, 2.1)))
    return env * s / 3

def bass_note(m, dur):
    t = np.arange(int(dur * SR)) / SR; f = hz(m)
    env = (1 - np.exp(-t * 80)) * np.exp(-t * 1.2)
    return env * (np.sin(2 * np.pi * f * t) + 0.2 * np.sin(2 * np.pi * 2 * f * t))

def kick_hit():
    t = np.arange(int(0.45 * SR)) / SR
    ph = 2 * np.pi * np.cumsum(45 + 75 * np.exp(-t * 30)) / SR
    return np.sin(ph) * np.exp(-t * 9)

def snare_hit():
    t = np.arange(int(0.3 * SR)) / SR
    return bp(rng.standard_normal(len(t)), 900, 5000) * np.exp(-t * 18) * 0.6 + 0.2 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30)

def hat_hit():
    t = np.arange(int(0.08 * SR)) / SR
    return hp(rng.standard_normal(len(t)), 7000) * np.exp(-t * 60)

bars = int(np.ceil(DUR / BAR))
drum_from, drum_to = 4, bars - 4            # drums enter after the intro and leave for the outro
for b in range(bars):
    t0 = b * BAR; c = b % 4
    for k, m in enumerate(CHORDS[c]):        # chord on beat 1, gently strummed, re-struck softer on the "and" of 3
        add(keys, t0 + 0.018 * k + rng.uniform(0, 0.006), epiano(m + 12, BAR + 0.6, 0.20 + rng.uniform(-0.03, 0.03)))
        if k >= 2: add(keys, t0 + 2.5 * BEAT + 0.015 * k, epiano(m + 12, 1.6 * BEAT, 0.09))
    for m in CHORDS[c][1:4]: add(pad, t0, pad_note(m, BAR + 0.4))
    add(bass, t0, bass_note(ROOTS[c], 1.9 * BEAT)); add(bass, t0 + 2.5 * BEAT, bass_note(ROOTS[c], 1.4 * BEAT))
    if drum_from <= b < drum_to:
        swing = 0.12 * BEAT
        add(kick, t0, kick_hit()); add(kick, t0 + 2.5 * BEAT, kick_hit() * 0.7)
        add(snare, t0 + BEAT, snare_hit()); add(snare, t0 + 3 * BEAT, snare_hit())
        for e in range(8):
            add(hats, t0 + e * BEAT / 2 + (swing if e % 2 else 0), hat_hit() * (0.5 if e % 2 else 0.8) * rng.uniform(0.7, 1))
    if 8 <= b < bars - 6 and b % 8 in (4, 5, 6):   # a few sparse, quiet melody notes now and then
        for s in sorted(rng.choice(8, size=3, replace=False)):
            add(lead, t0 + s * BEAT / 2, epiano(int(rng.choice(PENTA)) + 24, 1.2, 0.06))

crackle = np.zeros(N); idx = rng.choice(N, size=int(DUR * 6), replace=False)
crackle[idx] = rng.uniform(-1, 1, len(idx)); crackle = hp(crackle, 2000) * 0.5 + 0.004 * lp(rng.standard_normal(N), 4000)

mix = (1.2 * lp(keys, 6500) + 0.16 * lp(pad, 2500) + 0.22 * lp(bass, 350) + 0.22 * hp(kick, 45) + 0.16 * lp(snare, 6000)
       + 0.18 * hats + 1.1 * lp(lead, 5500) + 0.25 * crackle)
mix = hp(mix, 40)
mix = lp(mix, 9000, 1)                       # tape-ish top end
mix += 0.18 * np.concatenate([np.zeros(int(0.23 * SR)), mix[: -int(0.23 * SR)]])   # small room echo
mix *= 0.5 * (1 + 0.003 * np.sin(2 * np.pi * 0.3 * t_all))
fade = np.minimum(1, t_all / 4.0) * np.minimum(1, (DUR - t_all) / 6.0)
mix *= fade
mix = np.tanh(mix / np.max(np.abs(mix)) * 1.2) / np.tanh(1.2) * 0.5      # gentle saturation, peak -6 dB
st = np.stack([mix, np.concatenate([np.zeros(300), mix[:-300]])], 1)     # slight stereo width
wavfile.write("/tmp/vid2/music.wav", SR, (st * 32767).astype(np.int16))
print("rms dBFS", round(20 * np.log10(np.sqrt(np.mean(mix ** 2))), 1), "peak", round(float(np.max(np.abs(mix))), 3))
