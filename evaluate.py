"""Evaluate fixed-duration generated clips and matched excerpts from the test split."""
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks

from long_samples import DEST, MODELS, SECONDS, SEEDS
from prepare import RATE, decode

N = SECONDS * RATE
GROUPS = (*MODELS, "reference")
LAGS = np.arange(30, 101)  # 10 ms hops, 60-200 BPM
NOTES = "C C# D D# E F F# G G# A A# B".split()


def acf(x):
    """Biased autocorrelation normalized by the energy after mean removal."""
    z = x - x.mean()
    r = np.correlate(z, z, mode="full")[len(z)-1:]
    return r / max(r[0], 1e-15)


def rhythm(flux):
    # Select a lag on the first half only. Score that exact lag on the second.
    first, second = np.array_split(flux, 2)
    lag = LAGS[acf(first)[LAGS].argmax()]
    r = acf(flux)
    return dict(peak_acf=float(r[LAGS].max()), selected_lag_ms=int(10*lag),
                repeated_pulse=float(acf(second)[lag]), onset_acf=r[LAGS].tolist())


def chroma_frames(frames):
    """Spectral power folded to pitch classes, using non-overlapping frames."""
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(frames.shape[1]), 8192))**2
    freq = np.fft.rfftfreq(8192, 1/RATE)
    keep = (freq >= 65) & (freq <= 2000)
    midi = np.rint(69 + 12*np.log2(freq[keep]/440)).astype(int)
    profile = spectrum[:, keep] @ np.eye(12)[midi % 12]
    return profile / np.maximum(np.linalg.norm(profile, axis=1, keepdims=True), 1e-15)


def chroma_metrics(c):
    sim = c @ c.T
    adjacent = np.diag(sim, 1).mean()
    # Exact expected adjacent similarity over all permutations without replacement.
    chance = (sim.sum() - sim.trace()) / (len(c) * (len(c)-1))
    distribution = c.sum(axis=0)
    distribution /= max(distribution.sum(), 1e-15)
    return dict(chroma_profile=dict(zip(NOTES, distribution.tolist())),
                chroma_adjacent=float(adjacent), chroma_shuffled=float(chance),
                chroma_excess=float(adjacent-chance),
                chroma_lags=[float(np.diag(sim, i).mean()-chance) for i in range(1, min(17, len(c)))])


def pitch_metrics(frames):
    # Periodic frames only. In a mix this is a dominant period, not a transcription.
    pitches = []
    for frame in frames:
        r = acf(frame)
        peaks, _ = find_peaks(r, height=0.6)
        valid = peaks[(peaks >= 16) & (peaks <= 246)]
        if len(valid):
            lag = valid[r[valid].argmax()]
            pitches.append(69 + 12*np.log2(RATE / lag / 440))
    counts = np.bincount(np.rint(pitches).astype(int) % 12, minlength=12)
    return dict(periodic_fraction=len(pitches)/len(frames),
                pitch_class_counts=dict(zip(NOTES, counts.tolist())),
                median_midi=float(np.median(pitches)) if pitches else None)


def features(x):
    if x.shape != (N,) or not np.all(np.isfinite(x)) or np.std(x) < 1e-7:
        raise ValueError("Expected a finite, nonconstant 15-second mono clip")
    frames = np.lib.stride_tricks.sliding_window_view(x, 640)[::160]
    mag = np.abs(np.fft.rfft(frames * np.hanning(640), axis=1))
    freqs = np.fft.rfftfreq(640, 1/RATE)
    centroid = (mag @ freqs) / np.maximum(mag.sum(1), 1e-15)
    power = np.maximum(mag**2, 1e-12)
    flatness = np.exp(np.log(power).mean(1)) / power.mean(1)
    flux = np.maximum(0, np.diff(np.log1p(mag), axis=0)).sum(1)
    blocks = x.reshape(-1, RATE//8)
    return dict(centroid_hz=float(centroid.mean()), flatness=float(flatness.mean()),
                zcr=float((np.signbit(x[1:]) != np.signbit(x[:-1])).mean()),
                rms=float(np.sqrt(np.mean(x*x))), **rhythm(flux),
                **chroma_metrics(chroma_frames(blocks)), **pitch_metrics(blocks))


def clips(root=Path("data")):
    for group in MODELS:
        for i, seed in enumerate(SEEDS):
            path = DEST / f"{group}_{seed}.wav"
            audio, rate = sf.read(path)
            if rate != RATE:
                raise ValueError(f"Wrong sample rate for {path}")
            yield group, dict(file=path.name, training_seed=seed, sampling_seed=42+i), audio
    meta = json.loads((root / "manifest.json").read_text())
    if meta["sample_rate"] != RATE:
        raise ValueError("Mismatched reference rate")
    for track in meta["tracks"]:
        if track["split"] != "test":
            continue
        data = np.load(root / track["file"], mmap_mode="r")
        if len(data) < 4*N:
            raise ValueError("Test recordings must be at least 60 seconds long")
        for center in (len(data)//4, len(data)//2, 3*len(data)//4):
            start = center - N//2
            yield "reference", dict(file=track["file"], start=start), decode(data[start:start+N])


def main():
    groups = {name: [] for name in GROUPS}
    audio = {name: [] for name in GROUPS}
    for name, clip, x in clips():
        groups[name].append(dict(**clip, **features(x)))
        audio[name].append(x)
    if [len(groups[k]) for k in GROUPS] != [3, 3, 6]:
        raise ValueError("Expected six generated and six reference clips")
    stats = {}
    for name, rows in groups.items():
        stats[name] = {}
        for key in ("centroid_hz", "flatness", "zcr", "rms", "chroma_adjacent",
                    "chroma_shuffled", "chroma_excess", "peak_acf", "repeated_pulse",
                    "periodic_fraction"):
            vals = np.array([r[key] for r in rows])
            stats[name][key] = dict(mean=float(vals.mean()), sd=float(vals.std(ddof=1)))
            print(name, key, vals.round(4), round(vals.mean(), 5))
    output = dict(rate=RATE, seconds=SECONDS, groups=groups, summary=stats)
    (DEST / "metrics.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    # Pass audio locally to the optional VGGish environment. No excerpts are exported.
    np.savez(DEST / "fad_input.npz", **{k: np.asarray(v, np.float32) for k,v in audio.items()})


if __name__ == "__main__":
    main()
