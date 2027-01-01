"""Prepare independent mono tracks. Never pool audio across a split boundary."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 16000
# Group by the artist prefix in the supplied collection.
SPLITS = {"John Lopker": "train", "One Man Book": "train",
          "legacyAlli": "val", "Ron Milazzo": "test"}


def encode(x):
    y = np.sign(x) * np.log1p(255 * np.abs(np.clip(x, -1, 1))) / np.log(256)
    return np.rint(127.5 * (y + 1)).astype(np.uint8)


def decode(tokens):
    y = np.asarray(tokens, dtype=np.float64) / 127.5 - 1
    return np.sign(y) * np.expm1(np.abs(y) * np.log(256)) / 255


def preprocess(path):
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    frames, channels = x.shape
    gcd = math.gcd(rate, RATE)
    x = resample_poly(x.mean(axis=1), RATE // gcd, rate // gcd)
    peak = np.abs(x).max()
    if not np.isfinite(peak) or peak <= 1e-7:
        raise ValueError(f"Silent or corrupt input: {path}")
    x /= peak
    # Trim only the edges. Deleting quiet samples inside notes changes pitch.
    active = np.flatnonzero(np.abs(x) >= 0.001)
    x = x[active[0]:active[-1]+1]
    return encode(x), dict(source_rate=rate, channels=channels, frames=frames,
                           samples=len(x), seconds=len(x)/RATE)


def prepare(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, path in enumerate(sorted(source.glob("*.mp3"))):
        artist = next((a for a in SPLITS if path.name.startswith(a+" ")), None)
        if artist is None:
            raise ValueError(f"Assign an artist split in SPLITS for {path.name}")
        tokens, stats = preprocess(path)
        file = f"track_{i:02d}.npy"
        np.save(dest / file, tokens)
        rows.append(dict(file=file, source=path.name, artist=artist,
                         split=SPLITS[artist], **stats))
        print(file, artist, SPLITS[artist], stats["seconds"])
    if {r["split"] for r in rows} != {"train", "val", "test"}:
        raise ValueError("Expected MP3s for train, val and test. Check --source.")
    (dest / "manifest.json").write_text(json.dumps(
        dict(sample_rate=RATE, tracks=rows), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("../FinalProject/Dataset/mp3songs"))
    parser.add_argument("--dest", type=Path, default=Path("data"))
    args = parser.parse_args()
    prepare(args.source, args.dest)
