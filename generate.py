"""Sample unconditionally from a local checkpoint, discarding the synthetic prompt."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from model import WaveNet
from prepare import decode, encode


@torch.no_grad()
def sample(model, count, seed, temperature):
    if temperature <= 0 or count < 1:
        raise ValueError("Temperature and sample count must be positive")
    model.eval()
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 0.015, model.context)
    tokens = torch.empty(model.context + count, dtype=torch.long)
    tokens[:model.context] = torch.from_numpy(encode(noise))
    generator = torch.Generator().manual_seed(seed)
    for t in range(model.context, tokens.numel()):
        logits = model(tokens[None, t-model.context:t])[0, -1]
        probs = (logits / temperature).softmax(-1)
        tokens[t] = torch.multinomial(probs, 1, generator=generator)[0]
    return decode(tokens[model.context:].numpy())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/sample.wav"))
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = WaveNet(**checkpoint["config"])
    model.load_state_dict(checkpoint["state"])
    rate = checkpoint["rate"]
    audio = sample(model, round(args.seconds * rate), args.seed, args.temperature)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, audio, rate, subtype="PCM_16")
    print(args.out, len(audio), rate, "Hz", "RMS", np.sqrt(np.mean(audio**2)))


if __name__ == "__main__":
    main()
