"""Paired temperature-1 rollouts from synthetic prompts, one per trained model."""
import argparse
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from model import WaveNet
from prepare import decode, encode

SEEDS = (7, 13, 23)
MODELS = ("baseline", "attention")
SECONDS = 15
DEST = Path("runs/long")


def native(model, prompt, draws, binary, check=0):
    buf = io.BytesIO()
    buf.write(np.int32(model.attention is not None).tobytes())
    for param in model.parameters():
        buf.write(param.detach().numpy().astype(np.float32).tobytes())
    buf.write(np.array([len(draws), check], np.int32).tobytes())
    buf.write(prompt.tobytes())
    buf.write(draws.tobytes())
    out = subprocess.run([str(binary)], input=buf.getvalue(), stdout=subprocess.PIPE,
                         check=True).stdout
    scores = np.frombuffer(out, dtype=np.float32, count=check*256).reshape(check, 256)
    tokens = np.frombuffer(out, dtype=np.uint8, offset=check*256*4)
    if len(tokens) != len(draws):
        raise ValueError("Unexpected number of output tokens")
    return tokens, scores


@torch.no_grad()
def rollout(model, seed, count, binary):
    rng = np.random.default_rng(seed)
    prompt = encode(rng.normal(0, 0.015, model.context))
    draws = rng.random(count, dtype=np.float32)
    if binary:
        # Check both the padded boundary and a complete window of sampled tokens.
        n = min(300, count)
        pilot, logits = native(model, prompt, draws[:n], binary, n)
        history = torch.from_numpy(np.concatenate([prompt, pilot])).long()
        idx = sorted({0, 1, min(63, n-1), min(127, n-1), min(255, n-1), n-1})
        expected = model(torch.stack([history[i:i+256] for i in idx]))[:, -1]
        np.testing.assert_allclose(logits[idx], expected.numpy(), atol=5e-5, rtol=1e-5)
        print("Checked logits. Largest absolute error:", np.abs(logits[idx]-expected.numpy()).max(), flush=True)
        codes, _ = native(model, prompt, draws, binary)
        np.testing.assert_array_equal(codes[:n], pilot)
        return decode(codes)
    history = torch.empty(256 + count, dtype=torch.long)
    history[:256] = torch.from_numpy(prompt)
    for i, u in enumerate(draws):
        logits = model(history[None, i:i+256])[0, -1]
        cdf = logits.softmax(-1).cumsum(-1)
        history[i+256] = torch.searchsorted(cdf, float(u), right=True).clamp_max(255)
    return decode(history[256:].numpy())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--portable", action="store_true", help="Use plain PyTorch on macOS")
    parser.add_argument("--seconds", type=float, default=SECONDS)
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    binary = None
    if sys.platform == "darwin" and not args.portable:
        binary = args.out / "fast_sample"
        subprocess.run(["clang++", "-std=c++17", "-O3", "-framework", "Accelerate", "fast_sample.cpp",
            "-o", str(binary)], check=True)
    for i, seed in enumerate(SEEDS):
        for name in MODELS:
            print("Sampling", name, seed, flush=True)
            ckpt = torch.load(f"runs/{name}_{seed}.pt", map_location="cpu")
            config = dict(attention=name == "attention", width=32, layers=6, context=256)
            if ckpt["config"] != config or ckpt["rate"] != 16000:
                raise ValueError("Expected the report architecture and 16 kHz checkpoints")
            model = WaveNet(**config)
            model.load_state_dict(ckpt["state"])
            audio = rollout(model.eval(), 42+i, round(args.seconds * 16000), binary)
            sf.write(args.out / f"{name}_{seed}.wav", audio, 16000, subtype="PCM_16")


if __name__ == "__main__":
    main()
