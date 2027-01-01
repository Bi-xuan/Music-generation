"""Run a paired comparison using identical windows and shared initial weights."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import WaveNet


def load_tracks(root):
    meta = json.loads((root / "manifest.json").read_text())
    tracks = {name: {} for name in ("train", "val", "test")}
    for row in meta["tracks"]:
        tracks[row["split"]][row["file"]] = np.load(root / row["file"], mmap_mode="r")
    return meta, tracks


def windows(track, starts, length):
    samples = np.stack([track[i:i+length+1] for i in starts])
    batch = torch.as_tensor(samples, dtype=torch.long)
    return batch[:, :-1], batch[:, 1:]


def draw_batch(tracks, rng, batch_size, length):
    items = []
    for index in rng.integers(len(tracks), size=batch_size):
        track = tracks[index]
        start = rng.integers(len(track) - length)
        items.append(track[start:start+length+1])
    batch = torch.as_tensor(np.stack(items), dtype=torch.long)
    return batch[:, :-1], batch[:, 1:]


def loss(model, x, y, bypass=False):
    logits = model(x, bypass=bypass)
    # Let the convolutional stack see its full history before scoring.
    start = 2**len(model.blocks) - 1
    return F.cross_entropy(logits[:, start:].reshape(-1, 256), y[:, start:].reshape(-1))


@torch.no_grad()
def evaluate(model, tracks, bypass=False):
    model.eval()
    scores = {}
    for name, track in tracks.items():
        starts = np.linspace(0, len(track)-model.context-1, 128, dtype=int)
        values = []
        for offsets in np.split(starts, 16):
            x, y = windows(track, offsets, model.context)
            values.append(loss(model, x, y, bypass).item() / math.log(2))
        scores[name] = float(np.mean(values))
    return scores


def run(args, meta, tracks, seed, attention):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config = dict(attention=attention, width=32, layers=6, context=256)
    model = WaveNet(**config)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    name = "attention" if attention else "baseline"
    checkpoint = args.out / f"{name}_{seed}.pt"
    history = []
    best = math.inf
    train_tracks = list(tracks["train"].values())
    total = 0.
    start = time.perf_counter()
    for step in range(1, args.steps+1):
        model.train()
        x, y = draw_batch(train_tracks, rng, args.batch, model.context)
        optimizer.zero_grad()
        objective = loss(model, x, y)
        if not torch.isfinite(objective):
            raise ValueError("Nonfinite objective")
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        total += objective.item() / math.log(2)
        if step % args.interval == 0 or step == args.steps:
            val = float(np.mean(list(evaluate(model, tracks["val"]).values())))
            interval = step - (history[-1]["step"] if history else 0)
            history.append(dict(step=step, train=total/interval, val=val))
            total = 0.
            print(seed, name, step, round(val, 4), flush=True)
            if val < best:
                best, best_step = val, step
                torch.save(dict(config=config, state=model.state_dict(),
                                rate=meta["sample_rate"], step=step), checkpoint)
    seconds = time.perf_counter() - start
    model.load_state_dict(torch.load(checkpoint, map_location="cpu")["state"])
    test = evaluate(model, tracks["test"])
    bypass = evaluate(model, tracks["test"], True) if attention else None
    return dict(seed=seed, model=name, config=config, num_params=sum(p.numel() for p in model.parameters()),
                seconds=seconds, history=history, best_step=best_step, val=best,
                test=test, test_mean=float(np.mean(list(test.values()))), bypass=bypass)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--interval", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 13, 23])
    parser.add_argument("--lr", type=float, default=0.003)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    meta, tracks = load_tracks(args.data)
    results = dict(args=vars(args), torch=torch.__version__, numpy=np.__version__,
                   dataset=meta, runs=[])
    for seed in args.seeds:
        for attention in [False, True]:
            results["runs"].append(run(args, meta, tracks, seed, attention))
            (args.out / "metrics.json").write_text(json.dumps(results, default=str, indent=2)+"\n")


if __name__ == "__main__":
    main()
