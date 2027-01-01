"""Check the saved checkpoints against the recorded split and reported scores."""
import json
from pathlib import Path

import numpy as np
import torch

from model import WaveNet
from train import evaluate, load_tracks


def main():
    torch.set_num_threads(1)
    report = json.loads(Path("runs/metrics.json").read_text())
    meta, tracks = load_tracks(Path(report["args"]["data"]))
    assert report["dataset"] == meta
    artists = {}
    for row in meta["tracks"]:
        assert artists.setdefault(row["artist"], row["split"]) == row["split"]
        assert len(tracks[row["split"]][row["file"]]) == row["samples"]
    assert len(report["runs"]) == 2 * len(report["args"]["seeds"])
    for r in report["runs"]:
        path = Path("runs") / f"{r['model']}_{r['seed']}.pt"
        ckpt = torch.load(path, map_location="cpu")
        assert ckpt["config"] == r["config"] and ckpt["step"] == r["best_step"]
        assert ckpt["rate"] == meta["sample_rate"]
        model = WaveNet(**ckpt["config"])
        model.load_state_dict(ckpt["state"])
        score = evaluate(model, tracks["test"])
        for name, value in score.items():
            np.testing.assert_allclose(value, r["test"][name], atol=1e-5)
        np.testing.assert_allclose(np.mean(list(score.values())), r["test_mean"], atol=1e-5)
        if model.attention is not None:
            for name, value in evaluate(model, tracks["test"], bypass=True).items():
                np.testing.assert_allclose(value, r["bypass"][name], atol=1e-5)
        print(path.name, "OK")


if __name__ == "__main__":
    main()
