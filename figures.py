"""Build the report figures and numerical tables from the local experiment."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import welch

REPORT = Path("report")
COLORS = ["#314975", "#08796D"]
NAMES = ["WaveNet", "WaveNet + attention"]
MODELS = ["baseline", "attention"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#aab6c2", "axes.labelcolor": "#20354d",
                     "xtick.color": "#34495e", "ytick.color": "#34495e",
                     "axes.titlelocation": "left", "axes.titleweight": "bold",
                     "pdf.fonttype": 42})


def chart_axes():
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.25), constrained_layout=True)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2eaee", linewidth=0.7)
        ax.tick_params(length=2)
    return fig, axes


def results(metrics):
    runs = metrics["runs"]
    seeds = metrics["args"]["seeds"]
    groups = [[next(r for r in runs if r["model"] == name and r["seed"] == s)
               for s in seeds] for name in MODELS]
    fig, (left, right) = chart_axes()
    for group, label, color, ls in zip(groups, NAMES, COLORS, ["-", "--"]):
        x = [h["step"] for h in group[0]["history"]]
        y = np.array([[h["val"] for h in r["history"]] for r in group])
        left.fill_between(x, y.min(0), y.max(0), color=color, alpha=.12, lw=0)
        left.plot(x, y.mean(0), ls, color=color, lw=1.6, label=label)
    left.set(title="A   Validation loss", xlabel="Training step", ylabel="Bits per sample")
    left.legend(frameon=False, fontsize=8)
    a, b = groups
    delta = np.array([r["test_mean"] for r in b]) - np.array([r["test_mean"] for r in a])
    right.axhline(0, color="#697889", lw=.9)
    right.bar([str(s) for s in seeds], delta, width=.52, color=COLORS[1])
    right.set(title="B   Test loss difference", xlabel="Paired training seed",
              ylabel="Attention minus baseline")
    right.margins(y=.19)
    fig.savefig(REPORT / "comparison.pdf")
    plt.close(fig)
    rows = []
    for i, seed in enumerate(seeds):
        base, att = a[i], b[i]
        bypass = np.mean(list(att["bypass"].values()))
        rows.append([base["test_mean"], att["test_mean"], delta[i], bypass])
    with (REPORT / "scores.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["Seed", "WaveNet", "With attention", "Difference", "Branch bypassed"])
        values = [*rows, np.mean(rows, 0), np.std(rows, 0, ddof=1)]
        for label, vals in zip([*seeds, "Mean", "SD"], values):
            writer.writerow([label, *(f"{v:.4f}" for v in vals)])
    for group in groups:
        print(group[0]["model"], group[0]["num_params"], "steps", [r["best_step"] for r in group])
        print("Mean val, test, time", [np.mean([r[k] for r in group]) for k in ["val","test_mean","seconds"]])
        print("Test by track", np.mean([list(r["test"].values()) for r in group], 0))
    print("delta", delta, "mean", delta.mean(), "relative", delta.mean()/np.mean(rows, 0)[0])


def rollouts():
    fig, (left, right) = chart_axes()
    for name, label, color, ls in zip(MODELS, NAMES, COLORS, ["-", "--"]):
        x, rate = sf.read(f"runs/{name}.wav")
        assert rate == 16000 and x.shape == (rate,)
        rms = np.sqrt(np.mean(x.reshape(50, -1)**2, axis=1))
        left.plot(np.arange(10, 1000, 20), rms, ls, color=color, lw=1.2, label=label)
        f, p = welch(x, rate, nperseg=512)
        right.plot(f / 1000, 10*np.log10(p+1e-15), ls, color=color, lw=1.2)
        print(name, "RMS", np.sqrt(np.mean(x**2)), "peak", np.abs(x).max(),
              "power below 1 kHz", p[f < 1000].sum()/p.sum())
    left.set(title="A   Short-time amplitude", xlabel="Time (ms)", ylabel="RMS (20 ms)")
    left.set_ylim(bottom=0)
    left.legend(frameon=False, fontsize=8)
    right.set(title="B   Power spectrum", xlabel="Frequency (kHz)", ylabel="Power density (dB/Hz)")
    fig.savefig(REPORT / "rollouts.pdf")
    plt.close(fig)


if __name__ == "__main__":
    results(json.loads(Path("runs/metrics.json").read_text()))
    rollouts()
