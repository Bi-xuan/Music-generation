"""Build the musical coherence table and per-clip plot from saved measurements."""
import csv
import json
from pathlib import Path

import numpy as np

from figures import chart_axes, plt

GROUPS = ["baseline", "attention", "reference"]
COLORS = ["#314975", "#08796D", "#A95322"]


def main():
    data = json.loads(Path("runs/long/metrics.json").read_text())
    rows = [
        ("Peak onset autocorrelation", "peak_acf"),
        ("Pulse persistence", "repeated_pulse"),
        ("Adjacent chroma similarity", "chroma_adjacent"),
        ("Expected similarity after shuffling", "chroma_shuffled"),
        ("Chroma difference", "chroma_excess"),
        ("Frames with a detectable period", "periodic_fraction"),
    ]
    with Path("report/coherence.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["Measure", "WaveNet", "With attention", "Held-out music"])
        for label, key in rows:
            means = [data["summary"][g][key]["mean"] for g in GROUPS]
            fmt = ".1%" if key == "periodic_fraction" else ".4f"
            writer.writerow([label, *(format(v, fmt) for v in means)])

    fig, axes = chart_axes()
    fig.set_size_inches(7.1, 2.05)
    for ax, key, title in zip(axes, ["repeated_pulse", "chroma_excess"],
                              ["A   Pulse persistence", "B   Chroma difference"]):
        ax.axhline(0, color="#728196", lw=.8)
        for i, (group, color) in enumerate(zip(GROUPS, COLORS)):
            values = [r[key] for r in data["groups"][group]]
            positions = i + np.linspace(-.17, .17, len(values))
            ax.scatter(positions, values, color=color, s=20, zorder=3, edgecolors="white", lw=.4)
            ax.hlines(np.mean(values), i-.29, i+.29, color=color, lw=1.6)
        ax.set_xticks(range(3), ["WaveNet", "+ Attention", "Held-out"])
        ax.set_xlim(-.48, 2.48)
        ax.set_title(title, color="#182F49", fontsize=10)
        ax.margins(y=.15)
    fig.savefig("report/coherence.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
