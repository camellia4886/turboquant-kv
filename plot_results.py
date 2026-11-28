"""Render the Qwen3 error comparison figure from raw benchmark CSV rows."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


STYLES = {
    "uniform": ("Symmetric uniform", "#9B4A31", "o"),
    "uniform_rotated": ("Uniform + rotation", "#4B6596", "s"),
    "turboquant_mse": ("TurboQuant-MSE", "#086E63", "D"),
}


def render(metrics: Path, out: Path) -> None:
    with metrics.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["source"] == "qwen"]
    bits = sorted({int(row["bits"]) for row in rows if row["method"] in STYLES})
    if not bits or 4 not in bits:
        raise ValueError("The comparison figure requires a Qwen run including 4-bit results")

    def values(method, bit, scope):
        return [
            float(row["output_rrmse"])
            for row in rows
            if row["method"] == method and int(row["bits"]) == bit and row["scope"] == scope
        ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": "#263545",
        "axes.labelcolor": "#263545", "xtick.color": "#263545", "ytick.color": "#263545",
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.55))
    fig.subplots_adjust(left=0.093, right=0.978, bottom=0.22, top=0.73, wspace=0.35)
    fig.text(0.093, 0.945, "KV-cache quantization on Qwen3-0.6B", fontsize=19, weight="bold")
    fig.text(0.093, 0.883, "Layer 12 (zero-based) · 3 prompts · CPU evaluation", color="#526175")

    scopes = ("k", "v", "kv")
    x = np.arange(len(scopes))
    offsets = np.array([-0.23, 0, 0.23])
    handles = []
    for offset, (method, (label, color, marker)) in zip(offsets, STYLES.items()):
        y = [mean(values(method, bit, "kv")) for bit in bits]
        handle, = left.plot(bits, y, label=label, color=color, marker=marker, linewidth=2)
        handles.append(handle)
        right.bar(x + offset, [mean(values(method, 4, scope)) for scope in scopes],
                  width=0.20, color=color, alpha=0.92)

    for axis in (left, right):
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.28)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#B3BDC7")
        axis.tick_params(axis="both", length=0)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    left.set_title("Output error across bit widths", loc="left", fontweight="bold", pad=10)
    left.set_xticks(bits)
    left.set_xlabel("Bits per stored code")
    left.set_ylabel("Output relative RMSE")
    left.set_ylim(bottom=0)
    right.set_title("Four-bit error by quantized tensor", loc="left", fontweight="bold", pad=10)
    right.set_xticks(x, ["K only", "V only", "K and V"])
    right.set_ylabel("Output relative RMSE")
    right.set_ylim(bottom=0)
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.085, 0.055), ncol=3, frameon=False)
    fig.text(0.093, 0.038, "Mean across prompts and, for rotated methods, three rotation seeds.",
             fontsize=8.5, color="#526175")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("results/metrics.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/qwen3-comparison.png"))
    options = parser.parse_args()
    render(options.metrics, options.out)
