"""Plot the memory, quality and latency trade-offs from the decoder benchmark."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODES = {
    "fp32": ("FP32", "#586677", "o"),
    "fp16": ("FP16", "#688BA4", "s"),
    "int4": ("Uniform INT4", "#A7603A", "d"),
    "tq4_inverse": ("TQ4 inverse", "#8A657F", "^"),
    "tq4_rotated": ("TQ4 rotated", "#11776A", "D"),
    "fp16_k_tq4_v": ("FP16 K / TQ4 V", "#335CA0", "v"),
}


def plot(summary: Path, output: Path) -> None:
    with summary.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Expected decoder benchmark rows")
    contexts = sorted({int(row["context"]) for row in rows})
    by_key = {(row["mode"], int(row["context"])): row for row in rows}
    longest = contexts[-1]
    modes = [mode for mode in MODES if (mode, longest) in by_key]
    names = [MODES[mode][0] for mode in modes]
    colors = [MODES[mode][1] for mode in modes]
    selected = [by_key[mode, longest] for mode in modes]
    indices = np.arange(len(modes))

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": "#253346",
        "axes.labelcolor": "#253346", "xtick.color": "#253346", "ytick.color": "#253346",
    })
    fig = plt.figure(figsize=(13.0, 5.3))
    outer = fig.add_gridspec(1, 3, width_ratios=[1.05, 0.95, 1.35])
    memory, quality, latency = (fig.add_subplot(outer[0, i]) for i in range(3))
    fig.subplots_adjust(left=0.125, right=0.976, bottom=0.24, top=0.79, wspace=0.50)
    fig.text(0.125, 0.919, "Qwen3-0.6B CPU decoding with a packed KV cache", fontsize=18, weight="bold")
    count = selected[0]["scored_tokens"]
    cached_tokens = longest + int(count) // int(selected[0]["windows"])
    fig.text(0.125, 0.863, f"WikiText-2 raw test split · teacher-forced · {count} scored tokens per context",
             color="#526175")

    memory.barh(indices, [int(row["total_cache_bytes"]) / 2**20 for row in selected], color=colors)
    quality.barh(indices, [float(row["delta_nll_vs_fp32"]) for row in selected], color=colors)
    quality.axvline(0, color="#596676", linewidth=0.8, zorder=0)
    memory.set_yticks(indices, names)
    quality.set_yticks(indices, [])
    memory.invert_yaxis()
    quality.invert_yaxis()
    memory.set_title(f"Cache at {cached_tokens:,} total tokens", loc="left", fontweight="bold")
    memory.set_xlabel("MiB, including shared decoder state")
    quality.set_title(f"NLL change at {longest} tokens", loc="left", fontweight="bold")
    quality.set_xlabel("Δ NLL vs FP32, nats/token")

    for mode in modes:
        label, color, marker = MODES[mode]
        latency.plot(contexts, [float(by_key[mode, c]["decode_p50_ms"]) for c in contexts],
                     label=label, color=color, marker=marker, linewidth=1.7)
    latency.set_title("Model forward latency", loc="left", fontweight="bold")
    latency.set_xlabel("Prefill context tokens")
    latency.set_ylabel("Decode p50, ms/token")
    latency.set_xticks(contexts)
    latency.set_ylim(bottom=0)

    for axis in (memory, quality, latency):
        axis.set_axisbelow(True)
        axis.grid(axis="y" if axis is latency else "x", alpha=0.24)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#AEB7C1")
        axis.tick_params(length=0)
    fig.legend(*latency.get_legend_handles_labels(), loc="lower left",
               bbox_to_anchor=(0.115, 0.055), ncol=3, frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("results/inference/summary.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/inference/comparison.png"))
    args = parser.parse_args()
    plot(args.summary, args.out)
