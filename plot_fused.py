"""Plot the end-to-end decode comparison and GPU attribution."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cuda_cache import BASELINE_MODES, FUSED_MODE


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return {(row["mode"], int(row["context"])): row for row in csv.DictReader(file)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/cuda-fused"))
    args = parser.parse_args()
    folder = args.results
    results = read(folder / "summary.csv")
    phases = read(folder / "profile_summary.csv")
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    fp16, mixed = BASELINE_MODES
    styles = {
        fp16: ("Native FP16", "#8494A8", "s"),
        mixed: ("Original packed V", "#B46A39", "D"),
        FUSED_MODE: ("Fused packed V", "#187A6B", "o"),
    }
    contexts = sorted({context for _, context in results})
    profiled_contexts = sorted({context for _, context in phases})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.55))
    fig.subplots_adjust(left=0.105, right=0.97, top=0.72, bottom=0.19, wspace=0.34)
    for mode, (name, color, marker) in styles.items():
        y = [float(results[mode, c]["decode_tokens_per_sec"]) for c in contexts]
        left.plot(contexts, y, label=name, color=color, marker=marker, linewidth=2)
    left.set_xticks(contexts, [f"{context:,}" for context in contexts])
    left.set_title("End-to-end decode", loc="left", fontweight="bold", fontsize=11, pad=9)
    left.set_xlabel("Prefix tokens")
    left.set_ylabel("Output tokens / second")
    for index, mode in enumerate((mixed, FUSED_MODE)):
        values = [float(phases[mode, context]["reconstruct_v_ms"]) for context in profiled_contexts]
        positions = [i + (index - 0.5) * 0.34 for i in range(len(profiled_contexts))]
        bars = right.bar(positions, values, width=0.29, color=styles[mode][1])
        right.bar_label(bars, labels=[f"{x:.2f}" for x in values], padding=4, fontsize=9)
    right.set_xticks(range(len(profiled_contexts)), [f"{c:,}" for c in profiled_contexts])
    right.set_ylim(0, max(float(r["reconstruct_v_ms"]) for r in phases.values()) * 1.20)
    right.set_title("Historical V reconstruction", loc="left", fontweight="bold", fontsize=11, pad=9)
    right.set_xlabel("Prefix tokens")
    right.set_ylabel("Median ms / decode step")
    for axis in (left, right):
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    fig.legend(*left.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.985, 0.96),
               frameon=False, fontsize=9)
    fig.text(0.045, 0.91, "CUDA fusion for packed KV cache", fontsize=17, fontweight="bold")
    gpu = meta["gpu"].removeprefix("NVIDIA GeForce ")
    model = meta["model"].rsplit("/", 1)[-1]
    fig.text(0.045, 0.853, f"{model} FP16  ·  {gpu}", fontsize=9, color="#555555")
    fig.text(0.045, 0.058, "Throughput and CUDA-event attribution were measured in separate runs.",
             fontsize=9, color="#555555")
    fig.savefig(folder / "comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
