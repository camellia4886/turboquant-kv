"""Measure actual Qwen3 autoregressive KV cache variants on WikiText-2."""

import argparse
import csv
import json
import math
import os
import platform
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import pyarrow.parquet as parquet
import torch
import transformers
from huggingface_hub import hf_hub_download

from extract_qwen import CHECKPOINT_SHA256, MODEL_ID, MODEL_REVISION, sha256
from inference_cache import MODES, setup_cache
from run_inference import forward_last, load_qwen


DATASET = "Salesforce/wikitext"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
TEST_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
TEST_SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"


def read_test_tokens(tokenizer, file: Path | None) -> torch.Tensor:
    if file is None:
        file = Path(hf_hub_download(DATASET, TEST_FILE, repo_type="dataset", revision=DATASET_REVISION))
    if sha256(file) != TEST_SHA256:
        raise ValueError("The dataset file does not match the pinned WikiText-2 raw test split")
    paragraphs = parquet.read_table(file, columns=["text"]).column("text").to_pylist()
    text = "\n".join(paragraphs)
    ids = tokenizer.backend_tokenizer.encode(text, add_special_tokens=False).ids
    return torch.tensor(ids, dtype=torch.long)


@torch.inference_mode()
def test_window(model, setup, prefix, inputs, targets) -> tuple[list[dict], list[int], dict]:
    model.set_attn_implementation(setup.attention_backend)
    capacity = prefix.numel() + inputs.numel()
    cache = setup.create(model.config, capacity)
    start = perf_counter()
    forward_last(model, prefix.unsqueeze(0), cache)
    prefill_ms = (perf_counter() - start) * 1000
    steps = []
    predictions = []
    for idx in range(inputs.numel()):
        token = inputs[idx : idx + 1].unsqueeze(0)
        target = targets[idx]
        start = perf_counter()
        logits = forward_last(model, token, cache)[0]
        latency_ms = (perf_counter() - start) * 1000
        choice = int(logits.argmax())
        nll = float(torch.logsumexp(logits, dim=0) - logits[target])
        if not math.isfinite(nll):
            raise RuntimeError(f"Non-finite NLL at decode step {idx}")
        predictions.append(choice)
        steps.append({"step": idx, "nll": nll, "top1_hit": int(choice == target), "decode_ms": latency_ms})
    if any(layer.get_seq_length() != capacity for layer in cache.layers):
        raise RuntimeError("Every decoder layer must cache every evaluated token")
    payload, shared = setup.storage_bytes(cache)
    window = {
        "prefill_ms": prefill_ms,
        "resident_kv_bytes": payload,
        "shared_decoder_bytes": shared,
        "final_cached_tokens": capacity,
    }
    return steps, predictions, window


def summarize(step_rows: list[dict], window_rows: list[dict]) -> list[dict]:
    summary = []
    for mode, context in dict.fromkeys((r["mode"], r["context"]) for r in step_rows):
        steps = [r for r in step_rows if (r["mode"], r["context"]) == (mode, context)]
        windows = [r for r in window_rows if (r["mode"], r["context"]) == (mode, context)]
        baseline = [r for r in step_rows if r["mode"] == "fp32" and r["context"] == context]
        nll = mean(r["nll"] for r in steps)
        baseline_nll = mean(r["nll"] for r in baseline)
        p50, p95 = np.percentile([r["decode_ms"] for r in steps], [50, 95])
        payload = windows[0]["resident_kv_bytes"]
        shared = windows[0]["shared_decoder_bytes"]
        if any(r["resident_kv_bytes"] != payload or r["shared_decoder_bytes"] != shared for r in windows):
            raise RuntimeError("Identical cache shapes must use the same storage")
        summary.append({
            "mode": mode,
            "context": context,
            "windows": len(windows),
            "scored_tokens": len(steps),
            "mean_nll": nll,
            "delta_nll_vs_fp32": nll - baseline_nll,
            "perplexity": math.exp(nll),
            "next_token_top1_rate": mean(r["top1_hit"] for r in steps),
            "agreement_with_fp32": mean(r["matches_fp32"] for r in steps),
            "decode_p50_ms": float(p50),
            "decode_p95_ms": float(p95),
            "prefill_median_ms": float(np.median([r["prefill_ms"] for r in windows])),
            "resident_kv_bytes": payload,
            "shared_decoder_bytes": shared,
            "total_cache_bytes": payload + shared,
        })
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> None:
    tokenizer, model = load_qwen(args.model_dir, args.threads)
    tokens = read_test_tokens(tokenizer, args.dataset_file)
    max_context = max(args.contexts)
    if tokens.numel() <= max_context + args.steps + args.windows:
        raise ValueError("Insufficient test tokens for the requested experiment")
    # Each context length ends at the same anchor and predicts the same targets.
    anchors = np.linspace(max_context, tokens.numel() - args.steps - 1, args.windows + 2, dtype=int)[1:-1]
    if args.windows > 1 and np.min(np.diff(anchors)) < max_context + args.steps:
        raise ValueError("Too many windows to keep the sampled text regions disjoint")
    setups = {mode: setup_cache(mode, model.config.head_dim, args.seed) for mode in args.modes}
    print(f"Loaded {tokens.numel()} WikiText-2 tokens and {len(model.model.layers)} decoder layers.", flush=True)
    for setup in setups.values():
        test_window(model, setup, tokens[:16], tokens[16:18], tokens[17:19])

    step_rows = []
    window_rows = []
    other_modes = [mode for mode in setups if mode != "fp32"]
    for window_idx, anchor in enumerate(anchors):
        inputs = tokens[anchor : anchor + args.steps]
        targets = tokens[anchor + 1 : anchor + 1 + args.steps]
        shift = window_idx % max(1, len(other_modes))
        for context in args.contexts:
            prefix = tokens[anchor - context : anchor]
            reference_ids = None
            for mode in ["fp32", *other_modes[shift:], *other_modes[:shift]]:
                steps, choices, window = test_window(model, setups[mode], prefix, inputs, targets)
                if mode == "fp32":
                    reference_ids = choices
                ids = {"mode": mode, "context": context, "window": window_idx, "anchor": int(anchor)}
                for step, chosen, reference in zip(steps, choices, reference_ids, strict=True):
                    step_rows.append({**ids, **step, "matches_fp32": int(chosen == reference)})
                window_rows.append({**ids, **window})
                print(
                    f"{window_idx + 1}/{len(anchors)} context={context:>4} {mode:>12} "
                    f"NLL={mean(row['nll'] for row in steps):.3f} "
                    f"decode={mean(row['decode_ms'] for row in steps):.1f}ms/token",
                    flush=True,
                )
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "decode_steps.csv", step_rows)
    write_csv(args.out / "windows.csv", window_rows)
    write_csv(args.out / "summary.csv", summarize(step_rows, window_rows))
    metadata = {
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "checkpoint_sha256": CHECKPOINT_SHA256, "layers": len(model.model.layers),
        "dataset_id": DATASET, "dataset_revision": DATASET_REVISION, "dataset_file": TEST_FILE,
        "dataset_sha256": TEST_SHA256, "dataset_tokens": tokens.numel(),
        "contexts": args.contexts, "anchors": anchors.tolist(), "steps": args.steps, "modes": list(setups),
        "rotation_seed": args.seed, "torch_threads": torch.get_num_threads(),
        "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "cpu": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or platform.machine(),
        "platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--dataset-file", type=Path)
    parser.add_argument("--contexts", type=int, nargs="+", default=[128, 512, 1024])
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument("--out", type=Path, default=Path("results/inference"))
    args = parser.parse_args()
    if min(*args.contexts, args.windows, args.steps, args.threads) < 1 or args.seed < 0:
        parser.error("Contexts, windows, steps and threads must be positive; seed must be nonnegative")
    if "fp32" not in args.modes:
        parser.error("Include fp32 as the comparison baseline")
    if len(set(args.modes)) != len(args.modes) or len(set(args.contexts)) != len(args.contexts):
        parser.error("The modes and context lengths must be unique")
    run(args)
