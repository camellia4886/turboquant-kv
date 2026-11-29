"""Sequential A/B test of native and packed KV caches on one local CUDA GPU."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
from transformers import TextStreamer

from cuda_cache import BASELINE_MODES, FUSED_MODE, MODES, CudaCacheSetup
from evaluate_inference import DATASET, DATASET_REVISION, read_test_tokens, write_csv
from extract_qwen import MODEL_ID, MODEL_REVISION
from run_inference import forward_last, load_qwen


DEVICE = torch.device("cuda:0")
MIB = 1024 ** 2
DEMO_PROMPT = "用三句话解释大语言模型的 KV Cache，以及为什么长对话会消耗更多显存。"


@torch.inference_mode()
def measure_window(model, setup, prefix, inputs, targets) -> tuple[dict, list[dict]]:
    model.set_attn_implementation(setup.backend)
    capacity = prefix.shape[-1] + inputs.shape[-1]
    cache = setup.create(capacity)
    torch.cuda.synchronize(DEVICE)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    start = perf_counter()
    prefill = forward_last(model, prefix, cache)
    prefill.argmax(dim=-1)
    torch.cuda.synchronize(DEVICE)
    first_ms = (perf_counter() - start) * 1000
    del prefill
    steps = []
    for index in range(inputs.shape[-1]):
        # Synchronize at token boundaries to measure host-visible streaming latency.
        torch.cuda.synchronize(DEVICE)
        start = perf_counter()
        logits = forward_last(model, inputs[:, index:index + 1], cache)[0]
        predicted = logits.argmax()
        torch.cuda.synchronize(DEVICE)
        decode_ms = (perf_counter() - start) * 1000
        target = targets[index]
        logits = logits.float()
        nll = float(torch.logsumexp(logits, dim=0) - logits.gather(0, target.view(1))[0])
        if not math.isfinite(nll):
            raise RuntimeError(f"Invalid next-token NLL at step {index}")
        steps.append({"step": index, "decode_ms": decode_ms, "nll": nll, "predicted": int(predicted)})
    if len(cache.layers) != model.config.num_hidden_layers or any(
        layer.get_seq_length() != capacity for layer in cache.layers
    ):
        raise RuntimeError("The full model did not populate all cache layers")
    return {
        "first_token_ms": first_ms,
        "cache_bytes": setup.storage_bytes(cache),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(DEVICE),
    }, steps


@torch.inference_mode()
def generate_demo(tokenizer, model, setups: dict, prompt: str, limit: int, stream: bool) -> list[dict]:
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False, return_tensors="pt",
    ).to(DEVICE)
    stop = model.generation_config.eos_token_id
    stop = set(stop if isinstance(stop, list) else [stop])
    rows = []
    for mode, setup in setups.items():
        streamer = TextStreamer(tokenizer, skip_special_tokens=True) if stream else None
        if streamer:
            print(f"\n[{mode}]", flush=True)
        model.set_attn_implementation(setup.backend)
        cache = setup.create(prefix.shape[-1] + limit - 1)
        input_ids = prefix
        generated = []
        timings = []
        for _ in range(limit):
            start = perf_counter()
            logits = forward_last(model, input_ids, cache)
            input_ids = logits.argmax(dim=-1, keepdim=True)
            token = int(input_ids.item())
            timings.append((perf_counter() - start) * 1000)
            if token in stop:
                break
            generated.append(token)
            if streamer:
                streamer.put(torch.tensor([token]))
        if streamer:
            streamer.end()
        rows.append({
            "mode": mode,
            "generated_tokens": len(generated),
            "first_token_ms": timings[0],
            "median_decode_ms": median(timings[1:]) if len(timings) > 1 else None,
            "text": tokenizer.decode(generated, skip_special_tokens=True),
        })
    return rows


def run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch environment")
    properties = torch.cuda.get_device_properties(DEVICE)
    print(f"{properties.name}, CUDA {torch.version.cuda}, VRAM {properties.total_memory / MIB:.0f} MiB",
          flush=True)
    tokenizer, model = load_qwen(args.model_dir, threads=4, device=str(DEVICE))
    setups = {mode: CudaCacheSetup(mode, model.config, DEVICE) for mode in args.modes}
    tokens = read_test_tokens(tokenizer, args.dataset_file)
    max_context = max(args.contexts)
    if tokens.numel() <= max_context + args.steps + args.windows:
        raise ValueError("Insufficient test tokens for the requested experiment")
    anchors = np.linspace(max_context, tokens.numel() - args.steps - 1, args.windows + 2, dtype=int)[1:-1]
    if len(anchors) > 1 and np.min(np.diff(anchors)) < max_context + args.steps:
        raise ValueError("Requested windows overlap. Use fewer windows or shorter contexts.")
    for setup in setups.values():
        measure_window(
            model, setup, tokens[:64].unsqueeze(0).to(DEVICE),
            tokens[64:66].unsqueeze(0).to(DEVICE), tokens[65:67].to(DEVICE),
        )

    step_rows = []
    window_rows = []
    for window_index, anchor in enumerate(anchors):
        inputs = tokens[anchor:anchor + args.steps].unsqueeze(0).to(DEVICE)
        targets = tokens[anchor + 1:anchor + args.steps + 1].to(DEVICE)
        for context in args.contexts:
            prefix = tokens[anchor - context:anchor].unsqueeze(0).to(DEVICE)
            offset = window_index % len(args.modes)
            modes = args.modes[offset:] + args.modes[:offset]
            measurements = {}
            for mode in modes:
                window, steps = measure_window(model, setups[mode], prefix, inputs, targets)
                measurements[mode] = steps
                window_rows.append({"mode": mode, "context": context, "window": window_index, **window})
                print(f"context={context:>4} window={window_index + 1} {mode:>12} "
                      f"decode p50={median(row['decode_ms'] for row in steps):.2f} ms",
                      flush=True)
            for mode in args.modes:
                for index, (step, base) in enumerate(zip(measurements[mode], measurements["fp16"], strict=True)):
                    row = {
                        "mode": mode, "context": context, "window": window_index,
                        "step": step["step"], "decode_ms": step["decode_ms"], "nll": step["nll"],
                        "matches_fp16": int(step["predicted"] == base["predicted"]),
                    }
                    if "fp16_k_tq4_v" in measurements:
                        mixed = measurements["fp16_k_tq4_v"][index]
                        row["matches_original_mixed"] = int(step["predicted"] == mixed["predicted"])
                        row["nll_delta_vs_original_mixed"] = step["nll"] - mixed["nll"]
                    step_rows.append(row)

    summary = []
    for context in args.contexts:
        for mode in args.modes:
            matching = [row for row in step_rows if row["mode"] == mode and row["context"] == context]
            cases = [row for row in window_rows if row["mode"] == mode and row["context"] == context]
            p50, p95 = np.percentile([row["decode_ms"] for row in matching], [50, 95])
            row = {
                "mode": mode, "context": context, "scored_tokens": len(matching),
                "first_token_p50_ms": median(row["first_token_ms"] for row in cases),
                "decode_p50_ms": float(p50), "decode_p95_ms": float(p95),
                "decode_tokens_per_sec": 1000 / mean(row["decode_ms"] for row in matching),
                "cache_mib": mean(row["cache_bytes"] for row in cases) / MIB,
                "peak_allocated_mib": max(row["peak_allocated_bytes"] for row in cases) / MIB,
                "perplexity": math.exp(mean(row["nll"] for row in matching)),
                "agreement_with_fp16": mean(row["matches_fp16"] for row in matching),
            }
            if "matches_original_mixed" in matching[0]:
                row["agreement_with_original_mixed"] = mean(r["matches_original_mixed"] for r in matching)
                row["max_abs_nll_delta_vs_original_mixed"] = max(
                    abs(r["nll_delta_vs_original_mixed"]) for r in matching
                )
            summary.append(row)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "decode_steps.csv", step_rows)
    write_csv(args.out / "windows.csv", window_rows)
    write_csv(args.out / "summary.csv", summary)
    demo = generate_demo(tokenizer, model, setups, args.prompt, args.demo_tokens, args.stream_demo)
    metadata = {
        "gpu": properties.name, "vram_bytes": properties.total_memory, "torch": torch.__version__,
        "cuda": torch.version.cuda, "model": MODEL_ID, "model_revision": MODEL_REVISION,
        "weight_dtype": "float16", "backend": "PyTorch SDPA", "dataset": DATASET,
        "dataset_revision": DATASET_REVISION, "anchors": anchors.tolist(),
        "contexts": args.contexts, "steps": args.steps, "modes": args.modes, "demo_prompt": args.prompt,
        "demo": demo,
    }
    if FUSED_MODE in args.modes:
        import cupy

        metadata["cupy"] = cupy.__version__
    (args.out / "manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--dataset-file", type=Path)
    parser.add_argument("--contexts", type=int, nargs="+", default=[512, 2048, 4096])
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(BASELINE_MODES))
    parser.add_argument("--windows", type=int, default=3)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--prompt", default=DEMO_PROMPT)
    parser.add_argument("--demo-tokens", type=int, default=48)
    parser.add_argument("--stream-demo", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/cuda"))
    args = parser.parse_args()
    if min(*args.contexts, args.windows, args.steps, args.demo_tokens) < 1 or (
        len(args.contexts) != len(set(args.contexts))
    ):
        parser.error("Use positive counts and unique context lengths")
    if "fp16" not in args.modes or len(args.modes) != len(set(args.modes)):
        parser.error("Select unique modes that include the fp16 reference")
    run(args)
