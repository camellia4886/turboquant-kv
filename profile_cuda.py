"""CUDA-event attribution for cache and attention stages during Qwen3 decode."""

import argparse
from collections import defaultdict
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import AttentionInterface
from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS

from cuda_cache import CudaCacheSetup, CudaCodec, CudaMixedLayer
from evaluate_inference import read_test_tokens, write_csv
from run_inference import forward_last, load_qwen


DEVICE = torch.device("cuda:0")


class StageEvents:
    def __init__(self):
        self.events = defaultdict(list)
        self.enabled = False

    def wrap(self, name, fn):
        @wraps(fn)
        def measured(*args, **kwargs):
            if not self.enabled:
                return fn(*args, **kwargs)
            first = torch.cuda.Event(enable_timing=True)
            last = torch.cuda.Event(enable_timing=True)
            first.record()
            result = fn(*args, **kwargs)
            last.record()
            self.events[name].append((first, last))
            return result

        return measured

    def measurements(self):
        torch.cuda.synchronize(DEVICE)
        rows = {name: sum(first.elapsed_time(last) for first, last in calls)
                for name, calls in self.events.items()}
        self.events.clear()
        return rows


@torch.inference_mode()
def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA PyTorch runtime is required")
    tokenizer, model = load_qwen(args.model_dir, threads=4, device=str(DEVICE))
    source = read_test_tokens(tokenizer, args.dataset_file)
    anchor = max(args.contexts) + 2048
    if anchor + args.steps > len(source):
        raise ValueError("The input is too short for the requested profile")
    rows = []
    decode_peaks = {}
    for mode in args.modes:
        setup = CudaCacheSetup(mode, model.config, DEVICE)
        model.set_attn_implementation(setup.backend)
        # Warm model and optional GPU compilation outside the measured runs.
        warm_cache = setup.create(34)
        forward_last(model, source[:33].unsqueeze(0).to(DEVICE), warm_cache)
        forward_last(model, source[33:34].unsqueeze(0).to(DEVICE), warm_cache)
        torch.cuda.synchronize(DEVICE)
        del warm_cache

        probe = StageEvents()
        attention = ALL_ATTENTION_FUNCTIONS[setup.backend]
        AttentionInterface.register(setup.backend, probe.wrap("attention_ms", attention))
        forward = probe.wrap("forward_ms", forward_last)
        try:
            with (
                patch.object(CudaCodec, "pack", probe.wrap("encode_v_ms", CudaCodec.pack)),
                patch.object(CudaMixedLayer, "restore_values",
                             probe.wrap("reconstruct_v_ms", CudaMixedLayer.restore_values)),
                patch.object(CudaMixedLayer, "update", probe.wrap("cache_update_ms", CudaMixedLayer.update)),
            ):
                for context in args.contexts:
                    cache = setup.create(context + args.steps)
                    prefix = source[anchor - context:anchor].unsqueeze(0).to(DEVICE)
                    inputs = source[anchor:anchor + args.steps].unsqueeze(0).to(DEVICE)
                    forward_last(model, prefix, cache)
                    torch.cuda.synchronize(DEVICE)
                    torch.cuda.reset_peak_memory_stats(DEVICE)
                    probe.enabled = True
                    for step in range(args.steps):
                        forward(model, inputs[:, step:step + 1], cache)
                        timing = probe.measurements()
                        rows.append({"mode": mode, "context": context, "step": step, **timing})
                    probe.enabled = False
                    decode_peaks[mode, context] = round(torch.cuda.max_memory_allocated(DEVICE) / 2**20, 3)
                    del cache
        finally:
            AttentionInterface.register(setup.backend, attention)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "profile_steps.csv", rows)
    fields = ("forward_ms", "cache_update_ms", "encode_v_ms", "reconstruct_v_ms", "attention_ms")
    summary = []
    for context in args.contexts:
        for mode in args.modes:
            matched = [r for r in rows if r["mode"] == mode and r["context"] == context]
            medians = {name: round(float(np.median([r[name] for r in matched])), 4) for name in fields}
            summary.append({"mode": mode, "context": context, "steps": len(matched), **medians,
                            "decode_peak_allocated_mib": decode_peaks[mode, context]})
            print(f"{mode} context={context}: {medians}", flush=True)
    write_csv(args.out / "profile_summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--dataset-file", type=Path)
    parser.add_argument("--contexts", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--modes", nargs="+", choices=("fp16_k_tq4_v", "fp16_k_tq4_v_fused"),
                        default=["fp16_k_tq4_v"])
    parser.add_argument("--out", type=Path, default=Path("results/cuda-fused"))
    args = parser.parse_args()
    if (min(*args.contexts, args.steps) < 1 or len(args.contexts) != len(set(args.contexts))
            or len(args.modes) != len(set(args.modes))):
        parser.error("Expected positive counts, unique context lengths and unique modes")
    run(args)
