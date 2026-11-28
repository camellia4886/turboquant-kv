"""Compare packed KV quantizers on synthetic and captured Qwen3 attention."""

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from attention import AttentionSample, attention, relative_rmse
from quantization import VectorQuantizer


METHODS = ("uniform", "uniform_rotated", "turboquant_mse")
SCOPES = ("k", "v", "kv")


def synthetic_samples(lengths: list[int]) -> list[AttentionSample]:
    samples = []
    for length in lengths:
        rng = np.random.default_rng(2026 + length)
        count = min(24, length)
        positions = np.arange(length - count, length)
        q = rng.standard_normal((4, count, 128), dtype=np.float32)
        k = rng.standard_normal((2, length, 128), dtype=np.float32)
        v = rng.standard_normal(k.shape, dtype=np.float32)
        samples.append(AttentionSample("gaussian", q, k, v, positions))
        factors = np.ones(128, dtype=np.float32)
        factors[::16] = 8
        samples.append(AttentionSample("outliers", q, k * factors, v * factors, positions))
    return samples


def captured_samples(path: Path) -> tuple[dict, list[AttentionSample]]:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        samples = []
        for case in metadata["cases"]:
            name = case["name"]
            q, k, v, positions, reference = (
                archive[f"{name}_{field}"] for field in ("q", "k", "v", "positions", "reference")
            )
            _, output, _ = attention(q, k, v, positions)
            if relative_rmse(output, reference) > 1e-5:
                raise ValueError(f"Fixture {name} does not match Transformers eager attention")
            samples.append(AttentionSample(name, q, k, v, positions))
    return metadata, samples


def time_ms(operation, repeats: int) -> float | None:
    if repeats == 0:
        return None
    operation()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        operation()
        times.append((perf_counter() - start) * 1000)
    return statistics.median(times)


def evaluate(sample: AttentionSample, source: str, args: argparse.Namespace):
    ref_scores, ref_output, valid = attention(sample.q, sample.k, sample.v, sample.positions)
    fp16_bytes = (sample.k.size + sample.v.size) * np.dtype(np.float16).itemsize

    def row(method, bits, seed, scope, k, v, cache_bytes, state_bytes, encode_ms=None, decode_ms=None):
        scores, output, _ = attention(sample.q, k, v, sample.positions)
        return {
            "source": source,
            "sample": sample.name,
            "tokens": sample.k.shape[1],
            "query_tokens": sample.q.shape[1],
            "method": method,
            "bits": bits,
            "rotation_seed": seed,
            "scope": scope,
            "score_rrmse": relative_rmse(scores[:, valid], ref_scores[:, valid]),
            "output_rrmse": relative_rmse(output, ref_output),
            "cache_bytes": cache_bytes,
            "fp16_cache_bytes": fp16_bytes,
            "decoder_state_bytes": state_bytes,
            "encode_ms": encode_ms,
            "decode_ms": decode_ms,
        }

    yield row(
        "fp16", 16, None, "kv", sample.k.astype(np.float16).astype(np.float32),
        sample.v.astype(np.float16).astype(np.float32), fp16_bytes, 0,
    )
    for bits in args.bits:
        for method in METHODS:
            seeds = [None] if method == "uniform" else args.seeds
            for seed in seeds:
                quantizer = VectorQuantizer(method, bits, sample.k.shape[-1], seed)
                keys = quantizer.encode(sample.k)
                values = quantizer.encode(sample.v)
                reconstructed_k = quantizer.decode(keys)
                reconstructed_v = quantizer.decode(values)
                encode_ms = time_ms(
                    lambda: (quantizer.encode(sample.k), quantizer.encode(sample.v)),
                    args.timing_repeats,
                )
                decode_ms = time_ms(
                    lambda: (quantizer.decode(keys), quantizer.decode(values)),
                    args.timing_repeats,
                )
                for scope in SCOPES:
                    quantize_k, quantize_v = "k" in scope, "v" in scope
                    k = reconstructed_k if quantize_k else sample.k
                    v = reconstructed_v if quantize_v else sample.v
                    cache_bytes = (keys.nbytes if quantize_k else k.nbytes)
                    cache_bytes += values.nbytes if quantize_v else v.nbytes
                    yield row(
                        method, bits, seed, scope, k, v, cache_bytes,
                        quantizer.decoder_state_bytes,
                        encode_ms if scope == "kv" else None,
                        decode_ms if scope == "kv" else None,
                    )


def run(args: argparse.Namespace) -> None:
    samples = []
    capture_metadata = None
    fixture_sha256 = None
    if args.source in ("all", "synthetic"):
        samples.extend(("synthetic", sample) for sample in synthetic_samples(args.lengths))
    if args.source in ("all", "qwen"):
        capture_metadata, real_samples = captured_samples(args.fixture)
        samples.extend(("qwen", sample) for sample in real_samples)
        with args.fixture.open("rb") as stream:
            fixture_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()

    rows = []
    for source, sample in samples:
        rows.extend(evaluate(sample, source, args))
        print(f"{source}/{sample.name}: {sample.k.shape[1]} tokens, {len(rows)} rows total", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta = {
        "manifest_version": 1,
        "source": args.source,
        "bits": args.bits,
        "rotation_seeds": args.seeds,
        "synthetic_context_lengths": args.lengths,
        "timing_repeats": args.timing_repeats,
        "total_trials": len(rows),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cpu": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or platform.machine(),
        "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "omp_threads": os.environ.get("OMP_NUM_THREADS"),
        "fixture_sha256": fixture_sha256,
        "capture": capture_metadata,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {args.out / 'metrics.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("all", "synthetic", "qwen"), default="all")
    parser.add_argument("--fixture", type=Path, default=Path("data/qwen3_layer12.npz"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--bits", type=int, nargs="+", choices=(2, 3, 4), default=[2, 3, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 31])
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--timing-repeats", type=int, default=5, help="Set 0 to skip local timings")
    args = parser.parse_args()
    if min(args.lengths) < 1 or min(args.seeds) < 0 or args.timing_repeats < 0:
        parser.error("Lengths must be positive and seeds and timing repetitions nonnegative")
    if any(len(values) != len(set(values)) for values in (args.bits, args.seeds, args.lengths)):
        parser.error("List values must be unique")
    if args.source != "synthetic" and not args.fixture.is_file():
        parser.error(f"Missing tensor fixture {args.fixture}. Run extract_qwen.py or use --source synthetic")
    return args


if __name__ == "__main__":
    run(parse_args())
