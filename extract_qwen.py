"""Export real Qwen3 tensors from the Transformers eager attention path."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from attention import attention, relative_rmse


MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "167b8104f88905a951069f5f95f9776908da5f68"
CHECKPOINT_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export(args: argparse.Namespace) -> None:
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer
    from transformers.models.qwen3 import modeling_qwen3

    torch.set_num_threads(args.threads)
    source = str(args.model_dir.resolve()) if args.model_dir else MODEL_ID
    options = {"local_files_only": True} if args.model_dir else {"revision": MODEL_REVISION}
    if args.model_dir and sha256(args.model_dir / "model.safetensors") != CHECKPOINT_SHA256:
        raise ValueError("Local weights do not match the published Qwen3-0.6B checkpoint")
    print(f"Loading {source} on CPU", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModel.from_pretrained(
        source, dtype=torch.float32, attn_implementation="eager",
        use_safetensors=True, **options,
    ).eval()
    if model.config.model_type != "qwen3":
        raise ValueError("The capture expects a Qwen3 decoder")
    if not 0 <= args.layer < model.config.num_hidden_layers:
        raise ValueError("Layer index exceeds the model depth")

    capture = {}
    eager = modeling_qwen3.eager_attention_forward

    def capture_attention(module, query, key, value, attention_mask, **kwargs):
        output, weights = eager(module, query, key, value, attention_mask, **kwargs)
        if module.layer_idx == args.layer:
            # Trailing query tokens are enough to measure the full causal span.
            capture.update(
                q=query[0, :, -args.queries:].float().cpu().contiguous().numpy(),
                k=key[0].float().cpu().contiguous().numpy(),
                v=value[0].float().cpu().contiguous().numpy(),
                reference=output[0, -args.queries:].transpose(0, 1).float().cpu().contiguous().numpy(),
            )
        return output, weights

    payload = {}
    cases = []
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    modeling_qwen3.eager_attention_forward = capture_attention
    try:
        with torch.inference_mode():
            for name, prompt in prompts.items():
                ids = tokenizer(
                    prompt, add_special_tokens=False, return_tensors="pt",
                    truncation=True, max_length=args.tokens,
                ).input_ids
                token_count = ids.shape[-1]
                if token_count < args.queries:
                    raise ValueError(f"Prompt {name} has fewer tokens than queries")
                capture.clear()
                model(input_ids=ids, use_cache=False)
                if not capture:
                    raise RuntimeError("Transformer did not call the requested attention layer")
                positions = np.arange(token_count - args.queries, token_count, dtype=np.int32)
                _, reproduced, _ = attention(capture["q"], capture["k"], capture["v"], positions)
                relative_error = relative_rmse(reproduced, capture["reference"])
                if relative_error > 1e-5:
                    raise RuntimeError(f"Attention verification failed for {name}: {relative_error:.2e}")
                for field, array in capture.items():
                    payload[f"{name}_{field}"] = array
                payload[f"{name}_positions"] = positions
                payload[f"{name}_ids"] = ids[0].cpu().numpy().astype(np.int32)
                cases.append(
                    {
                        "name": name,
                        "tokens": token_count,
                        "queries": args.queries,
                        "eager_relative_rmse": relative_error,
                        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    }
                )
                print(f"{name}: {token_count} tokens, eager error {relative_error:.2e}", flush=True)
    finally:
        modeling_qwen3.eager_attention_forward = eager

    metadata = {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "checkpoint_origin": args.checkpoint_origin,
        "layer_zero_based": args.layer,
        "capture": "Q/K after RoPE and V before GQA expansion, Transformers eager, fp32",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cases": cases,
    }
    payload["metadata"] = np.array(json.dumps(metadata, ensure_ascii=False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)
    print(f"Wrote {args.output}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Optional local safetensors checkpoint")
    parser.add_argument("--checkpoint-origin", help="Optional source URL for a local checkpoint")
    parser.add_argument("--prompts", type=Path, default=Path("data/prompts.json"))
    parser.add_argument("--output", type=Path, default=Path("data/qwen3_layer12.npz"))
    parser.add_argument("--layer", type=int, default=12, help="Zero-based layer index")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--queries", type=int, default=24)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.queries <= args.tokens or args.threads < 1:
        parser.error("expected 1 <= queries <= tokens and threads >= 1")
    return args


if __name__ == "__main__":
    export(parse_args())
