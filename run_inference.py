"""Greedy Qwen3 generation with a selectable CPU KV cache."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from extract_qwen import CHECKPOINT_SHA256, MODEL_ID, MODEL_REVISION, sha256
from inference_cache import MODES, setup_cache


def load_qwen(model_dir: Path | None, threads: int, device: str = "cpu"):
    torch.set_num_threads(threads)
    if model_dir is None:
        source = MODEL_ID
        options = {"revision": MODEL_REVISION}
    else:
        if sha256(model_dir / "model.safetensors") != CHECKPOINT_SHA256:
            raise ValueError("Local weights do not match the published Qwen3-0.6B checkpoint")
        source = str(model_dir.resolve())
        options = {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    dtype = torch.float32 if device == "cpu" else torch.float16
    attention_backend = "eager" if device == "cpu" else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        source, dtype=dtype, attn_implementation=attention_backend, use_safetensors=True, **options
    ).to(device).eval()
    return tokenizer, model


def forward_last(model, ids: torch.Tensor, cache) -> torch.Tensor:
    return model(
        input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1
    ).logits[:, -1, :]


@torch.inference_mode()
def generate(model, ids, mode: str, new_tokens: int, stop_ids: list[int]):
    setup = setup_cache(mode, model.config.head_dim)
    model.set_attn_implementation(setup.attention_backend)
    cache = setup.create(model.config, ids.shape[-1] + new_tokens - 1)
    start = perf_counter()
    logits = forward_last(model, ids, cache)
    prefill_ms = (perf_counter() - start) * 1000
    ids = []
    for step in range(new_tokens):
        token = logits.argmax(dim=-1, keepdim=True)
        token_id = int(token.item())
        if token_id in stop_ids:
            break
        ids.append(token_id)
        if step + 1 < new_tokens:
            logits = forward_last(model, token, cache)
    return ids, setup.storage_bytes(cache), prefill_ms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--mode", choices=MODES, default="fp16_k_tq4_v")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.new_tokens < 1 or args.threads < 1 or not args.prompt.strip():
        parser.error("Expected a prompt and positive token and thread counts")
    tokenizer, model = load_qwen(args.model_dir, args.threads)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}], add_generation_prompt=True,
        enable_thinking=False, tokenize=True, return_tensors="pt",
    )
    stop_ids = model.generation_config.eos_token_id
    stop_ids = stop_ids if isinstance(stop_ids, list) else [stop_ids]
    tokens, (payload, shared), prefill_ms = generate(
        model, ids, args.mode, args.new_tokens, stop_ids
    )
    print(tokenizer.decode(tokens, skip_special_tokens=True))
    print(f"Mode={args.mode} tokens={len(tokens)} KV={payload + shared:,} bytes prefill={prefill_ms:.1f} ms")
