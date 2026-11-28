"""CPU KV cache integration for the Transformers Qwen3 eager attention path."""

from dataclasses import dataclass

import numpy as np
import torch
from transformers import AttentionInterface
from transformers.cache_utils import Cache, CacheLayerMixin, DynamicCache
from transformers.masking_utils import AttentionMaskInterface, eager_mask
from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward

from quantization import PackedVectors, VectorQuantizer


MODES = ("fp32", "fp16", "int4", "tq4_inverse", "tq4_rotated", "fp16_k_tq4_v")


class TensorStorage:
    def __init__(self, shape: tuple[int, ...], quantizer: VectorQuantizer | None):
        self.quantizer = quantizer
        if quantizer is None:
            self.payload = np.empty(shape, dtype=np.float16)
            self.scales = None
        else:
            packed_width = (quantizer.width * quantizer.bits + 7) // 8
            self.payload = np.empty((*shape[:-1], packed_width), dtype=np.uint8)
            self.scales = np.empty((*shape[:-1], 1), dtype=np.float32)

    def append(self, start: int, end: int, states: torch.Tensor, rotation) -> torch.Tensor:
        vectors = states.detach().numpy()
        quantizer = self.quantizer
        if quantizer is None:
            self.payload[..., start:end, :] = vectors
        else:
            new = quantizer.encode(vectors)
            self.payload[..., start:end, :] = new.payload
            self.scales[..., start:end, :] = new.scale
        if rotation is not None:
            states = states @ rotation
        if start == 0:
            return states
        past = self.payload[..., :start, :]
        if quantizer is None:
            past = past.astype(np.float32)
        else:
            packed = PackedVectors(
                past, self.scales[..., :start, :], quantizer.bits, quantizer.width
            )
            past = quantizer.decode(packed, undo_rotation=rotation is None)
        return torch.cat((torch.from_numpy(past), states), dim=-2)

    @property
    def nbytes(self) -> int:
        return self.payload.nbytes + (0 if self.scales is None else self.scales.nbytes)


class StoredLayer(CacheLayerMixin):
    """Append-only K/V storage with a caller-specified token budget."""

    is_sliding = False

    def __init__(self, capacity: int, quantizer=None, rotation=None, values_only=False):
        super().__init__()
        if capacity < 1:
            raise ValueError("Cache capacity must be positive")
        self.capacity = capacity
        self.quantizer = quantizer
        self.rotation = rotation
        self.values_only = values_only
        self.length = 0

    def lazy_initialization(self, key_states: torch.Tensor):
        if key_states.device.type != "cpu" or key_states.dtype != torch.float32:
            raise ValueError("The stored cache expects FP32 CPU attention tensors")
        batch, heads, _, width = key_states.shape
        if self.quantizer is not None and width != self.quantizer.width:
            raise ValueError("Attention width does not match the configured quantizer")
        shape = (batch, heads, self.capacity, width)
        self.layout = (batch, heads, width)
        self.key_buffer = TensorStorage(shape, None if self.values_only else self.quantizer)
        self.value_buffer = TensorStorage(shape, self.quantizer)
        self.is_initialized = True

    def update(self, key_states, value_states, cache_kwargs=None):
        if key_states.ndim != 4 or key_states.shape != value_states.shape:
            raise ValueError("Expected same-shape [batch, heads, tokens, head_dim] K/V")
        if key_states.device != value_states.device or key_states.dtype != value_states.dtype:
            raise ValueError("K/V devices and dtypes must match")
        start = self.length
        end = start + key_states.shape[-2]
        if end <= start or end > self.capacity:
            raise ValueError(f"Invalid append of {end - start} tokens at {start} with capacity {self.capacity}")
        if cache_kwargs and (positions := cache_kwargs.get("cache_position")) is not None:
            if not torch.equal(positions, torch.arange(start, end, device=positions.device)):
                raise ValueError("The cache handles only contiguous append positions")
        if not self.is_initialized:
            self.lazy_initialization(key_states)
        batch, heads, _, width = key_states.shape
        if (
            (batch, heads, width) != self.layout
            or key_states.device.type != "cpu"
            or key_states.dtype != torch.float32
        ):
            raise ValueError("The K/V layout changed after cache initialization")
        # The current forward uses uncompressed incoming vectors. Only
        # previously cached positions are reconstructed, including after prefill.
        key_rotation = None if self.values_only else self.rotation
        key_states = self.key_buffer.append(start, end, key_states, key_rotation)
        value_states = self.value_buffer.append(start, end, value_states, self.rotation)
        self.length = end
        return key_states, value_states

    def get_seq_length(self) -> int:
        return self.length

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        return self.length + cache_position.numel(), 0

    def get_max_cache_shape(self) -> int:
        return self.capacity

    def reset(self):
        self.length = 0

    def reorder_cache(self, beam_idx):
        raise NotImplementedError("StoredLayer supports append-only inference without beam search")

    @property
    def payload_bytes(self) -> int:
        return self.key_buffer.nbytes + self.value_buffer.nbytes if self.is_initialized else 0


@dataclass
class CacheSetup:
    attention_backend: str
    quantizer: VectorQuantizer | None = None
    rotation: torch.Tensor | None = None
    use_native: bool = False
    values_only: bool = False

    def create(self, config, capacity: int) -> Cache:
        if self.use_native:
            return DynamicCache(config=config)
        return Cache(layers=[
            StoredLayer(capacity, self.quantizer, self.rotation, self.values_only)
            for _ in range(config.num_hidden_layers)
        ])

    def storage_bytes(self, cache: Cache) -> tuple[int, int]:
        if self.use_native:
            payload = sum(
                value.numel() * value.element_size()
                for layer in cache.layers if layer.is_initialized
                for value in (layer.keys, layer.values)
            )
        else:
            payload = sum(layer.payload_bytes for layer in cache.layers)
        shared = 0 if self.quantizer is None else self.quantizer.decoder_state_bytes
        return payload, shared


def setup_cache(mode: str, head_dim: int, seed: int = 7) -> CacheSetup:
    if mode == "fp32":
        return CacheSetup("eager", use_native=True)
    if mode == "fp16":
        return CacheSetup("eager")
    elif mode == "int4":
        return CacheSetup("eager", VectorQuantizer("uniform", 4, head_dim))
    if mode not in {"tq4_inverse", "tq4_rotated", "fp16_k_tq4_v"}:
        raise ValueError(f"Unknown cache mode: {mode}")

    quantizer = VectorQuantizer("turboquant_mse", 4, head_dim, seed)
    if mode == "tq4_inverse":
        return CacheSetup("eager", quantizer)

    rotation = torch.from_numpy(quantizer.rotation)
    values_only = mode == "fp16_k_tq4_v"
    backend = f"turboquant_mse_{mode}_{head_dim}_{seed}"

    def rotated_attention(module, query, key, value, attention_mask, **kwargs):
        # If K is rotated, rotate Q as well to preserve its scores. V is always
        # rotated in this backend, so undo that rotation after the weighted sum.
        if not values_only:
            query = query @ rotation
        output, weights = eager_attention_forward(
            module, query, key, value, attention_mask, **kwargs
        )
        return output @ rotation.T, weights

    AttentionInterface.register(backend, rotated_attention)
    AttentionMaskInterface.register(backend, eager_mask)
    return CacheSetup(backend, quantizer, rotation, values_only=values_only)
