"""On-device FP16 K and packed 4-bit TurboQuant-MSE V for Qwen3."""

from dataclasses import dataclass

import torch
from transformers import AttentionInterface
from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS

from inference_cache import StoredLayer
from quantization import VectorQuantizer


BASELINE_MODES = ("fp16", "fp16_k_tq4_v")
FUSED_MODE = "fp16_k_tq4_v_fused"
MODES = (*BASELINE_MODES, FUSED_MODE)


@dataclass(frozen=True)
class CudaCodec:
    rotation_fp32: torch.Tensor
    rotation_fp16: torch.Tensor
    decode_table: torch.Tensor
    thresholds: torch.Tensor

    @classmethod
    def create(cls, width: int, device: torch.device, seed: int = 7):
        if width < 2 or width % 2:
            raise ValueError("The nibble layout requires an even head dimension")
        reference = VectorQuantizer("turboquant_mse", 4, width, seed)
        rotation = torch.tensor(reference.rotation, device=device, dtype=torch.float32)
        centers = torch.tensor(reference.codebook.copy(), device=device)
        codes = torch.arange(256, device=device)
        decode_table = torch.stack((centers[codes & 15], centers[codes >> 4]), dim=-1)
        return cls(
            rotation,
            rotation.half(),
            decode_table,
            torch.tensor(reference.boundaries, device=device),
        )

    def pack(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        as_float = values.float()
        norms = torch.linalg.vector_norm(as_float, dim=-1, keepdim=True)
        safe_norms = torch.where(norms == 0, 1.0, norms)
        rotated = as_float @ self.rotation_fp32
        scaled = (rotated / safe_norms) * (values.shape[-1] ** 0.5)
        codes = torch.bucketize(scaled.contiguous(), self.thresholds, right=False).to(torch.uint8)
        return codes[..., ::2] | (codes[..., 1::2] << 4), norms, rotated.half()

    def unpack_rotated(self, packed: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
        rotated = self.decode_table[packed.long()].flatten(-2)
        return (rotated * (norms / (rotated.shape[-1] ** 0.5))).half()

    @property
    def nbytes(self) -> int:
        return sum(tensor.nbytes for tensor in (
            self.rotation_fp32, self.rotation_fp16, self.decode_table, self.thresholds,
        ))


class CudaMixedLayer(StoredLayer):
    """Append-only GPU buffers, one packed value row per head and token."""

    def __init__(self, capacity: int, codec: CudaCodec, fused_restore=None):
        super().__init__(capacity)
        self.codec = codec
        self.fused_restore = fused_restore

    def lazy_initialization(self, key_states: torch.Tensor):
        device = key_states.device
        if device.type != "cuda" or key_states.dtype != torch.float16:
            raise ValueError("The CUDA cache requires CUDA FP16 attention tensors")
        width = self.codec.rotation_fp16.shape[-1]
        if key_states.shape[-1] != width or device != self.codec.rotation_fp16.device:
            raise ValueError("Cache and codec layouts do not match")
        shape = (*key_states.shape[:-2], self.capacity)
        self.keys = torch.empty((*shape, width), device=device, dtype=key_states.dtype)
        self.codes = torch.empty((*shape, width // 2), device=device, dtype=torch.uint8)
        self.scales = torch.empty((*shape, 1), device=device, dtype=torch.float32)
        self.is_initialized = True

    def update(self, key_states, value_states, cache_kwargs=None):
        if key_states.ndim != 4 or key_states.shape != value_states.shape:
            raise ValueError("Expected same-shape [batch, heads, tokens, head_dim] K/V")
        if key_states.device != value_states.device or key_states.dtype != value_states.dtype:
            raise ValueError("K/V devices and dtypes must match")
        start = self.length
        end = start + key_states.shape[-2]
        if end <= start or end > self.capacity:
            raise ValueError(f"Invalid cache append [{start}, {end}) with capacity {self.capacity}")
        if cache_kwargs and (positions := cache_kwargs.get("cache_position")) is not None:
            if positions.shape != (end - start,):
                raise ValueError("Expected an append position for each input token")
        if not self.is_initialized:
            self.lazy_initialization(key_states)
        if (key_states.shape[:2] != self.keys.shape[:2] or key_states.shape[-1] != self.keys.shape[-1]
                or key_states.device != self.keys.device or key_states.dtype != self.keys.dtype):
            raise ValueError("The K/V layout changed after cache initialization")

        codes, scales, current_values = self.codec.pack(value_states)
        self.keys[..., start:end, :].copy_(key_states)
        self.codes[..., start:end, :].copy_(codes)
        self.scales[..., start:end, :].copy_(scales)
        if start:
            current_values = self.restore_values(start, current_values)
        self.length = end
        return self.keys[..., :end, :], current_values

    def restore_values(self, start: int, current_values: torch.Tensor) -> torch.Tensor:
        if self.fused_restore is not None:
            return self.fused_restore(self.codes, self.scales, current_values, self.codec.decode_table, start)
        past = self.codec.unpack_rotated(self.codes[..., :start, :], self.scales[..., :start, :])
        return torch.cat((past, current_values), dim=-2)

    @property
    def payload_bytes(self) -> int:
        return self.keys.nbytes + self.codes.nbytes + self.scales.nbytes if self.is_initialized else 0


class CudaCacheSetup:
    def __init__(self, mode: str, config, device: torch.device):
        if mode not in MODES:
            raise ValueError(f"Unknown CUDA cache mode: {mode}")
        self.config = config
        self.codec = None
        self.fused_restore = None
        self.backend = "sdpa"
        if mode != "fp16":
            if mode == FUSED_MODE:
                from fused_values import FusedValueRestorer

                self.fused_restore = FusedValueRestorer()
            codec = CudaCodec.create(config.head_dim, device)
            self.codec = codec
            self.backend = f"packed_v_cuda_sdpa_{mode}_{config.head_dim}_{device.index}"
            sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

            def rotated_value_attention(module, query, key, value, attention_mask, **kwargs):
                output, weights = sdpa(module, query, key, value, attention_mask, **kwargs)
                return output @ codec.rotation_fp16.T, weights

            AttentionInterface.register(self.backend, rotated_value_attention)
            AttentionMaskInterface.register(self.backend, sdpa_mask)

    def create(self, capacity: int) -> Cache:
        if self.codec is None:
            return DynamicCache(config=self.config)
        return Cache(layers=[
            CudaMixedLayer(capacity, self.codec, self.fused_restore) for _ in range(self.config.num_hidden_layers)
        ])

    def storage_bytes(self, cache: Cache) -> int:
        if self.codec is None:
            return sum(
                layer.keys.nbytes + layer.values.nbytes
                for layer in cache.layers if layer.is_initialized
            )
        return sum(layer.payload_bytes for layer in cache.layers) + self.codec.nbytes
