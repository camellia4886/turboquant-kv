"""Decode packed TurboQuant V and append the current V in one GPU dispatch."""

import math

import numpy as np
import torch


MAX_INDEX = (1 << 31) - 1


SOURCE = r"""
__device__ __forceinline__ unsigned short fp16_bits(float value) {
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

extern "C" __global__
void restore_values(unsigned long long packed_address,
                    unsigned long long norms_address,
                    unsigned long long current_address,
                    unsigned long long table_address,
                    unsigned long long output_address,
                    int capacity, int past, int appended, int width_pairs,
                    int n_pairs, float inv_sqrt_width) {
    const auto* packed = reinterpret_cast<const unsigned char*>(packed_address);
    const auto* norms = reinterpret_cast<const float*>(norms_address);
    const auto* current = reinterpret_cast<const unsigned short*>(current_address);
    const auto* table = reinterpret_cast<const float*>(table_address);
    auto* output = reinterpret_cast<unsigned int*>(output_address);
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n_pairs) return;

    const int length = past + appended;
    const int row = index / width_pairs;
    const int head = row / length;
    const int token = row % length;
    const int column = index % width_pairs;
    unsigned short lo, hi;
    if (token < past) {
        const int stored_row = head * capacity + token;
        const unsigned char code = packed[stored_row * width_pairs + column];
        const float scale = norms[stored_row] * inv_sqrt_width;
        lo = fp16_bits(table[2 * code] * scale);
        hi = fp16_bits(table[2 * code + 1] * scale);
    } else {
        const int pair = (head * appended + token - past) * width_pairs + column;
        lo = current[2 * pair];
        hi = current[2 * pair + 1];
    }
    output[index] = static_cast<unsigned int>(lo) | (static_cast<unsigned int>(hi) << 16);
}
"""


class TorchStream:
    def __init__(self, stream):
        self.stream = stream

    def __cuda_stream__(self):
        return 0, self.stream.cuda_stream


class FusedValueRestorer:
    def __init__(self):
        try:
            import cupy
        except ImportError as exc:
            raise RuntimeError("Install requirements-fused.txt to use the fused CUDA mode") from exc
        self.cupy = cupy
        self.kernel = cupy.RawKernel(SOURCE, "restore_values", backend="nvrtc")

    def __call__(self, packed, norms, incoming, table, past: int) -> torch.Tensor:
        if packed.ndim != 4 or incoming.ndim != 4:
            raise ValueError("Expected [batch, heads, tokens, width] cache tensors")
        device = packed.device
        width_pairs = packed.shape[-1]
        capacity = packed.shape[-2]
        if (device.type != "cuda" or not packed.is_contiguous() or not norms.is_contiguous()
                or not table.is_contiguous() or packed.dtype != torch.uint8 or norms.dtype != torch.float32
                or table.dtype != torch.float32 or incoming.dtype != torch.float16
                or not all(x.device == device for x in (norms, incoming, table))):
            raise ValueError("Expected contiguous CUDA cache and FP16 incoming values on the same GPU")
        if (width_pairs < 1 or norms.shape != (*packed.shape[:-1], 1)
                or incoming.shape[:-2] != packed.shape[:-2] or incoming.shape[-1] != 2 * width_pairs
                or table.shape != (256, 2) or past < 0 or not 0 < incoming.shape[-2] <= capacity - past):
            raise ValueError("The packed cache, decode table and incoming value layouts do not match")
        incoming = incoming.contiguous()
        if past == 0:
            return incoming
        appended = incoming.size(-2)
        output = torch.empty((*incoming.shape[:-2], past + appended, incoming.size(-1)),
                             device=device, dtype=incoming.dtype)
        n_pairs = output.numel() // 2
        if n_pairs == 0:
            return output
        if n_pairs > MAX_INDEX // 2 or packed.numel() > MAX_INDEX:
            raise ValueError("Fused value reconstruction exceeds the supported kernel index range")
        tensors = (packed, norms, incoming, table, output)
        args = (
            *(np.uint64(tensor.data_ptr()) for tensor in tensors),
            np.int32(capacity), np.int32(past), np.int32(appended), np.int32(width_pairs),
            np.int32(n_pairs), np.float32(1 / math.sqrt(incoming.size(-1))),
        )
        # The PyTorch allocator owns every tensor. Launch on its current stream.
        cp = self.cupy
        with cp.cuda.Device(device.index):
            stream = cp.cuda.Stream.from_external(TorchStream(torch.cuda.current_stream(device)))
            self.kernel(((n_pairs + 255) // 256,), (256,), args, stream=stream)
        return output
