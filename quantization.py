"""CPU reference quantizers and compact per-vector storage."""

from dataclasses import dataclass
from functools import lru_cache
from statistics import NormalDist

import numpy as np


def pack_codes(codes: np.ndarray, bits: int) -> np.ndarray:
    """Pack each row LSB-first, padding only the final byte of that row."""
    if not 1 <= bits <= 8 or codes.ndim == 0 or codes.shape[-1] == 0:
        raise ValueError("Expected nonempty rows and a bit width in [1, 8]")
    if not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("Codes must be integers")
    if np.any(codes < 0) or np.any(codes >= (1 << bits)):
        raise ValueError("Code does not fit the requested bit width")
    if bits == 4:
        # The KV hot path needs only two nibbles per byte, including odd widths.
        low = codes[..., ::2].astype(np.uint8, copy=True)
        high = codes[..., 1::2].astype(np.uint8, copy=False)
        low[..., :high.shape[-1]] |= high << 4
        return low
    shifts = np.arange(bits, dtype=np.uint8)
    digits = ((codes.astype(np.uint8)[..., None] >> shifts) & 1)
    return np.packbits(digits.reshape(*codes.shape[:-1], -1), axis=-1, bitorder="little")


def unpack_codes(payload: np.ndarray, bits: int, width: int) -> np.ndarray:
    """Restore unsigned codes from rows written by pack_codes."""
    if not 1 <= bits <= 8 or width < 1 or payload.ndim == 0:
        raise ValueError("Expected nonempty rows and a bit width in [1, 8]")
    if payload.dtype != np.uint8 or payload.shape[-1] != (width * bits + 7) // 8:
        raise ValueError("Packed byte size does not match bit width and row width")
    if bits == 4:
        codes = np.empty((*payload.shape[:-1], width), dtype=np.uint8)
        codes[..., ::2] = payload & 15
        codes[..., 1::2] = payload[..., :width // 2] >> 4
        return codes
    digits = np.unpackbits(payload, axis=-1, count=width * bits, bitorder="little")
    digits = digits.reshape(*payload.shape[:-1], width, bits)
    weights = 1 << np.arange(bits, dtype=np.uint8)
    return (digits @ weights).astype(np.uint8, copy=False)


@dataclass(frozen=True)
class PackedVectors:
    payload: np.ndarray
    scale: np.ndarray
    bits: int
    width: int

    @property
    def nbytes(self) -> int:
        return self.payload.nbytes + self.scale.nbytes


def orthogonal_rotation(width: int, seed: int) -> np.ndarray:
    matrix = np.random.default_rng(seed).standard_normal((width, width))
    orthogonal, triangular = np.linalg.qr(matrix)
    signs = np.where(np.diag(triangular) < 0.0, -1.0, 1.0)
    return (orthogonal * signs).astype(np.float32)


@lru_cache(maxsize=32)
def sphere_codebook(width: int, bits: int) -> np.ndarray:
    """Lloyd–Max centroids for sqrt(d) times a unit-sphere coordinate."""
    if width < 3 or not 2 <= bits <= 4:
        raise ValueError("The sphere codebook supports d >= 3 and 2–4 bits")
    limit = np.sqrt(width)
    size = 1 << bits
    probabilities = (np.arange(size) + 0.5) / size
    centers = np.array([NormalDist().inv_cdf(p) for p in probabilities])
    # The normal quantiles are only a starting point. Integrate over the exact
    # spherical marginal; its common normalizing constant cancels in the ratio.
    centers *= limit / max(limit, np.max(np.abs(centers)) * 1.05)
    nodes, weights = np.polynomial.legendre.leggauss(48)
    for _ in range(2048):
        cut = np.r_[-limit, (centers[:-1] + centers[1:]) / 2, limit]
        midpoint = (cut[1:] + cut[:-1]) / 2
        half_width = (cut[1:] - cut[:-1]) / 2
        samples = midpoint[:, None] + half_width[:, None] * nodes
        density = (1 - samples**2 / width) ** ((width - 3) / 2)
        mass = density * weights
        updated = np.sum(samples * mass, axis=1) / np.sum(mass, axis=1)
        if np.max(np.abs(updated - centers)) < 1e-9:
            centers = updated
            break
        centers = updated
    else:
        raise RuntimeError("Lloyd–Max codebook did not converge")
    codebook = (0.5 * (centers - centers[::-1])).astype(np.float32)
    codebook.setflags(write=False)
    return codebook


class VectorQuantizer:
    """Per-vector uniform quantization or TurboQuant's MSE quantizer."""

    def __init__(self, method: str, bits: int, width: int, seed: int = 7):
        if method not in {"uniform", "uniform_rotated", "turboquant_mse"}:
            raise ValueError(f"Unknown quantizer: {method}")
        if not 2 <= bits <= 4 or width < 3:
            raise ValueError("Expected 2–4 bits and vectors of width >= 3")
        self.method = method
        self.bits = bits
        self.width = width
        self.rotation = orthogonal_rotation(width, seed) if method != "uniform" else None
        self.codebook = sphere_codebook(width, bits) if method == "turboquant_mse" else None
        self.boundaries = None
        if self.codebook is not None:
            self.boundaries = (self.codebook[1:] + self.codebook[:-1]) / 2

    @property
    def decoder_state_bytes(self) -> int:
        """State shared across rows, outside the cache payload."""
        return sum(array.nbytes for array in (self.rotation, self.codebook) if array is not None)

    def encode(self, vectors: np.ndarray) -> PackedVectors:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 0 or vectors.shape[-1] != self.width or not np.isfinite(vectors).all():
            raise ValueError("Expected finite vectors of the configured width")
        rotated = vectors if self.rotation is None else vectors @ self.rotation
        if self.boundaries is None:
            largest_code = (1 << (self.bits - 1)) - 1
            scale = np.max(np.abs(rotated), axis=-1, keepdims=True) / largest_code
            safe_scale = np.where(scale == 0, np.float32(1), scale)
            signed = np.rint(rotated / safe_scale).clip(-largest_code, largest_code)
            codes = (signed + largest_code).astype(np.uint8)
        else:
            # The paper operates on unit vectors. Keep one fp32 norm per row
            # to preserve the magnitude of real model activations.
            scale = np.linalg.norm(vectors, axis=-1, keepdims=True)
            safe_scale = np.where(scale == 0, np.float32(1), scale)
            unit = (rotated / safe_scale) * np.float32(np.sqrt(self.width))
            codes = np.searchsorted(self.boundaries, unit).astype(np.uint8)
        return PackedVectors(pack_codes(codes, self.bits), scale, self.bits, self.width)

    def decode(self, cache: PackedVectors, *, undo_rotation: bool = True) -> np.ndarray:
        if cache.bits != self.bits or cache.width != self.width:
            raise ValueError("Packed vectors do not match the quantizer")
        codes = unpack_codes(cache.payload, self.bits, self.width)
        if self.codebook is None:
            largest_code = (1 << (self.bits - 1)) - 1
            rotated = (codes.astype(np.float32) - largest_code) * cache.scale
        else:
            rotated = self.codebook[codes] * (cache.scale / np.float32(np.sqrt(self.width)))
        if self.rotation is not None and undo_rotation:
            return rotated @ self.rotation.T
        return rotated
