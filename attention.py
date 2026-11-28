"""Single-layer causal attention for GQA tensor captures."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AttentionSample:
    name: str
    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    positions: np.ndarray


def attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, positions: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return scaled scores, attended values and a mask for valid scores."""
    if q.ndim != 3 or k.ndim != 3 or v.shape != k.shape:
        raise ValueError("Expected arrays of shape [heads, tokens, head_dim]")
    q_heads, q_count, width = q.shape
    kv_heads, kv_count, kv_width = k.shape
    if min(q_heads, q_count, width, kv_heads, kv_count) < 1 or q_heads % kv_heads or width != kv_width:
        raise ValueError("Expected matching head widths and whole GQA groups")
    if positions.shape != (q_count,) or np.any(positions < 0) or np.any(positions >= kv_count):
        raise ValueError("Query positions must index the K/V sequence")

    groups = q_heads // kv_heads
    grouped_q = q.reshape(kv_heads, groups, q_count, width)
    scores = grouped_q @ k[:, None].swapaxes(-1, -2)
    scores = scores.reshape(q_heads, q_count, kv_count) / np.float32(np.sqrt(width))
    valid = np.arange(kv_count)[None, :] <= positions[:, None]
    masked = np.where(valid, scores, -np.inf)
    weights = np.exp(masked - masked.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    output = weights.reshape(kv_heads, groups, q_count, kv_count) @ v[:, None]
    return scores, output.reshape(q_heads, q_count, width), valid


def relative_rmse(actual: np.ndarray, reference: np.ndarray) -> float:
    reference = reference.astype(np.float64, copy=False)
    error = np.asarray(actual, dtype=np.float64) - reference
    error_norm = np.linalg.norm(error.ravel())
    ref_norm = np.linalg.norm(reference.ravel())
    if ref_norm == 0:
        return 0.0 if error_norm == 0 else float("inf")
    return float(error_norm / ref_norm)
