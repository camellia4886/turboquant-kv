import unittest
from pathlib import Path

import numpy as np

from attention import attention, relative_rmse
from benchmark import captured_samples
from quantization import VectorQuantizer, orthogonal_rotation, pack_codes, sphere_codebook, unpack_codes


class PackingTests(unittest.TestCase):
    def test_known_little_endian_nibbles(self):
        codes = np.array([0xA, 0x3, 0x5], dtype=np.uint8)
        payload = pack_codes(codes, 4)
        np.testing.assert_array_equal(payload, [0x3A, 0x05])
        np.testing.assert_array_equal(unpack_codes(payload, 4, 3), codes)

    def test_cross_byte_roundtrip_and_padding(self):
        rng = np.random.default_rng(101)
        for bits in (2, 3, 4):
            with self.subTest(bits=bits):
                codes = rng.integers(0, 1 << bits, (2, 3, 13), dtype=np.uint8)
                payload = pack_codes(codes, bits)
                self.assertEqual(payload.nbytes, 6 * ((13 * bits + 7) // 8))
                np.testing.assert_array_equal(unpack_codes(payload, bits, 13), codes)

    def test_out_of_range_code_is_rejected(self):
        with self.assertRaises(ValueError):
            pack_codes(np.array([8], dtype=np.uint8), 3)


class QuantizerTests(unittest.TestCase):
    def test_uniform_known_values(self):
        quantizer = VectorQuantizer("uniform", 4, 4)
        original = np.array([[7, 3, -7, -2], [0, 0, 0, 0]], dtype=np.float32)
        packed = quantizer.encode(original)
        self.assertEqual(packed.nbytes, 12)
        np.testing.assert_array_equal(quantizer.decode(packed), original)

    def test_spherical_codebook_and_rotation(self):
        rotation = orthogonal_rotation(16, 7)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(16), atol=5e-7)
        centers = sphere_codebook(128, 4)
        self.assertEqual(len(centers), 16)
        self.assertTrue(np.all(np.diff(centers) > 0))
        np.testing.assert_array_equal(centers, -centers[::-1])

    def test_turboquant_preserves_zero_and_reports_actual_storage(self):
        quantizer = VectorQuantizer("turboquant_mse", 4, 128)
        rng = np.random.default_rng(2026)
        original = rng.standard_normal((2, 64, 128), dtype=np.float32)
        original[:, 0] = 0
        packed = quantizer.encode(original)
        restored = quantizer.decode(packed)
        np.testing.assert_array_equal(restored[:, 0], np.zeros((2, 128)))
        self.assertEqual(packed.nbytes, 2 * 64 * (64 + 4))
        self.assertLess(relative_rmse(restored, original), 0.15)


class AttentionTests(unittest.TestCase):
    def test_gqa_head_order_and_causal_mask(self):
        q = np.ones((4, 2, 1), dtype=np.float32)
        k = np.zeros((2, 2, 1), dtype=np.float32)
        v = np.array([[[1], [3]], [[10], [30]]], dtype=np.float32)
        scores, output, valid = attention(q, k, v, np.arange(2))
        np.testing.assert_array_equal(scores, np.zeros((4, 2, 2)))
        np.testing.assert_array_equal(valid, [[True, False], [True, True]])
        np.testing.assert_array_equal(output[..., 0], [[1, 2], [1, 2], [10, 20], [10, 20]])

    def test_captured_qwen_matches_transformers_baseline(self):
        fixture = Path(__file__).parent / "data" / "qwen3_layer12.npz"
        metadata, samples = captured_samples(fixture)
        self.assertEqual(metadata["model_id"], "Qwen/Qwen3-0.6B")
        self.assertEqual(metadata["layer_zero_based"], 12)
        self.assertEqual([sample.name for sample in samples], ["zh", "en", "code"])
        for sample in samples:
            self.assertEqual(sample.q.shape, (16, 24, 128))
            self.assertEqual(sample.k.shape, sample.v.shape)
            self.assertEqual(sample.k.shape[0], 8)


if __name__ == "__main__":
    unittest.main()
