import importlib.util
import unittest

import numpy as np


HAS_MODEL_RUNTIME = all(importlib.util.find_spec(name) for name in ("torch", "transformers"))
if HAS_MODEL_RUNTIME:
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from cuda_cache import CudaCodec
    from inference_cache import StoredLayer, setup_cache
    from quantization import VectorQuantizer
    from run_inference import forward_last


@unittest.skipUnless(HAS_MODEL_RUNTIME, "Optional model runtime is not installed")
class InferenceCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        cls.config = Qwen3Config(
            vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        )
        cls.config._attn_implementation = "eager"
        cls.model = Qwen3ForCausalLM(cls.config).eval()
        cls.tokens = torch.tensor([[1, 5, 9, 12, 6, 15, 17]])

    def setUp(self):
        self.enterContext(torch.inference_mode())

    def test_cache_appends_and_keeps_only_packed_history(self):
        quantizer = VectorQuantizer("uniform", 4, 8)
        layer = StoredLayer(3, quantizer)
        key = torch.arange(16, dtype=torch.float32).reshape(1, 1, 2, 8)
        value = -key
        returned = layer.update(key, value, {"cache_position": torch.arange(2)})
        torch.testing.assert_close(returned[0], key)
        current = torch.full((1, 1, 1, 8), 3.5)
        keys, values = layer.update(current, -current, {"cache_position": torch.tensor([2])})
        expected = quantizer.decode(quantizer.encode(np.stack((key.numpy(), value.numpy()))))
        np.testing.assert_array_equal(keys[..., :2, :].numpy(), expected[0])
        np.testing.assert_array_equal(values[..., :2, :].numpy(), expected[1])
        torch.testing.assert_close(keys[..., -1:, :], current)
        self.assertIsNone(layer.keys)
        self.assertIsNone(layer.values)
        self.assertEqual(layer.payload_bytes, 2 * 3 * (4 + 4))
        self.assertEqual(layer.get_seq_length(), 3)
        with self.assertRaises(ValueError):
            layer.update(current, -current)
        self.assertEqual(layer.get_seq_length(), 3)

    def test_noncontiguous_position_is_rejected_without_append(self):
        layer = StoredLayer(4)
        key = torch.ones((1, 1, 2, 8))
        with self.assertRaises(ValueError):
            layer.update(key, key, {"cache_position": torch.tensor([0, 2])})
        self.assertEqual(layer.get_seq_length(), 0)
        self.assertEqual(layer.payload_bytes, 0)

    def test_rotated_backend_matches_inverse_rotation_through_real_model_code(self):
        prefix = self.tokens[:, :4]
        continuation = self.tokens[:, 4:]
        observed = {}
        for mode in ("tq4_inverse", "tq4_rotated"):
            setup = setup_cache(mode, self.config.head_dim)
            self.model.set_attn_implementation(setup.attention_backend)
            cache = setup.create(self.config, self.tokens.shape[-1])
            logits = [forward_last(self.model, prefix, cache)]
            for token in continuation.split(1, dim=1):
                logits.append(forward_last(self.model, token, cache))
            self.assertTrue(all(layer.get_seq_length() == 7 for layer in cache.layers))
            observed[mode] = (torch.stack(logits), setup.storage_bytes(cache))
        torch.testing.assert_close(observed["tq4_inverse"][0], observed["tq4_rotated"][0],
                                   rtol=2e-4, atol=2e-6)
        self.assertEqual(observed["tq4_inverse"][1], observed["tq4_rotated"][1])

    def test_rotated_prefill_keeps_the_causal_mask(self):
        setup = setup_cache("tq4_rotated", self.config.head_dim)
        self.model.set_attn_implementation(setup.attention_backend)
        changed = self.tokens.clone()
        changed[:, -1] = 42
        results = [
            self.model(input_ids=ids, past_key_values=setup.create(self.config, ids.shape[-1]),
                       use_cache=True).logits[:, :-1]
            for ids in (self.tokens, changed)
        ]
        torch.testing.assert_close(*results, rtol=2e-5, atol=2e-6)

    def test_fp32_baseline_matches_full_sequence_at_each_decode_step(self):
        setup = setup_cache("fp32", self.config.head_dim)
        self.model.set_attn_implementation(setup.attention_backend)
        cache = setup.create(self.config, self.tokens.shape[-1])
        forward_last(self.model, self.tokens[:, :4], cache)
        for end in range(5, 8):
            incremental = forward_last(self.model, self.tokens[:, end - 1:end], cache)
            full = self.model(input_ids=self.tokens[:, :end], use_cache=False).logits[:, -1, :]
            torch.testing.assert_close(incremental, full, rtol=2e-5, atol=2e-6)

    def test_mixed_precision_counts_two_storage_formats(self):
        setup = setup_cache("fp16_k_tq4_v", self.config.head_dim)
        self.model.set_attn_implementation(setup.attention_backend)
        cache = setup.create(self.config, self.tokens.shape[-1])
        forward_last(self.model, self.tokens[:, :4], cache)
        forward_last(self.model, self.tokens[:, 4:5], cache)
        payload, shared = setup.storage_bytes(cache)
        key_bytes = 8 * 2
        value_bytes = 8 // 2 + 4
        self.assertEqual(payload, 2 * 2 * 7 * (key_bytes + value_bytes))
        self.assertEqual(shared, 8 * 8 * 4 + 16 * 4)
        self.assertTrue(all(layer.get_seq_length() == 5 for layer in cache.layers))

    def test_torch_codec_matches_numpy_nibble_layout(self):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        codec = CudaCodec.create(128, device)
        reference = VectorQuantizer("turboquant_mse", 4, 128)
        values = torch.randn((1, 2, 17, 128), dtype=torch.float16)
        values[:, 0, 0].zero_()
        input_on_device = values.to(device)
        expected = reference.encode(values.numpy())
        packed, scales, _ = codec.pack(input_on_device)
        np.testing.assert_array_equal(packed.cpu().numpy(), expected.payload)
        np.testing.assert_allclose(scales.cpu().numpy(), expected.scale, rtol=2e-6)
        np.testing.assert_allclose(
            codec.unpack_rotated(packed, scales).cpu().numpy(),
            reference.decode(expected, undo_rotation=False),
            rtol=6e-4,
            atol=5e-5,
        )


if __name__ == "__main__":
    unittest.main()
