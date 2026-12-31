import unittest

import torch

from sonar.generation import decode, encode, generate
from sonar.model import SonarModel


class SonarModelTests(unittest.TestCase):
    def test_parameter_count_is_close_to_target(self):
        model = SonarModel()
        self.assertEqual(model.parameter_count(), 1852992)
        self.assertLess(abs(model.parameter_count() - 1853000), 100)

    def test_forward_pass_shape(self):
        model = SonarModel(d_model=32, n_heads=4, n_layers=1, max_seq_len=16, ff_mult=2)
        idx = torch.randint(0, 256, (2, 8), dtype=torch.long)
        self.assertEqual(model(idx).shape, (2, 8, 256))

    def test_utf8_round_trip(self):
        text = "Bonjour à tous !"
        self.assertEqual(decode(encode(text)), text)

    def test_generation_returns_text(self):
        model = SonarModel(d_model=32, n_heads=4, n_layers=1, max_seq_len=16, ff_mult=2)
        result = generate(model, "Bonjour", max_new_tokens=3, temperature=0)
        self.assertIsInstance(result, str)
        self.assertGreaterEqual(len(result), len("Bonjour"))

    def test_generation_preserves_prompt_longer_than_context(self):
        model = SonarModel(d_model=32, n_heads=4, n_layers=1, max_seq_len=8, ff_mult=2)
        prompt = "prompt plus long que la fenêtre"
        result = generate(model, prompt, max_new_tokens=2, temperature=0)
        self.assertTrue(result.startswith(prompt))


if __name__ == "__main__":
    unittest.main()
