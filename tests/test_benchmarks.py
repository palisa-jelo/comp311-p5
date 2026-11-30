"""Small correctness/integration checks; no model download or GPU required."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


class BenchmarkTests(unittest.TestCase):
    def test_fixed_decoder_matches_transformers_greedy_and_first_token(self):
        import torch
        from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM
        from model_utils import generate_fixed, first_token
        torch.manual_seed(311)
        config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2,
                             num_key_value_heads=2, max_position_embeddings=64, eos_token_id=None)
        config._attn_implementation = "eager"
        model = LlamaForCausalLM(config).eval()
        for batch in (1, 4):
            inputs = {"input_ids": torch.tensor([[1, 5, 8]] * batch),
                      "attention_mask": torch.ones(batch, 3, dtype=torch.long)}
            with torch.inference_mode():
                actual = generate_fixed(model, inputs, "cpu", 4)
                expected = model.generate(**inputs, generation_config=GenerationConfig(
                    max_new_tokens=4, do_sample=False, use_cache=True,
                    eos_token_id=None, pad_token_id=0))[:, 3:]
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(first_token(model, inputs, "cpu"), actual[:, :1])
                self.assertEqual(tuple(actual.shape), (batch, 4))
                self.assertEqual(actual.device.type, "cpu")

    def test_fixed_decoder_does_not_stop_at_eos(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from model_utils import generate_fixed
        config = LlamaConfig(vocab_size=16, hidden_size=8, intermediate_size=16,
                             num_hidden_layers=1, num_attention_heads=2,
                             num_key_value_heads=2, eos_token_id=0)
        config._attn_implementation = "eager"
        model = LlamaForCausalLM(config).eval()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        inputs = {"input_ids": torch.tensor([[1, 3]]),
                  "attention_mask": torch.ones(1, 2, dtype=torch.long)}
        with torch.inference_mode():
            output = generate_fixed(model, inputs, "cpu", 4)
        self.assertEqual(output.tolist(), [[0, 0, 0, 0]])

    def test_matmul_writes_consistent_results_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "matrix.csv"
            subprocess.run([sys.executable, str(ROOT / "scripts/bench_matmul.py"),
                            "--device", "cpu", "--sizes", "8", "--trials", "2",
                            "--warmup", "1", "--output", str(output)], check=True,
                           capture_output=True, text=True, timeout=90)
            with output.open() as f:
                rows = list(csv.DictReader(f))
            with output.with_suffix(".raw.csv").open() as f:
                raw = list(csv.DictReader(f))
            metadata = json.loads(output.with_suffix(".metadata.json").read_text())
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(raw), 4)
            self.assertEqual({r["boundary"] for r in rows}, {"resident", "complete"})
            for row in rows:
                self.assertEqual(row["run_id"], metadata["run_id"])
                self.assertGreater(float(row["median_ms"]), 0)
                self.assertAlmostEqual(float(row["median_ms"]), float(row["median_seconds"]) * 1000)
            self.assertIn("scripts/bench_matmul.py", metadata["source_sha256"])

    def test_unavailable_gpu_fails_without_cpu_result(self):
        import torch
        if torch.cuda.is_available():
            self.skipTest("CUDA is available on this machine")
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "not-a-gpu-result.csv"
            result = subprocess.run([sys.executable, str(ROOT / "scripts/bench_matmul.py"),
                                     "--device", "cuda", "--sizes", "8", "--output", str(output)],
                                    capture_output=True, text=True, timeout=60)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("CUDA is unavailable", result.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
