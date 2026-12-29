"""Unit and integration tests for rx_ocr scaffold (compatible with unittest and pytest)."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from PIL import Image

    _HAS_PIL = True
except ImportError:
    Image = None  # type: ignore[assignment]
    _HAS_PIL = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if _HAS_PIL:
    import predict as predict_cli
    from rx_ocr.models.base import BaseRecognizer, PredictionResult
from rx_ocr.data.lexicon import MedicineLexicon, normalize_medicine_name
from rx_ocr.metrics.evaluation import (
    compute_cer,
    compute_exact_match,
    compute_wer,
    evaluate_predictions,
)
from rx_ocr.models.postprocess import postprocess_prediction
from rx_ocr.rl.environment import PrescriptionRLEnv
from rx_ocr.rl.reward_hacking_tests import run_reward_hacking_suite


if _HAS_PIL:

    class _DummyRecognizer(BaseRecognizer):
        def __init__(self, fixed_outputs: list[str]) -> None:
            super().__init__(model_id_or_path="dummy")
            self._outputs = fixed_outputs
            self._idx = 0

        def load(self) -> None:
            self._loaded = True

        def predict_one(self, image: Image.Image) -> PredictionResult:
            text = self._outputs[self._idx % len(self._outputs)]
            self._idx += 1
            return PredictionResult(raw_text=text, confidence=0.95, latency_ms=1.0)


class TestLexiconAndMetrics(unittest.TestCase):
    def setUp(self) -> None:
        self.lexicon = MedicineLexicon(["Amoxicillin", "Paracetamol", "Metformin"])

    def test_normalization_and_fuzzy_match(self) -> None:
        self.assertEqual(normalize_medicine_name("  Paracetamol  "), "paracetamol")
        self.assertIn("amoxicillin", self.lexicon)
        match, score = self.lexicon.match_closest("Amoxicilin", cutoff=80.0)
        self.assertEqual(match, "Amoxicillin")
        self.assertGreaterEqual(score, 80.0)

    def test_evaluation_metrics_and_dangerous_substitution(self) -> None:
        refs = ["Amoxicillin", "Paracetamol", "Metformin"]
        preds = ["Amoxicillin", "Amoxicillin", "Metformn"]  # 1 exact, 1 dangerous sub, 1 OOV
        report = evaluate_predictions(preds, refs, lexicon=self.lexicon)
        self.assertAlmostEqual(report.exact_match, 1 / 3, places=4)
        self.assertAlmostEqual(report.dangerous_substitution_rate, 1 / 3, places=4)
        self.assertEqual(report.dangerous_substitution_count, 1)
        self.assertAlmostEqual(report.invalid_oov_rate, 1 / 3, places=4)
        self.assertGreater(compute_cer(preds, refs), 0.0)
        self.assertAlmostEqual(compute_wer(preds, refs), 2 / 3, places=4)
        self.assertAlmostEqual(compute_exact_match(preds, refs), 1 / 3, places=4)

    def test_postprocess_snaps_close_match(self) -> None:
        res = postprocess_prediction("Paracetmol", self.lexicon, fuzzy_cutoff=80.0)
        self.assertEqual(res.prediction, "Paracetamol")
        self.assertTrue(res.matched_lexicon)

        quoted = postprocess_prediction('"Relvis"', self.lexicon, fuzzy_cutoff=80.0)
        self.assertEqual(quoted.prediction, "Relvis")


class TestRLAndHackingSuite(unittest.TestCase):
    def test_reward_hacking_suite_all_pass(self) -> None:
        checks = run_reward_hacking_suite()
        self.assertTrue(len(checks) >= 6)
        for check in checks:
            self.assertTrue(check.passed, msg=f"{check.name} failed: {check.details}")

    def test_rl_environment_rollout(self) -> None:
        lexicon = MedicineLexicon(["Amoxicillin", "Paracetamol"])
        env = PrescriptionRLEnv(
            samples=[(Path("a.png"), "Amoxicillin"), (Path("b.png"), "Paracetamol")],
            lexicon=lexicon,
        )
        obs = env.reset(sample_idx=0)
        self.assertEqual(obs.sample_idx, 0)
        step_res = env.step("Amoxicillin")
        self.assertTrue(step_res.done)
        self.assertGreater(step_res.reward, 0.0)

        summary = env.evaluate_policy_rollouts(["Amoxicillin", "Amoxicillin"])
        self.assertAlmostEqual(summary["exact_match_rate"], 0.5, places=4)
        self.assertAlmostEqual(summary["dangerous_sub_rate"], 0.5, places=4)


class TestPredictCLI(unittest.TestCase):
    @unittest.skipUnless(_HAS_PIL, "Pillow is required for CLI image test")
    def test_predict_cli_writes_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_dir = tmp / "images"
            img_dir.mkdir()
            for name in ["rx1.png", "rx2.png"]:
                Image.new("RGB", (64, 32), color="white").save(img_dir / name)

            lex_file = tmp / "lexicon.txt"
            lex_file.write_text("Amoxicillin\nParacetamol\n", encoding="utf-8")
            out_csv = tmp / "preds.csv"

            dummy = _DummyRecognizer(["Amoxicilin", "Paracetamol"])
            with patch.object(predict_cli, "build_recognizer", return_value=dummy):
                predict_cli.main(
                    [
                        "--images",
                        str(img_dir),
                        "--lexicon",
                        str(lex_file),
                        "--out",
                        str(out_csv),
                    ]
                )

            self.assertTrue(out_csv.exists())
            with out_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], ["image", "prediction"])
            self.assertEqual(rows[1], ["rx1.png", "Amoxicillin"])
            self.assertEqual(rows[2], ["rx2.png", "Paracetamol"])


if __name__ == "__main__":
    unittest.main()
