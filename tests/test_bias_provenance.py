"""Proweniencja normal_logit_bias i progów OOD w karcie modelu (TODO: model C, bias z demo_test)."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.export_model import bias_provenance_from_checkpoint, open_set_provenance_fields  # noqa: E402


class TestBiasProvenance(unittest.TestCase):
    def test_missing_fields_are_unknown_not_guessed(self):
        prov = bias_provenance_from_checkpoint({"state_dict": {}})
        self.assertEqual(prov["bias_source"], "unknown")
        self.assertEqual(prov["bias_selected_on"], "unknown")
        self.assertIsNone(prov["ood_threshold_floor"])
        self.assertIsNone(open_set_provenance_fields(prov, [0.3, 0.3, 0.3])["thresholds_at_floor"])

    def test_recalibration_floor_wins_over_training_floor(self):
        prov = bias_provenance_from_checkpoint(
            {"ood_threshold_min": 0.2, "recalibration_threshold_min": 0.3, "bias_source": "x", "bias_selected_on": "validate"}
        )
        self.assertEqual(prov["ood_threshold_floor"], 0.3)
        self.assertEqual(prov["bias_selected_on"], "validate")

    def test_thresholds_at_floor_detection(self):
        prov = {"ood_threshold_floor": 0.3}
        self.assertTrue(open_set_provenance_fields(prov, [0.3, 0.3, 0.3])["thresholds_at_floor"])
        self.assertFalse(open_set_provenance_fields(prov, [0.3, 0.41, 0.3])["thresholds_at_floor"])

    def test_non_dict_checkpoint(self):
        self.assertEqual(bias_provenance_from_checkpoint(object())["bias_source"], "unknown")

    def test_deployed_card_declares_bias_provenance(self):
        card = json.loads((ROOT / "android/app/src/main/assets/model_card.json").read_text(encoding="utf-8"))
        ood = card["open_set_ood"]
        for key in ("bias_source", "bias_selected_on", "thresholds_at_floor"):
            self.assertIn(key, ood)


if __name__ == "__main__":
    unittest.main()
