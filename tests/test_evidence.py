"""Scientific acceptance validates saved records, without running ML code."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.demo.evidence import FEATURES, MAIN_MODELS, METRICS, POLICY, SOURCES, collect_model_evidence


class ModelEvidenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.summary = {
            "dataset": "Porto Taxi Trajectory", "experiment": "offline_known_route",
            "train_rows": 100, "validation_rows": 20, "test_rows": 30,
            "used_test_for_training": False, "include_ablations": True,
            "models": [],
            "status": "pass", "inputs_unchanged": True, "policy": POLICY,
            "used_test_for_selection": False, "weights_retrained": False,
        }
        values = {
            "Random Forest": [160.0, 330.0, 23.0, 0.29],
            "ANN": [161.0, 350.0, 21.0, 0.30],
            "LSTM": [135.0, 285.0, 18.0, 0.25],
            "Geo-Conv + LSTM": [130.0, 260.0, 17.3, 0.245],
            "DeepTTE-inspired": [123.82759886266231, 244.95640841412103, 16.955394008811332, 0.23543818061035265],
            "Ablation base": [128.0, 255.0, 17.1, 0.24],
            "Ablation attention_only": [127.0, 256.0, 17.0, 0.239],
            "Ablation local_only": [123.95676904836665, 243.60179375696865, 16.993617828349812, 0.23508752886472656],
            "Ablation full": [123.82759886266231, 244.95640841412103, 16.955394008811332, 0.23543818061035265],
        }
        self.summary["models"] = [
            {"Model": name, "Train rows": 100, "inference_policy": {"Random Forest": "saved_random_forest_predict_unchanged", "ANN": "saved_tabular_ann_unchanged"}.get(name, POLICY), **dict(zip(METRICS, metrics))}
            for name, metrics in values.items()
        ]
        self.metadata = {
            "experiment": "offline_known_route", "train_rows": 100, "val_rows": 20,
            "features": FEATURES, "target": "duration_seconds", "target_transform": "log1p",
            "test_used": False,
        }
        self.freeze = {"policy": POLICY, "status": "frozen"}
        for field, relative in (("checkpoint_sha256", "models/porto/deeptte/full/model.pth"),
                                ("scaler_sha256", "models/porto/deeptte/full/scaler.joblib"),
                                ("inference_source_sha256", "src/porto/inference.py")):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"frozen fixture")
            self.freeze[field] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.write_sources()

    def path(self, name):
        return self.root / SOURCES[name]

    def write_sources(self):
        for path in SOURCES.values():
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        self.path("policy_freeze").write_text(json.dumps(self.freeze), encoding="utf-8")
        self.summary["freeze"] = {"sha256": hashlib.sha256(self.path("policy_freeze").read_bytes()).hexdigest()}
        self.path("test_summary").write_text(json.dumps(self.summary), encoding="utf-8")
        self.path("model_metadata").write_text(json.dumps(self.metadata), encoding="utf-8")
        self.write_csv(self.summary["models"])

    def write_csv(self, rows):
        with self.path("test_comparison").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["Model", "Train rows", "inference_policy", *METRICS])
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def failed_check(report, name):
        return next(check for check in report["checks"] if check["name"] == name)

    def test_valid_sources_preserve_scope_and_metric_direction(self):
        report = collect_model_evidence(self.root)
        self.assertEqual(report["status"], "pass", report)
        self.assertTrue(report["recorded_only"])
        self.assertFalse(report["pre_departure_accuracy_verified"])
        self.assertFalse(report["statistical_significance_verified"])
        self.assertEqual(list(report["recorded_metrics"]), list(MAIN_MODELS))
        deep_mae = report["recorded_metrics"]["DeepTTE-inspired"]["MAE_seconds"]
        self.assertAlmostEqual(report["mae_reduction_percent"]["Random Forest"], (160.0 - deep_mae) / 160.0 * 100.0)
        self.assertEqual(report["local_only_better_metrics"], ["RMSE_seconds", "RMSLE"])
        self.assertIn("Không kết luận full tốt nhất", report["ablation_note"])
        self.assertEqual(report["split_rows"], {"train": 100, "validation": 20, "test": 30})

    def test_model_metadata_row_mismatch_fails(self):
        self.metadata["train_rows"] = 101
        self.write_sources()
        report = collect_model_evidence(self.root)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(self.failed_check(report, "recorded_training_contract")["status"], "fail")

    def test_individual_model_train_rows_must_match_summary(self):
        self.summary["models"][0]["Train rows"] = 99
        self.write_sources()
        report = collect_model_evidence(self.root)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(self.failed_check(report, "recorded_metric_consistency")["status"], "fail")

    def test_csv_metric_disagreement_fails(self):
        rows = [dict(row) for row in self.summary["models"]]
        rows[0]["MAE_seconds"] += 0.001
        self.write_csv(rows)
        report = collect_model_evidence(self.root)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["recorded_metrics"], {})

    def test_nan_is_rejected_even_when_json_and_csv_agree(self):
        self.summary["models"][0]["RMSE_seconds"] = float("nan")
        self.write_sources()
        report = collect_model_evidence(self.root)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(self.failed_check(report, "recorded_metric_consistency")["status"], "fail")

    def test_scope_and_training_flags_cannot_claim_predeparture_validation(self):
        for key, value in (("experiment", "pre_departure"), ("used_test_for_training", True)):
            with self.subTest(key=key):
                original = self.summary[key]
                self.summary[key] = value
                self.write_sources()
                report = collect_model_evidence(self.root)
                self.assertEqual(report["status"], "fail")
                self.assertFalse(report["pre_departure_accuracy_verified"])
                self.summary[key] = original

    def test_feature_order_is_validated(self):
        self.metadata["features"] = list(reversed(FEATURES))
        self.write_sources()
        self.assertEqual(collect_model_evidence(self.root)["status"], "fail")

    def test_sources_are_fingerprinted_and_never_modified(self):
        before = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        report = collect_model_evidence(self.root)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(before, {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()})
        self.assertEqual(len(report["sources"]), 4)
        for source in report["sources"]:
            raw = (self.root / source["relative_path"]).read_bytes()
            self.assertEqual(source["sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(source["size_bytes"], len(raw))

    def test_missing_final_test_source_is_failure_not_a_fallback(self):
        self.path("test_comparison").unlink()
        report = collect_model_evidence(self.root)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["recorded_metrics"], {})

    def test_changed_frozen_artifact_and_policy_are_rejected(self):
        path = self.root / "src/porto/inference.py"
        path.write_bytes(b"changed inference")
        self.assertEqual(collect_model_evidence(self.root)["status"], "fail")
        path.write_bytes(b"frozen fixture")
        self.summary["policy"] = "legacy_dynamic_padding"
        self.write_sources()
        self.assertEqual(collect_model_evidence(self.root)["status"], "fail")

    def test_per_model_policy_and_freeze_link_are_validated(self):
        self.summary["models"][2]["inference_policy"] = "legacy_dynamic_padding"
        self.write_sources()
        self.assertEqual(collect_model_evidence(self.root)["status"], "fail")
        self.summary["models"][2]["inference_policy"] = POLICY
        self.write_sources()
        self.summary["freeze"]["sha256"] = "wrong"
        self.path("test_summary").write_text(json.dumps(self.summary), encoding="utf-8")
        self.assertEqual(collect_model_evidence(self.root)["status"], "fail")


if __name__ == "__main__":
    unittest.main()
