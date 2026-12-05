"""Audit batch-dependent inference using Validation only; never rebuild caches.

    python scripts/audit_inference.py --sample-size 1024 --threads 1
    python scripts/audit_inference.py --sample-size 8192 --threads 1 --full-validation
    python scripts/audit_inference.py --sample-size all --threads 1

The fixed tolerance is 0.01 seconds + abs(individual ETA) * 1e-6.
Legacy dynamically padded batches are diagnostic. Only canonical consistency
determines acceptance. Accuracy metrics describe this selected sample only.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPORT_FILE = ROOT / "results/porto/demo/validation_inference_audit.json"
TRIPS_FILE = ROOT / "results/porto/demo/validation_inference_audit_trips.csv"
FULL_PREDICTIONS_FILE = ROOT / "results/porto/demo/canonical_validation_predictions.csv"
ATOL_SECONDS = 0.01
RTOL = 1e-6
CANONICAL_NAMES = (
    "canonical_batch1_original", "canonical_batch32_original", "canonical_batch128_original",
    "canonical_batch128_reversed", "canonical_batch128_shuffled",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sample_size(value):
    if value == "all":
        return None
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--sample-size cần số nguyên dương hoặc all") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("--sample-size cần số nguyên dương hoặc all")
    return result


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--dataset", choices=("val",), default="val", help="Only Validation is permitted")
    result.add_argument("--sample-size", type=sample_size, default=1024)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--threads", type=int, default=1, help="Explicit PyTorch CPU threads for this process")
    result.add_argument("--full-validation", action="store_true", help="After sample consistency passes, evaluate all Validation rows once with canonical batch128")
    return result


def select_indices(lengths, count=1024, seed=42):
    """Include boundary lengths, then one per available stratum, then uniform rows."""
    lengths = np.asarray(lengths)
    require(lengths.ndim == 1 and len(lengths) > 0, "Validation lengths must be a nonempty vector")
    require(np.issubdtype(lengths.dtype, np.integer) and np.all((lengths >= 3) & (lengths <= 256)), "Invalid Validation sequence lengths")
    size = len(lengths) if count is None else min(int(count), len(lengths))
    require(size > 0, "Sample must contain at least one trip")
    rng = np.random.default_rng(seed)
    present = np.unique(lengths)
    edges = [length for length in (3, 5, 256) if length in present]
    require(size >= len(edges), "Sample too small to include all present boundary lengths 3, 5, 256")
    chosen = []
    for length in edges:
        chosen.append(int(rng.choice(np.flatnonzero(lengths == length))))
    remaining_strata = rng.permutation([length for length in present if length not in edges])
    for length in remaining_strata:
        if len(chosen) >= size:
            break
        chosen.append(int(rng.choice(np.flatnonzero(lengths == length))))
    if len(chosen) < size:
        available = np.ones(len(lengths), dtype=bool)
        available[chosen] = False
        chosen.extend(rng.choice(np.flatnonzero(available), size=size - len(chosen), replace=False).tolist())
    return np.sort(np.asarray(chosen, dtype=np.int64))


def difference_summary(reference, prediction, atol_seconds=ATOL_SECONDS, rtol=RTOL):
    reference, prediction = np.asarray(reference, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    require(reference.ndim == 1 and reference.shape == prediction.shape and len(reference) > 0, "Invalid prediction vector shapes")
    require(np.isfinite(reference).all() and np.isfinite(prediction).all(), "Non-finite predictions cannot pass an audit")
    require(np.all(reference > 0) and np.all(prediction > 0), "ETA values must be positive")
    require(np.isfinite(atol_seconds) and np.isfinite(rtol) and atol_seconds >= 0 and rtol >= 0, "Invalid audit tolerance")
    absolute = np.abs(prediction - reference)
    tolerance = atol_seconds + np.abs(reference) * rtol
    return {
        "count": len(reference), "mean_abs_seconds": float(absolute.mean()),
        "p50_abs_seconds": float(np.quantile(absolute, 0.50)),
        "p95_abs_seconds": float(np.quantile(absolute, 0.95)),
        "p99_abs_seconds": float(np.quantile(absolute, 0.99)),
        "max_abs_seconds": float(absolute.max()),
        "counts_above_seconds": {str(threshold): int(np.count_nonzero(absolute > threshold)) for threshold in (0.001, 0.01, 1.0)},
        "out_of_tolerance_count": int(np.count_nonzero(absolute > tolerance)),
        "within_tolerance": bool(np.all(absolute <= tolerance)),
    }


def accuracy_metrics(targets, predictions, scope="selected_validation_sample_only"):
    targets, predictions = np.asarray(targets, dtype=np.float64), np.asarray(predictions, dtype=np.float64)
    require(targets.ndim == 1 and targets.shape == predictions.shape and len(targets) > 0, "Invalid accuracy vectors")
    require(np.isfinite(targets).all() and np.isfinite(predictions).all() and np.all(targets > 0) and np.all(predictions > 0), "Accuracy requires finite positive durations")
    require(scope in ("selected_validation_sample_only", "full_validation"), "Unknown accuracy scope")
    errors = predictions - targets
    return {
        "rows": len(targets), "scope": scope,
        "MAE_seconds": float(np.mean(np.abs(errors))),
        "RMSE_seconds": float(np.sqrt(np.mean(errors ** 2))),
        "MAPE_percent": float(np.mean(np.abs(errors) / targets) * 100),
        "RMSLE": float(np.sqrt(np.mean((np.log1p(predictions) - np.log1p(targets)) ** 2))),
    }


def canonical_acceptance(variants):
    by_name = {item["name"]: item for item in variants}
    canonical_count = sum(item["name"] in CANONICAL_NAMES for item in variants)
    return canonical_count == len(CANONICAL_NAMES) and all(
        name in by_name and by_name[name].get("status") == "pass"
        and by_name[name].get("difference", {}).get("within_tolerance") is True
        for name in CANONICAL_NAMES
    )


def length_coverage(population, sampled):
    population, sampled = np.asarray(population), np.asarray(sampled)
    bins = []
    for lower, upper in ((3, 5), (6, 16), (17, 32), (33, 64), (65, 128), (129, 256)):
        full = population[(population >= lower) & (population <= upper)]
        selected = sampled[(sampled >= lower) & (sampled <= upper)]
        bins.append({
            "lower": lower, "upper": upper, "population_rows": len(full), "sample_rows": len(selected),
            "population_distinct_lengths": len(np.unique(full)), "sample_distinct_lengths": len(np.unique(selected)),
            "population_min": int(full.min()) if len(full) else None, "population_max": int(full.max()) if len(full) else None,
            "sample_min": int(selected.min()) if len(selected) else None, "sample_max": int(selected.max()) if len(selected) else None,
        })
    return bins


def file_stats(paths):
    return {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): {
        "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns,
    } for path in paths}


def fingerprints(paths):
    return {str(path.relative_to(ROOT)): {
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    } for path in paths}


class ValidationCache:
    """Direct read-only memmaps; CSV is checked by signature, never scanned."""

    def __init__(self, source, directory, features, sequence_features, scaler, cache_version=1):
        self.source, self.directory = Path(source), Path(directory)
        require(self.source.name == "val.csv", "Only val.csv is permitted for this audit")
        self.feature_names = list(features)
        self.paths = {key: self.directory / f"val_{filename}" for key, filename in {
            "metadata": "metadata.json", "offsets": "offsets.npy", "sequence": "sequence.bin",
            "features": "features.bin", "targets": "targets.bin",
        }.items()}
        self._mappings = []
        try:
            self._open(sequence_features, scaler, cache_version)
        except BaseException:
            self.close()
            raise

    def _open(self, sequence_features, scaler, version):
        require(all(path.is_file() for path in [self.source, *self.paths.values()]), "Validation source/cache missing; audit will not rebuild it")
        metadata = json.loads(self.paths["metadata"].read_text(encoding="utf-8"))
        require(isinstance(metadata, dict), "Validation metadata must be a JSON object")
        require(len(self.feature_names) == 10 and list(sequence_features) == ["x_km", "y_km", "dx_km", "dy_km"], "Invalid Validation feature schema")
        stat = self.source.stat()
        expected = {"version": version, "source_bytes": stat.st_size, "source_mtime_ns": stat.st_mtime_ns,
                    "features": self.feature_names, "sequence_features": list(sequence_features)}
        require(all(metadata.get(key) == value for key, value in expected.items()), "Validation cache signature/schema mismatch")
        rows, points = metadata.get("rows"), metadata.get("points")
        require(type(rows) is int and rows > 0 and type(points) is int and points > 0, "Invalid Validation row/point counts")
        for key, size in (("sequence", points * 4 * 4), ("features", rows * 10 * 4), ("targets", rows * 4)):
            require(self.paths[key].stat().st_size == size, f"Invalid Validation {key} file size")
        self.offsets = np.load(self.paths["offsets"], mmap_mode="r", allow_pickle=False)
        self._mappings.append(self.offsets)
        require(self.offsets.dtype == np.dtype("int64") and self.offsets.shape == (rows + 1,), "Invalid Validation offsets dtype/shape")
        require(self.paths["offsets"].stat().st_size == self.offsets.offset + self.offsets.nbytes, "Invalid Validation offsets file size")
        require(int(self.offsets[0]) == 0 and int(self.offsets[-1]) == points, "Invalid Validation offset bounds")
        self.lengths = np.diff(self.offsets)
        require(np.all((self.lengths >= 3) & (self.lengths <= 256)), "Invalid Validation sequence lengths")
        for key, shape in (("sequence", (points, 4)), ("features", (rows, 10)), ("targets", (rows,))):
            mapping = np.memmap(self.paths[key], dtype=np.float32, mode="r", shape=shape)
            self._mappings.append(mapping)
            setattr(self, key, mapping)
        self.mean = np.asarray(scaler.mean_, dtype=np.float32).copy()
        self.scale = np.asarray(scaler.scale_, dtype=np.float32).copy()
        require(self.mean.shape == self.scale.shape == (10,) and np.isfinite(self.mean).all()
                and np.isfinite(self.scale).all() and np.all(self.scale > 0), "Invalid saved scaler")
        self.metadata = metadata
        self.rows = rows

    def sample(self, indices):
        sequences = [np.array(self.sequence[int(self.offsets[index]):int(self.offsets[index + 1])], dtype=np.float32, copy=True) for index in indices]
        raw_attributes = np.asarray(self.features[indices], dtype=np.float32)
        attributes = np.asarray((raw_attributes - self.mean) / self.scale, dtype=np.float32)
        targets = np.array(self.targets[indices], dtype=np.float64, copy=True)
        require(all(np.isfinite(sequence).all() for sequence in sequences) and np.isfinite(attributes).all(), "Sample contains non-finite model inputs")
        require(np.isfinite(targets).all() and np.all(targets > 0), "Sample contains invalid Validation targets")
        return sequences, attributes, targets

    def close(self):
        for mapping in reversed(self._mappings):
            handle = getattr(mapping, "_mmap", None)
            if handle is not None:
                handle.close()
        self._mappings.clear()


def decode_logs(logs):
    logs = np.asarray(logs, dtype=np.float64).reshape(-1)
    require(np.isfinite(logs).all(), "Model returned non-finite logits")
    seconds = np.expm1(np.clip(logs, -20, 18))
    require(np.isfinite(seconds).all() and np.all(seconds > 0), "Model returned nonpositive/non-finite ETA")
    return seconds


def infer_individual(model, sequences, attributes):
    import torch
    logs = []
    started = time.perf_counter()
    with torch.inference_mode():
        for index, (sequence, attrs) in enumerate(zip(sequences, attributes)):
            value, _ = model(torch.from_numpy(sequence).unsqueeze(0), torch.tensor([len(sequence)], dtype=torch.long), torch.from_numpy(attrs).unsqueeze(0))
            logs.append(float(value.item()))
            if (index + 1) % 128 == 0 or index + 1 == len(sequences):
                print(f"Individual: {index + 1}/{len(sequences)} chuyến; {time.perf_counter() - started:.1f}s", flush=True)
    return decode_logs(logs)


def infer_legacy_dynamic(model, sequences, attributes, batch_size):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    logs = []
    with torch.inference_mode():
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start:start + batch_size]
            values, _ = model(
                pad_sequence([torch.from_numpy(sequence) for sequence in batch], batch_first=True),
                torch.tensor([len(sequence) for sequence in batch], dtype=torch.long),
                torch.from_numpy(attributes[start:start + batch_size]),
            )
            logs.extend(values.detach().cpu().numpy().reshape(-1).tolist())
    return decode_logs(logs)


def restore_order(values, order):
    values, order = np.asarray(values, dtype=np.float64), np.asarray(order)
    require(values.shape == order.shape and values.ndim == 1, "Invalid reordered prediction shape")
    require(np.array_equal(np.sort(order), np.arange(len(order))), "Order must be a permutation")
    restored = np.empty_like(values)
    restored[order] = values
    return restored


def audit(args):
    import torch
    from src.api import main as api
    from src.porto.inference import INFERENCE_POLICY, predict_seconds

    started = time.perf_counter()
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "status": "fail",
        "dataset": "validation", "dataset_code": "val", "targets_used_for_policy_selection": False,
        "policy": {"reference": "independent_single_trip_forward_no_external_padding", "canonical": "exact_length_groups",
                   "atol_seconds": ATOL_SECONDS, "rtol": RTOL, "acceptance_rule": "absolute_difference <= atol_seconds + abs(reference_seconds) * rtol",
                   "legacy_dynamic_batches": "diagnostic_only", "weights_retrained": False},
        "runtime": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                    "scikit-learn": importlib.metadata.version("scikit-learn"), "torch_cpu_threads": torch.get_num_threads()},
        "variants": [],
    }
    fingerprint_paths = [
        ROOT / "models/porto/deeptte/full" / name for name in ("model.pth", "scaler.joblib", "metadata.json")
    ] + [ROOT / name for name in (
        "src/porto/preprocess.py", "src/porto/train lstm.py", "src/porto/train deeptte.py",
        "src/porto/inference.py", "src/api/main.py", "scripts/audit_inference.py",
    )]
    report["fingerprints_before"] = fingerprints(fingerprint_paths)
    print("Đang mở mô hình và cache Validation hiện có (chỉ đọc)...", flush=True)
    module, model, scaler, metadata, _ = api.load_pipeline()
    baseline = module.baseline
    cache = ValidationCache(
        ROOT / "data/porto/processed/val.csv", ROOT / "data/porto/processed/lstm_cache",
        baseline.FEATURES, baseline.SEQUENCE_FEATURES, scaler, baseline.CACHE_VERSION,
    )
    predictions = {}
    try:
        observed_paths = [cache.source, *cache.paths.values()]
        before = file_stats(observed_paths)
        report["validation_files_before"] = before
        require(cache.rows == metadata.get("val_rows"), "Model metadata and Validation cache row counts differ")
        indices = select_indices(cache.lengths, args.sample_size, args.seed)
        sequences, attributes, targets = cache.sample(indices)
        lengths = cache.lengths[indices]
        unique, counts = np.unique(lengths, return_counts=True)
        report["sample"] = {
            "seed": args.seed, "requested_rows": args.sample_size or "all", "rows": len(indices), "validation_rows": cache.rows,
            "selection": "boundary_lengths_3_5_256_then_one_per_length_stratum_then_uniform_without_replacement",
            "validation_indices": indices.tolist(), "sequence_length_counts": {str(length): int(count) for length, count in zip(unique, counts)},
            "index_sha256_little_endian_int64": hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest(),
            "length_coverage_bins": length_coverage(cache.lengths, lengths),
            "available_boundary_lengths": [length for length in (3, 5, 256) if np.any(cache.lengths == length)],
            "sampled_boundary_lengths": [length for length in (3, 5, 256) if np.any(lengths == length)],
        }
        print(f"Validation: {cache.rows:,} chuyến; chọn {len(indices):,}; {len(unique)} độ dài; CPU threads={torch.get_num_threads()}.", flush=True)
        reference_start = time.perf_counter()
        reference = infer_individual(model, sequences, attributes)
        report["reference"] = {"elapsed_seconds": time.perf_counter() - reference_start, "accuracy": accuracy_metrics(targets, reference)}
        predictions["individual"] = reference
        orders = {"original": np.arange(len(indices)), "reversed": np.arange(len(indices))[::-1], "shuffled": np.random.default_rng(args.seed + 1).permutation(len(indices))}
        variants = [("canonical", batch, "original") for batch in (1, 32, 128)]
        variants += [("canonical", 128, order) for order in ("reversed", "shuffled")]
        variants += [("legacy_dynamic", batch, "original") for batch in (32, 128, 512)]
        variants += [("legacy_dynamic", 512, order) for order in ("reversed", "shuffled")]
        for policy, batch_size, order_name in variants:
            name = f"{policy}_batch{batch_size}_{order_name}"
            operation_start = time.perf_counter()
            item = {"name": name, "policy": policy, "batch_size": batch_size, "order": order_name}
            try:
                order = orders[order_name]
                ordered_sequences = [sequences[index] for index in order]
                ordered_attributes = attributes[order]
                raw = (predict_seconds(model, ordered_sequences, ordered_attributes, batch_size=batch_size)
                       if policy == "canonical" else infer_legacy_dynamic(model, ordered_sequences, ordered_attributes, batch_size))
                prediction = restore_order(raw, order)
                item["difference"] = difference_summary(reference, prediction)
                item["accuracy"] = accuracy_metrics(targets, prediction)
                item["status"] = ("pass" if item["difference"]["within_tolerance"] else "fail") if policy == "canonical" else "diagnostic"
                predictions[name] = prediction
            except Exception as exc:
                item.update(status="fail" if policy == "canonical" else "diagnostic_error", error=f"{type(exc).__name__}: {exc}")
            item["elapsed_seconds"] = time.perf_counter() - operation_start
            report["variants"].append(item)
            print(f"{name}: {item['status'].upper()}; {item['elapsed_seconds']:.1f}s", flush=True)
        full_result = {"status": "skipped", "scope": "full_validation", "requested": args.full_validation}
        if args.full_validation and canonical_acceptance(report["variants"]):
            full_started = time.perf_counter()
            full_result.update(status="fail", rows=cache.rows, batch_size=128, policy=INFERENCE_POLICY)
            print(f"Full Validation: bắt đầu {cache.rows:,} chuyến, canonical batch128; không chạy individual/legacy toàn tập.", flush=True)
            try:
                full_indices = np.arange(cache.rows, dtype=np.int64)
                full_sequences, full_attributes, full_targets = cache.sample(full_indices)
                full_predictions = predict_seconds(model, full_sequences, full_attributes, batch_size=128)
                full_result["accuracy"] = accuracy_metrics(full_targets, full_predictions, scope="full_validation")
                FULL_PREDICTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
                with FULL_PREDICTIONS_FILE.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["validation_index", "sequence_points", "actual_seconds", "predicted_seconds", "policy"])
                    for index, target, prediction in zip(full_indices, full_targets, full_predictions):
                        writer.writerow([int(index), int(cache.lengths[index]), float(target), float(prediction), INFERENCE_POLICY])
                full_result.update(status="pass", predictions_csv=str(FULL_PREDICTIONS_FILE.relative_to(ROOT)))
                del full_sequences, full_attributes, full_targets, full_predictions
            except Exception as exc:
                full_result["error"] = f"{type(exc).__name__}: {exc}"
            full_result["elapsed_seconds"] = time.perf_counter() - full_started
            print(f"Full Validation: {full_result['status'].upper()}; {full_result['elapsed_seconds']:.1f}s", flush=True)
        elif args.full_validation:
            full_result["reason"] = "Canonical sample consistency did not pass; full forward was not run."
        else:
            full_result["reason"] = "No --full-validation supplied."
        report["full_validation"] = full_result
        report["validation_files_after"] = file_stats(observed_paths)
        report["fingerprints_after"] = fingerprints(fingerprint_paths)
        report["inputs_unchanged"] = before == report["validation_files_after"] and report["fingerprints_before"] == report["fingerprints_after"]
        report["canonical_consistent"] = canonical_acceptance(report["variants"])
        full_ok = not args.full_validation or full_result["status"] == "pass"
        report["status"] = "pass" if report["canonical_consistent"] and report["inputs_unchanged"] and full_ok else "fail"
        report["elapsed_seconds"] = time.perf_counter() - started
        REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
        fields = ["validation_index", "sequence_points", "actual_seconds", "allowed_difference_seconds"]
        for name in predictions:
            fields.append(name + "_seconds")
            if name != "individual":
                fields.append(name + "_minus_individual_seconds")
        with TRIPS_FILE.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for position, index in enumerate(indices):
                row = {"validation_index": int(index), "sequence_points": int(lengths[position]), "actual_seconds": float(targets[position]),
                       "allowed_difference_seconds": ATOL_SECONDS + abs(reference[position]) * RTOL}
                for name, prediction in predictions.items():
                    row[name + "_seconds"] = float(prediction[position])
                    if name != "individual":
                        row[name + "_minus_individual_seconds"] = float(prediction[position] - reference[position])
                writer.writerow(row)
        report["per_trip_comparisons"] = str(TRIPS_FILE.relative_to(ROOT))
        return report
    finally:
        cache.close()


def main(argv=None):
    arguments = parser()
    args = arguments.parse_args(argv)
    if not 1 <= args.threads <= 64:
        arguments.error("--threads cần nằm trong khoảng 1–64")
    import torch
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(args.threads)
        try:
            report = audit(args)
        except Exception as exc:
            report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "status": "fail", "dataset": "validation",
                      "error": f"{type(exc).__name__}: {exc}", "policy": {"atol_seconds": ATOL_SECONDS, "rtol": RTOL}}
        REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
        REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Audit: {report['status'].upper()}\nReport: {REPORT_FILE}\nCSV: {TRIPS_FILE}", flush=True)
        return 0 if report["status"] == "pass" else 1
    finally:
        torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
