"""Plot the saved canonical Final Test; no model or dataset is loaded."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
POLICY = "length_grouped_unpadded_v1"
SOURCE = ROOT / "results/porto/final_test" / POLICY
OUTPUT = ROOT / "results/report"


def main():
    summary_file = SOURCE / "test_summary.json"
    comparison_file = SOURCE / "test_comparison.csv"
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    if summary.get("status") != "pass" or summary.get("policy") != POLICY:
        raise ValueError("A successful canonical Final Test report is required")
    with comparison_file.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    names = [row["Model"] for row in rows]
    if names != summary["predeclared_models"] or len(names) != 9:
        raise ValueError("All nine predeclared models must be present in order")
    metrics = ("MAE_seconds", "RMSE_seconds", "MAPE_percent", "RMSLE")
    for row, recorded in zip(rows, summary["models"]):
        for metric in metrics:
            if abs(float(row[metric]) - recorded[metric]) > 1e-9:
                raise ValueError("CSV and JSON metrics disagree")
    labels = [name.replace("Ablation ", "Abl. ") for name in names]
    colors = ["#19806a" if name in ("DeepTTE-inspired", "Ablation full") else "#507fa5" for name in names]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    for ax, metric, title, unit, precision in zip(
        axes.flat, metrics, ("MAE", "RMSE", "MAPE", "RMSLE"),
        ("seconds", "seconds", "percent", "log error"), (3, 3, 3, 4),
    ):
        values = [float(row[metric]) for row in rows]
        bars = ax.barh(labels, values, color=colors, height=0.66)
        ax.invert_yaxis()
        ax.bar_label(bars, labels=[f"{value:.{precision}f}" for value in values], padding=4, fontsize=9)
        ax.set_xlim(0, max(values) * 1.2)
        ax.set_title(f"{title} (lower is better)", fontsize=12)
        ax.set_xlabel(unit)
        ax.tick_params(axis="y", labelsize=10)
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Porto Final Test: 229,849 historical trips\nFrozen sequence inference; unchanged saved checkpoints", fontsize=15)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    png = OUTPUT / "porto_canonical_test_metrics.png"
    fig.savefig(png, dpi=200, facecolor="white")
    plt.close(fig)
    manifest = {
        "policy": POLICY, "test_rows": summary["test_rows"], "models": names,
        "scope": "offline_known_route; not pre-departure accuracy",
        "sources": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (summary_file, comparison_file)},
        "output": png.relative_to(ROOT).as_posix(),
        "output_sha256": hashlib.sha256(png.read_bytes()).hexdigest(),
        "inference_or_training_run": False,
    }
    (OUTPUT / "porto_canonical_figure.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(png)


if __name__ == "__main__":
    main()
