"""Plot the saved Validation audit; no inference, training or Test reads."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "results/porto/demo/validation_inference_audit.json"
OUTPUT = ROOT / "results/porto/demo/inference_consistency_validation.png"


def main():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if report.get("status") != "pass":
        raise ValueError("A successful Validation audit is required")
    variants = {item["name"]: item for item in report["variants"]}
    names = ("legacy_dynamic_batch128_original", "canonical_batch128_original")
    keys = ("p50_abs_seconds", "p95_abs_seconds", "max_abs_seconds")
    labels = ("Median", "95th percentile", "Maximum")
    fig, ax = plt.subplots(figsize=(9, 5.7))
    x = np.arange(len(keys))
    for offset, name, color, label in (
        (-0.2, names[0], "#cf6b32", "Legacy: dynamic padding"),
        (0.2, names[1], "#287a91", "Canonical: exact-length groups"),
    ):
        values = [variants[name]["difference"][key] for key in keys]
        if any(value <= 0 for value in values):
            raise ValueError("Log-scale bars require positive differences")
        bars = ax.bar(x + offset, values, width=0.36, color=color, label=label)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value * 1.24, f"{value:.4g} s",
                    ha="center", va="bottom", fontsize=10)
    ax.set_yscale("log")
    ax.set_ylim(0.00005, 1000)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Absolute difference from single-trip ETA (seconds; log scale)")
    ax.set_title(f"Validation inference consistency — {report['sample']['rows']:,} trips\n"
                 "Same checkpoint and batch size 128", pad=15)
    ax.grid(axis="y", which="major", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.10, 0.06, "Reference: independent unpadded single-trip inference. Sample covers 252 sequence lengths.",
             fontsize=9, color="#444444")
    fig.text(0.10, 0.025, "These are differences between inference methods, not errors against trip-duration labels.",
             fontsize=9, color="#444444")
    fig.tight_layout(rect=(0.02, 0.10, 1, 1))
    fig.savefig(OUTPUT, dpi=200, facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
