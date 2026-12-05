
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PORTO_DIR = ROOT / "results" / "porto" / "final_test" / "with_ablations"
REPORT_DIR = ROOT / "results" / "report"

METRICS = [
    "MAE_seconds",
    "RMSE_seconds",
    "MAPE_percent",
    "RMSLE",
]

MODELS = [
    "Random Forest",
    "ANN",
    "LSTM",
    "Geo-Conv + LSTM",
    "DeepTTE-inspired",
]

NYC = pd.DataFrame([
    {
        "Model": "Random Forest",
        "Train rows": 1019578,
        "Validation rows": 218487,
        "Test rows": 218466,
        "val_MAE_seconds": 208.307,
        "val_RMSE_seconds": 350.504,
        "val_MAPE_percent": 40.623,
        "val_RMSLE": 0.408,
        "test_MAE_seconds": 204.189,
        "test_RMSE_seconds": 341.366,
        "test_MAPE_percent": 41.156,
        "test_RMSLE": 0.406,
    },
    {
        "Model": "ANN",
        "Train rows": 1019578,
        "Validation rows": 218487,
        "Test rows": 218466,
        "val_MAE_seconds": 208.091,
        "val_RMSE_seconds": 364.310,
        "val_MAPE_percent": 29.882,
        "val_RMSLE": 0.383,
        "test_MAE_seconds": 206.285,
        "test_RMSE_seconds": 352.130,
        "test_MAPE_percent": 30.563,
        "test_RMSLE": 0.385,
    },
])


def save_horizontal(
    frame,
    label_col,
    metric_col,
    title,
    filename
):
    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.barh(
        frame[label_col],
        frame[metric_col]
    )

    ax.invert_yaxis()
    ax.set_title(title)

    ax.set_xlabel(
        metric_col.replace("_", " ")
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / filename,
        dpi=180
    )

    plt.close(fig)


def save_validation_test(frame):
    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    x = np.arange(len(frame))

    ax.bar(
        x - 0.19,
        frame["val_MAE_seconds"],
        width=0.38,
        label="Validation"
    )

    ax.bar(
        x + 0.19,
        frame["test_MAE_seconds"],
        width=0.38,
        label="Test"
    )

    ax.set_xticks(
        x,
        frame["Model"],
        rotation=18,
        ha="right"
    )

    ax.set_ylabel("MAE (seconds)")
    ax.set_title("Porto: Validation vs Test")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / "porto_validation_test.png",
        dpi=180
    )

    plt.close(fig)


def markdown_table(frame, columns):
    header = (
        "| " + " | ".join(columns) + " |"
    )

    separator = (
        "| "
        + " | ".join(["---"] * len(columns))
        + " |"
    )

    rows = []

    for values in frame[columns].itertuples(
        index=False,
        name=None
    ):
        row = [
            f"{value:.3f}"
            if isinstance(
                value,
                (float, np.floating)
            )
            else str(value)
            for value in values
        ]

        rows.append(
            "| " + " | ".join(row) + " |"
        )

    return "\n".join(
        [header, separator, *rows]
    )


def main():
    files = [
        PORTO_DIR / "test_comparison.csv",
        PORTO_DIR / "validation_vs_test.csv",
    ]

    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    porto_test = pd.read_csv(files[0])
    porto_gaps = pd.read_csv(files[1])

    porto_main = (
        porto_test
        .set_index("Model")
        .loc[MODELS]
        .reset_index()
    )

    porto_main_gaps = (
        porto_gaps
        .set_index("Model")
        .loc[MODELS]
        .reset_index()
    )

    porto_ablation = porto_test[
        porto_test["Model"].str.startswith(
            "Ablation "
        )
    ].copy()

    if len(porto_ablation) != 4:
        raise ValueError(
            "Thiếu kết quả Test của bốn biến thể Ablation"
        )

    NYC.to_csv(
        REPORT_DIR / "nyc_summary.csv",
        index=False
    )

    porto_main.to_csv(
        REPORT_DIR / "porto_main_summary.csv",
        index=False
    )

    porto_main_gaps.to_csv(
        REPORT_DIR / "porto_validation_test.csv",
        index=False
    )

    porto_ablation.to_csv(
        REPORT_DIR / "porto_ablation_test.csv",
        index=False
    )

    save_horizontal(
        NYC,
        "Model",
        "test_MAE_seconds",
        "NYC – Final Test MAE",
        "nyc_test_mae.png"
    )

    save_horizontal(
        porto_main,
        "Model",
        "MAE_seconds",
        "Porto – Final Test MAE",
        "porto_test_mae.png"
    )

    save_horizontal(
        porto_ablation,
        "Model",
        "MAE_seconds",
        "Porto – Ablation Test MAE",
        "porto_ablation_mae.png"
    )

    save_validation_test(
        porto_main_gaps
    )

    lines = [
        "# Urban Traffic Travel Time Estimation",
        "",
        "## NYC Taxi Trip Duration",
        "",
        markdown_table(
            NYC,
            [
                "Model",
                "val_MAE_seconds",
                "test_MAE_seconds",
                "test_RMSE_seconds",
                "test_MAPE_percent",
                "test_RMSLE",
            ]
        ),
        "",
        "## Porto Taxi – Final Test",
        "",
        markdown_table(
            porto_main,
            ["Model", *METRICS]
        ),
        "",
        "## Porto – Validation vs Test",
        "",
        markdown_table(
            porto_main_gaps,
            [
                "Model",
                "val_MAE_seconds",
                "test_MAE_seconds",
            ]
        ),
        "",
        "## Porto – Ablation Test",
        "",
        markdown_table(
            porto_ablation,
            ["Model", *METRICS]
        ),
        "",
        "## Figures",
        "",
        "![NYC Test MAE](nyc_test_mae.png)",
        "![Porto Test MAE](porto_test_mae.png)",
        "![Porto Validation vs Test](porto_validation_test.png)",
        "![Porto Ablation](porto_ablation_mae.png)",
        "",
        "## Experimental limitations",
        "",
        "NYC and Porto have different data distributions and feature availability. Do not compare their raw MAE as equivalent benchmarks.",
        "Porto sequence models consume trajectories from completed historical trips, so this is an offline known-route experiment, not a demonstrated pre-departure ETA service.",
        "The dataset-derived duration target and resampling interval require careful leakage assessment.",
        "Check that scikit-learn versions match the saved estimator before publishing final reproducible results.",
    ]

    (
        REPORT_DIR / "experiment_summary.md"
    ).write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("Đã tạo:", REPORT_DIR)


if __name__ == "__main__":
    main()
