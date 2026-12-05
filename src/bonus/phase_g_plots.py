"""Create Phase G figures from committed history and metrics artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SEEDS = (42, 43, 44)
MODELS = ("baseline", "mean_pooling")
LABELS = ("NEG", "NEU", "POS")

MODEL_TITLES = {
    "baseline": "Baseline AraBERTv02",
    "mean_pooling": "Mean pooling",
}

RUNS = (
    {
        "model": "baseline",
        "seed": 42,
        "history": "checkpoints/bonus/repro_arabertv02_base/history.csv",
        "metrics": "results/bonus/phase_f/baseline_seed42_metrics.json",
    },
    {
        "model": "baseline",
        "seed": 43,
        "history": "checkpoints/bonus/repro_arabertv02_base_seed43/history.csv",
        "metrics": "results/bonus/phase_f/baseline_seed43_metrics.json",
    },
    {
        "model": "baseline",
        "seed": 44,
        "history": "checkpoints/bonus/repro_arabertv02_base_seed44/history.csv",
        "metrics": "results/bonus/phase_f/baseline_seed44_metrics.json",
    },
    {
        "model": "mean_pooling",
        "seed": 42,
        "history": "checkpoints/bonus/enh_mean_pooling_seed42/history.csv",
        "metrics": "results/bonus/phase_f/mean_pooling_seed42_metrics.json",
    },
    {
        "model": "mean_pooling",
        "seed": 43,
        "history": "checkpoints/bonus/enh_mean_pooling_seed43/history.csv",
        "metrics": "results/bonus/phase_f/mean_pooling_seed43_metrics.json",
    },
    {
        "model": "mean_pooling",
        "seed": 44,
        "history": "checkpoints/bonus/enh_mean_pooling_seed44/history.csv",
        "metrics": "results/bonus/phase_f/mean_pooling_seed44_metrics.json",
    },
)

HISTORY_COLUMNS = (
    "epoch",
    "train_loss",
    "train_accuracy",
    "train_macro_f_pn",
    "validation_loss",
    "validation_accuracy",
    "validation_macro_f_pn",
)

METRICS_KEYS = ("per_class", "confusion_matrix")

MODEL_COLORS = {
    "baseline": ("#08306b", "#08519c", "#2171b5"),
    "mean_pooling": ("#6baed6", "#9ecae1", "#c6dbef"),
}

BAR_COLORS = {
    "baseline": "#08519c",
    "mean_pooling": "#9ecae1",
}

GRID_COLOR = "#dbe9f6"
EDGE_COLOR = "#08306b"
TEXT_COLOR = "#08306b"

CURVE_METRICS = (
    ("train_loss", "validation_loss", "Loss"),
    ("train_accuracy", "validation_accuracy", "Accuracy"),
    ("train_macro_f_pn", "validation_macro_f_pn", "Macro F-PN"),
)


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], path: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"Missing expected column(s) {missing} in history file: {path}")


def _load_history(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"History file not found: {path}")
    frame = pd.read_csv(path)
    _require_columns(frame, HISTORY_COLUMNS, path)
    return frame


def _load_metrics(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    missing = [key for key in METRICS_KEYS if key not in metrics]
    if missing:
        raise KeyError(f"Missing expected key(s) {missing} in metrics file: {path}")
    per_class = metrics["per_class"]
    missing_labels = [label for label in LABELS if label not in per_class]
    if missing_labels:
        raise KeyError(
            f"Missing expected per_class label(s) {missing_labels} in metrics file: {path}"
        )
    for label in LABELS:
        if "f1" not in per_class[label]:
            raise KeyError(
                f"Missing expected per_class f1 key for {label} in metrics file: {path}"
            )
    matrix = np.asarray(metrics["confusion_matrix"], dtype=float)
    if matrix.shape != (len(LABELS), len(LABELS)):
        raise ValueError(
            f"Confusion matrix shape is {matrix.shape}, expected {(len(LABELS), len(LABELS))}: {path}"
        )
    return metrics


def _seed_color(model: str, seed: int) -> str:
    return MODEL_COLORS[model][SEEDS.index(seed)]


def _best_epoch(frame: pd.DataFrame) -> int:
    values = frame["validation_macro_f_pn"].to_numpy(dtype=float)
    epochs = frame["epoch"].to_numpy(dtype=int)
    return int(epochs[int(np.argmax(values))])


def _load_runs(project_root: Path) -> list[dict]:
    runs = []
    for spec in RUNS:
        history_path = project_root / spec["history"]
        metrics_path = project_root / spec["metrics"]
        history = _load_history(history_path)
        metrics = _load_metrics(metrics_path)
        runs.append(
            {
                "model": spec["model"],
                "seed": spec["seed"],
                "history": history,
                "metrics": metrics,
                "best_epoch": _best_epoch(history),
            }
        )
    return runs


def _plot_training_validation_curves(runs: list[dict], output_path: Path) -> None:
    fig, axes = plt.subplots(
        len(MODELS),
        len(CURVE_METRICS),
        figsize=(15, 8),
        sharex=True,
    )
    for row_index, model in enumerate(MODELS):
        model_runs = [run for run in runs if run["model"] == model]
        for column_index, (train_column, validation_column, title) in enumerate(
            CURVE_METRICS
        ):
            axis = axes[row_index, column_index]
            for run in model_runs:
                frame = run["history"]
                color = _seed_color(model, run["seed"])
                epochs = frame["epoch"].to_numpy(dtype=int)
                axis.plot(
                    epochs,
                    frame[train_column].to_numpy(dtype=float),
                    color=color,
                    linestyle="--",
                    linewidth=1.6,
                    label=f"seed {run['seed']} training",
                )
                axis.plot(
                    epochs,
                    frame[validation_column].to_numpy(dtype=float),
                    color=color,
                    linestyle="-",
                    linewidth=1.8,
                    label=f"seed {run['seed']} validation",
                )
                best_rows = frame.loc[frame["epoch"] == run["best_epoch"]]
                best_value = float(best_rows.iloc[0][validation_column])
                axis.plot(
                    [run["best_epoch"]],
                    [best_value],
                    marker="o",
                    markersize=7,
                    markerfacecolor="white",
                    markeredgecolor=color,
                    markeredgewidth=1.6,
                    linestyle="None",
                    label="_nolegend_",
                )
            axis.set_title(f"{MODEL_TITLES[model]}: {title}")
            axis.set_xlabel("Epoch")
            axis.set_ylabel(title)
            axis.set_xticks(np.arange(1, 11))
            axis.grid(True, color=GRID_COLOR, linestyle=":", linewidth=0.6)
            if column_index == 0:
                axis.legend(fontsize=7, frameon=True, framealpha=0.9)
    fig.suptitle(
        "Training and validation curves for baseline and mean pooling",
        fontsize=15,
    )
    fig.text(
        0.5,
        0.01,
        "Dashed lines are training and solid lines are validation. "
        "Open circles mark the earliest best validation macro F-PN epoch.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(output_path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _plot_validation_comparison(runs: list[dict], output_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(11, 6))
    for run in runs:
        frame = run["history"]
        model = run["model"]
        color = _seed_color(model, run["seed"])
        linestyle = "-" if model == "baseline" else "--"
        marker = "o" if model == "baseline" else "s"
        epochs = frame["epoch"].to_numpy(dtype=int)
        values = frame["validation_macro_f_pn"].to_numpy(dtype=float)
        axis.plot(
            epochs,
            values,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=4.5,
            linewidth=1.8,
            label=f"{MODEL_TITLES[model]} seed {run['seed']}",
        )
        best_rows = frame.loc[frame["epoch"] == run["best_epoch"]]
        best_value = float(best_rows.iloc[0]["validation_macro_f_pn"])
        axis.scatter(
            [run["best_epoch"]],
            [best_value],
            marker="*",
            s=150,
            color=color,
            edgecolors="white",
            linewidths=0.8,
            zorder=6,
        )
    axis.set_title("Validation macro F-PN per epoch for all six runs")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Validation macro F-PN")
    axis.set_xticks(np.arange(1, 11))
    axis.grid(True, color=GRID_COLOR, linestyle=":", linewidth=0.6)
    axis.legend(fontsize=8, ncol=2, frameon=True, framealpha=0.9)
    fig.text(
        0.5,
        0.01,
        "Stars mark the earliest best validation macro F-PN epoch for each run.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output_path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _row_normalize(matrix: np.ndarray | list) -> tuple[np.ndarray, np.ndarray]:
    counts = np.asarray(matrix, dtype=float)
    row_sums = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(
        counts,
        row_sums,
        out=np.zeros_like(counts),
        where=row_sums != 0,
    )
    return counts, normalized


def _draw_confusion_panel(axis, matrix: np.ndarray | list, title: str):
    counts, normalized = _row_normalize(matrix)
    image = axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(np.arange(len(LABELS)), LABELS)
    axis.set_yticks(np.arange(len(LABELS)), LABELS)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title(title)
    for row_index in range(len(LABELS)):
        for column_index in range(len(LABELS)):
            share = normalized[row_index, column_index]
            text_color = "white" if share > 0.55 else TEXT_COLOR
            axis.text(
                column_index,
                row_index,
                f"{int(round(counts[row_index, column_index]))}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10,
            )
    return image


def _plot_confusion_matrices(runs: list[dict], output_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for axis, run in zip(axes.ravel(), runs):
        image = _draw_confusion_panel(
            axis,
            run["metrics"]["confusion_matrix"],
            f"{MODEL_TITLES[run['model']]} seed {run['seed']}",
        )
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.suptitle(
        "Row-normalized test confusion matrices for each run",
        fontsize=15,
    )
    fig.text(
        0.5,
        0.01,
        "Cell annotations are raw counts. The test set is label-shifted relative to validation.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(output_path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrices_summed(runs: list[dict], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for axis, model in zip(axes, MODELS):
        model_runs = [run for run in runs if run["model"] == model]
        summed = np.sum(
            [np.asarray(run["metrics"]["confusion_matrix"], dtype=float) for run in model_runs],
            axis=0,
        )
        image = _draw_confusion_panel(
            axis,
            summed,
            f"{MODEL_TITLES[model]} summed over seeds",
        )
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.suptitle(
        "Row-normalized summed test confusion matrices by model",
        fontsize=15,
    )
    fig.text(
        0.5,
        0.01,
        "Cell annotations are summed raw counts. The test set is label-shifted relative to validation.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(output_path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _plot_per_class_f1(runs: list[dict], output_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(10, 6))
    positions = np.arange(len(LABELS))
    width = 0.36
    for model_index, model in enumerate(MODELS):
        means = []
        standard_deviations = []
        for label in LABELS:
            values = np.asarray(
                [
                    run["metrics"]["per_class"][label]["f1"]
                    for run in runs
                    if run["model"] == model
                ],
                dtype=float,
            )
            means.append(float(values.mean()))
            standard_deviations.append(float(values.std(ddof=1)))
        offsets = positions + (model_index - (len(MODELS) - 1) / 2.0) * width
        axis.bar(
            offsets,
            means,
            width=width,
            label=MODEL_TITLES[model],
            color=BAR_COLORS[model],
            edgecolor=EDGE_COLOR,
            linewidth=0.8,
            yerr=standard_deviations,
            capsize=4,
            error_kw={
                "ecolor": EDGE_COLOR,
                "elinewidth": 1.0,
                "capthick": 1.0,
            },
        )
    axis.set_title("Per-class test F1 by model, averaged over seeds")
    axis.set_xlabel("Class")
    axis.set_ylabel("Test F1 (mean over seeds)")
    axis.set_xticks(positions, LABELS)
    axis.set_ylim(0.0, 1.0)
    axis.grid(axis="y", color=GRID_COLOR, linestyle=":", linewidth=0.6)
    axis.legend(frameon=True, framealpha=0.9)
    fig.text(
        0.5,
        0.01,
        "Error bars are sample standard deviations over seeds (ddof=1). "
        "The test set is label-shifted relative to validation.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output_path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def run_phase_g_plots(project_root, output_dir=None) -> list[Path]:
    """Generate all Phase G figures and return the written paths."""
    root = Path(project_root)
    output_path = (
        root / "results/bonus/phase_g/figures"
        if output_dir is None
        else Path(output_dir)
    )
    output_path.mkdir(parents=True, exist_ok=True)

    runs = _load_runs(root)

    created = [
        output_path / "training_validation_curves.png",
        output_path / "validation_curves_comparison.png",
        output_path / "confusion_matrices.png",
        output_path / "confusion_matrices_summed.png",
        output_path / "per_class_f1_test.png",
    ]
    _plot_training_validation_curves(runs, created[0])
    _plot_validation_comparison(runs, created[1])
    _plot_confusion_matrices(runs, created[2])
    _plot_confusion_matrices_summed(runs, created[3])
    _plot_per_class_f1(runs, created[4])
    return created


if __name__ == "__main__":
    run_phase_g_plots(Path.cwd())
