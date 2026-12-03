"""Build descriptive Phase G tables from committed predictions and metadata."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from pathlib import Path
from typing import Any
import unicodedata

import numpy as np
import pandas as pd

from .evaluate import calculate_metrics


SEEDS = (42, 43, 44)
MODELS = ("baseline", "mean_pooling")
LABELS = ("NEG", "NEU", "POS")
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
EXPECTED_TEST_ROWS = 3_000
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42
BOOTSTRAP_CONFIDENCE = 0.95
BOOTSTRAP_BATCH_SIZE = 100
UNRELIABLE_GROUP_THRESHOLD = 100
METRICS = ("accuracy", "weighted_f1", "macro_f_pn", "macro_f1")

RUNS = {
    ("baseline", 42): "repro_arabertv02_base",
    ("baseline", 43): "repro_arabertv02_base_seed43",
    ("baseline", 44): "repro_arabertv02_base_seed44",
    ("mean_pooling", 42): "enh_mean_pooling_seed42",
    ("mean_pooling", 43): "enh_mean_pooling_seed43",
    ("mean_pooling", 44): "enh_mean_pooling_seed44",
}


def _test_prediction_path(root: Path, model: str, seed: int) -> Path:
    return root / "results/bonus/phase_f" / f"{model}_seed{seed}_test_predictions.csv"


def _read_predictions(path: Path, expected_rows: int | None = None) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"row_index", "true_label", "predicted_label"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Prediction file has unexpected columns: {path}")
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(
            f"Prediction row count is {len(frame)}, expected {expected_rows}: {path}"
        )
    if not np.array_equal(frame["row_index"].to_numpy(), np.arange(len(frame))):
        raise ValueError(f"Prediction row_index is not the zero-based file order: {path}")
    for column in ("true_label", "predicted_label"):
        values = frame[column].to_numpy(dtype=int)
        if np.any((values < 0) | (values >= len(LABELS))):
            raise ValueError(f"{column} contains a label outside NEG, NEU, POS: {path}")
        frame[column] = values
    return frame


def _metrics_from_confusions(confusions: np.ndarray) -> dict[str, np.ndarray]:
    """Apply calculate_metrics definitions to one or more confusion matrices."""
    matrices = np.asarray(confusions, dtype=float)
    if matrices.ndim == 2:
        matrices = matrices[None, :, :]
    support = matrices.sum(axis=2)
    predicted = matrices.sum(axis=1)
    true_positive = np.diagonal(matrices, axis1=1, axis2=2)
    denominator = support + predicted
    f1 = np.divide(
        2.0 * true_positive,
        denominator,
        out=np.zeros_like(true_positive),
        where=denominator != 0,
    )
    total = support.sum(axis=1)
    accuracy = np.divide(
        true_positive.sum(axis=1),
        total,
        out=np.zeros_like(total),
        where=total != 0,
    )
    weighted_f1 = np.divide(
        (f1 * support).sum(axis=1),
        total,
        out=np.zeros_like(total),
        where=total != 0,
    )
    return {
        "accuracy": accuracy,
        "weighted_f1": weighted_f1,
        "macro_f_pn": (f1[:, LABEL_TO_ID["POS"]] + f1[:, LABEL_TO_ID["NEG"]]) / 2.0,
        "macro_f1": f1.mean(axis=1),
    }


def _confusion_from_labels(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    encoded = labels.astype(np.int64) * len(LABELS) + predictions.astype(np.int64)
    return np.bincount(encoded, minlength=len(LABELS) ** 2).reshape(len(LABELS), len(LABELS))


def _metric_values(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    metrics = calculate_metrics(labels, predictions)
    return {
        "accuracy": float(metrics["accuracy"]),
        "weighted_f1": float(metrics["weighted_f1"]),
        "macro_f_pn": float(metrics["macro_f_pn"]),
        "macro_f1": float(
            np.mean([item["f1"] for item in metrics["per_class"].values()])
        ),
    }


def _bootstrap_metric_values(
    labels: np.ndarray,
    predictions: np.ndarray,
    indices: np.ndarray,
) -> dict[str, np.ndarray]:
    batch_count, row_count = indices.shape
    row_offsets = np.arange(batch_count, dtype=np.int64)[:, None] * (len(LABELS) ** 2)
    sampled_labels = labels[indices]
    sampled_predictions = predictions[indices]
    encoded = (
        row_offsets
        + sampled_labels.astype(np.int64) * len(LABELS)
        + sampled_predictions.astype(np.int64)
    )
    confusions = np.bincount(
        encoded.ravel(), minlength=batch_count * (len(LABELS) ** 2)
    ).reshape(batch_count, len(LABELS), len(LABELS))
    if row_count == 0:
        raise ValueError("Cannot bootstrap an empty prediction file")
    return _metrics_from_confusions(confusions)


def _mcnemar_exact_p(discordant_baseline_only: int, discordant_mean_pooling_only: int) -> str:
    total = discordant_baseline_only + discordant_mean_pooling_only
    if total == 0:
        return "1.000000000000E+00"
    lower_tail = sum(math.comb(total, value) for value in range(min(
        discordant_baseline_only, discordant_mean_pooling_only
    ) + 1))
    with localcontext() as context:
        context.prec = 24
        probability = min(Decimal(1), Decimal(2 * lower_tail) / Decimal(2**total))
        return f"{probability:.12E}"


def _paired_tests(
    test_labels: np.ndarray,
    predictions: dict[tuple[str, int], np.ndarray],
) -> pd.DataFrame:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    per_seed_bootstrap = {
        seed: {metric: np.empty(BOOTSTRAP_RESAMPLES, dtype=float) for metric in METRICS}
        for seed in SEEDS
    }
    run_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        baseline = predictions[("baseline", seed)]
        candidate = predictions[("mean_pooling", seed)]
        baseline_correct = baseline == test_labels
        candidate_correct = candidate == test_labels
        baseline_only = int(np.count_nonzero(baseline_correct & ~candidate_correct))
        candidate_only = int(np.count_nonzero(candidate_correct & ~baseline_correct))
        baseline_metrics = _metric_values(test_labels, baseline)
        candidate_metrics = _metric_values(test_labels, candidate)
        row: dict[str, Any] = {
            "seed": seed,
            "discordant_baseline_only": baseline_only,
            "discordant_mean_pooling_only": candidate_only,
            "mcnemar_p_value_raw": _mcnemar_exact_p(baseline_only, candidate_only),
        }
        for metric in METRICS:
            row[f"{metric}_difference"] = candidate_metrics[metric] - baseline_metrics[metric]
        run_rows.append(row)

    for start in range(0, BOOTSTRAP_RESAMPLES, BOOTSTRAP_BATCH_SIZE):
        stop = min(start + BOOTSTRAP_BATCH_SIZE, BOOTSTRAP_RESAMPLES)
        indices = rng.integers(
            0,
            len(test_labels),
            size=(stop - start, len(test_labels)),
            dtype=np.int32,
        )
        for seed in SEEDS:
            baseline_bootstrap = _bootstrap_metric_values(
                test_labels, predictions[("baseline", seed)], indices
            )
            candidate_bootstrap = _bootstrap_metric_values(
                test_labels, predictions[("mean_pooling", seed)], indices
            )
            for metric in METRICS:
                per_seed_bootstrap[seed][metric][start:stop] = (
                    candidate_bootstrap[metric] - baseline_bootstrap[metric]
                )

    rows: list[dict[str, Any]] = []
    for run_row in run_rows:
        seed = int(run_row["seed"])
        row = dict(run_row)
        row["statistic"] = "seed"
        for metric in METRICS:
            samples = per_seed_bootstrap[seed][metric]
            lower, upper = np.percentile(
                samples,
                [100.0 * (1.0 - BOOTSTRAP_CONFIDENCE) / 2.0,
                 100.0 * (1.0 + BOOTSTRAP_CONFIDENCE) / 2.0],
            )
            row[f"{metric}_ci_low"] = float(lower)
            row[f"{metric}_ci_high"] = float(upper)
        rows.append(row)

    mean_row: dict[str, Any] = {
        "seed": "mean",
        "statistic": "mean_over_seeds",
        "discordant_baseline_only": "",
        "discordant_mean_pooling_only": "",
        "mcnemar_p_value_raw": "",
    }
    for metric in METRICS:
        mean_row[f"{metric}_difference"] = float(
            np.mean([row[f"{metric}_difference"] for row in run_rows])
        )
        samples = np.mean(
            np.stack([per_seed_bootstrap[seed][metric] for seed in SEEDS]), axis=0
        )
        lower, upper = np.percentile(
            samples,
            [100.0 * (1.0 - BOOTSTRAP_CONFIDENCE) / 2.0,
             100.0 * (1.0 + BOOTSTRAP_CONFIDENCE) / 2.0],
        )
        mean_row[f"{metric}_ci_low"] = float(lower)
        mean_row[f"{metric}_ci_high"] = float(upper)
    rows.append(mean_row)
    return pd.DataFrame(rows)


def _markdown_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6f}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _markdown_table(frame: pd.DataFrame) -> list[str]:
    headers = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(_markdown_value(row[column]) for column in headers) + " |")
    return lines


def _ascii_category(value: Any) -> str:
    if pd.isna(value):
        return "missing"
    text = "".join(
        "-" if ord(character) > 127 and unicodedata.category(character).startswith("P") else character
        for character in str(value)
    )
    return text.replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _group_analysis(
    metadata: pd.DataFrame,
    test_labels: np.ndarray,
    predictions: dict[tuple[str, int], np.ndarray],
    column: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_values = metadata[column].where(metadata[column].notna(), "missing")
    for group_value in sorted(group_values.unique(), key=lambda value: str(value)):
        selected = group_values.to_numpy() == group_value
        group_labels = test_labels[selected]
        group_size = int(np.count_nonzero(selected))
        by_model: dict[str, dict[str, list[float]]] = {}
        for model in MODELS:
            by_model[model] = {"accuracy": [], "macro_f_pn": []}
            for seed in SEEDS:
                metrics = _metric_values(group_labels, predictions[(model, seed)][selected])
                for metric in by_model[model]:
                    by_model[model][metric].append(metrics[metric])
        baseline_accuracy = float(np.mean(by_model["baseline"]["accuracy"]))
        candidate_accuracy = float(np.mean(by_model["mean_pooling"]["accuracy"]))
        baseline_macro = float(np.mean(by_model["baseline"]["macro_f_pn"]))
        candidate_macro = float(np.mean(by_model["mean_pooling"]["macro_f_pn"]))
        rows.append(
            {
                "group": _ascii_category(group_value),
                "group_size": group_size,
                "unreliable_under_threshold": "yes" if group_size < UNRELIABLE_GROUP_THRESHOLD else "no",
                "baseline_accuracy": baseline_accuracy,
                "mean_pooling_accuracy": candidate_accuracy,
                "accuracy_difference": candidate_accuracy - baseline_accuracy,
                "baseline_macro_f_pn": baseline_macro,
                "mean_pooling_macro_f_pn": candidate_macro,
                "macro_f_pn_difference": candidate_macro - baseline_macro,
            }
        )
    return pd.DataFrame(rows)


def _label_shift_table(
    root: Path,
    test_class_counts: np.ndarray,
    predictions: dict[tuple[str, int], pd.DataFrame],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model in MODELS:
        for seed in SEEDS:
            run_dir = root / "checkpoints/bonus" / RUNS[(model, seed)]
            validation_path = run_dir / "validation_predictions.csv"
            history_path = run_dir / "history.csv"
            validation = _read_predictions(validation_path)
            history = pd.read_csv(history_path, usecols=["epoch", "validation_macro_f_pn"])
            if history.empty:
                raise ValueError(f"History has no completed epochs: {history_path}")
            best_score = pd.to_numeric(history["validation_macro_f_pn"], errors="raise")
            best_epoch = int(pd.to_numeric(history.loc[best_score.idxmax(), "epoch"], errors="raise"))
            val_cm = _confusion_from_labels(
                validation["true_label"].to_numpy(dtype=int),
                validation["predicted_label"].to_numpy(dtype=int),
            ).astype(float)
            val_support = val_cm.sum(axis=1)
            row_rates = np.divide(
                val_cm,
                val_support[:, None],
                out=np.zeros_like(val_cm),
                where=val_support[:, None] != 0,
            )
            expected_cm = row_rates * test_class_counts[:, None]
            expected = _metrics_from_confusions(expected_cm)
            test_frame = predictions[(model, seed)]
            observed = _metric_values(
                test_frame["true_label"].to_numpy(dtype=int),
                test_frame["predicted_label"].to_numpy(dtype=int),
            )
            row: dict[str, Any] = {"model": model, "seed": seed, "best_epoch": best_epoch}
            for metric in ("accuracy", "weighted_f1", "macro_f_pn"):
                row[f"expected_{metric}"] = float(expected[metric][0])
                row[f"observed_{metric}"] = observed[metric]
                row[f"observed_minus_expected_{metric}"] = observed[metric] - float(expected[metric][0])
            rows.append(row)
    return pd.DataFrame(rows)


def _prediction_balance(
    test_labels: np.ndarray,
    predictions: dict[tuple[str, int], np.ndarray],
    validation_labels: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    test_denominator = len(test_labels) * len(SEEDS)
    validation_counts = np.bincount(validation_labels, minlength=len(LABELS))
    for model in MODELS:
        model_predictions = np.concatenate([predictions[(model, seed)] for seed in SEEDS])
        model_true = np.concatenate([test_labels for _ in SEEDS])
        predicted_counts = np.bincount(model_predictions, minlength=len(LABELS))
        true_counts = np.bincount(model_true, minlength=len(LABELS))
        for label_id, label in enumerate(LABELS):
            rows.append(
                {
                    "model": model,
                    "class": label,
                    "predicted_count_summed_over_seeds": int(predicted_counts[label_id]),
                    "predicted_share_summed_over_seeds": predicted_counts[label_id] / test_denominator,
                    "true_count_summed_over_seeds": int(true_counts[label_id]),
                    "true_share_summed_over_seeds": true_counts[label_id] / test_denominator,
                    "validation_count": int(validation_counts[label_id]),
                    "validation_share": validation_counts[label_id] / len(validation_labels),
                }
            )
    return pd.DataFrame(rows)


def _validate_metadata_labels(metadata_path: Path, prediction_frames: dict[tuple[str, int], pd.DataFrame]) -> tuple[pd.DataFrame, np.ndarray]:
    metadata = pd.read_csv(metadata_path)
    required = {"sentiment", "dialect", "sarcasm"}
    if not required.issubset(metadata.columns):
        raise ValueError(f"Raw test metadata has unexpected columns: {metadata_path}")
    sentiment = metadata["sentiment"].astype(str).str.strip().str.upper()
    unknown = ~sentiment.isin(LABEL_TO_ID)
    if unknown.any():
        row_index = int(np.flatnonzero(unknown.to_numpy())[0])
        raise ValueError(
            f"Unknown metadata sentiment at row_index {row_index}: {metadata_path}"
        )
    mapped_labels = sentiment.map(LABEL_TO_ID).to_numpy(dtype=int)
    for (model, seed), frame in prediction_frames.items():
        true_labels = frame["true_label"].to_numpy(dtype=int)
        if len(mapped_labels) != len(true_labels):
            first = min(len(mapped_labels), len(true_labels))
            raise ValueError(
                f"Metadata and prediction row counts differ for {model} seed {seed} at row_index {first}"
            )
        mismatches = np.flatnonzero(mapped_labels != true_labels)
        if mismatches.size:
            row_index = int(mismatches[0])
            raise ValueError(
                f"Metadata label mismatch for {model} seed {seed} at row_index {row_index}: "
                f"metadata sentiment {sentiment.iloc[row_index]} maps to {mapped_labels[row_index]}, "
                f"prediction true_label is {true_labels[row_index]}"
            )
    return metadata, mapped_labels


def run_phase_g_tables(
    project_root: str | Path,
    output_dir: str | Path = "results/bonus/phase_g",
) -> dict[str, str]:
    """Write Phase G CSV tables and a Markdown report from committed artifacts."""
    root = Path(project_root).resolve()
    output_path = Path(output_dir)
    if not output_path.is_absolute():
        output_path = root / output_path

    prediction_frames: dict[tuple[str, int], pd.DataFrame] = {}
    prediction_arrays: dict[tuple[str, int], np.ndarray] = {}
    for model in MODELS:
        for seed in SEEDS:
            key = (model, seed)
            frame = _read_predictions(
                _test_prediction_path(root, model, seed), expected_rows=EXPECTED_TEST_ROWS
            )
            prediction_frames[key] = frame
            prediction_arrays[key] = frame["predicted_label"].to_numpy(dtype=int)

    metadata_path = root / "data/raw/arsarcasm_v2/testing_data.csv"
    metadata, test_labels = _validate_metadata_labels(metadata_path, prediction_frames)
    if len(metadata) != EXPECTED_TEST_ROWS:
        raise ValueError(
            f"Raw test metadata has {len(metadata)} rows, expected {EXPECTED_TEST_ROWS}: {metadata_path}"
        )
    if any(
        not np.array_equal(frame["true_label"].to_numpy(dtype=int), test_labels)
        for frame in prediction_frames.values()
    ):
        raise ValueError("Phase F prediction files do not share the metadata-verified true labels")
    test_class_counts = np.bincount(test_labels, minlength=len(LABELS))

    validation_frames: dict[tuple[str, int], pd.DataFrame] = {}
    for (model, seed), run_name in RUNS.items():
        validation_path = root / "checkpoints/bonus" / run_name / "validation_predictions.csv"
        validation_frames[(model, seed)] = _read_predictions(validation_path)
    validation_labels = validation_frames[("baseline", SEEDS[0])]["true_label"].to_numpy(dtype=int)
    for frame in validation_frames.values():
        if not np.array_equal(frame["true_label"].to_numpy(dtype=int), validation_labels):
            raise ValueError("Validation prediction files do not share the same true labels")

    paired = _paired_tests(test_labels, prediction_arrays)
    label_shift = _label_shift_table(root, test_class_counts, prediction_frames)
    balance = _prediction_balance(test_labels, prediction_arrays, validation_labels)
    dialect = _group_analysis(metadata, test_labels, prediction_arrays, "dialect")
    sarcasm = _group_analysis(metadata, test_labels, prediction_arrays, "sarcasm")

    output_path.mkdir(parents=True, exist_ok=True)
    tables = {
        "paired_tests": paired,
        "label_shift": label_shift,
        "prediction_balance": balance,
        "dialect_groups": dialect,
        "sarcasm_groups": sarcasm,
    }
    for name, frame in tables.items():
        frame.to_csv(output_path / f"{name}.csv", index=False)

    report: list[str] = [
        "# Phase G descriptive analysis",
        "",
        "## Settings",
        "",
        f"- Bootstrap resamples: {BOOTSTRAP_RESAMPLES}",
        f"- Bootstrap random seed: {BOOTSTRAP_SEED}",
        f"- Bootstrap percentile interval: {100.0 * BOOTSTRAP_CONFIDENCE:.0f} percent",
        f"- Bootstrap interval uses the same sampled row indices for both models and all {len(SEEDS)} seeds.",
        f"- Groups with fewer than {UNRELIABLE_GROUP_THRESHOLD} rows are flagged as unreliable.",
        "- McNemar test: exact two-sided test on accuracy, raw p-values, no multiplicity correction.",
        "- Bootstrap intervals measure test-sample noise only and do not measure training-seed variability.",
        "- Metric definitions use src/bonus/evaluate.py calculate_metrics. Bootstrap and fractional confusion-matrix calculations use the same confusion-matrix definitions.",
        "- The test metadata labels were checked against every Phase F prediction file before joining by row index.",
        "- No model is loaded and no model is evaluated again.",
        "",
        "## Paired tests",
        "",
        "Bootstrap percentile intervals measure test-sample noise only.",
        "",
        *_markdown_table(paired),
        "",
        "## Label shift check",
        "",
        *_markdown_table(label_shift),
        "",
        "## Prediction balance",
        "",
        *_markdown_table(balance),
        "",
        "## Dialect groups",
        "",
        *_markdown_table(dialect),
        "",
        "## Sarcasm groups",
        "",
        *_markdown_table(sarcasm),
        "",
        "## Limitations",
        "",
        "- Bootstrap intervals describe test-sample noise only. Training-seed variability is visible in the per-seed results and is not captured by those intervals.",
        f"- Group results are point estimates averaged over seeds. Groups under {UNRELIABLE_GROUP_THRESHOLD} rows are flagged as unreliable, and no inference is made on groups.",
        "- Label shift results are descriptive checks. They do not tune or select anything.",
        "- Phase G results do not change the candidate, checkpoints, success rule, or headline claims.",
        "- The claims ledger in the handoff governs wording.",
        "",
    ]
    report_path = output_path / "phase_g_tables.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    return {
        "output_dir": str(output_path),
        "report": str(report_path),
        **{name: str(output_path / f"{name}.csv") for name in tables},
    }
