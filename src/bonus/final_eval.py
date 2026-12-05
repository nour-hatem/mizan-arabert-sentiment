"""Phase F preflight and one-time evaluation for the six fixed runs."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoTokenizer

from .evaluate import evaluate_model_on_csv_with_predictions, evaluate_test_once_with_predictions
from .model import build_model
from .train import _load_checkpoint


MAX_VALIDATION_PREDICTION_DIFFERENCES = 3
MAX_VALIDATION_MACRO_F_PN_ABS_DIFF = 0.002
TEST_CSV_RELATIVE_PATH = Path("data/splits/arsarcasm_v2/test.csv")
RUNS = (
    {
        "label": "baseline",
        "seed": 42,
        "run_dir": "checkpoints/bonus/repro_arabertv02_base",
        "fallback_config": "configs/bonus/repro_arabertv02_base.yaml",
    },
    {
        "label": "baseline",
        "seed": 43,
        "run_dir": "checkpoints/bonus/repro_arabertv02_base_seed43",
        "fallback_config": "configs/bonus/repro_arabertv02_base.yaml",
    },
    {
        "label": "baseline",
        "seed": 44,
        "run_dir": "checkpoints/bonus/repro_arabertv02_base_seed44",
        "fallback_config": "configs/bonus/repro_arabertv02_base.yaml",
    },
    {
        "label": "mean_pooling",
        "seed": 42,
        "run_dir": "checkpoints/bonus/enh_mean_pooling_seed42",
        "fallback_config": "configs/bonus/enh_mean_pooling.yaml",
    },
    {
        "label": "mean_pooling",
        "seed": 43,
        "run_dir": "checkpoints/bonus/enh_mean_pooling_seed43",
        "fallback_config": "configs/bonus/enh_mean_pooling_seed43.yaml",
    },
    {
        "label": "mean_pooling",
        "seed": 44,
        "run_dir": "checkpoints/bonus/enh_mean_pooling_seed44",
        "fallback_config": "configs/bonus/enh_mean_pooling_seed44.yaml",
    },
)


def _resolve_path(project_root: Path, path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else project_root / path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_output(project_root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _working_changes_exist(project_root: Path, pathspec: str) -> bool:
    return bool(_git_output(project_root, "status", "--porcelain", "--", pathspec))


def _load_run_configuration(project_root: Path, run: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    run_dir = _resolve_path(project_root, run["run_dir"])
    snapshot_path = run_dir / "config.json"
    if snapshot_path.is_file():
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        if not isinstance(snapshot.get("config"), dict):
            raise ValueError(f"Run config snapshot has no config section: {snapshot_path}")
        return snapshot["config"], snapshot

    fallback_path = _resolve_path(project_root, run["fallback_config"])
    with fallback_path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream), {}


def _evaluation_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_model_and_tokenizer(
    config: dict[str, Any],
    evaluation_device: torch.device,
) -> tuple[torch.nn.Module, Any, torch.device]:
    model_config = config["model"]
    tokenizer = AutoTokenizer.from_pretrained(model_config["name"])
    bundle = build_model(
        model_config["name"],
        int(model_config["num_labels"]),
        architecture=model_config.get("architecture", "sequence_classification"),
        loss=model_config.get("loss", "cross_entropy"),
        model_params=model_config.get("params"),
        loss_params=model_config.get("loss_params"),
        class_counts=[1] * int(model_config["num_labels"]),
    )
    return bundle.model.to(evaluation_device), tokenizer, evaluation_device


def _best_history_row(history_path: Path) -> tuple[pd.DataFrame, int, float]:
    history = pd.read_csv(history_path)
    required = {"epoch", "validation_macro_f_pn"}
    if not required.issubset(history.columns):
        raise ValueError(f"History is missing required columns: {history_path}")
    epochs = history["epoch"].astype(int).tolist()
    if len(epochs) != 10 or sorted(epochs) != list(range(1, 11)):
        raise ValueError(f"History must contain epochs 1 through 10 exactly once: {history_path}")
    scores = pd.to_numeric(history["validation_macro_f_pn"], errors="raise")
    if scores.isna().any():
        raise ValueError(f"History contains an empty validation macro F-PN: {history_path}")
    best_score = float(scores.max())
    best_epoch = int(history.loc[scores.eq(best_score), "epoch"].astype(int).min())
    return history, best_epoch, best_score


def _check_validation_predictions(
    project_root: Path,
    config: dict[str, Any],
    run_dir: Path,
    checkpoint: dict[str, Any],
    best_epoch: int,
    best_score: float,
    evaluation_device: torch.device,
) -> dict[str, Any]:
    missing_fields = [key for key in ("epoch", "best_macro_f_pn") if key not in checkpoint]
    if "epoch" in checkpoint and int(checkpoint["epoch"]) != best_epoch:
        raise ValueError(f"Best checkpoint epoch disagrees with history: {run_dir}")
    if "best_macro_f_pn" in checkpoint and abs(float(checkpoint["best_macro_f_pn"]) - best_score) > 1e-9:
        raise ValueError(f"Best checkpoint score disagrees with history: {run_dir}")

    validation_path = _resolve_path(project_root, config["data"]["validation_file"])
    saved_predictions_path = run_dir / "validation_predictions.csv"
    if not saved_predictions_path.is_file():
        raise FileNotFoundError(f"Validation predictions not found: {saved_predictions_path}")

    model, tokenizer, device = _build_model_and_tokenizer(config, evaluation_device)
    model.load_state_dict(checkpoint["model_state"])
    metrics, predictions = evaluate_model_on_csv_with_predictions(
        model,
        tokenizer,
        validation_path,
        batch_size=int(config["training"]["batch_size"]),
        max_length=int(config["training"]["max_length"]),
        device=device,
    )
    saved_predictions = pd.read_csv(saved_predictions_path)
    columns = ["row_index", "true_label", "predicted_label"]
    if not set(columns).issubset(saved_predictions.columns):
        raise ValueError(f"Saved validation predictions have unexpected columns: {saved_predictions_path}")
    if len(saved_predictions) != len(predictions):
        raise ValueError(f"Saved validation prediction count disagrees with evaluation: {run_dir}")
    for column in ("row_index", "true_label"):
        if not np.array_equal(saved_predictions[column].to_numpy(), predictions[column].to_numpy()):
            raise ValueError(f"Saved validation {column} values disagree with evaluation: {run_dir}")
    differing_predictions = int(
        np.count_nonzero(
            saved_predictions["predicted_label"].to_numpy()
            != predictions["predicted_label"].to_numpy()
        )
    )
    score_difference = abs(float(metrics["macro_f_pn"]) - best_score)
    if differing_predictions > MAX_VALIDATION_PREDICTION_DIFFERENCES:
        raise ValueError(f"Too many validation prediction differences: {run_dir}")
    if score_difference > MAX_VALIDATION_MACRO_F_PN_ABS_DIFF:
        raise ValueError(f"Validation macro F-PN disagrees with history: {run_dir}")
    return {
        "payload_fields_missing": missing_fields,
        "validation_prediction_differences": differing_predictions,
        "validation_macro_f_pn": float(metrics["macro_f_pn"]),
        "validation_macro_f_pn_abs_difference": score_difference,
    }


def _timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def run_preflight(
    project_root: str | Path,
    output_dir: str | Path = "results/bonus/phase_f",
) -> dict[str, Any]:
    """Validate all six best checkpoints and write a passing preflight manifest.

    The test CSV is hashed as bytes and is never parsed during preflight. Any failed
    check raises an error and leaves no passing manifest for the evaluation step.
    """
    project_root = Path(project_root).resolve()
    output_path = _resolve_path(project_root, output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    manifest_path = output_path / "manifest.json"
    manifest_path.unlink(missing_ok=True)

    test_csv = project_root / TEST_CSV_RELATIVE_PATH
    test_hash = _sha256_file(test_csv)
    evaluation_device = _evaluation_device()
    checked_runs: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for run in RUNS:
        try:
            run_dir = _resolve_path(project_root, run["run_dir"])
            if (run_dir / "test_evaluation.json").exists():
                raise ValueError(f"Test evaluation marker already exists: {run_dir}")
            history_path = run_dir / "history.csv"
            _, best_epoch, best_score = _best_history_row(history_path)
            checkpoint_path = run_dir / "checkpoint_best.pt"
            if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
                raise ValueError(f"Best checkpoint is missing or empty: {checkpoint_path}")
            checkpoint_hash = _sha256_file(checkpoint_path)
            checkpoint = _load_checkpoint(checkpoint_path)
            config, snapshot = _load_run_configuration(project_root, run)
            validation_check = _check_validation_predictions(
                project_root,
                config,
                run_dir,
                checkpoint,
                best_epoch,
                best_score,
                evaluation_device,
            )
            checked_runs.append(
                {
                    "label": run["label"],
                    "seed": run["seed"],
                    "run_dir": run["run_dir"],
                    "checkpoint_sha256": checkpoint_hash,
                    "best_epoch": best_epoch,
                    "best_validation_macro_f_pn": best_score,
                    "run_git_commit": snapshot.get("git_commit_hash") or "unrecorded",
                    "device": snapshot.get("resolved", {}).get("device") or "unrecorded",
                    **validation_check,
                }
            )
        except Exception as exc:
            failures.append(
                {
                    "label": run["label"],
                    "seed": run["seed"],
                    "message": str(exc),
                }
            )

    if failures:
        details = "; ".join(
            f"{failure['label']} seed {failure['seed']}: {failure['message']}"
            for failure in failures
        )
        raise ValueError(f"Preflight failed for {len(failures)} run(s): {details}")

    manifest = {
        "status": "preflight_passed",
        "created_at_utc": _timestamp_utc(),
        "evaluation_device": str(evaluation_device),
        "test_csv": str(TEST_CSV_RELATIVE_PATH),
        "test_csv_sha256": test_hash,
        "evaluation_code_git_commit": _git_output(project_root, "rev-parse", "HEAD"),
        "src_has_uncommitted_changes": _working_changes_exist(project_root, "src/"),
        "configs_has_uncommitted_changes": _working_changes_exist(project_root, "configs/"),
        "runs": checked_runs,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _verify_manifest_hashes(
    project_root: Path,
    manifest: dict[str, Any],
) -> None:
    if manifest.get("status") != "preflight_passed":
        raise ValueError("Final evaluation requires a preflight_passed manifest")
    recorded_runs = {
        (run.get("label"), int(run.get("seed"))): run
        for run in manifest.get("runs", [])
        if "seed" in run
    }
    expected_runs = {(run["label"], run["seed"]) for run in RUNS}
    if set(recorded_runs) != expected_runs:
        raise ValueError("Preflight manifest does not contain all six expected runs")
    for run in RUNS:
        run_dir = _resolve_path(project_root, run["run_dir"])
        checkpoint_path = run_dir / "checkpoint_best.pt"
        if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
            raise ValueError(f"Best checkpoint is missing or empty: {checkpoint_path}")
        current_hash = _sha256_file(checkpoint_path)
        recorded_hash = recorded_runs[(run["label"], run["seed"])].get("checkpoint_sha256")
        if current_hash != recorded_hash:
            raise ValueError(f"Checkpoint hash changed since preflight: {checkpoint_path}")
    test_csv = project_root / TEST_CSV_RELATIVE_PATH
    if _sha256_file(test_csv) != manifest.get("test_csv_sha256"):
        raise ValueError("Test CSV hash changed since preflight")
    for run in RUNS:
        marker = _resolve_path(project_root, run["run_dir"]) / "test_evaluation.json"
        if marker.exists():
            raise ValueError(f"Test evaluation marker already exists: {marker}")


def _metrics_with_macro_f1(metrics: dict[str, Any]) -> dict[str, Any]:
    result = dict(metrics)
    result["macro_f1"] = float(np.mean([item["f1"] for item in metrics["per_class"].values()]))
    return result


def _metric_columns() -> list[str]:
    columns = ["accuracy", "weighted_f1", "macro_f_pn", "macro_f1"]
    for label in ("NEG", "NEU", "POS"):
        for metric in ("precision", "recall", "f1"):
            columns.append(f"{label}_{metric}")
    return columns


def _flat_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    flat = {name: float(metrics[name]) for name in ("accuracy", "weighted_f1", "macro_f_pn", "macro_f1")}
    for label, values in metrics["per_class"].items():
        for metric, value in values.items():
            flat[f"{label}_{metric}"] = float(value)
    return flat


def _write_summaries(
    output_path: Path,
    run_results: list[dict[str, Any]],
    evaluation_device: str,
    evaluation_code_commit: str,
    matches_manifest_commit: bool,
) -> None:
    metric_columns = _metric_columns()
    csv_rows: list[dict[str, Any]] = []
    markdown = [
        "# Phase F final test evaluation",
        "",
        "**The test set is label-shifted relative to validation. No model or checkpoint was chosen using test results.**",
        f"- Evaluation code commit: `{evaluation_code_commit}`",
        f"- Commit matches the manifest evaluation code commit: `{str(matches_manifest_commit).lower()}`",
        f"- Evaluation device: `{evaluation_device}`",
        "",
        "## Per-run metrics",
        "",
        "| Label | Seed | Accuracy | Weighted F1 | Macro F-PN | Three-class macro F1 | NEG precision | NEG recall | NEG F1 | NEU precision | NEU recall | NEU F1 | POS precision | POS recall | POS F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in run_results:
        flat = _flat_metrics(result["metrics"])
        csv_rows.append(
            {
                "label": result["label"],
                "seed": result["seed"],
                "statistic": "run",
                "evaluation_device": evaluation_device,
                **flat,
                "confusion_matrix": json.dumps(result["metrics"]["confusion_matrix"], separators=(",", ":")),
            }
        )
        values = [result["label"], str(result["seed"])] + [f"{flat[column]:.6f}" for column in metric_columns]
        markdown.append("| " + " | ".join(values) + " |")

    markdown.extend(
        [
            "",
            "## Across-seed metrics",
            "",
            "Means and sample standard deviations use the three seeds and ddof=1.",
            "",
            "| Label | Statistic | " + " | ".join(metric_columns) + " |",
            "| --- | --- | " + " | ".join(["---:"] * len(metric_columns)) + " |",
        ]
    )
    for label in ("baseline", "mean_pooling"):
        group = [result for result in run_results if result["label"] == label]
        group_metrics = [_flat_metrics(result["metrics"]) for result in group]
        for statistic in ("mean", "std"):
            aggregate = {
                column: float(
                    np.mean([row[column] for row in group_metrics])
                    if statistic == "mean"
                    else np.std([row[column] for row in group_metrics], ddof=1)
                )
                for column in metric_columns
            }
            csv_rows.append(
                {
                    "label": label,
                    "seed": "",
                    "statistic": statistic,
                    "evaluation_device": evaluation_device,
                    **aggregate,
                    "confusion_matrix": "",
                }
            )
            markdown.append(
                "| " + " | ".join([label, statistic] + [f"{aggregate[column]:.6f}" for column in metric_columns]) + " |"
            )

    markdown.extend(
        ["", "## Confusion matrices", "", "Matrix row and column order is NEG, NEU, POS.", ""]
    )
    matrix_sums: dict[str, np.ndarray] = {}
    for label in ("baseline", "mean_pooling"):
        group = [result for result in run_results if result["label"] == label]
        matrix_sums[label] = np.sum(
            [np.asarray(result["metrics"]["confusion_matrix"], dtype=int) for result in group], axis=0
        )
        markdown.extend([f"### {label}", ""])
        for result in group:
            matrix = result["metrics"]["confusion_matrix"]
            markdown.append(f"Seed {result['seed']}: `{json.dumps(matrix, separators=(',', ':'))}`")
        summed = matrix_sums[label].tolist()
        markdown.append(f"Summed: `{json.dumps(summed, separators=(',', ':'))}`")
        csv_rows.append(
            {
                "label": label,
                "seed": "",
                "statistic": "summed_confusion_matrix",
                "evaluation_device": evaluation_device,
                "confusion_matrix": json.dumps(summed, separators=(",", ":")),
            }
        )
        markdown.append("")

    csv_path = output_path / "phase_f_test_summary.csv"
    markdown_path = output_path / "phase_f_test_summary.md"
    columns = ["label", "seed", "statistic", "evaluation_device", *metric_columns, "confusion_matrix"]
    pd.DataFrame(csv_rows, columns=columns).to_csv(csv_path, index=False)
    markdown_path.write_text("\n".join(markdown).rstrip() + "\n", encoding="utf-8")


def run_final_evaluation(
    project_root: str | Path,
    output_dir: str | Path = "results/bonus/phase_f",
) -> dict[str, Any]:
    """Run the fixed six test evaluations after hash-verified preflight."""
    project_root = Path(project_root).resolve()
    output_path = _resolve_path(project_root, output_dir)
    manifest_path = output_path / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Preflight manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _verify_manifest_hashes(project_root, manifest)
    evaluation_device = _evaluation_device()
    evaluation_code_commit = _git_output(project_root, "rev-parse", "HEAD")
    matches_manifest_commit = evaluation_code_commit == manifest.get("evaluation_code_git_commit")
    output_path.mkdir(parents=True, exist_ok=True)
    test_csv = project_root / TEST_CSV_RELATIVE_PATH
    run_results: list[dict[str, Any]] = []
    for run in RUNS:
        run_dir = _resolve_path(project_root, run["run_dir"])
        config, snapshot = _load_run_configuration(project_root, run)
        checkpoint_path = run_dir / "checkpoint_best.pt"
        checkpoint = _load_checkpoint(checkpoint_path)
        model, tokenizer, device = _build_model_and_tokenizer(config, evaluation_device)
        model.load_state_dict(checkpoint["model_state"])
        metrics, _ = evaluate_test_once_with_predictions(
            model,
            tokenizer,
            test_csv,
            run_dir,
            batch_size=int(config["training"]["batch_size"]),
            max_length=int(config["training"]["max_length"]),
            device=device,
        )
        metrics = _metrics_with_macro_f1(metrics)
        prediction_name = f"{run['label']}_seed{run['seed']}_test_predictions.csv"
        shutil.copy2(run_dir / "test_predictions.csv", output_path / prediction_name)
        metrics_name = f"{run['label']}_seed{run['seed']}_metrics.json"
        (output_path / metrics_name).write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        run_results.append(
            {
                "label": run["label"],
                "seed": run["seed"],
                "evaluation_device": str(evaluation_device),
                "metrics": metrics,
                "predictions_file": prediction_name,
                "metrics_file": metrics_name,
            }
        )

    _write_summaries(
        output_path,
        run_results,
        str(evaluation_device),
        evaluation_code_commit,
        matches_manifest_commit,
    )
    return {
        "status": "complete",
        "output_dir": str(output_path),
        "evaluation_device": str(evaluation_device),
        "evaluation_code_git_commit": evaluation_code_commit,
        "matches_manifest_commit": matches_manifest_commit,
        "runs": run_results,
    }
