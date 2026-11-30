"""Validation-only Phase E reporting with a per-view majority direction rule."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd


SEEDS = (42, 43, 44)
EXPECTED_EPOCHS = tuple(range(1, 11))
METRICS = ("accuracy", "weighted_f1", "macro_f_pn")
BASELINE_DIRS = {
    42: Path("checkpoints/bonus/repro_arabertv02_base"),
    43: Path("checkpoints/bonus/repro_arabertv02_base_seed43"),
    44: Path("checkpoints/bonus/repro_arabertv02_base_seed44"),
}
CANDIDATE_DIRS = {
    "mean_pooling": {
        42: Path("checkpoints/bonus/enh_mean_pooling_seed42"),
        43: Path("checkpoints/bonus/enh_mean_pooling_seed43"),
        44: Path("checkpoints/bonus/enh_mean_pooling_seed44"),
    },
    "richer_head": {
        42: Path("checkpoints/bonus/enh_richer_head_seed42"),
        43: Path("checkpoints/bonus/enh_richer_head_seed43"),
        44: Path("checkpoints/bonus/enh_richer_head_seed44"),
    },
}
SUMMARY_CSV = Path("checkpoints/bonus/phase_e_rerun_summary.csv")
SUMMARY_MD = Path("checkpoints/bonus/phase_e_rerun_summary.md")


def _history(directory: Path, label: str) -> pd.DataFrame:
    """Read and validate a run's training history, which contains validation metrics."""
    history_path = directory / "history.csv"
    if not history_path.is_file():
        raise FileNotFoundError(f"Missing {label} history: {history_path}")
    frame = pd.read_csv(history_path)
    if "epoch" not in frame.columns:
        raise ValueError(f"{history_path} has no epoch column")
    frame = frame.copy()
    frame["epoch"] = pd.to_numeric(frame["epoch"], errors="raise").astype(int)
    epochs = tuple(sorted(frame["epoch"].tolist()))
    if epochs != EXPECTED_EPOCHS or frame["epoch"].duplicated().any():
        raise ValueError(
            f"{history_path} must contain exactly epochs 1 to 10; found {epochs}"
        )
    required = {f"validation_{metric}" for metric in METRICS}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{history_path} is missing metrics: {sorted(missing)}")
    return frame.sort_values("epoch", kind="stable").reset_index(drop=True)


def _views(frame: pd.DataFrame) -> dict[str, tuple[int, dict[str, float]]]:
    best = frame.sort_values(
        ["validation_macro_f_pn", "epoch"],
        ascending=[False, True],
        kind="stable",
    ).iloc[0]
    last = frame.loc[frame["epoch"] == 10].iloc[0]
    selected = {"best": best, "last": last}
    return {
        view: (
            int(row["epoch"]),
            {metric: float(row[f"validation_{metric}"]) for metric in METRICS},
        )
        for view, row in selected.items()
    }


def _sample_std(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def aggregate_enhancement_rerun(
    *, summary_csv: str | Path = SUMMARY_CSV, summary_markdown: str | Path = SUMMARY_MD
) -> dict[str, Any]:
    """Write per-seed and across-seed validation results for Phase E.

    Best view uses the earliest epoch tied for maximum validation macro F-PN;
    last view uses epoch 10. The decision criterion is macro F-PN: a candidate
    must exceed the baseline mean by more than one baseline sample SD in both
    views, and exceed the baseline on at least two of three seeds in each view.
    """
    run_dirs = {"baseline": BASELINE_DIRS, **CANDIDATE_DIRS}
    per_run: dict[tuple[str, int, str], dict[str, Any]] = {}
    for model, directories in run_dirs.items():
        for seed in SEEDS:
            frame = _history(directories[seed], f"{model} seed {seed}")
            for view, (epoch, values) in _views(frame).items():
                per_run[(model, seed, view)] = {
                    "model": model,
                    "view": view,
                    "seed": seed,
                    "epoch": epoch,
                    **values,
                }

    rows: list[dict[str, Any]] = list(per_run.values())
    baseline_stats: dict[str, dict[str, dict[str, float]]] = {}
    for view in ("best", "last"):
        baseline_stats[view] = {}
        for metric in METRICS:
            baseline_values = [per_run[("baseline", seed, view)][metric] for seed in SEEDS]
            baseline_stats[view][metric] = {
                "mean": sum(baseline_values) / len(baseline_values),
                "std": _sample_std(baseline_values),
            }

    direction_counts: dict[str, dict[str, int]] = {}
    statuses: dict[str, str] = {}
    gains: dict[str, dict[str, dict[str, float | None]]] = {}
    for candidate in CANDIDATE_DIRS:
        direction_counts[candidate] = {
            view: sum(
                per_run[(candidate, seed, view)]["macro_f_pn"]
                > per_run[("baseline", seed, view)]["macro_f_pn"]
                for seed in SEEDS
            )
            for view in ("best", "last")
        }
        direction_majority_both_views = all(
            direction_counts[candidate][view] >= 2 for view in ("best", "last")
        )
        beats_threshold_both_views = all(
            (
                sum(per_run[(candidate, seed, view)]["macro_f_pn"] for seed in SEEDS)
                / len(SEEDS)
                - baseline_stats[view]["macro_f_pn"]["mean"]
            )
            > baseline_stats[view]["macro_f_pn"]["std"]
            for view in ("best", "last")
        )
        statuses[candidate] = (
            "selected"
            if beats_threshold_both_views and direction_majority_both_views
            else "no_reliable_gain"
        )
        gains[candidate] = {}
        for view in ("best", "last"):
            gains[candidate][view] = {}
            for metric in METRICS:
                candidate_mean = sum(
                    per_run[(candidate, seed, view)][metric] for seed in SEEDS
                ) / len(SEEDS)
                baseline_mean = baseline_stats[view][metric]["mean"]
                baseline_std = baseline_stats[view][metric]["std"]
                gains[candidate][view][metric] = (
                    (candidate_mean - baseline_mean) / baseline_std
                    if baseline_std
                    else None
                )

    held_out_seed_means: dict[str, dict[str, dict[str, float]]] = {}
    for candidate in CANDIDATE_DIRS:
        held_out_seed_means[candidate] = {}
        for view in ("best", "last"):
            held_out_seed_means[candidate][view] = {
                "candidate_mean_macro_f_pn": sum(
                    per_run[(candidate, seed, view)]["macro_f_pn"] for seed in (43, 44)
                )
                / 2,
                "baseline_mean_macro_f_pn": sum(
                    per_run[("baseline", seed, view)]["macro_f_pn"] for seed in (43, 44)
                )
                / 2,
            }

    for model in run_dirs:
        for view in ("best", "last"):
            for statistic in ("mean", "std"):
                values = {
                    metric: [per_run[(model, seed, view)][metric] for seed in SEEDS]
                    for metric in METRICS
                }
                summary: dict[str, Any] = {
                    "model": model,
                    "view": view,
                    "seed": statistic,
                    "epoch": None,
                    **{
                        metric: (
                            sum(metric_values) / len(metric_values)
                            if statistic == "mean"
                            else _sample_std(metric_values)
                        )
                        for metric, metric_values in values.items()
                    },
                    "status": statuses.get(model, ""),
                    "beats_baseline_seed_count": (
                        direction_counts[model][view]
                        if model in CANDIDATE_DIRS and statistic == "mean"
                        else None
                    ),
                }
                for candidate in CANDIDATE_DIRS:
                    for metric in METRICS:
                        summary[f"{candidate}_gain_in_baseline_std_{metric}"] = (
                            gains[candidate][view][metric]
                            if model == candidate and statistic == "mean"
                            else None
                        )
                rows.append(summary)

    per_seed_status_rows = []
    for model, seed, view in per_run:
        row = dict(per_run[(model, seed, view)])
        row["status"] = statuses.get(model, "")
        per_seed_status_rows.append(row)
    report_rows = per_seed_status_rows + [
        row for row in rows if row.get("seed") in ("mean", "std")
    ]
    csv_path = Path(summary_csv)
    md_path = Path(summary_markdown)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report_rows).to_csv(csv_path, index=False)

    lines = [
        "# Phase E enhancement rerun summary",
        "",
        "Best selects the earliest epoch with maximum validation macro F-PN; last is epoch 10.",
        "Across-seed standard deviations use the sample standard deviation (ddof=1).",
        "Selection uses macro F-PN: both view means must exceed the corresponding baseline mean by more than its across-seed SD, and the candidate must beat baseline on at least two of three seeds in each view.",
        "",
    ]
    columns = ["model", "seed", "epoch", *METRICS, "status", "beats_baseline_seed_count"]
    for view in ("best", "last"):
        lines.extend([f"## {view.title()} view", "", "| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"])
        for row in report_rows:
            if row["view"] != view:
                continue
            cells = []
            for column in columns:
                value = row.get(column)
                cells.append("" if value is None else f"{value:.6f}" if isinstance(value, float) else str(value))
            lines.append("| " + " | ".join(cells) + " |")
        lines.extend(["", "Candidate mean gains in baseline sample SD units:"])
        for candidate in CANDIDATE_DIRS:
            details = ", ".join(
                f"{metric}={gains[candidate][view][metric]:.3f}"
                if gains[candidate][view][metric] is not None
                else f"{metric}=undefined (baseline SD is zero)"
                for metric in METRICS
            )
            lines.append(
                f"- {candidate}: beats baseline on {direction_counts[candidate][view]} of 3 seeds; "
                f"{details}; status `{statuses[candidate]}`."
            )
        lines.append("")
    lines.extend(
        [
            "## Held-out seeds (not used for screening)",
            "",
            "| Candidate | View | Candidate mean macro F-PN (seeds 43–44) | Baseline mean macro F-PN (seeds 43–44) |",
            "|---|---|---:|---:|",
        ]
    )
    for candidate in CANDIDATE_DIRS:
        for view in ("best", "last"):
            held_out = held_out_seed_means[candidate][view]
            lines.append(
                f"| {candidate} | {view} | {held_out['candidate_mean_macro_f_pn']:.6f} | "
                f"{held_out['baseline_mean_macro_f_pn']:.6f} |"
            )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "status": statuses,
        "beats_baseline_seed_count": direction_counts,
        "gains_in_baseline_std": gains,
        "held_out_seeds_not_used_for_screening": held_out_seed_means,
        "summary_csv": str(csv_path),
        "summary_markdown": str(md_path),
    }
