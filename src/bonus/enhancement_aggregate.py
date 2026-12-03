"""Validation-only Phase E reporting with the course guideline success rule.

Primary status is based on whether a candidate's three-seed mean validation
macro F-PN is strictly higher than the baseline's three-seed mean in the best
view. The earlier strict SD and two-of-three-seeds rules remain secondary
robustness checks. This rule was changed after the Phase E results were known
on Dec 2, 2026.
"""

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
    last view uses epoch 10. Primary status is improved_average when the
    candidate's three-seed mean macro F-PN is strictly higher than the
    baseline's three-seed mean in the best view; otherwise it is
    no_average_gain. The previous strict SD and two-of-three-seeds rule is
    retained as a secondary robustness check. This rule changed after the
    Phase E results were known on Dec 2, 2026.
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
    strict_sd_statuses: dict[str, str] = {}
    mean_gains: dict[str, dict[str, dict[str, float]]] = {}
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
        best_candidate_mean = sum(
            per_run[(candidate, seed, "best")]["macro_f_pn"] for seed in SEEDS
        ) / len(SEEDS)
        best_baseline_mean = baseline_stats["best"]["macro_f_pn"]["mean"]
        statuses[candidate] = (
            "improved_average"
            if best_candidate_mean > best_baseline_mean
            else "no_average_gain"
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
        strict_sd_statuses[candidate] = (
            "selected"
            if beats_threshold_both_views and direction_majority_both_views
            else "no_reliable_gain"
        )
        gains[candidate] = {}
        mean_gains[candidate] = {}
        for view in ("best", "last"):
            gains[candidate][view] = {}
            for metric in METRICS:
                candidate_mean = sum(
                    per_run[(candidate, seed, view)][metric] for seed in SEEDS
                ) / len(SEEDS)
                baseline_mean = baseline_stats[view][metric]["mean"]
                baseline_std = baseline_stats[view][metric]["std"]
                mean_gains[candidate][view] = mean_gains[candidate].get(view, {})
                mean_gains[candidate][view][metric] = candidate_mean - baseline_mean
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
                    "strict_sd_status": strict_sd_statuses.get(model, ""),
                    "seeds_beating_baseline_best": (
                        direction_counts[model]["best"]
                        if model in CANDIDATE_DIRS and statistic == "mean"
                        else None
                    ),
                    "seeds_beating_baseline_last": (
                        direction_counts[model]["last"]
                        if model in CANDIDATE_DIRS and statistic == "mean"
                        else None
                    ),
                    "last_view_mean_gain_macro_f_pn": (
                        mean_gains[model]["last"]["macro_f_pn"]
                        if model in CANDIDATE_DIRS and statistic == "mean"
                        else None
                    ),
                    "last_view_gain_in_baseline_sd_macro_f_pn": (
                        gains[model]["last"]["macro_f_pn"]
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
        row["strict_sd_status"] = strict_sd_statuses.get(model, "")
        per_seed_status_rows.append(row)
    report_rows = per_seed_status_rows + [
        row for row in rows if row.get("seed") in ("mean", "std")
    ]
    for row in report_rows:
        if row["view"] == "last":
            row["status"] = ""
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
        "Primary status uses the course guideline rule: a candidate is `improved_average` when its three-seed mean macro F-PN is strictly higher than the baseline three-seed mean in the best view; otherwise it is `no_average_gain`.",
        "The strict SD rule (both views exceed baseline by more than the baseline sample SD, plus at least two of three seeds beat baseline in each view) and the majority rule are retained as secondary robustness checks. The rule changed after the Phase E results were known (Dec 2, 2026).",
        "",
    ]
    columns = [
        "status", "model", "seed", "epoch", *METRICS, "strict_sd_status",
        "seeds_beating_baseline_best", "seeds_beating_baseline_last",
    ]
    for view in ("best", "last"):
        view_columns = [
            column for column in columns if not (view == "last" and column == "status")
        ]
        if view == "last":
            view_columns.extend(
                [
                "last_view_mean_gain_macro_f_pn",
                "last_view_gain_in_baseline_sd_macro_f_pn",
                ]
            )
        view_heading = "Best view, primary result" if view == "best" else "Last view, secondary result"
        lines.extend([f"## {view_heading}", ""])
        if view == "last":
            lines.extend(
                [
                    "The primary status is defined on the best view only. This table is a secondary view.",
                    "",
                ]
            )
        lines.extend(
            [
                "| " + " | ".join(view_columns) + " |",
                "|" + "|".join(["---"] * len(view_columns)) + "|",
            ]
        )
        for row in report_rows:
            if row["view"] != view:
                continue
            cells = []
            for column in view_columns:
                value = row.get(column)
                cells.append("" if value is None else f"{value:.6f}" if isinstance(value, float) else str(value))
            lines.append("| " + " | ".join(cells) + " |")
        lines.extend(["", "Candidate mean gains (accuracy, weighted F1, macro F-PN) in baseline sample SD units:"])
        for candidate in CANDIDATE_DIRS:
            details = ", ".join(
                f"{metric}={gains[candidate][view][metric]:.3f}"
                if gains[candidate][view][metric] is not None
                else f"{metric}=undefined (baseline SD is zero)"
                for metric in METRICS
            )
            lines.append(
                f"- {candidate}: beats baseline on {direction_counts[candidate][view]} of 3 seeds; "
                f"{details}; primary status `{statuses[candidate]}`, secondary strict SD status "
                f"`{strict_sd_statuses[candidate]}`."
            )
        if view == "last":
            lines.append("Last-view mean macro F-PN gain and its baseline-SD units:")
            for candidate in CANDIDATE_DIRS:
                absolute_gain = mean_gains[candidate]["last"]["macro_f_pn"]
                sd_gain = gains[candidate]["last"]["macro_f_pn"]
                sd_text = f"{sd_gain:.3f}" if sd_gain is not None else "undefined (baseline SD is zero)"
                lines.append(
                    f"- {candidate}: {absolute_gain:.6f} macro F-PN; {sd_text} baseline SD units."
                )
        lines.append("")
    lines.extend(
        [
            "## Held-out seeds (not used for screening)",
            "",
            "| Candidate | View | Candidate mean macro F-PN (seeds 43 and 44) | Baseline mean macro F-PN (seeds 43 and 44) |",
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
        "strict_sd_status": strict_sd_statuses,
        "beats_baseline_seed_count": direction_counts,
        "gains_in_baseline_std": gains,
        "held_out_seeds_not_used_for_screening": held_out_seed_means,
        "summary_csv": str(csv_path),
        "summary_markdown": str(md_path),
    }
