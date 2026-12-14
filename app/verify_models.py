"""Load every app checkpoint and run parity checks.

Run from the repository root:

    python3 app/verify_models.py

The script never computes test metrics.  The only test-file comparison is a
row-level parity check between the converted team model and that model's own
saved prediction file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_registry import PROJECT_ROOT, get_spec, load_report, predict_proba  # noqa: E402

SAMPLE_SENTENCES = [
    "الخدمة كانت ممتازة والموظفين محترمين جداً 😍",
    "أسوأ تجربة شراء في حياتي ومش هكررها تاني أبداً",
    "المؤتمر الصحفي هيتذاع الساعة 8 مساءً بتوقيت القاهرة",
]


def _check_load(key: str) -> None:
    spec = get_spec(key)
    print(f"\n=== {spec.name} ===")
    print(f"weights: {spec.weights}")
    predict_proba(key, [SAMPLE_SENTENCES[0]])  # triggers the strict load
    report = load_report(key)
    print(f"load: {report}")
    if report != "all keys matched":
        raise RuntimeError(f"{key}: {report}")

    cleaned, probs = predict_proba(key, SAMPLE_SENTENCES)
    print(f"preprocessing: {spec.prep_name}")
    for text, clean, row in zip(SAMPLE_SENTENCES, cleaned, probs):
        label = spec.labels[int(row.argmax())]
        print(f"  {text[:38]!r} -> {label}  {np.round(row, 4).tolist()}")
        print(f"    cleaned: {clean[:70]!r}")


def _report_parity(name: str, ours: np.ndarray, saved: np.ndarray) -> None:
    ours = np.asarray(ours, dtype=np.float64)
    saved = np.asarray(saved, dtype=np.float64)
    if ours.shape != saved.shape:
        raise RuntimeError(f"{name}: shape mismatch {ours.shape} vs {saved.shape}")
    diff = np.abs(ours - saved)
    max_diff = float(diff.max())
    label_mismatch = int((ours.argmax(axis=1) != saved.argmax(axis=1)).sum())
    print(f"  parity: max |Δp| = {max_diff:.3e}; label disagreements = {label_mismatch}")
    if label_mismatch:
        raise RuntimeError(f"{name}: {label_mismatch} labels disagree")


def check_arsas_parity() -> None:
    print("\n=== ArSAS validation parity (first 20 rows) ===")
    val = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "val.csv")
    saved = np.load(
        PROJECT_ROOT
        / "results"
        / "enhancement_arsas"
        / "large_twitter_emoji+rdrop_seed42_val_probs.npy"
    )
    if len(val) != len(saved):
        raise RuntimeError(f"ArSAS validation rows {len(val)} vs saved {len(saved)}")
    texts = val["Tweet_text"].astype(str).tolist()[:20]
    _, ours = predict_proba("arsas", texts)
    _report_parity("ArSAS", ours, saved[:20])


def _arsarcasm_validation_frame() -> pd.DataFrame:
    """Rebuild notebook 09's validation frame to recover raw tweets."""
    raw = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "arsarcasm_v2" / "training_data.csv")
    labels = {"NEG": 0, "NEU": 1, "POS": 2}
    raw["label"] = raw["sentiment"].str.strip().str.upper().map(labels)
    if raw["label"].isna().any():
        raise RuntimeError("ArSarcasm raw labels did not map cleanly")
    raw["label"] = raw["label"].astype(int)
    raw["sarc"] = (
        raw["sarcasm"].astype(str).str.strip().str.lower() == "true"
    ).astype(int)
    dialects = sorted(raw["dialect"].astype(str).unique())
    raw["dia"] = raw["dialect"].astype(str).map({d: i for i, d in enumerate(dialects)})
    _, validation = train_test_split(
        raw, test_size=0.1, random_state=42, shuffle=True, stratify=raw["label"]
    )

    frozen = pd.read_csv(
        PROJECT_ROOT / "data" / "splits" / "arsarcasm_v2" / "validation.csv",
        keep_default_na=False,
    )
    if frozen["label"].tolist() != validation["label"].tolist():
        raise RuntimeError("ArSarcasm validation row order differs from notebook 09")
    return validation


def check_arsarcasm_parity() -> None:
    print("\n=== ArSarcasm-v2 validation parity (first 20 rows) ===")
    validation = _arsarcasm_validation_frame()
    saved = np.load(
        PROJECT_ROOT
        / "results"
        / "bonus"
        / "enhancement"
        / "large_twitter_emoji+fgm_seed42_val_probs.npy"
    )
    if len(validation) != len(saved):
        raise RuntimeError(
            f"ArSarcasm validation rows {len(validation)} vs saved {len(saved)}"
        )
    texts = validation["tweet"].astype(str).tolist()[:20]
    _, ours = predict_proba("arsarcasm", texts)
    _report_parity("ArSarcasm-v2", ours, saved[:20])


def check_team_parity() -> None:
    print("\n=== Team AraBERT parity (first 5 saved test rows) ===")
    notebook = json.loads(
        (PROJECT_ROOT / "notebooks" / "ArSAS_Evaluation.ipynb").read_text(encoding="utf-8")
    )
    notebook_source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )
    for required in ("arabert_model", "AraBERT", "_prob_", "test_predictions.csv"):
        if required not in notebook_source:
            raise RuntimeError(
                f"Could not confirm test_predictions.csv provenance: missing {required!r}"
            )
    print(
        "  provenance: notebooks/ArSAS_Evaluation.ipynb loads results/arabert_model "
        "and writes the AraBERT_* columns in results/test_predictions.csv"
    )

    predictions = pd.read_csv(PROJECT_ROOT / "results" / "test_predictions.csv")
    expected = {
        "Tweet_ID",
        "AraBERT_prediction",
        "AraBERT_prob_Negative",
        "AraBERT_prob_Neutral",
        "AraBERT_prob_Positive",
    }
    if not expected <= set(predictions.columns):
        raise RuntimeError(f"Unexpected prediction columns: {predictions.columns.tolist()}")

    test = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "test.csv")
    predictions["Tweet_ID"] = predictions["Tweet_ID"].astype(str)
    test["#Tweet_ID"] = test["#Tweet_ID"].astype(str)
    merged = predictions.merge(
        test, left_on="Tweet_ID", right_on="#Tweet_ID", how="left"
    )
    rows = merged.head(5)
    if rows["Tweet_text"].isna().any():
        raise RuntimeError("Could not match saved prediction rows to test texts")

    texts = rows["Tweet_text"].astype(str).tolist()
    _, ours = predict_proba("team", texts)
    saved = rows[
        [
            "AraBERT_prob_Negative",
            "AraBERT_prob_Neutral",
            "AraBERT_prob_Positive",
        ]
    ].to_numpy()
    _report_parity("Team AraBERT", ours, saved)
    print("  no test metrics computed")


def main() -> None:
    _check_load("arsas")
    check_arsas_parity()
    _check_load("arsarcasm")
    check_arsarcasm_parity()
    _check_load("team")
    check_team_parity()
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
