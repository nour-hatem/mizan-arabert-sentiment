"""Exact model loading for the Mizan Gradio app.

The app serves three checkpoints.  Each entry keeps the architecture,
preprocessing, pooling, label order and sequence length used when the
checkpoint was trained:

* ArSAS winner  -> notebooks/bonus/10_arsas_enhancement.ipynb
* ArSarcasm-v2  -> notebooks/bonus/09_sentiment_enhancement_colab.ipynb
* Team AraBERT  -> notebooks/02_arabert_training.ipynb and
                   notebooks/ArSAS_Evaluation.ipynb

Only one model is held in memory.  Selecting a different model releases the
previous one before the next load.  The two enhancement checkpoints are fp16
and are cast to fp32 for CPU inference.  The team checkpoint is a TensorFlow
HDF5 file; it is converted to the identical PyTorch BERT module at load time
so the app does not need a TensorFlow runtime.
"""

from __future__ import annotations

import gc
import html
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    BertConfig,
    BertForSequenceClassification,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cpu")
MAX_LEN = 256

LABELS = ("Negative", "Neutral", "Positive")

# Exact emoji-preserving preprocessor from notebook 09 (ArSarcasm-v2) and
# notebook 10 (ArSAS).  The two notebooks define the same function.
EMOJI = re.compile(r"([\U0001F000-\U0001FAFF\u2600-\u27BF])")


def keep_emoji_text(text: str) -> str:
    """Light cleaning that keeps emojis as separate tokens."""
    t = html.unescape(str(text))
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"https?://\S+|www\.\S+", " [رابط] ", t)
    t = re.sub(r"\S+@\S+\.\S+", " [بريد] ", t)
    t = re.sub(r"@\w+", " [مستخدم] ", t)
    t = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", t)  # tashkeel and tatweel
    t = re.sub(r"([^\d\s])\1{2,}", r"\1\1", t)  # cap repeated characters at two
    t = EMOJI.sub(r" \1 ", t)
    return " ".join(t.split())


def raw_text(text: str) -> str:
    """Team model: notebook 02 tokenized ``Tweet_text`` directly."""
    return str(text)


class _PtClassifier(nn.Module):
    """Exact ``Net`` used by notebooks 09 and 10 (``multitask=False``)."""

    def __init__(self, config, pool: str):
        super().__init__()
        self.enc = AutoModel.from_config(config)
        self.pool = pool
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(config.hidden_size, len(LABELS))

    def forward(self, input_ids, attention_mask):  # noqa: D401 - mirror notebook
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask)
        if self.pool == "mean":
            mask = attention_mask.unsqueeze(-1).to(out.last_hidden_state.dtype)
            h = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
        elif self.pool == "cls":
            h = out.last_hidden_state[:, 0]
        else:
            h = out.pooler_output
        return self.head(self.drop(h))


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    dataset: str
    dataset_size: str
    weights: Path
    weights_label: str
    loader: str  # "torch_half" or "tf_h5"
    backbone: str
    pool: str
    prep_name: str
    prep: Callable[[str], str]
    labels: tuple[str, ...]
    display_labels: tuple[str, ...]
    training: str
    max_len: int
    metrics: dict
    metric_sources: tuple[str, ...]


def _read_json(path: Path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _enhanced_metrics(val_path: Path, test_path: Path, test_key: str) -> dict:
    val = _read_json(val_path)
    test = _read_json(test_path)

    validation = None
    if val and isinstance(val.get("best"), dict):
        best = val["best"]
        validation = {
            "macro_f1": best.get("macro_f1"),
            "accuracy": best.get("accuracy"),
            "weighted_f1": best.get("weighted_f1"),
            "f_pn": best.get("f_pn"),
        }

    test_row = None
    if test and isinstance(test.get(test_key), dict):
        row = test[test_key]
        test_row = {
            "macro_f1": row.get("macro_f1"),
            "accuracy": row.get("accuracy"),
            "weighted_f1": row.get("weighted_f1"),
            "f_pn": row.get("f_pn"),
        }

    return {
        "validation": validation,
        "test": test_row,
        "test_label": "saved 3-seed mean (not this single checkpoint)",
    }


def _team_metrics(path: Path) -> dict:
    data = _read_json(path)
    row = None
    if data and isinstance(data.get("models", {}).get("AraBERT"), dict):
        row = data["models"]["AraBERT"]
    test_row = None
    f_pn = None
    if row:
        report = row.get("classification_report", {})
        neg = report.get("Negative", {}).get("f1-score")
        pos = report.get("Positive", {}).get("f1-score")
        if neg is not None and pos is not None:
            f_pn = (neg + pos) / 2
        test_row = {
            "macro_f1": row.get("f1_macro"),
            "accuracy": row.get("accuracy"),
            "weighted_f1": row.get("f1_weighted"),
            "f_pn": f_pn,
        }
    return {
        "validation": None,
        "test": test_row,
        "test_label": "exact model (saved evaluation file)",
    }


def _build_specs() -> dict[str, ModelSpec]:
    arsas_weights = Path.home() / "mizan-models" / "arsas" / "best.pt"
    arsarcasm_weights = Path.home() / "mizan-models" / "arsarcasm" / "best.pt"
    team_dir = PROJECT_ROOT / "results" / "arabert_model"
    team_weights = team_dir / "tf_model.h5"

    specs = [
        ModelSpec(
            key="arsas",
            name="ArSAS · large_twitter_emoji+rdrop (seed 42)",
            dataset="ArSAS — 3-class sentiment",
            dataset_size="1,826-row test split",
            weights=arsas_weights,
            weights_label="~/mizan-models/arsas/best.pt",
            loader="torch_half",
            backbone="aubmindlab/bert-large-arabertv02-twitter",
            pool="cls",
            prep_name="Emoji-preserving (notebook 10)",
            prep=keep_emoji_text,
            labels=LABELS,
            display_labels=LABELS,
            training="batch 16 · lr 1e-5 · 10 epochs · R-Drop",
            max_len=MAX_LEN,
            metrics=_enhanced_metrics(
                PROJECT_ROOT
                / "results"
                / "enhancement_arsas"
                / "large_twitter_emoji+rdrop_seed42.json",
                PROJECT_ROOT / "results" / "enhancement_arsas" / "test_report.json",
                "large_twitter_emoji+rdrop_seed_mean",
            ),
            metric_sources=(
                "results/enhancement_arsas/large_twitter_emoji+rdrop_seed42.json",
                "results/enhancement_arsas/test_report.json",
            ),
        ),
        ModelSpec(
            key="arsarcasm",
            name="ArSarcasm-v2 · large_twitter_emoji+fgm (seed 42)",
            dataset="ArSarcasm-v2 — 3-class sentiment (NEG / NEU / POS)",
            dataset_size="3,000-row test split",
            weights=arsarcasm_weights,
            weights_label="~/mizan-models/arsarcasm/best.pt",
            loader="torch_half",
            backbone="aubmindlab/bert-large-arabertv02-twitter",
            pool="cls",
            prep_name="Emoji-preserving (notebook 09)",
            prep=keep_emoji_text,
            labels=("NEG", "NEU", "POS"),
            display_labels=("Negative (NEG)", "Neutral (NEU)", "Positive (POS)"),
            training="batch 16 · lr 1e-5 · 10 epochs · FGM",
            max_len=MAX_LEN,
            metrics=_enhanced_metrics(
                PROJECT_ROOT
                / "results"
                / "bonus"
                / "enhancement"
                / "large_twitter_emoji+fgm_seed42.json",
                PROJECT_ROOT / "results" / "bonus" / "enhancement" / "test_report.json",
                "large_twitter_emoji+fgm_seed_mean",
            ),
            metric_sources=(
                "results/bonus/enhancement/large_twitter_emoji+fgm_seed42.json",
                "results/bonus/enhancement/test_report.json",
            ),
        ),
        ModelSpec(
            key="team",
            name="ArSAS · Team AraBERTv0.2-base (TensorFlow original)",
            dataset="ArSAS — 3-class sentiment",
            dataset_size="1,826-row test split",
            weights=team_weights,
            weights_label="results/arabert_model/tf_model.h5",
            loader="tf_h5",
            backbone="aubmindlab/bert-base-arabertv02",
            pool="pooler",
            prep_name="Raw Tweet_text (notebook 02)",
            prep=raw_text,
            labels=LABELS,
            display_labels=LABELS,
            training="batch 16 · lr 1e-5 · 10 epochs",
            max_len=MAX_LEN,
            metrics=_team_metrics(PROJECT_ROOT / "results" / "evaluation_metrics.json"),
            metric_sources=("results/evaluation_metrics.json",),
        ),
    ]
    return {spec.key: spec for spec in specs}


SPECS = _build_specs()

_CACHE: dict = {
    "key": None,
    "model": None,
    "tokenizer": None,
    "load_report": None,
}


def get_spec(key: str) -> ModelSpec:
    try:
        return SPECS[key]
    except KeyError as exc:
        raise KeyError(f"Unknown model: {key}") from exc


def unload_model() -> None:
    """Release the resident model so only one checkpoint occupies memory."""
    if _CACHE["model"] is not None:
        del _CACHE["model"]
    if _CACHE["tokenizer"] is not None:
        del _CACHE["tokenizer"]
    _CACHE.update(key=None, model=None, tokenizer=None, load_report=None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _to_float32(state: dict) -> dict:
    return {name: tensor.float() for name, tensor in state.items()}


def _convert_tf_h5(path: Path) -> dict[str, torch.Tensor]:
    """Convert the saved TF ``tf_model.h5`` into BERT PyTorch state-dict keys.

    The HDF5 file stores Dense kernels as ``[in, out]``.  PyTorch stores them
    transposed, so every ``kernel`` is transposed while ``bias``, LayerNorm
    ``gamma``/``beta`` and embeddings are copied as-is.  The expected layout is
    the standard HuggingFace ``TFBertForSequenceClassification`` save format.
    """
    import h5py

    bert_prefix = "bert/tf_bert_for_sequence_classification/"
    classifier_prefix = "classifier/tf_bert_for_sequence_classification/"

    def map_name(name: str, array: np.ndarray):
        name = name.split(":")[0]
        if name.startswith(classifier_prefix):
            rest = name[len(classifier_prefix) :]
            kind = rest.split("/")[-1]
            if kind == "kernel":
                return "classifier.weight", array.T.copy()
            if kind == "bias":
                return "classifier.bias", array.copy()
            raise ValueError(f"Unexpected classifier tensor: {name}")

        if not name.startswith(bert_prefix):
            raise ValueError(f"Unexpected tensor group: {name}")
        rest = name[len(bert_prefix) :]
        if not rest.startswith("bert/"):
            raise ValueError(f"Unexpected BERT tensor: {name}")
        rest = rest[len("bert/") :].replace("layer_._", "layer.")

        kind = rest.split("/")[-1]
        base = "/".join(rest.split("/")[:-1])

        if base.endswith("/LayerNorm"):
            key = base + (".weight" if kind == "gamma" else ".bias")
        elif base == "embeddings/word_embeddings" and kind == "weight":
            key = base + ".weight"
        elif base in (
            "embeddings/position_embeddings",
            "embeddings/token_type_embeddings",
        ) and kind == "embeddings":
            key = base + ".weight"
        elif kind == "kernel":
            key = base + ".weight"
            array = array.T.copy()
        elif kind == "bias":
            key = base + ".bias"
        else:
            raise ValueError(f"Unexpected BERT tensor: {name} ({kind})")
        return "bert." + key.replace("/", "."), array

    state: dict[str, torch.Tensor] = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            key, array = map_name(name, obj[()])
            state[key] = torch.from_numpy(np.asarray(array)).float()

    with h5py.File(path, "r") as handle:
        handle.visititems(visit)
    return state


def load_model(key: str):
    """Load one model lazily, evicting any previously loaded model first."""
    spec = get_spec(key)
    if _CACHE["key"] == key and _CACHE["model"] is not None:
        return _CACHE["model"], _CACHE["tokenizer"]

    unload_model()
    if not spec.weights.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found for {spec.name}: {spec.weights}"
        )

    if spec.loader == "torch_half":
        config = AutoConfig.from_pretrained(spec.backbone)
        model = _PtClassifier(config, spec.pool)
        try:
            state = torch.load(spec.weights, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(spec.weights, map_location="cpu", weights_only=False)
        report = model.load_state_dict(_to_float32(state), strict=True)
        tokenizer = AutoTokenizer.from_pretrained(spec.backbone)
    elif spec.loader == "tf_h5":
        config = BertConfig.from_pretrained(spec.weights.parent)
        config.num_labels = len(spec.labels)
        config.id2label = {i: label for i, label in enumerate(spec.labels)}
        config.label2id = {label: i for i, label in enumerate(spec.labels)}
        model = BertForSequenceClassification(config)
        report = model.load_state_dict(_convert_tf_h5(spec.weights), strict=True)
        tokenizer = AutoTokenizer.from_pretrained(
            spec.weights.parent, local_files_only=True
        )
    else:
        raise ValueError(f"Unknown loader: {spec.loader}")

    model.to(DEVICE)
    model.float()
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    _CACHE.update(
        key=key,
        model=model,
        tokenizer=tokenizer,
        load_report=report,
    )
    return model, tokenizer


def loaded_key() -> str | None:
    return _CACHE["key"]


def load_report(key: str) -> str | None:
    if _CACHE["key"] != key or _CACHE["load_report"] is None:
        return None
    report = _CACHE["load_report"]
    missing = list(report.missing_keys)
    unexpected = list(report.unexpected_keys)
    if not missing and not unexpected:
        return "all keys matched"
    return f"missing={missing} unexpected={unexpected}"


@torch.inference_mode()
def predict_proba(key: str, texts: Sequence[str]):
    """Return the exact preprocessed texts and softmax probabilities."""
    spec = get_spec(key)
    model, tokenizer = load_model(key)
    cleaned = [spec.prep(text) for text in texts]
    encoded = tokenizer(
        cleaned,
        truncation=True,
        max_length=spec.max_len,
        padding=True,
        return_tensors="pt",
    )
    if spec.loader == "torch_half":
        logits = model(encoded["input_ids"], encoded["attention_mask"])
    else:
        logits = model(**encoded).logits
    probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    return cleaned, probs


def list_specs() -> list[ModelSpec]:
    return list(SPECS.values())
