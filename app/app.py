"""Gradio demo for the three Mizan sentiment checkpoints."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_registry import (  # noqa: E402
    get_spec,
    list_specs,
    load_report,
    loaded_key,
    predict_proba,
)

# ---------------------------------------------------------------------------
# Palette and layout. Everything is a shade of blue, with variables that switch
# for dark mode (Gradio's `.dark` class or the operating-system preference).
# ---------------------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');

:root {
    --mz-page: #edf4ff;
    --mz-page-2: #dfeaff;
    --mz-card: #ffffff;
    --mz-card-soft: #f5f9ff;
    --mz-border: #c9dcf6;
    --mz-border-strong: #a9c8ef;
    --mz-text: #0a2a54;
    --mz-muted: #41648f;
    --mz-faint: #6d89ad;
    --mz-accent: #1f63c4;
    --mz-accent-strong: #0b3f8f;
    --mz-accent-soft: #e5efff;
    --mz-focus: rgba(31, 99, 196, 0.22);
    --mz-track: #e3edfb;
    --mz-bar-1: #0b3f8f;
    --mz-bar-2: #2f74cf;
    --mz-bar-3: #7fb4ef;
    --mz-shadow: 0 10px 30px rgba(19, 63, 122, 0.10);
    --mz-shadow-sm: 0 3px 10px rgba(19, 63, 122, 0.07);
    --mz-radius: 16px;
}

.dark {
    --mz-page: #050f1e;
    --mz-page-2: #081b33;
    --mz-card: #0c213b;
    --mz-card-soft: #0f2948;
    --mz-border: #1e426c;
    --mz-border-strong: #2b5789;
    --mz-text: #e8f1ff;
    --mz-muted: #a9c6e8;
    --mz-faint: #7f9fc4;
    --mz-accent: #6fb0ff;
    --mz-accent-strong: #3d8ae6;
    --mz-accent-soft: #122f52;
    --mz-focus: rgba(111, 176, 255, 0.28);
    --mz-track: #14304f;
    --mz-bar-1: #8cc3ff;
    --mz-bar-2: #5798e8;
    --mz-bar-3: #2f6cad;
    --mz-shadow: 0 12px 32px rgba(0, 0, 0, 0.38);
    --mz-shadow-sm: 0 3px 12px rgba(0, 0, 0, 0.30);
}

@media (prefers-color-scheme: dark) {
    :root:not(.light) {
        --mz-page: #050f1e;
        --mz-page-2: #081b33;
        --mz-card: #0c213b;
        --mz-card-soft: #0f2948;
        --mz-border: #1e426c;
        --mz-border-strong: #2b5789;
        --mz-text: #e8f1ff;
        --mz-muted: #a9c6e8;
        --mz-faint: #7f9fc4;
        --mz-accent: #6fb0ff;
        --mz-accent-strong: #3d8ae6;
        --mz-accent-soft: #122f52;
        --mz-focus: rgba(111, 176, 255, 0.28);
        --mz-track: #14304f;
        --mz-bar-1: #8cc3ff;
        --mz-bar-2: #5798e8;
        --mz-bar-3: #2f6cad;
        --mz-shadow: 0 12px 32px rgba(0, 0, 0, 0.38);
        --mz-shadow-sm: 0 3px 12px rgba(0, 0, 0, 0.30);
    }
}

body {
    background-color: var(--mz-page) !important;
    background-image: linear-gradient(180deg, var(--mz-page), var(--mz-page-2)) !important;
    background-repeat: no-repeat !important;
    background-size: 100% 100% !important;
    min-height: 100vh;
    color: var(--mz-text) !important;
}

footer {
    display: none !important;
}

.gradio-container {
    max-width: 1100px !important;
    margin: 0 auto !important;
    padding: 22px 18px 44px !important;
    background: transparent !important;
    color: var(--mz-text) !important;
    font-family: "IBM Plex Sans Arabic", "Noto Naskh Arabic", "Noto Sans Arabic",
        "Segoe UI", Tahoma, sans-serif !important;
}

/* Header */
.mz-header {
    display: flex;
    flex-direction: column;
    gap: 2px;
    margin: 2px 0 20px;
}
.mz-brand {
    display: flex;
    align-items: center;
    gap: 10px;
}
.mz-mark {
    display: inline-grid;
    place-items: center;
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: linear-gradient(145deg, var(--mz-accent), var(--mz-accent-strong));
    color: #ffffff;
    font-weight: 700;
    font-size: 1.05rem;
    box-shadow: var(--mz-shadow-sm);
}
.mz-header h1 {
    margin: 0;
    font-size: 1.55rem;
    line-height: 1.15;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: var(--mz-text);
}
.mz-header p {
    margin: 4px 0 0 44px;
    color: var(--mz-muted);
    font-size: 0.95rem;
    line-height: 1.5;
}

/* Panels */
.mz-panel {
    background: var(--mz-card) !important;
    border: 1px solid var(--mz-border) !important;
    border-radius: var(--mz-radius) !important;
    padding: 18px !important;
    box-shadow: var(--mz-shadow) !important;
    gap: 14px !important;
}

.mz-main {
    gap: 18px !important;
    align-items: flex-start !important;
}

.mz-section-label {
    margin: 2px 0 0;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--mz-faint);
}

/* Inputs */
#mz-text textarea {
    direction: rtl;
    text-align: right;
    font-size: 1.15rem !important;
    line-height: 1.95 !important;
    min-height: 150px !important;
    background: var(--mz-card-soft) !important;
    color: var(--mz-text) !important;
    border-radius: 14px !important;
}
#mz-text label span {
    font-size: 0.92rem !important;
    color: var(--mz-muted) !important;
}

.gradio-container input:focus,
.gradio-container textarea:focus,
.gradio-container select:focus {
    border-color: var(--mz-accent) !important;
    box-shadow: 0 0 0 3px var(--mz-focus) !important;
    outline: none !important;
}

/* Buttons */
.gradio-container button.primary,
.gradio-container button.mz-analyze {
    background: linear-gradient(135deg, var(--mz-accent), var(--mz-accent-strong)) !important;
    border: none !important;
    color: #ffffff !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    box-shadow: 0 6px 16px var(--mz-focus) !important;
    transition: transform 0.12s ease, box-shadow 0.12s ease !important;
}
.gradio-container button.primary:hover,
.gradio-container button.mz-analyze:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 9px 20px var(--mz-focus) !important;
}
.gradio-container button.secondary,
.gradio-container button.mz-clear {
    background: var(--mz-accent-soft) !important;
    border: 1px solid var(--mz-border-strong) !important;
    color: var(--mz-accent-strong) !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
}
.dark .gradio-container button.secondary,
.dark .gradio-container button.mz-clear {
    color: var(--mz-text) !important;
}
.gradio-container button.mz-example {
    background: var(--mz-card-soft) !important;
    border: 1px solid var(--mz-border) !important;
    color: var(--mz-muted) !important;
    border-radius: 10px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    text-align: right !important;
    direction: rtl;
    line-height: 1.45 !important;
    min-height: 46px;
    white-space: normal !important;
    box-shadow: none !important;
}
.gradio-container button.mz-example:hover {
    border-color: var(--mz-accent) !important;
    color: var(--mz-accent-strong) !important;
    background: var(--mz-accent-soft) !important;
}

.mz-actions {
    gap: 10px !important;
}
.mz-examples {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 8px !important;
}
.mz-examples > * {
    flex: 1 1 46% !important;
    min-width: 0 !important;
}

/* Prediction hero */
.mz-hero {
    border-radius: var(--mz-radius);
    border: 1px solid var(--mz-border);
    background:
        radial-gradient(120% 140% at 100% 0%, var(--mz-accent-soft), transparent 60%),
        var(--mz-card-soft);
    padding: 22px 22px 20px;
    min-height: 168px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 6px;
}
.mz-hero-kicker {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--mz-faint);
}
.mz-hero-label {
    font-size: 2.15rem;
    font-weight: 700;
    line-height: 1.15;
    letter-spacing: -0.01em;
    color: var(--mz-accent-strong);
    overflow-wrap: anywhere;
}
.dark .mz-hero-label,
.mz-hero-muted .mz-hero-label {
    color: var(--mz-text);
}
.mz-hero-conf {
    font-size: 1rem;
    color: var(--mz-muted);
}
.mz-hero-conf b {
    color: var(--mz-accent);
    font-size: 1.15rem;
}
.mz-hero-sub {
    font-size: 0.9rem;
    color: var(--mz-muted);
    line-height: 1.5;
}
.mz-hero-error .mz-hero-label {
    color: var(--mz-accent-strong);
    font-size: 1.35rem;
}
.mz-spinner {
    width: 26px;
    height: 26px;
    border-radius: 50%;
    border: 3px solid var(--mz-track);
    border-top-color: var(--mz-accent);
    animation: mz-spin 0.9s linear infinite;
    margin-bottom: 6px;
}
@keyframes mz-spin {
    to { transform: rotate(360deg); }
}

/* Probability bars */
.mz-bars {
    margin-top: 14px;
    display: flex;
    flex-direction: column;
    gap: 12px;
}
.mz-bar-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 10px;
    font-size: 0.9rem;
}
.mz-bar-name {
    color: var(--mz-text);
    font-weight: 500;
}
.mz-bar-pct {
    color: var(--mz-muted);
    font-variant-numeric: tabular-nums;
    font-size: 0.86rem;
}
.mz-track {
    margin-top: 5px;
    height: 10px;
    border-radius: 999px;
    background: var(--mz-track);
    overflow: hidden;
}
.mz-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.35s ease;
}
.mz-bar.is-top .mz-bar-name {
    color: var(--mz-accent-strong);
    font-weight: 700;
}
.dark .mz-bar.is-top .mz-bar-name {
    color: var(--mz-accent);
}

/* Status line */
.mz-status {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    font-size: 0.84rem;
    line-height: 1.5;
    color: var(--mz-muted);
    padding: 2px 2px 0;
    overflow-wrap: anywhere;
}
.mz-status::before {
    content: "";
    flex: 0 0 auto;
    width: 7px;
    height: 7px;
    margin-top: 6px;
    border-radius: 50%;
    background: var(--mz-faint);
}
.mz-status.is-ok::before { background: var(--mz-accent); }
.mz-status.is-loading::before {
    background: var(--mz-accent);
    animation: mz-pulse 1s ease-in-out infinite;
}
.mz-status.is-warn::before { background: var(--mz-bar-2); }
@keyframes mz-pulse {
    50% { opacity: 0.25; }
}
.mz-status code {
    font-size: 0.82em;
    color: var(--mz-accent-strong);
}

/* Stat cards */
.mz-stats {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 18px 0 4px;
}
.mz-stat {
    background: var(--mz-card);
    border: 1px solid var(--mz-border);
    border-radius: 14px;
    padding: 14px 16px;
    box-shadow: var(--mz-shadow-sm);
    min-width: 0;
}
.mz-stat-title {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--mz-faint);
}
.mz-stat-value {
    margin-top: 5px;
    font-size: 1.22rem;
    font-weight: 700;
    color: var(--mz-text);
    line-height: 1.25;
    overflow-wrap: anywhere;
}
.mz-stat-value.is-small { font-size: 0.95rem; font-weight: 600; }
.mz-stat-sub {
    margin-top: 4px;
    font-size: 0.78rem;
    color: var(--mz-muted);
    line-height: 1.4;
    overflow-wrap: anywhere;
}
.mz-warning {
    margin: 12px 2px 0;
    font-size: 0.82rem;
    color: var(--mz-faint);
}

/* Collapsed details */
.mz-accordion {
    margin-top: 12px !important;
    border: 1px solid var(--mz-border) !important;
    border-radius: 14px !important;
    background: var(--mz-card) !important;
    box-shadow: var(--mz-shadow-sm) !important;
    overflow: hidden;
}
.mz-accordion > button {
    color: var(--mz-text) !important;
    font-weight: 600 !important;
    background: var(--mz-card) !important;
}
.mz-detail-grid {
    display: grid;
    grid-template-columns: 130px 1fr;
    gap: 6px 16px;
    font-size: 0.86rem;
}
.mz-key { color: var(--mz-faint); }
.mz-val { color: var(--mz-text); overflow-wrap: anywhere; }

.mz-metrics {
    width: 100%;
    border-collapse: collapse;
    margin-top: 16px;
    font-size: 0.84rem;
}
.mz-metrics th,
.mz-metrics td {
    border-bottom: 1px solid var(--mz-border);
    padding: 7px 8px;
    text-align: right;
    vertical-align: top;
}
.mz-metrics th:first-child,
.mz-metrics td:first-child { text-align: left; }
.mz-metrics th {
    color: var(--mz-faint);
    font-weight: 600;
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.mz-note {
    margin-top: 14px;
    padding: 10px 12px;
    background: var(--mz-accent-soft);
    border-left: 3px solid var(--mz-accent);
    border-radius: 8px;
    color: var(--mz-muted);
    font-size: 0.82rem;
    line-height: 1.55;
}
.mz-empty {
    color: var(--mz-muted);
    font-size: 0.92rem;
    padding: 6px 0;
}
.mz-hint {
    margin: 16px 0 0;
    padding-top: 14px;
    border-top: 1px solid var(--mz-border);
    color: var(--mz-faint);
    font-size: 0.8rem;
    line-height: 1.55;
}

/* Responsive */
@media (max-width: 880px) {
    .mz-main { flex-direction: column !important; }
    .mz-main > .mz-panel { width: 100% !important; flex-basis: 100% !important; }
    .mz-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 560px) {
    .gradio-container { padding: 14px 12px 32px !important; }
    .mz-header p { margin-left: 0; }
    .mz-stats { grid-template-columns: 1fr; }
    .mz-examples > * { flex-basis: 100% !important; }
    .mz-hero-label { font-size: 1.75rem; }
    .mz-detail-grid { grid-template-columns: 1fr; gap: 2px; }
    .mz-detail-grid .mz-key { margin-top: 8px; }
    .mz-metrics, .mz-metrics tbody, .mz-metrics tr, .mz-metrics td { display: block; width: 100%; }
    .mz-metrics thead { display: none; }
    .mz-metrics tr {
        padding: 10px 0;
        border-bottom: 1px solid var(--mz-border);
    }
    .mz-metrics td { border: 0; padding: 0; text-align: left; }
    .mz-metrics td:first-child { font-weight: 600; color: var(--mz-text); }
    .mz-metrics td:nth-child(2) {
        margin-top: 3px;
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--mz-accent);
    }
    .mz-metrics td:nth-child(3) {
        margin-top: 4px;
        color: var(--mz-muted);
        font-size: 0.78rem;
        line-height: 1.55;
    }
}
"""

BLUE_SHADES = ("var(--mz-bar-1)", "var(--mz-bar-2)", "var(--mz-bar-3)")

THEME = gr.themes.Base(
    primary_hue="blue",
    secondary_hue="blue",
    neutral_hue="slate",
).set(
    body_background_fill="transparent",
    body_background_fill_dark="transparent",
    block_background_fill="var(--mz-card)",
    block_border_color="var(--mz-border)",
    button_primary_background_fill="var(--mz-accent)",
    button_primary_background_fill_hover="var(--mz-accent-strong)",
    input_background_fill="var(--mz-card-soft)",
)

EXAMPLES = [
    ["الخدمة كانت ممتازة والموظفين محترمين جداً 😍"],
    ["برافو عليكم، وصلت الطلبية بعد شهر والحاجة مكسورة!"],
    ["المؤتمر الصحفي هيتذاع الساعة 8 مساءً بتوقيت القاهرة"],
    ["أسوأ تجربة شراء في حياتي ومش هكررها تاني أبداً"],
]

# Short labels keep the selector readable at narrow widths.
MENU_LABELS = {
    "arsas": "ArSAS · large + R-Drop (seed 42)",
    "arsarcasm": "ArSarcasm-v2 · large + FGM (seed 42)",
    "team": "ArSAS · Team AraBERT base",
}


def _esc(value) -> str:
    return html.escape(str(value))


def _pct(value) -> str:
    if value is None:
        return "—"
    return f"{100 * float(value):.2f}%"


def _ratio(value) -> str:
    if value is None:
        return "—"
    return f"{float(value):.3f}"


def _metric_rows(metrics: dict) -> list[tuple[str, str, str]]:
    rows = []
    val = metrics.get("validation")
    test = metrics.get("test")
    if val:
        rows.append(
            (
                "Validation (this checkpoint)",
                _pct(val.get("macro_f1")),
                f"acc {_pct(val.get('accuracy'))} · wF1 {_pct(val.get('weighted_f1'))} · F-PN {_pct(val.get('f_pn'))}",
            )
        )
    if test:
        rows.append(
            (
                f"Test — {metrics.get('test_label', 'saved result')}",
                _pct(test.get("macro_f1")),
                f"acc {_pct(test.get('accuracy'))} · wF1 {_pct(test.get('weighted_f1'))} · F-PN {_pct(test.get('f_pn'))}",
            )
        )
    return rows


def _metrics_table(metrics: dict) -> str:
    rows = _metric_rows(metrics)
    if not rows:
        return '<p class="mz-empty">No saved metrics found for this model.</p>'
    body = "".join(
        f"<tr><td>{_esc(head)}</td><td>{_esc(macro)}</td>"
        f"<td>{_esc(extra)}</td></tr>"
        for head, macro, extra in rows
    )
    return (
        '<table class="mz-metrics">'
        "<thead><tr><th>Run</th><th>Macro F1</th><th>Other recorded scores</th></tr></thead>"
        f"<tbody>{body}</tbody></table>"
    )


def _stat(title: str, value: str, sub: str = "", small: bool = False) -> str:
    cls = "mz-stat-value is-small" if small else "mz-stat-value"
    return (
        '<div class="mz-stat">'
        f'<div class="mz-stat-title">{_esc(title)}</div>'
        f'<div class="{cls}">{_esc(value)}</div>'
        f'<div class="mz-stat-sub">{_esc(sub)}</div>'
        "</div>"
    )


def render_stats(key: str) -> str:
    spec = get_spec(key)
    metrics = spec.metrics or {}
    val = metrics.get("validation") or {}
    test = metrics.get("test") or {}
    weights_value = "Ready" if spec.weights.is_file() else "Missing"
    weights_sub = spec.weights_label
    if not spec.weights.is_file():
        weights_value = "Weights missing"
        weights_sub = f"Expected at {spec.weights_label}"
    cards = [
        _stat("Dataset", spec.dataset, spec.dataset_size, small=True),
        _stat(
            "Validation macro-F1",
            _ratio(val.get("macro_f1")),
            "No saved validation row" if not val else f"acc {_pct(val.get('accuracy'))}",
        ),
        _stat(
            "Test macro-F1",
            _ratio(test.get("macro_f1")),
            metrics.get("test_label", "No saved test row") if test else "No saved test row",
            small=True,
        ),
        _stat("Checkpoint", weights_value, weights_sub, small=True),
    ]
    return '<div class="mz-stats">' + "".join(cards) + "</div>"


def render_details(key: str) -> str:
    spec = get_spec(key)
    labels = " / ".join(spec.labels) + " = 0/1/2"
    display_row = ""
    if tuple(spec.labels) != tuple(spec.display_labels):
        display_row = (
            '<div class="mz-key">Display labels</div>'
            f'<div class="mz-val">{_esc(" / ".join(spec.display_labels))}</div>'
        )
    sources = "<br>".join(_esc(s) for s in spec.metric_sources)
    if spec.loader == "tf_h5":
        load_note = (
            "The saved TensorFlow HDF5 weights are converted to the identical "
            "PyTorch BERT module at load time."
        )
    else:
        load_note = "FP16 checkpoint weights are cast to FP32 for CPU inference."
    return f"""
    <div class="mz-detail-grid">
      <div class="mz-key">Weights</div><div class="mz-val">{_esc(spec.weights_label)}</div>
      <div class="mz-key">Backbone</div><div class="mz-val">{_esc(spec.backbone)}</div>
      <div class="mz-key">Pooling</div><div class="mz-val">{_esc(spec.pool)}</div>
      <div class="mz-key">Preprocessing</div><div class="mz-val">{_esc(spec.prep_name)}</div>
      <div class="mz-key">Training</div><div class="mz-val">{_esc(spec.training)}</div>
      <div class="mz-key">Label order</div><div class="mz-val">{_esc(labels)}</div>
      {display_row}
      <div class="mz-key">Max length</div><div class="mz-val">{spec.max_len}</div>
      <div class="mz-key">Dtype / device</div><div class="mz-val">float32 · CPU</div>
      <div class="mz-key">Metric sources</div><div class="mz-val">{sources}</div>
    </div>
    {_metrics_table(spec.metrics)}
    <div class="mz-note">
      Metrics are read from the saved result files listed above. For the two
      enhanced checkpoints the test row is the saved three-seed mean, not this
      single checkpoint. The app never trains or scores a test set. {_esc(load_note)}
    </div>
    """


def render_status(key: str, state: str = "auto", message: str = "") -> str:
    spec = get_spec(key)
    if state == "loading":
        return (
            f'<div class="mz-status is-loading">{_esc(message)}</div>'
        )
    if state == "error":
        return f'<div class="mz-status is-warn">{message}</div>'
    if state == "empty":
        return '<div class="mz-status is-warn">No input yet — enter Arabic text or pick an example.</div>'
    if not spec.weights.is_file():
        return (
            '<div class="mz-status is-warn">Weights missing. Add '
            f"<code>{_esc(spec.weights_label)}</code> to enable this model.</div>"
        )
    if loaded_key() == key:
        report = load_report(key) or "loaded"
        return (
            f'<div class="mz-status is-ok">Loaded · {_esc(spec.name)} · '
            f"{_esc(spec.weights_label)} · float32 · CPU · {_esc(report)}</div>"
        )
    return (
        f'<div class="mz-status">{_esc(spec.name)} loads on the first analysis '
        "and is released when you switch models.</div>"
    )


def render_hero_idle(labels) -> str:
    return (
        '<div class="mz-hero mz-hero-muted">'
        '<div class="mz-hero-kicker">Prediction</div>'
        '<div class="mz-hero-label">No prediction yet</div>'
        '<div class="mz-hero-sub">Enter Arabic text or choose an example to see '
        "the label and confidence.</div>"
        "</div>"
    )


def render_hero_loading(message: str) -> str:
    return (
        '<div class="mz-hero">'
        '<div class="mz-spinner" aria-hidden="true"></div>'
        '<div class="mz-hero-kicker">Working</div>'
        f'<div class="mz-hero-label" style="font-size:1.35rem;">{_esc(message)}</div>'
        '<div class="mz-hero-sub">The first analysis loads the checkpoint on CPU '
        "and may take a while.</div>"
        "</div>"
    )


def render_hero_error(title: str, detail: str) -> str:
    return (
        '<div class="mz-hero mz-hero-error">'
        '<div class="mz-hero-kicker">Cannot analyze</div>'
        f'<div class="mz-hero-label">{_esc(title)}</div>'
        f'<div class="mz-hero-sub">{_esc(detail)}</div>'
        "</div>"
    )


def render_bars(probs, labels, loading: bool = False) -> str:
    labels = list(labels)
    if probs is None:
        rows = []
        for label in labels:
            rows.append(
                '<div class="mz-bar">'
                f'<div class="mz-bar-head"><span class="mz-bar-name">{_esc(label)}</span>'
                '<span class="mz-bar-pct">—</span></div>'
                '<div class="mz-track"></div>'
                "</div>"
            )
        return '<div class="mz-bars">' + "".join(rows) + "</div>"

    probs = [float(x) for x in probs]
    top = max(range(len(probs)), key=lambda i: probs[i])
    rows = []
    for i, (label, value) in enumerate(zip(labels, probs)):
        width = max(0.0, min(100.0, value * 100))
        shade = BLUE_SHADES[i % len(BLUE_SHADES)]
        rows.append(
            f'<div class="mz-bar{" is-top" if i == top else ""}">'
            f'<div class="mz-bar-head"><span class="mz-bar-name">{_esc(label)}</span>'
            f'<span class="mz-bar-pct">{width:.2f}%</span></div>'
            '<div class="mz-track" role="progressbar" '
            f'aria-label="{_esc(label)}" aria-valuenow="{width:.1f}" '
            f'aria-valuemin="0" aria-valuemax="100">'
            f'<div class="mz-fill" style="width:{width:.2f}%;background:{shade};"></div>'
            "</div></div>"
        )
    return '<div class="mz-bars">' + "".join(rows) + "</div>"


def render_hero(labels, probs) -> str:
    probs = [float(x) for x in probs]
    top = max(range(len(probs)), key=lambda i: probs[i])
    return (
        '<div class="mz-hero">'
        '<div class="mz-hero-kicker">Predicted sentiment</div>'
        f'<div class="mz-hero-label">{_esc(labels[top])}</div>'
        f'<div class="mz-hero-conf">Confidence <b>{probs[top] * 100:.2f}%</b></div>'
        "</div>"
    )


def on_model_change(key: str):
    spec = get_spec(key)
    return (
        render_stats(key),
        render_details(key),
        render_status(key),
        render_hero_idle(spec.display_labels),
        render_bars(None, spec.display_labels),
    )


def on_analyze(key: str, text: str):
    spec = get_spec(key)
    text = (text or "").strip()
    labels = spec.display_labels

    if not text:
        yield (
            "",
            "",
            render_hero_idle(labels),
            render_bars(None, labels),
            render_status(key, "empty"),
        )
        return

    if not spec.weights.is_file():
        yield (
            text,
            "",
            render_hero_error(
                "Weights not found",
                f"Expected {spec.weights_label}. Add the checkpoint file, then try again.",
            ),
            render_bars(None, labels),
            render_status(key, "error", f"Missing checkpoint: <code>{_esc(spec.weights_label)}</code>"),
        )
        return

    if loaded_key() != key:
        loading = f"Loading {spec.name.split(' · ')[0]}…"
    else:
        loading = "Analyzing…"
    yield (
        text,
        "",
        render_hero_loading(loading),
        render_bars(None, labels, loading=True),
        render_status(key, "loading", f"{_esc(loading)} This can take a moment on CPU."),
    )

    try:
        cleaned, probs = predict_proba(key, [text])
    except FileNotFoundError as exc:
        detail = str(exc)
        yield (
            text,
            "",
            render_hero_error("Weights not found", detail),
            render_bars(None, labels),
            render_status(key, "error", f"Missing checkpoint: {_esc(detail)}"),
        )
        return
    except Exception as exc:  # surface load errors in the UI
        detail = str(exc)
        yield (
            text,
            "",
            render_hero_error("Could not run this model", detail),
            render_bars(None, labels),
            render_status(key, "error", f"Load failed: {_esc(detail)}"),
        )
        return

    yield (
        text,
        cleaned[0],
        render_hero(labels, probs[0]),
        render_bars(probs[0], labels),
        render_status(key),
    )


def on_clear(key: str):
    spec = get_spec(key)
    return (
        "",
        "",
        render_hero_idle(spec.display_labels),
        render_bars(None, spec.display_labels),
        render_status(key),
    )


def _example_runner(example_text: str):
    def run(key: str):
        yield from on_analyze(key, example_text)

    return run


def build_interface() -> gr.Blocks:
    specs = list_specs()
    choices = [(MENU_LABELS.get(spec.key, spec.name), spec.key) for spec in specs]
    default = specs[0]

    with gr.Blocks(title="Mizan — Arabic Sentiment Analysis") as demo:
        gr.HTML(
            '<header class="mz-header">'
            '<div class="mz-brand"><span class="mz-mark">M</span>'
            "<h1>Mizan — Arabic Sentiment Analysis</h1></div>"
            "<p>Three-class sentiment for Arabic text. Choose a checkpoint, paste a "
            "sentence, and inspect its probabilities.</p>"
            "</header>"
        )

        with gr.Row(elem_classes="mz-main"):
            with gr.Column(scale=5, elem_classes="mz-panel"):
                model_dd = gr.Dropdown(
                    choices=choices,
                    value=default.key,
                    label="Model",
                    info="One checkpoint stays in memory at a time.",
                )
                text_in = gr.Textbox(
                    label="Arabic text",
                    placeholder="اكتب التغريدة أو الجملة هنا...",
                    lines=6,
                    rtl=True,
                    text_align="right",
                    elem_id="mz-text",
                )
                with gr.Row(elem_classes="mz-actions"):
                    analyze_btn = gr.Button(
                        "Analyze", variant="primary", elem_classes="mz-analyze"
                    )
                    clear_btn = gr.Button(
                        "Clear", variant="secondary", elem_classes="mz-clear"
                    )
                status_html = gr.HTML(render_status(default.key))
                gr.HTML('<p class="mz-section-label">Try an example</p>')
                example_buttons = []
                with gr.Row(elem_classes="mz-examples"):
                    for example in EXAMPLES:
                        example_buttons.append(
                            gr.Button(
                                example[0],
                                size="sm",
                                elem_classes="mz-example",
                            )
                        )
                with gr.Accordion(
                    "Preprocessed text", open=False, elem_classes="mz-accordion"
                ):
                    cleaned_out = gr.Textbox(
                        show_label=False,
                        interactive=False,
                        lines=4,
                        rtl=True,
                        text_align="right",
                    )

            with gr.Column(scale=4, elem_classes="mz-panel"):
                hero_html = gr.HTML(render_hero_idle(default.display_labels))
                bars_html = gr.HTML(
                    render_bars(None, default.display_labels)
                )
                gr.HTML(
                    '<p class="mz-hint">The highest probability becomes the prediction. '
                    "Scores are softmax outputs from the selected checkpoint.</p>"
                )

        stats_html = gr.HTML(render_stats(default.key))
        with gr.Accordion(
            "Model details & metrics", open=False, elem_classes="mz-accordion"
        ):
            details_html = gr.HTML(render_details(default.key))
        gr.HTML(
            '<p class="mz-warning">Scores from different datasets are not comparable.</p>'
        )

        # Wiring resolves component references to the actual components.
        analyze_outputs = [text_in, cleaned_out, hero_html, bars_html, status_html]
        model_dd.change(
            fn=on_model_change,
            inputs=[model_dd],
            outputs=[stats_html, details_html, status_html, hero_html, bars_html],
        )
        analyze_btn.click(
            fn=on_analyze,
            inputs=[model_dd, text_in],
            outputs=analyze_outputs,
        )
        text_in.submit(
            fn=on_analyze,
            inputs=[model_dd, text_in],
            outputs=analyze_outputs,
        )
        clear_btn.click(
            fn=on_clear,
            inputs=[model_dd],
            outputs=analyze_outputs,
        )
        for button, example in zip(example_buttons, EXAMPLES):
            button.click(
                fn=_example_runner(example[0]),
                inputs=[model_dd],
                outputs=analyze_outputs,
            )

    return demo


if __name__ == "__main__":
    # Gradio 6 expects theme/css on launch(); the arguments also work on 5.x.
    build_interface().launch(theme=THEME, css=CSS)
