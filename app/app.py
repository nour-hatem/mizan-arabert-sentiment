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

CSS = """
.gradio-container { max-width: 1120px !important; }
.mz-card {
    border: 1px solid #d8e4f5;
    border-radius: 12px;
    padding: 16px 18px;
    background: linear-gradient(180deg, #f7fbff, #ffffff);
}
.mz-title { font-size: 1.12rem; font-weight: 700; color: #0b2a6b; }
.mz-sub { color: #315a8a; margin: 2px 0 12px; }
.mz-grid {
    display: grid;
    grid-template-columns: 150px 1fr;
    gap: 4px 14px;
    font-size: 0.9rem;
}
.mz-key { color: #315a8a; }
.mz-val { color: #102a43; }
.mz-metrics {
    width: 100%;
    border-collapse: collapse;
    margin-top: 12px;
    font-size: 0.88rem;
}
.mz-metrics th, .mz-metrics td {
    border-bottom: 1px solid #e3edf9;
    padding: 5px 6px;
    text-align: right;
}
.mz-metrics th:first-child, .mz-metrics td:first-child { text-align: left; }
.mz-metrics th { color: #0b2a6b; }
.mz-note {
    margin-top: 11px;
    padding: 8px 10px;
    background: #eef5ff;
    border-left: 4px solid #2f6fc4;
    color: #102a43;
    font-size: 0.86rem;
    border-radius: 6px;
}
.mz-status { color: #315a8a; font-size: 0.86rem; padding: 6px 2px; }
.mz-bars { padding: 4px 0; }
.mz-pred { font-size: 1.05rem; font-weight: 700; color: #0b2a6b; margin-bottom: 12px; }
.mz-row {
    display: grid;
    grid-template-columns: 92px 1fr 66px;
    gap: 10px;
    align-items: center;
    margin: 7px 0;
}
.mz-label { color: #102a43; font-size: 0.9rem; }
.mz-track {
    background: #e8f0fb;
    border-radius: 999px;
    height: 14px;
    overflow: hidden;
}
.mz-fill { height: 100%; border-radius: 999px; }
.mz-pct {
    text-align: right;
    color: #315a8a;
    font-variant-numeric: tabular-nums;
    font-size: 0.88rem;
}
.mz-empty { color: #627d98; font-size: 0.95rem; padding: 18px 0; }
"""

BLUE_SHADES = ("#0b2a6b", "#2f6fc4", "#8fc2f2")

THEME = gr.themes.Base(primary_hue="blue", neutral_hue="slate")

EXAMPLES = [
    ["الخدمة كانت ممتازة والموظفين محترمين جداً 😍"],
    ["برافو عليكم، وصلت الطلبية بعد شهر والحاجة مكسورة!"],
    ["المؤتمر الصحفي هيتذاع الساعة 8 مساءً بتوقيت القاهرة"],
    ["أسوأ تجربة شراء في حياتي ومش هكررها تاني أبداً"],
]


def _pct(value) -> str:
    if value is None:
        return "—"
    return f"{100 * float(value):.2f}%"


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
        f"<tr><td>{html.escape(head)}</td><td>{html.escape(macro)}</td>"
        f"<td>{html.escape(extra)}</td></tr>"
        for head, macro, extra in rows
    )
    return (
        '<table class="mz-metrics">'
        "<thead><tr><th>Run</th><th>Macro F1</th><th>Other recorded scores</th></tr></thead>"
        f"<tbody>{body}</tbody></table>"
    )


def render_model_info(key: str) -> str:
    spec = get_spec(key)
    labels = " / ".join(spec.labels) + " = 0/1/2"
    display_row = ""
    if tuple(spec.labels) != tuple(spec.display_labels):
        display_row = (
            '<div class="mz-key">Display labels</div>'
            f'<div class="mz-val">{html.escape(" / ".join(spec.display_labels))}</div>'
        )
    sources = "<br>".join(html.escape(s) for s in spec.metric_sources)
    if spec.loader == "tf_h5":
        load_note = (
            "The saved TensorFlow HDF5 weights are converted to the identical "
            "PyTorch BERT module at load time."
        )
    else:
        load_note = "FP16 checkpoint weights are cast to FP32 for CPU inference."
    return f"""
    <div class="mz-card">
      <div class="mz-title">{html.escape(spec.name)}</div>
      <div class="mz-sub">{html.escape(spec.dataset)} · {html.escape(spec.dataset_size)}</div>
      <div class="mz-grid">
        <div class="mz-key">Weights</div><div class="mz-val">{html.escape(spec.weights_label)}</div>
        <div class="mz-key">Backbone</div><div class="mz-val">{html.escape(spec.backbone)}</div>
        <div class="mz-key">Pooling</div><div class="mz-val">{html.escape(spec.pool)}</div>
        <div class="mz-key">Preprocessing</div><div class="mz-val">{html.escape(spec.prep_name)}</div>
        <div class="mz-key">Training</div><div class="mz-val">{html.escape(spec.training)}</div>
        <div class="mz-key">Label order</div><div class="mz-val">{html.escape(labels)}</div>
        {display_row}
        <div class="mz-key">Max length</div><div class="mz-val">{spec.max_len}</div>
        <div class="mz-key">Dtype / device</div><div class="mz-val">float32 · CPU</div>
        <div class="mz-key">Metric sources</div><div class="mz-val">{sources}</div>
      </div>
      {_metrics_table(spec.metrics)}
      <div class="mz-note">
        Metrics are read from the saved result files listed above. Scores from
        <b>different datasets are not comparable</b>. For the two enhanced
        checkpoints the test row is the saved three-seed mean, not this single
        checkpoint. The app never trains or scores a test set. {html.escape(load_note)}
      </div>
    </div>
    """


def render_status(key: str) -> str:
    spec = get_spec(key)
    if loaded_key() == key:
        report = load_report(key) or "loaded"
        return (
            f'<div class="mz-status">Loaded <b>{html.escape(spec.name)}</b> · '
            f"{html.escape(spec.weights_label)} · float32 · CPU · {html.escape(report)}</div>"
        )
    return (
        f'<div class="mz-status">Not loaded yet. <b>{html.escape(spec.name)}</b> '
        "loads on the first analysis and is released when you switch models.</div>"
    )


def render_bars(probs, labels) -> str:
    if probs is None:
        return '<div class="mz-empty">Probability bars will appear after analysis.</div>'
    probs = [float(x) for x in probs]
    top = max(range(len(probs)), key=lambda i: probs[i])
    rows = []
    for i, (label, value) in enumerate(zip(labels, probs)):
        width = max(0.0, min(100.0, value * 100))
        shade = BLUE_SHADES[i % len(BLUE_SHADES)]
        rows.append(
            '<div class="mz-row">'
            f'<div class="mz-label">{html.escape(str(label))}</div>'
            '<div class="mz-track">'
            f'<div class="mz-fill" style="width:{width:.2f}%;background:{shade};"></div>'
            "</div>"
            f'<div class="mz-pct">{width:.2f}%</div>'
            "</div>"
        )
    return (
        '<div class="mz-bars">'
        f'<div class="mz-pred">Prediction: {html.escape(str(labels[top]))} '
        f"({probs[top] * 100:.2f}%)</div>"
        + "".join(rows)
        + "</div>"
    )


def on_model_change(key: str):
    return render_model_info(key), render_status(key)


def on_analyze(key: str, text: str):
    spec = get_spec(key)
    if not text or not text.strip():
        return (
            "",
            '<div class="mz-empty">Enter some Arabic text to analyze.</div>',
            '<div class="mz-status">No input yet.</div>',
        )
    try:
        cleaned, probs = predict_proba(key, [text])
    except Exception as exc:  # surface load errors in the UI
        return (
            "",
            f'<div class="mz-empty">Could not run {html.escape(spec.name)}: {html.escape(str(exc))}</div>',
            f'<div class="mz-status">Load failed: {html.escape(str(exc))}</div>',
        )
    return cleaned[0], render_bars(probs[0], spec.display_labels), render_status(key)


def build_interface() -> gr.Blocks:
    specs = list_specs()
    choices = [(spec.name, spec.key) for spec in specs]
    default = specs[0]

    with gr.Blocks(title="Mizan — Arabic Sentiment Analysis") as demo:
        gr.Markdown(
            "# Mizan — Arabic Sentiment Analysis\n"
            "Choose a checkpoint, enter Arabic text, and compare the model's "
            "softmax probabilities. Only one model stays in memory at a time."
        )

        model_dd = gr.Dropdown(
            choices=choices,
            value=default.key,
            label="Model",
            info="Each option shows the run and dataset; metrics are below.",
        )
        status_html = gr.HTML(render_status(default.key))
        info_html = gr.HTML(render_model_info(default.key))

        with gr.Row():
            with gr.Column(scale=1):
                text_in = gr.Textbox(
                    label="Arabic text (raw tweet or sentence)",
                    placeholder="اكتب التغريدة هنا...",
                    lines=5,
                )
                analyze_btn = gr.Button("Analyze", variant="primary")
                gr.Examples(examples=EXAMPLES, inputs=[text_in])
            with gr.Column(scale=1):
                cleaned_out = gr.Textbox(
                    label="Exact preprocessed text",
                    interactive=False,
                    lines=5,
                )
                bars_out = gr.HTML(render_bars(None, default.display_labels))

        gr.Markdown(
            "Metrics are read from saved result files. **Scores from different "
            "datasets are not comparable.** The app does not train or score a "
            "test set."
        )

        model_dd.change(
            fn=on_model_change,
            inputs=[model_dd],
            outputs=[info_html, status_html],
        )
        analyze_btn.click(
            fn=on_analyze,
            inputs=[model_dd, text_in],
            outputs=[cleaned_out, bars_out, status_html],
        )
        text_in.submit(
            fn=on_analyze,
            inputs=[model_dd, text_in],
            outputs=[cleaned_out, bars_out, status_html],
        )

    return demo


if __name__ == "__main__":
    # Gradio 6 expects theme/css on launch(); the arguments also work on 5.x.
    build_interface().launch(theme=THEME, css=CSS)
