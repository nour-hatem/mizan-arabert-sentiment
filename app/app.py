"""Gradio Demo App for Mizan AraBERT Sentiment Analysis."""

from __future__ import annotations

from pathlib import Path
import sys

import gradio as gr
import torch
from transformers import AutoTokenizer

# Add project root to sys.path so `src.bonus` imports work regardless of CWD
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bonus.model import build_model
from src.bonus.preprocessing import preprocess_text

MODEL_NAME = "aubmindlab/bert-base-arabertv02"
LABELS = ["سلبي (Negative)", "محايد (Neutral)", "إيجابي (Positive)"]
MAX_LENGTH = 128

CANDIDATE_CHECKPOINTS = [
    ("checkpoints/bonus/enh_mean_pooling_seed42/checkpoint_best.pt", "mean_pooling"),
    ("checkpoints/bonus/enh_mean_pooling_seed43/checkpoint_best.pt", "mean_pooling"),
    ("checkpoints/bonus/enh_mean_pooling_seed44/checkpoint_best.pt", "mean_pooling"),
    ("checkpoints/bonus/repro_arabertv02_base/checkpoint_best.pt", "sequence_classification"),
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)


def _load_demo_model() -> tuple[torch.nn.Module, str]:
    """Load the best available fine-tuned checkpoint, or fall back to base weights."""
    for rel_path, arch in CANDIDATE_CHECKPOINTS:
        ckpt_path = PROJECT_ROOT / rel_path
        if ckpt_path.is_file():
            bundle = build_model(MODEL_NAME, num_labels=3, architecture=arch)
            checkpoint = torch.load(ckpt_path, map_location=DEVICE)
            state_dict = checkpoint.get("model_state", checkpoint)
            bundle.model.load_state_dict(state_dict)
            bundle.model.to(DEVICE).eval()
            return bundle.model, f"Loaded fine-tuned checkpoint: `{rel_path}` ({arch})"

    # Fallback if checkpoints/ folder is excluded from Git
    bundle = build_model(MODEL_NAME, num_labels=3, architecture="mean_pooling")
    bundle.model.to(DEVICE).eval()
    return (
        bundle.model,
        "⚠️ Warning: No local `checkpoint_best.pt` found in `checkpoints/bonus/`. "
        "Running with un-finetuned `bert-base-arabertv02` head.",
    )


MODEL, STATUS_MSG = _load_demo_model()


def predict_sentiment(raw_text: str) -> tuple[str, dict[str, float]]:
    """Preprocess an Arabic tweet and return cleaned text + class probabilities."""
    cleaned = preprocess_text(raw_text)
    if not cleaned.strip():
        return "", {label: 0.0 for label in LABELS}

    encoded = TOKENIZER(
        cleaned,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True,
        return_tensors="pt",
    )
    encoded = {k: v.to(DEVICE) for k, v in encoded.items()}

    with torch.no_grad():
        outputs = MODEL(**encoded)
        probs = torch.softmax(outputs.logits, dim=-1).squeeze(0).cpu().tolist()

    scores = {LABELS[i]: float(probs[i]) for i in range(len(LABELS))}
    return cleaned, scores


EXAMPLES = [
    ["الخدمة كانت ممتازة والموظفين محترمين جداً"],
    ["برافو عليكم، وصلت الطلبية بعد شهر والحاجة مكسورة!"],
    ["المؤتمر الصحفي هيتذاع الساعة 8 مساءً بتوقيت القاهرة"],
    ["أسوأ تجربة شراء في حياتي ومش هكررها تاني أبداً"],
]


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="Mizan — Arabic Sentiment & Sarcasm Analysis") as demo:
        gr.Markdown(
            "# Mizan — Arabic Sentiment Analysis (AraBERT v0.2 + Mean Pooling)\n"
            "أدخل أي تغريدة أو نص عربي لتحليل المشاعر باستخدام نموذج **AraBERT v0.2**."
        )
        gr.Markdown(f"**Model Status:** {STATUS_MSG}")

        with gr.Row():
            with gr.Column():
                input_text = gr.Textbox(
                    label="النص العربي (Raw Tweet / Text)",
                    placeholder="اكتب التغريدة هنا...",
                    lines=4,
                )
                submit_btn = gr.Button("تحليل المشاعر (Analyze)", variant="primary")
            with gr.Column():
                cleaned_output = gr.Textbox(
                    label="النص بعد المعالجة (Preprocessed Text)",
                    interactive=False,
                )
                label_output = gr.Label(num_top_classes=3, label="التصنيف ونسب الثقة")

        submit_btn.click(
            fn=predict_sentiment,
            inputs=[input_text],
            outputs=[cleaned_output, label_output],
        )
        gr.Examples(examples=EXAMPLES, inputs=[input_text])

    return demo


if __name__ == "__main__":
    app = build_interface()
    app.launch()