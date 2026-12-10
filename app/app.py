"""Gradio Demo App for Mizan AraBERT Sentiment Analysis (TensorFlow Model)."""

from __future__ import annotations

import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

from pathlib import Path
import sys

import gradio as gr
import numpy as np
import tensorflow as tf
from transformers import AutoTokenizer, TFAutoModelForSequenceClassification

# Add project root to sys.path so `src` imports work regardless of CWD
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# لو دالة المعالجة موجودة في src.bonus أو src.preprocessing هنجيبها، ولو لأ هنستخدم النص مباشرة
try:
    from src.bonus.preprocessing import preprocess_text
except ImportError:
    def preprocess_text(text: str) -> str:
        return text.strip()

MODEL_DIR = PROJECT_ROOT / "results" / "arabert_model"
LABELS = ["سلبي (Negative)", "محايد (Neutral)", "إيجابي (Positive)"]
MAX_LENGTH = 256


def _load_demo_model():
    """Load the fine-tuned TensorFlow AraBERT model from results/arabert_model."""
    if not (MODEL_DIR / "config.json").is_file():
        raise FileNotFoundError(
            f"لم يتم العثور على ملفات الموديل في المسار: {MODEL_DIR}"
        )

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = TFAutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    status = f"✅ Loaded fine-tuned TensorFlow model from: `results/arabert_model`"
    return tokenizer, model, status


TOKENIZER, MODEL, STATUS_MSG = _load_demo_model()


def predict_sentiment(raw_text: str) -> tuple[str, dict[str, float]]:
    """Preprocess an Arabic tweet and return cleaned text + class probabilities."""
    cleaned = preprocess_text(raw_text)
    if not cleaned.strip():
        return "", {label: 0.0 for label in LABELS}

    encoded = TOKENIZER(
        [cleaned],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True,
        return_tensors="tf",
    )

    logits = MODEL(encoded).logits
    probs = tf.nn.softmax(logits, axis=-1).numpy()[0]

    # ترتيب الكلاسات في الموديل: {0: Negative, 1: Neutral, 2: Positive}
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
            "# Mizan — Arabic Sentiment Analysis (AraBERT v0.2)\n"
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