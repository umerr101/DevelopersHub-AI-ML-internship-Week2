"""
app.py
------
Gradio web app for live news headline classification using the
fine-tuned bert-base-uncased model.

Usage:
    python app.py

Launches a local Gradio interface at http://127.0.0.1:7860
"""

import os
import torch
import gradio as gr
from transformers import BertTokenizerFast, BertForSequenceClassification
import torch.nn.functional as F

# ── Configuration ────────────────────────────────────────────────────────────
MODEL_DIR   = "./outputs"
MAX_LENGTH  = 128
LABEL_NAMES = ["🌍 World", "🏆 Sports", "💼 Business", "🔬 Sci/Tech"]
LABEL_COLORS = ["#3b82f6", "#22c55e", "#f59e0b", "#a855f7"]

# ── Sanity check ─────────────────────────────────────────────────────────────
if not os.path.isdir(MODEL_DIR):
    raise FileNotFoundError(
        f"Model directory '{MODEL_DIR}' not found.\n"
        "Please run `python train.py` first."
    )

# ── Load model & tokeniser ───────────────────────────────────────────────────
print("Loading fine-tuned model ...")
device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = BertTokenizerFast.from_pretrained(MODEL_DIR)
model     = BertForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()
print(f"Model loaded on {device} [OK]")

# ── Inference function ───────────────────────────────────────────────────────
def classify_headline(headline: str):
    """Return a dict of {label: confidence} for the given headline."""
    if not headline or not headline.strip():
        return {label: 0.0 for label in LABEL_NAMES}

    inputs = tokenizer(
        headline,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits

    probabilities = F.softmax(logits, dim=-1).squeeze().cpu().tolist()
    return {label: float(prob) for label, prob in zip(LABEL_NAMES, probabilities)}

# ── Sample headlines ─────────────────────────────────────────────────────────
EXAMPLES = [
    ["NASA launches new telescope to study deep space phenomena"],
    ["Stock markets surge as Federal Reserve signals rate cuts"],
    ["Brazil wins the FIFA World Cup in dramatic penalty shootout"],
    ["UN Security Council meets over escalating tensions in the Middle East"],
    ["Apple unveils AI-powered chips for next generation of MacBooks"],
    ["Manchester United signs striker in record-breaking transfer deal"],
    ["Oil prices rise amid supply concerns from OPEC nations"],
    ["Scientists discover potential cure for antibiotic-resistant bacteria"],
]

# ── Gradio UI ────────────────────────────────────────────────────────────────
THEME = gr.themes.Base(
    primary_hue="violet",
    secondary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
).set(
    body_background_fill="linear-gradient(135deg, #0f0c29, #302b63, #24243e)",
    body_background_fill_dark="linear-gradient(135deg, #0f0c29, #302b63, #24243e)",
    block_background_fill="rgba(255,255,255,0.05)",
    block_background_fill_dark="rgba(255,255,255,0.05)",
    block_border_color="rgba(255,255,255,0.1)",
    block_border_color_dark="rgba(255,255,255,0.1)",
    block_label_text_color="#c4b5fd",
    block_label_text_color_dark="#c4b5fd",
    input_background_fill="rgba(255,255,255,0.08)",
    input_background_fill_dark="rgba(255,255,255,0.08)",
    input_border_color="rgba(167,139,250,0.3)",
    input_border_color_dark="rgba(167,139,250,0.3)",
    button_primary_background_fill="linear-gradient(90deg, #7c3aed, #2563eb)",
    button_primary_background_fill_hover="linear-gradient(90deg, #6d28d9, #1d4ed8)",
    button_primary_text_color="white",
)

CSS = """
#title-block {
    text-align: center;
    padding: 2rem 1rem 1rem;
}
#title-block h1 {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.4rem;
}
#title-block p {
    color: #94a3b8;
    font-size: 1.05rem;
}
.gradio-container {
    max-width: 860px !important;
    margin: auto !important;
}
#classify-btn {
    font-size: 1.05rem;
    font-weight: 600;
    padding: 0.7rem 2rem;
    border-radius: 12px;
}
.label-confidence {
    font-size: 0.9rem;
}
footer { display: none !important; }
"""

DESCRIPTION = """
<div id="title-block">
  <h1>📰 BERT News Classifier</h1>
  <p>Fine-tuned <strong>bert-base-uncased</strong> on the AG News dataset — classifies headlines into <strong>4 topic categories</strong>.</p>
</div>
"""

INFO_MD = """
| Category | Description |
|----------|-------------|
| 🌍 **World** | International news, politics, conflicts |
| 🏆 **Sports** | Match results, transfers, tournaments |
| 💼 **Business** | Markets, companies, economy, finance |
| 🔬 **Sci/Tech** | Science discoveries, tech products, AI |
"""

with gr.Blocks(theme=THEME, css=CSS, title="BERT News Classifier") as demo:
    gr.HTML(DESCRIPTION)

    with gr.Row():
        with gr.Column(scale=2):
            headline_input = gr.Textbox(
                label="📝 News Headline",
                placeholder="Enter a news headline here …",
                lines=3,
                elem_id="headline-input",
            )
            classify_btn = gr.Button("🔍 Classify", variant="primary", elem_id="classify-btn")

            gr.Examples(
                examples=EXAMPLES,
                inputs=headline_input,
                label="💡 Try these examples",
            )

        with gr.Column(scale=3):
            confidence_output = gr.Label(
                label="📊 Category Confidence",
                num_top_classes=4,
                elem_id="confidence-output",
            )

    gr.Markdown(INFO_MD)

    gr.Markdown(
        "<p style='text-align:center; color:#475569; font-size:0.85rem;'>"
        "Model: <strong>bert-base-uncased</strong> fine-tuned on "
        "<a href='https://huggingface.co/datasets/ag_news' target='_blank' style='color:#a78bfa;'>AG News</a> "
        "· ~93–94% test accuracy"
        "</p>"
    )

    # Wire up
    classify_btn.click(fn=classify_headline, inputs=headline_input, outputs=confidence_output)
    headline_input.submit(fn=classify_headline, inputs=headline_input, outputs=confidence_output)

# ── Launch ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
    )
