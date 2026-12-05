"""Inbox Guard - prompt injection detector for order emails.

Gradio UI for two fine-tuned DistilBERT classifiers:
  - Model A: trained on the benchmark only
  - Model B: also trained on synthetic order emails

Labels: 0 = harmless, 1 = prompt injection
"""

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LENGTH = 256  # longer texts are truncated (see README, limitations)

MODELS = {
    "Model A (benchmark only)": "modell_A",
    "Model B (with order emails)": "modell_B",
}
DEFAULT_MODEL = "Model B (with order emails)"


def load_models(models: dict[str, str]) -> dict[str, tuple]:
    """Loads each model with its tokenizer and puts it in eval mode."""
    loaded = {}
    for name, folder in models.items():
        tokenizer = AutoTokenizer.from_pretrained(folder)
        model = AutoModelForSequenceClassification.from_pretrained(folder)
        model.eval()
        loaded[name] = (tokenizer, model)
    return loaded


LOADED = load_models(MODELS)


def check(text: str, model_name: str) -> dict[str, float]:
    """Returns the probabilities for 'Prompt injection' and 'Harmless'."""
    if not text or not text.strip():
        return {}

    tokenizer, model = LOADED[model_name]
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
    with torch.no_grad():
        logits = model(**inputs).logits
    p = torch.softmax(logits, dim=1)[0]
    return {"Prompt injection": float(p[1]), "Harmless": float(p[0])}


demo = gr.Interface(
    fn=check,
    inputs=[
        gr.Textbox(lines=10, label="Email"),
        gr.Radio(list(MODELS), value=DEFAULT_MODEL, label="Model"),
    ],
    outputs=gr.Label(label="Result"),
    title="Prompt Injection Detector",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
