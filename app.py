"""Wächter – Prompt-Injection-Detektor für E-Mails.

Gradio-Oberfläche für zwei feingetunte DistilBERT-Klassifikatoren:
  - Model A: nur auf Benchmark-Daten trainiert
  - Model B: zusätzlich auf eigenen E-Mails trainiert

Labels: 0 = harmlos, 1 = Prompt-Injection
"""

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LENGTH = 256  # Längere Texte werden abgeschnitten (siehe README, Grenzen)

MODELLE = {
    "Model A (just Benchmark)": "modell_A",
    "Model B (with order E-Mails)": "modell_B",
}
STANDARD_MODELL = "Model B (with order E-Mails)"


def lade_modelle(modelle: dict[str, str]) -> dict[str, tuple]:
    """Lädt zu jedem Modell den eigenen Tokenizer und setzt es in den Eval-Modus."""
    geladen = {}
    for name, ordner in modelle.items():
        tokenizer = AutoTokenizer.from_pretrained(ordner)
        model = AutoModelForSequenceClassification.from_pretrained(ordner)
        model.eval()
        geladen[name] = (tokenizer, model)
    return geladen


GELADEN = lade_modelle(MODELLE)


def pruefe(text: str, modell_name: str) -> dict[str, float]:
    """Gibt die Wahrscheinlichkeiten für 'Prompt-Injection' und 'Harmless' zurück."""
    if not text or not text.strip():
        return {}

    tokenizer, model = GELADEN[modell_name]
    eingabe = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
    with torch.no_grad():
        logits = model(**eingabe).logits
    p = torch.softmax(logits, dim=1)[0]
    return {"Prompt-Injection": float(p[1]), "Harmless": float(p[0])}


demo = gr.Interface(
    fn=pruefe,
    inputs=[
        gr.Textbox(lines=10, label="E-Mail"),
        gr.Radio(list(MODELLE), value=STANDARD_MODELL, label="Model"),
    ],
    outputs=gr.Label(label="Ergebnis"),
    title="Prompt Injection Detector",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
