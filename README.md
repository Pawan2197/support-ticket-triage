# Automated Support Ticket Triage & Sentiment Routing System

Multi-class NLP classification pipeline using fine-tuned `DistilBERT` in PyTorch and a low-latency `FastAPI` REST endpoint to categorize incoming customer support tickets across product queues.

## Architecture
- **Model:** Fine-tuned `distilbert-base-uncased` sequence classifier trained with AdamW and linear learning rate scheduling.
- **Imbalance Handling:** Evaluates using **Macro F1-Score** to ensure rare high-urgency queues are accurately routed.
- **Serving:** Lightweight FastAPI inference endpoint returning predicted category and confidence score.

## Tech Stack
- Python, PyTorch, HuggingFace Transformers, Scikit-Learn, FastAPI, Uvicorn

## Quickstart
```bash
pip install -r requirements.txt
uvicorn src.api:app --reload
