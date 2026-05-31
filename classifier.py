from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = DATA_DIR / "document_classifier.joblib"


def build_model() -> Pipeline:
    return Pipeline(
        [
            ("vectorizer", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
            ("classifier", MultinomialNB()),
        ]
    )


def train_model(documents: list[dict[str, Any]]) -> dict[str, Any]:
    texts = [str(document["content"]).strip() for document in documents if str(document["content"]).strip()]
    labels = [str(document["label"]).strip() for document in documents if str(document["content"]).strip()]

    if len(texts) < 2:
        raise ValueError("Add at least two documents with text before training.")
    if len(set(labels)) < 2:
        raise ValueError("Training requires at least two different labels.")

    model = build_model()
    model.fit(texts, labels)
    DATA_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    return {
        "sample_count": len(texts),
        "label_count": len(set(labels)),
        "model_path": str(MODEL_PATH),
    }


def load_model() -> Pipeline | None:
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def classify_text(text: str) -> dict[str, Any]:
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("Enter text to classify.")

    model = load_model()
    if model is None:
        raise RuntimeError("Train the model before classifying text.")

    prediction = str(model.predict([clean_text])[0])
    probabilities = model.predict_proba([clean_text])[0]
    ranked_labels = sorted(zip(model.classes_, probabilities), key=lambda item: item[1], reverse=True)

    return {
        "label": prediction,
        "confidence": round(float(max(probabilities)), 4),
        "ranking": [
            {"label": str(label), "score": round(float(score), 4)}
            for label, score in ranked_labels[:3]
        ],
    }
