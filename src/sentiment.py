"""PyTorch Transformer sentiment labeling and scikit-learn lexical consistency validation."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupKFold
from textblob import TextBlob
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.analytics import SENTIMENT_TO_SCORE


DEFAULT_MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

_LABEL_NORMALIZATION = {
    "negative": "Negative",
    "neutral": "Neutral",
    "positive": "Positive",
    "label_0": "Negative",
    "label_1": "Neutral",
    "label_2": "Positive",
}


def _load_roberta_model(model_name: str = DEFAULT_MODEL_NAME):
    """Load tokenizer and model, preferring local HF cache when offline."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, local_files_only=True
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def label_sentiment_roberta(
    df: pd.DataFrame,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 32,
    max_length: int = 256,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign 3-class sentiment labels (Positive, Negative, Neutral) using PyTorch RoBERTa."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    out = df.copy()
    tokenizer, model = _load_roberta_model(model_name)

    id2label = {
        int(k): _LABEL_NORMALIZATION.get(str(v).lower(), str(v).title())
        for k, v in model.config.id2label.items()
    }
    label_to_idx = {label: idx for idx, label in id2label.items()}
    neg_idx = label_to_idx["Negative"]
    neu_idx = label_to_idx["Neutral"]
    pos_idx = label_to_idx["Positive"]

    substantive_mask = ~out["is_non_substantive"]
    unique_texts: List[str] = (
        out.loc[substantive_mask, "model_text"].drop_duplicates().tolist()
    )
    unique_texts.sort(key=len)

    text_preds: Dict[str, Tuple[str, float, float, float, float]] = {}

    with torch.no_grad():
        for start in range(0, len(unique_texts), batch_size):
            batch_texts = unique_texts[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            logits = model(**enc).logits
            probs = F.softmax(logits, dim=-1).cpu().numpy()

            for txt, p in zip(batch_texts, probs):
                p_neg = float(p[neg_idx])
                p_neu = float(p[neu_idx])
                p_pos = float(p[pos_idx])
                pred_idx = int(np.argmax(p))
                pred_label = id2label[pred_idx]
                conf = float(p[pred_idx])
                text_preds[txt] = (pred_label, conf, p_neg, p_neu, p_pos)

    sentiments = []
    confidences = []
    prob_negs = []
    prob_neus = []
    prob_poss = []

    for non_sub, txt in zip(out["is_non_substantive"], out["model_text"]):
        if non_sub:
            sentiments.append("Neutral")
            confidences.append(1.0)
            prob_negs.append(0.0)
            prob_neus.append(1.0)
            prob_poss.append(0.0)
        else:
            lbl, conf, pn, p0, pp = text_preds[txt]
            sentiments.append(lbl)
            confidences.append(conf)
            prob_negs.append(pn)
            prob_neus.append(p0)
            prob_poss.append(pp)

    out["sentiment"] = sentiments
    out["sentiment_confidence"] = np.round(confidences, 4)
    out["prob_negative"] = np.round(prob_negs, 4)
    out["prob_neutral"] = np.round(prob_neus, 4)
    out["prob_positive"] = np.round(prob_poss, 4)
    out["sentiment_score"] = out["sentiment"].map(SENTIMENT_TO_SCORE).astype(int)
    return out


def validate_with_sklearn_probe(df: pd.DataFrame, n_splits: int = 5) -> Dict[str, object]:
    """Cross-validate a TF-IDF + LogisticRegression probe on labeled texts (group-aware)."""
    sub = df[~df["is_non_substantive"]].copy()
    X_text = sub["model_text"].values
    y = sub["sentiment"].values
    groups = sub["model_text"].values

    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.empty(len(sub), dtype=object)

    for train_idx, val_idx in gkf.split(X_text, y, groups):
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=8000,
            min_df=2,
            stop_words="english",
        )
        X_tr = vec.fit_transform(X_text[train_idx])
        X_va = vec.transform(X_text[val_idx])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(X_tr, y[train_idx])
        oof_preds[val_idx] = clf.predict(X_va)

    acc = float(accuracy_score(y, oof_preds))
    macro_f1 = float(f1_score(y, oof_preds, average="macro"))
    report = classification_report(y, oof_preds, output_dict=True)

    unique_df = sub.drop_duplicates(subset=["model_text"])
    vec_full = TfidfVectorizer(
        ngram_range=(1, 2), max_features=8000, min_df=2, stop_words="english"
    )
    X_full = vec_full.fit_transform(unique_df["model_text"])
    clf_full = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    clf_full.fit(X_full, unique_df["sentiment"])

    feature_names = np.array(vec_full.get_feature_names_out())
    top_terms: Dict[str, List[str]] = {}
    for i, cls in enumerate(clf_full.classes_):
        top_idx = np.argsort(clf_full.coef_[i])[-10:][::-1]
        top_terms[str(cls)] = feature_names[top_idx].tolist()

    return {
        "cv_accuracy": round(acc, 4),
        "cv_macro_f1": round(macro_f1, 4),
        "classification_report": report,
        "top_terms": top_terms,
    }


def compute_textblob_baseline(
    df: pd.DataFrame, pos_threshold: float = 0.05, neg_threshold: float = -0.05
) -> pd.DataFrame:
    """Compute TextBlob lexicon polarity/subjectivity baseline alongside RoBERTa labels."""
    out = df.copy()
    polarities: List[float] = []
    subjectivities: List[float] = []
    tb_labels: List[str] = []

    for non_sub, txt in zip(out["is_non_substantive"], out["model_text"]):
        if non_sub or not str(txt).strip():
            polarities.append(0.0)
            subjectivities.append(0.0)
            tb_labels.append("Neutral")
        else:
            tb = TextBlob(str(txt)).sentiment
            pol = float(tb.polarity)
            subj = float(tb.subjectivity)
            polarities.append(round(pol, 4))
            subjectivities.append(round(subj, 4))
            if pol > pos_threshold:
                tb_labels.append("Positive")
            elif pol < neg_threshold:
                tb_labels.append("Negative")
            else:
                tb_labels.append("Neutral")

    out["textblob_polarity"] = polarities
    out["textblob_subjectivity"] = subjectivities
    out["textblob_sentiment"] = tb_labels
    return out


def compare_roberta_vs_textblob(df: pd.DataFrame) -> Dict[str, object]:
    """Compare PyTorch RoBERTa sentiment labels against the TextBlob lexicon baseline."""
    agreement = float((df["sentiment"] == df["textblob_sentiment"]).mean())
    crosstab = pd.crosstab(df["sentiment"], df["textblob_sentiment"])
    return {
        "agreement": round(agreement, 4),
        "textblob_distribution": df["textblob_sentiment"].value_counts().to_dict(),
        "crosstab": crosstab,
    }
