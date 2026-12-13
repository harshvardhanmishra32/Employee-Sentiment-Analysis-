"""Preprocessing and non-leaking feature extraction utilities for employee emails."""

from __future__ import annotations

import quopri
import re

import pandas as pd


_TRIVIAL_SUBJECTS = {"", "(no subject)", "no subject", "fw:", "re:", "fwd:"}


def decode_quoted_printable(text: object) -> str:
    """Decode quoted-printable email artifacts and normalize whitespace."""
    if not isinstance(text, str):
        return ""
    if "=" in text:
        try:
            raw_bytes = text.encode("latin1", errors="ignore")
            decoded = quopri.decodestring(raw_bytes).decode("utf-8", errors="replace")
        except Exception:
            decoded = text
    else:
        decoded = text
    # Remove ASCII control characters (e.g., \x01 from '=01)') while keeping spaces
    decoded = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", decoded)
    decoded = re.sub(r"\s+", " ", decoded).strip()
    return decoded


def is_non_substantive(clean_subject: str, clean_body: str) -> bool:
    """Return True when both subject and body carry no evaluative text."""
    subj_norm = clean_subject.strip().lower()
    body_norm = re.sub(r"[\W_]+", "", clean_body)
    return (len(body_norm) == 0) and (subj_norm in _TRIVIAL_SUBJECTS)


def build_model_text(clean_subject: str, clean_body: str) -> str:
    """Construct clean text input combining meaningful subject and body."""
    subj = "" if clean_subject.strip().lower() in {"(no subject)", "no subject"} else clean_subject.strip()
    if subj and clean_body:
        return f"{subj}. {clean_body}"
    return subj or clean_body


def _uppercase_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if ch.isupper()) / len(letters)


def preprocess_messages(df: pd.DataFrame) -> pd.DataFrame:
    """Clean email text and engineer message-level structural features.

    Preserves raw columns (`Subject`, `body`, `date`, `from`) untouched.
    """
    out = df.copy()
    out["date_dt"] = pd.to_datetime(out["date"], errors="raise")
    out["year_month"] = out["date_dt"].dt.to_period("M").astype(str)
    out["year"] = out["date_dt"].dt.year
    out["month"] = out["date_dt"].dt.month
    out["day_of_week"] = out["date_dt"].dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    raw_subject = out["Subject"].fillna("").astype(str)
    raw_body = out["body"].fillna("").astype(str)

    out["clean_subject"] = raw_subject.map(decode_quoted_printable)
    out["clean_body"] = raw_body.map(decode_quoted_printable)
    out["model_text"] = [
        build_model_text(s, b) for s, b in zip(out["clean_subject"], out["clean_body"])
    ]
    out["is_non_substantive"] = [
        is_non_substantive(s, b) for s, b in zip(out["clean_subject"], out["clean_body"])
    ]

    # Message-level structural & lexical features (zero label leakage)
    out["is_no_subject"] = (
        raw_subject.str.strip().str.lower().isin({"(no subject)", "no subject", ""})
    ).astype(int)
    out["is_reply_or_fwd"] = (
        raw_subject.str.strip().str.match(r"^(re|fw|fwd)\s*:", case=False)
    ).astype(int)
    out["subject_char_len"] = out["clean_subject"].str.len()
    out["subject_word_count"] = out["clean_subject"].str.split().str.len()

    out["raw_body_char_len"] = raw_body.str.len()
    out["clean_body_char_len"] = out["clean_body"].str.len()
    out["clean_body_word_count"] = out["clean_body"].str.split().str.len()
    out["is_empty_body"] = (out["clean_body_char_len"] == 0).astype(int)
    out["is_truncated_999"] = (out["raw_body_char_len"] == 999).astype(int)

    out["exclamation_count"] = out["model_text"].str.count(r"!")
    out["question_count"] = out["model_text"].str.count(r"\?")
    out["uppercase_ratio"] = out["model_text"].map(_uppercase_ratio)

    # Duplicate content indicator within dataset
    out["is_repeated_content"] = out.duplicated(subset=["Subject", "body"], keep=False).astype(int)

    return out
