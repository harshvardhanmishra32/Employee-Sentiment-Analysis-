# Employee Sentiment Analysis

End-to-end NLP, exploratory data analysis, monthly engagement scoring, employee ranking, rolling 30-day flight-risk detection, and linear regression trend modeling on `2,191` unlabeled employee messages (`test.csv`, `2010–2011`).

> **Note:** Per the internal evaluation instructions, no Word (`.doc` / `.docx`) document is generated. The complete technical report is provided in [`REPORT.md`](REPORT.md) and inside the executed primary notebook [`employee_sentiment_analysis.ipynb`](employee_sentiment_analysis.ipynb).

---

## Executive Summary

### Top 3 Positive & Bottom 3 (Most Negative / Lowest) Employees (24-Month Cumulative)

| Category | Rank | Employee | Cumulative Score | Mean Monthly Score | Positive / Neutral / Negative |
|---|---:|---|---:|---:|---|
| **Top 3 Positive** | 1 | `johnny.palmer@enron.com` | **+52** | 2.17 | 63 / 139 / 11 |
| **Top 3 Positive** | 2 | `sally.beck@enron.com` | **+50** | 2.08 | 63 / 151 / 13 |
| **Top 3 Positive** | 3 | `lydia.delgado@enron.com` | **+49** | 2.04 | 66 / 201 / 17 |
| **Top 3 Negative (Lowest)** | 1 | `rhonda.denton@enron.com` | **+19** | 0.79 | 30 / 131 / 11 |
| **Top 3 Negative (Lowest)** | 2 | `john.arnold@enron.com` | **+26** | 1.08 | 44 / 194 / 18 |
| **Top 3 Negative (Lowest)** | 3 | `don.baughman@enron.com` | **+27** | 1.13 | 36 / 168 / 9 |

> Monthly Top 3 Positive and Top 3 Negative (Lowest) leaderboards for all `24` individual calendar months (`2010-01` through `2011-12`) are saved in [`outputs/top_3_positive_monthly.csv`](outputs/top_3_positive_monthly.csv) and [`outputs/top_3_negative_monthly.csv`](outputs/top_3_negative_monthly.csv).

### Flagged Flight Risk Employees ($\ge 4$ Negative Emails in Any Rolling 30-Day Span)
1. **`john.arnold@enron.com`** — Peak `4` negative emails in rolling 30 days (`2010-06-06` to `2010-06-21`, 16-day span; and `2010-06-14` to `2010-07-11`, 28-day span; `18` total negative emails).
2. **`rhonda.denton@enron.com`** — Peak `4` negative emails in **`9` days** (`2010-12-24` to `2011-01-01`; `11` total negative emails). Because this burst crossed the year-end boundary, her single-calendar-month peak was only `3`, demonstrating why rolling 30-day detection is critical.

### Key Insights & Recommendations
- **Overall Sentiment Climate:** `71.3%` Neutral (`1,563`), `22.7%` Positive (`497`), and `6.0%` Negative (`131`), with an upward organizational trend of `+0.30` net points/month over 2010–2011.
- **Volume Drives Cumulative Monthly Score:** In a well-conditioned 9-feature OLS Linear Regression (`Test R² = 0.3266`, `RMSE = 1.7161`, `Temporal 2010→2011 R² = 0.2745`), `message_count` is the primary statistically significant predictor ($\beta_{\text{std}} = +0.9237$, $p < 0.0001$).
- **Actionable Recommendations:**
  1. Conduct retention check-ins with **`john.arnold@enron.com`** and **`rhonda.denton@enron.com`**.
  2. Monitor **`bobette.riner@ipgdirect.com`** (`19` total negative emails — highest in dataset, though dispersed at peak `3` per 30 days).
  3. Pair raw monthly sentiment sums with rate-normalized metrics (`negative_rate`, `monthly_score / message_count`) and keep continuous rolling 30-day alerting active across month boundaries.

---

## Methodology Overview

1. **Task 1 — Sentiment Labeling ([`src/preprocessing.py`](src/preprocessing.py), [`src/sentiment.py`](src/sentiment.py)):**
   - Decodes quoted-printable email artifacts (`=01)`, `=20`, soft line breaks), applies a non-substantive guard for empty header-only pings (`Neutral`), and runs deterministic PyTorch inference using `cardiffnlp/twitter-roberta-base-sentiment-latest`.
   - Benchmarked against both a `TextBlob` lexicon polarity baseline (`textblob_polarity`, `textblob_sentiment` saved alongside RoBERTa in `outputs/labeled_messages.csv`; `51.89%` agreement due to TextBlob over-triggering Positive on routine `"Thanks"`/`"Best"` sign-offs) and a 5-fold **GroupKFold** `scikit-learn` TF-IDF + `LogisticRegression` probe (`76.69%` accuracy, `0.5710` Macro-F1).
2. **Task 2 — EDA:** Audits missingness (`0`), repeated templates (`625` repeated instances across `1,566` unique texts), `(No Subject)` (`144`), empty bodies (`30`), `999`-char truncation (`1`), temporal drift, and length-vs-sentiment patterns.
3. **Task 3 & Task 4 — Scoring & Rankings ([`src/analytics.py`](src/analytics.py)):** Maps `Positive = +1`, `Negative = -1`, `Neutral = 0`, resets monthly, and extracts Top 3 Positive (descending score, alphabetical tie-break) and Top 3 Negative (lowest score first, alphabetical tie-break).
4. **Task 5 — Flight Risk Detection ([`src/analytics.py`](src/analytics.py)):** $O(N \log N)$ two-pointer sliding window across sorted negative email timestamps per employee (`span < 30` days), cross-checked against `31`-day and calendar-month bounds.
5. **Task 6 — Predictive Modeling ([`src/modeling.py`](src/modeling.py)):** Predicts `monthly_score` from non-leaking behavioral and temporal features via `scikit-learn` `LinearRegression` / `RidgeCV` and `scipy.stats` OLS t-tests, after removing character-vs-word-count multicollinearity.

---

## Repository Structure

```text
.
├── employee_sentiment_analysis.ipynb   # Primary executed Jupyter Notebook (Tasks 1–6)
├── run_pipeline.py                     # End-to-end reproducible CLI pipeline
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                # Quoted-printable decoding & feature engineering
│   ├── sentiment.py                    # PyTorch RoBERTa labeling + sklearn CV probe
│   ├── analytics.py                    # Monthly scoring, rankings, rolling 30-day flight risks
│   ├── modeling.py                     # Linear Regression, RidgeCV, temporal & OLS inference
│   └── visualizations.py               # 7 publication-grade charts saved to visualization/
├── test.csv                            # Input unlabeled dataset (2,191 messages)
├── outputs/                            # Generated CSVs & pipeline_summary.json
├── visualization/                      # 7 PNG charts (01_*.png – 07_*.png)
├── REPORT.md                           # Detailed Markdown analytical report
├── requirements.txt                    # Python dependencies
├── .env.example                        # Optional environment configuration
└── README.md                           # Setup, usage, and executive summary
```

---

## Setup & Usage

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env  # Optional; pipeline runs locally with zero API keys
```

> **Note on Initial Model Download:** The first run downloads `cardiffnlp/twitter-roberta-base-sentiment-latest` (~501 MB) from Hugging Face Hub into `~/.cache/huggingface`. Once cached, subsequent runs work offline (`HF_HUB_OFFLINE=1`). If downloads stall on macOS/corporate networks, keep `HF_HUB_DISABLE_XET=1` set (already configured in `.env.example`).

### 2. Run the End-to-End Pipeline (CLI)
```bash
python3 run_pipeline.py
```
This reproduces all outputs in `outputs/` and all 7 charts in `visualization/`.

### 3. Run / Inspect the Primary Jupyter Notebook
```bash
jupyter notebook employee_sentiment_analysis.ipynb
```
Or re-execute non-interactively:
```bash
jupyter nbconvert --to notebook --execute --inplace employee_sentiment_analysis.ipynb
```
