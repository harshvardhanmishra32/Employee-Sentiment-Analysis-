# Employee Sentiment Analysis — Comprehensive Analytical Report

> **Confidentiality Notice:** Per project instructions, no information has been saved into any Word (`.doc` / `.docx`) document. All reporting is contained in this Markdown report, `README.md`, and the executed Jupyter Notebook [`employee_sentiment_analysis.ipynb`](employee_sentiment_analysis.ipynb).

---

## 1. Executive Summary

This report presents an end-to-end NLP and statistical evaluation of `2,191` unlabeled internal employee emails (`test.csv`) spanning `24` calendar months (`2010-01-01` through `2011-12-31`) across `10` employees.

- **Overall Sentiment Climate:** Using a deterministic PyTorch RoBERTa sequence classifier (`cardiffnlp/twitter-roberta-base-sentiment-latest`) with quoted-printable decoding and a non-substantive message guard, **`1,563` (71.3%)** emails were classified as **Neutral**, **`497` (22.7%)** as **Positive**, and **`131` (6.0%)** as **Negative**. Mean model confidence was `0.8115` (median `0.8531`).
- **Top 3 Positive Employees (24-Month Cumulative):**
  1. `johnny.palmer@enron.com` (`+52` cumulative, `2.17`/mo)
  2. `sally.beck@enron.com` (`+50` cumulative, `2.08`/mo)
  3. `lydia.delgado@enron.com` (`+49` cumulative, `2.04`/mo)
- **Lowest / Most Negative Employees (24-Month Cumulative):**
  1. `rhonda.denton@enron.com` (`+19` cumulative, `0.79`/mo — lowest overall)
  2. `john.arnold@enron.com` (`+26` cumulative, `1.08`/mo)
  3. `don.baughman@enron.com` (`+27` cumulative, `1.13`/mo)
- **Flight Risk Identification (Rolling 30-Day Window, $\ge 4$ Negative Emails):**
  - **`john.arnold@enron.com`** — Peak `4` negative emails in rolling 30 days (`2010-06-06` to `2010-06-21`, 16-day span; `2010-06-14` to `2010-07-11`, 28-day span; `18` total negative emails).
  - **`rhonda.denton@enron.com`** — Peak `4` negative emails in just **`9` days** (`2010-12-24` to `2011-01-01`; `11` total negative emails). Because this burst crossed the December/January boundary, her calendar-month maximum was only `3` — demonstrating why the rolling 30-day window is essential.
- **Predictive Linear Regression:** On strictly non-leaking employee-month behavioral features (`n = 240`), a parsimonious 9-feature OLS Linear Regression model achieved **Test $R^2 = 0.3266$** (Adjusted $R^2 = 0.1671$, `RMSE = 1.7161`, `MAE = 1.2671`) and **Temporal 2010 $\rightarrow$ 2011 $R^2 = 0.2745$**, with monthly message volume (`message_count`) emerging as the dominant statistically significant driver ($\beta_{\text{std}} = +0.9237$, $t = 9.45$, $p < 0.0001$).

---

## 2. Task 1: Sentiment Labeling Methodology & Validation

### 2.1 Preprocessing & Normalization (`src/preprocessing.py`)
Raw emails in `test.csv` contain RFC-2045 quoted-printable artifacts (e.g., `=01)`, `=20`, soft `=\n` line breaks) and ASCII control characters. Before model tokenization:
1. Quoted-printable sequences are decoded via `quopri.decodestring` and non-printable control characters are stripped.
2. Placeholder subjects (`(No Subject)`, `no subject`) are omitted when constructing `model_text` so the transformer focuses on substantive subject + body content.
3. **Non-Substantive Message Guard:** `7` messages had both empty/punctuation-only bodies and trivial header-only subjects (`FW:`, `(No Subject)`). These carry zero evaluative signal and are deterministically assigned `Neutral` (`confidence = 1.0`). Meanwhile, `23` empty-body emails with informative subjects (e.g., `"Incorrectly booked deals"`) remain evaluated by the model.

### 2.2 PyTorch Transformer Classification (`src/sentiment.py`)
We use `cardiffnlp/twitter-roberta-base-sentiment-latest` via PyTorch (`torch.no_grad()`, `eval()` mode, `max_length=256`, length-sorted batching with `batch_size=32`, seed `42`). Each unique cleaned `model_text` (`1,566` unique entries) is scored once and mapped back across all `2,191` rows, guaranteeing exact deterministic consistency on repeated templates.

| Sentiment | Count | Share (%) | Mean Word Count | Median Word Count |
|---|---:|---:|---:|---:|
| **Neutral** | 1,563 | 71.34% | 40.88 | 27.0 |
| **Positive** | 497 | 22.68% | 45.89 | 35.0 |
| **Negative** | 131 | 5.98% | 32.20 | 21.0 |
| **Total** | **2,191** | **100.00%** | — | — |

### 2.3 Independent Lexical Cross-Validation (`scikit-learn` & `TextBlob`)
To verify that the transformer labels capture genuine linguistic polarity and justify choosing RoBERTa over simpler lexicon rules:
1. **5-Fold GroupKFold TF-IDF + `LogisticRegression` Probe** (grouped by exact `model_text` so repeated templates never leak across folds):
   - **Group-CV Accuracy:** `0.7669` | **Macro-F1:** `0.5710`
   - **Top Positive Terms:** `great`, `thanks`, `hope`, `good`, `congratulations`, `happy`, `thank`, `sounds`, `nice`
   - **Top Negative Terms:** `wrong`, `sorry`, `asshole`, `doesn`, `fuck`, `shit`, `unavailable`, `dues`, `sucks`
   - **Top Neutral Terms:** `fw`, `30`, `think`, `power`, `2001`, `draft`, `10`, `00`, `info`, `report`
2. **`TextBlob` Lexicon Baseline Comparison (`±0.05` polarity deadzone):**
   - `TextBlob` labels `1,166` (`53.22%`) Positive, `758` (`34.60%`) Neutral, and `267` (`12.19%`) Negative (`51.89%` exact 3-class agreement with RoBERTa).
   - **Why RoBERTa is Preferred:** `708` emails classified as `Neutral` by RoBERTa are labeled `Positive` by `TextBlob` due to routine corporate sign-offs (`"Thanks,"`, `"Best regards"`, `"Good morning"`), whereas RoBERTa isolates substantive praise and catches informal negativity (`"comed sucks!"`, sarcasm, profanity) that bag-of-words polarity misses. Both `sentiment` (RoBERTa) and `textblob_polarity` / `textblob_sentiment` are saved in `outputs/labeled_messages.csv` for full auditability.

![Sentiment Label Distribution and Confidence](visualization/01_sentiment_distribution.png)

---

## 3. Task 2: Exploratory Data Analysis (EDA)

### 3.1 Dataset Structure & Anomalies
- **Completeness:** `2,191` rows × `4` raw columns (`Subject`, `body`, `date`, `from`), with `0` missing values and `0` exact full-row duplicates.
- **Balanced Panel Design:** Exactly `10` unique employees appear in all `24` months (`2010-01` to `2011-12`), with `91` or `92` total messages per month and `1` to `27` messages per employee-month (median `9.0`, mean `9.13`).
- **Repeated Templates:** Only `1,566` unique `(Subject, body)` combinations exist (`625` repeated instances across `1,074` rows), indicating corpus construction by sampling Enron messages across dates and senders. Weekend messages represent `30.5%` (`669/2191`), near the uniform calendar rate (`28.6%`).
- **Formatting Edge Cases:** `144` messages have `(No Subject)`/blank subjects, `30` have empty cleaned bodies, and `1` message is truncated at `999` characters.

### 3.2 Temporal & Employee-Level Trends
- Organizational monthly net sentiment remains strictly positive in every month, ranging from `+8` (`2010-02`) to `+22` (`2011-10`), with a gentle upward linear drift of **`+0.30` net points per month** across the 24-month horizon.
- Message volume per employee ranges from `172` (`rhonda.denton@enron.com`) to `284` (`lydia.delgado@enron.com`).
- Negative emails are substantially shorter (median `21` words) than Positive (`35` words) or Neutral (`27` words) emails.

![Monthly Message Volume and Net Sentiment Trend](visualization/02_eda_temporal_trends.png)

![Employee Volume, Sentiment Mix, and Word Count Distribution](visualization/03_eda_employee_patterns.png)

---

## 4. Task 3 & Task 4: Monthly Scoring and Employee Rankings

### 4.1 Monthly Scoring Rules (`src/analytics.py`)
Each message contributes `Positive = +1`, `Negative = -1`, `Neutral = 0`. Scores are summed within `(year_month, from)`, resetting to `0` at the start of every calendar month.

![Monthly Sentiment Score Heatmap](visualization/04_monthly_sentiment_heatmap.png)

### 4.2 Ranking Rules & Tie-Breaking
For each month:
- **Top 3 Positive:** Ranked by `monthly_score` descending, then `from` alphabetically ascending. All `72` monthly Top-3 Positive slots (`24 months × 3`) had strictly positive scores ($\ge +1$).
- **Top 3 Negative (Lowest):** Selected as the `3` employees with the lowest `monthly_score` in that month, ranked most-negative-first (`monthly_score` ascending) and tie-broken alphabetically by `from`. Notably, in **`10` of the `24` months** (`2010-01`, `2010-03`, `2010-04`, `2010-05`, `2010-11`, `2011-05`, `2011-07`, `2011-09`, `2011-10`, `2011-12`), **no employee had a score below `0`**, so the bottom-3 list captures the lowest non-negative performers (`0` or `+1`).

### 4.3 Cumulative 24-Month Leaderboard

| Rank | Employee | Cumulative Score | Mean Monthly Score | Total Msgs | Positive | Neutral | Negative | Positive Months | Negative Months |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `johnny.palmer@enron.com` | **+52** | 2.17 | 213 | 63 | 139 | 11 | 19 | 0 |
| 2 | `sally.beck@enron.com` | **+50** | 2.08 | 227 | 63 | 151 | 13 | 17 | 3 |
| 3 | `lydia.delgado@enron.com` | **+49** | 2.04 | 284 | 66 | 201 | 17 | 20 | 0 |
| 4 | `eric.bass@enron.com` | +43 | 1.79 | 210 | 51 | 151 | 8 | 19 | 1 |
| 5 | `bobette.riner@ipgdirect.com` | +37 | 1.54 | 217 | 56 | 142 | 19 | 16 | 3 |
| 6 | `patti.thompson@enron.com` | +35 | 1.46 | 225 | 49 | 162 | 14 | 14 | 2 |
| 7 | `kayne.coulter@enron.com` | +28 | 1.17 | 174 | 39 | 124 | 11 | 13 | 5 |
| 8 | `don.baughman@enron.com` | **+27** | 1.13 | 213 | 36 | 168 | 9 | 17 | 2 |
| 9 | `john.arnold@enron.com` | **+26** | 1.08 | 256 | 44 | 194 | 18 | 13 | 2 |
| 10 | `rhonda.denton@enron.com` | **+19** | 0.79 | 172 | 30 | 131 | 11 | 13 | 3 |

Full month-by-month rankings for all 24 months are stored in [`outputs/top_3_positive_monthly.csv`](outputs/top_3_positive_monthly.csv) and [`outputs/top_3_negative_monthly.csv`](outputs/top_3_negative_monthly.csv).

![Cumulative Rankings and Monthly Top-3 Appearances](visualization/05_employee_rankings.png)

---

## 5. Task 5: Flight Risk Identification

### 5.1 Algorithm & Robustness Checks (`src/analytics.py`)
An employee is flagged as a **Flight Risk** if they send $\ge 4$ `Negative` messages within any rolling `30`-day span (`(end_date - start_date).days < 30`, i.e., `[d, d+29]`), independent of calendar months and net score. We compute exact episodes via an $O(N \log N)$ two-pointer sliding window on each employee's sorted negative email dates and cross-verify sensitivity against:
1. A `31`-day inclusive span (`(end_date - start_date).days <= 30`) — identical peak counts for all 10 employees.
2. Calendar-month negative counts ($\ge 4$ within one `YYYY-MM`).

### 5.2 Results

| Employee | Flight Risk? | Peak 30-Day Neg | Peak Calendar-Month Neg | Total Neg | Trigger Window(s) |
|---|---|---:|---:|---:|---|
| `john.arnold@enron.com` | **True** | **4** | 4 (`2010-06`) | 18 | `2010-06-06` to `2010-06-21` (16d); `2010-06-14` to `2010-07-11` (28d) |
| `rhonda.denton@enron.com` | **True** | **4** | 3 (`None`) | 11 | `2010-12-24` to `2011-01-01` (**9 days**) |
| `bobette.riner@ipgdirect.com` | False | 3 | 3 | 19 | — *(highest cumulative neg count; dispersed)* |
| `lydia.delgado@enron.com` | False | 3 | 2 | 17 | — |
| `patti.thompson@enron.com` | False | 3 | 3 | 14 | — |
| `sally.beck@enron.com` | False | 2 | 2 | 13 | — |
| `johnny.palmer@enron.com` | False | 2 | 2 | 11 | — |
| `kayne.coulter@enron.com` | False | 2 | 2 | 11 | — |
| `don.baughman@enron.com` | False | 2 | 2 | 9 | — |
| `eric.bass@enron.com` | False | 2 | 1 | 8 | — |

**Key Takeaway:** `rhonda.denton@enron.com` concentrated 4 negative messages across `2010-12-24`–`2011-01-01`. Because that 9-day burst straddled two calendar years, only a true rolling-window detector flags her.

![Flight Risk Peak Counts and Rolling 30-Day Trajectory](visualization/06_flight_risk_timeline.png)

---

## 6. Task 6: Predictive Linear Regression Modeling

### 6.1 Feature Engineering & Multicollinearity Diagnosis (`src/modeling.py`)
All predictors are aggregated at the employee-month level (`n = 240`) with **zero target leakage** (no label counts or sentiment probabilities enter $X$).

Evaluating an initial 15-feature candidate set revealed severe multicollinearity between character-length and word-count proxies (`total_body_char_len` vs. `total_body_word_count`, inflating standard errors to `1.87` and reducing test Adjusted $R^2$ to `-0.0362`). Pruning redundant length proxies yielded a clean, well-conditioned **9-feature OLS Linear Regression** (`message_count`, `avg_body_word_count`, `avg_subject_char_len`, `no_subject_rate`, `reply_fwd_rate`, `avg_exclamation_count`, `avg_question_count`, `weekend_rate`, `time_index`).

### 6.2 Model Validation Metrics

| Model / Split | $R^2$ | Adjusted $R^2$ | RMSE | MAE |
|---|---:|---:|---:|---:|
| **Parsimonious OLS (Train, n=192)** | 0.2785 | 0.2428 | 1.3924 | 1.0460 |
| **Parsimonious OLS (Test 20%, n=48)** | **0.3266** | **0.1671** | **1.7161** | **1.2671** |
| **5-Fold Cross-Validation (n=240)** | 0.2224 ± 0.0943 | — | 1.5089 | — |
| **RidgeCV (`alpha=137.38`, Test)** | 0.2933 | -0.0380 | 1.7580 | 1.2909 |
| **Temporal Split (Train 2010 $\rightarrow$ Test 2011)** | 0.2745 | 0.2152 | 1.5609 | 1.1820 |
| **Employee Fixed Effects OLS (Test)** | 0.3183 | -0.3931 | 1.7267 | 1.3000 |
| **Full 15-Feature Collinear OLS (Test)** | 0.2945 | -0.0362 | 1.7565 | 1.2883 |

### 6.3 Coefficient Interpretation

| Feature | Std. $\beta$ | Std. Err | $t$-stat | $p$-value | Unscaled Coef |
|---|---:|---:|---:|---:|---:|
| `(Intercept)` | +1.5250 | 0.0950 | 16.0500 | 0.0000 | — |
| **`message_count`** | **+0.9237** | **0.0978** | **9.4471** | **< 0.0001** | **+0.1354** |
| `avg_exclamation_count` | +0.1627 | 0.0971 | 1.6752 | 0.0952 | +1.0001 |
| `reply_fwd_rate` | +0.1599 | 0.1052 | 1.5195 | 0.1300 | +0.8747 |
| `time_index` | +0.1463 | 0.0973 | 1.5041 | 0.1339 | +0.0186 |
| `avg_question_count` | -0.1171 | 0.0985 | -1.1881 | 0.2360 | -0.0597 |
| `weekend_rate` | -0.1117 | 0.0968 | -1.1532 | 0.2500 | -0.2515 |
| `avg_body_word_count` | +0.0979 | 0.1027 | 0.9530 | 0.3416 | +0.0045 |
| `no_subject_rate` | -0.0303 | 0.0994 | -0.3044 | 0.7611 | -0.5686 |
| `avg_subject_char_len` | -0.0195 | 0.0992 | -0.1969 | 0.8441 | -0.0050 |

**Interpretation:**
- **`message_count` is the single statistically significant predictor ($p < 0.0001$).** Because `monthly_score` is an additive sum (`+1 / -1 / 0`) and organizational positivity (`22.7%`) is nearly `4×` negativity (`6.0%`), each additional email sent in a month adds `+0.135` expected points.
- Marginal positive associations from `avg_exclamation_count` ($p = 0.095$, enthusiasm/congratulations) and `time_index` ($p = 0.134$, slight upward morale trend) and slight negative association from `weekend_rate` ($p = 0.250$) are directionally sensible, while the remaining ~`67%` of variance stems from message-specific semantic content not captured by metadata counts alone.

![Linear Regression Performance, Residuals, and Coefficients](visualization/07_regression_performance.png)

---

## 7. Recommendations

1. **Targeted Retention Outreach:** Schedule structured 1:1 check-ins for **`john.arnold@enron.com`** and **`rhonda.denton@enron.com`**, and add **`bobette.riner@ipgdirect.com`** (highest cumulative negative volume at `19`) to a supportive monitoring watchlist.
2. **Adopt Rolling-Window Alerting in Production:** Never rely solely on calendar-month thresholds for flight-risk detection; cross-month bursts (as seen in `rhonda.denton@enron.com`) require continuous 30-day sliding windows.
3. **Normalize Engagement KPIs by Volume:** Complement raw additive monthly scores with `negative_rate` (`negative_count / message_count`) and `net_positivity_rate` (`monthly_score / message_count`) so quieter employees are evaluated fairly alongside high-volume senders.
