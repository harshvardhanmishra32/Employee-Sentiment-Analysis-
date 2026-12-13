"""Monthly scoring, employee ranking, and rolling 30-day flight-risk analytics."""

from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd


SENTIMENT_TO_SCORE: Dict[str, int] = {
    "Positive": 1,
    "Negative": -1,
    "Neutral": 0,
}


def compute_monthly_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sentiment scores per employee per calendar month (Task 3).

    Scoring: Positive = +1, Negative = -1, Neutral = 0.
    Scores reset at the beginning of each calendar month (`year_month`).
    """
    scored = df.copy()
    if "sentiment_score" not in scored.columns:
        scored["sentiment_score"] = scored["sentiment"].map(SENTIMENT_TO_SCORE).astype(int)

    scored["is_pos"] = (scored["sentiment"] == "Positive").astype(int)
    scored["is_neg"] = (scored["sentiment"] == "Negative").astype(int)
    scored["is_neu"] = (scored["sentiment"] == "Neutral").astype(int)

    monthly = (
        scored.groupby(["year_month", "from"], as_index=False)
        .agg(
            monthly_score=("sentiment_score", "sum"),
            message_count=("sentiment_score", "count"),
            positive_count=("is_pos", "sum"),
            negative_count=("is_neg", "sum"),
            neutral_count=("is_neu", "sum"),
        )
        .sort_values(["year_month", "monthly_score", "from"], ascending=[True, False, True])
        .reset_index(drop=True)
    )
    monthly["positive_rate"] = monthly["positive_count"] / monthly["message_count"]
    monthly["negative_rate"] = monthly["negative_count"] / monthly["message_count"]
    return monthly


def compute_monthly_rankings(
    monthly_scores: pd.DataFrame, top_k: int = 3
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute monthly Top-K Positive and Top-K Negative employees (Task 4).

    Positive ranking: highest `monthly_score` descending, tie-broken alphabetically by `from`.
    Negative ranking: lowest (most negative) `monthly_score` ascending (most severe first),
    tie-broken alphabetically by `from`.
    Also returns cumulative 24-month rankings across all employees.
    """
    pos_rows: List[pd.DataFrame] = []
    neg_rows: List[pd.DataFrame] = []

    for _, grp in monthly_scores.groupby("year_month", sort=True):
        top_pos = (
            grp.sort_values(["monthly_score", "from"], ascending=[False, True])
            .head(top_k)
            .copy()
        )
        top_pos["rank"] = range(1, len(top_pos) + 1)
        top_pos["category"] = "Top Positive"
        pos_rows.append(top_pos)

        top_neg = (
            grp.sort_values(["monthly_score", "from"], ascending=[True, True])
            .head(top_k)
            .copy()
        )
        top_neg["rank"] = range(1, len(top_neg) + 1)
        top_neg["category"] = "Top Negative"
        neg_rows.append(top_neg)

    top_positive_df = pd.concat(pos_rows, ignore_index=True)
    top_negative_df = pd.concat(neg_rows, ignore_index=True)

    overall = (
        monthly_scores.groupby("from", as_index=False)
        .agg(
            cumulative_score=("monthly_score", "sum"),
            mean_monthly_score=("monthly_score", "mean"),
            total_messages=("message_count", "sum"),
            positive_count=("positive_count", "sum"),
            negative_count=("negative_count", "sum"),
            neutral_count=("neutral_count", "sum"),
            positive_months=("monthly_score", lambda s: int((s > 0).sum())),
            negative_months=("monthly_score", lambda s: int((s < 0).sum())),
        )
        .sort_values(["cumulative_score", "from"], ascending=[False, True])
        .reset_index(drop=True)
    )
    overall["overall_rank_positive"] = range(1, len(overall) + 1)
    return top_positive_df, top_negative_df, overall


def identify_flight_risks(
    df: pd.DataFrame, threshold: int = 4, window_days: int = 30
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Flag employees with >= `threshold` negative emails within a rolling `window_days` span (Task 5).

    Uses a two-pointer sliding window over sorted dates of Negative emails per employee,
    independent of calendar month boundaries (`(end_date - start_date).days < window_days`,
    i.e., inclusive 30-day span [d, d + 29 days]).
    """
    work = df.copy()
    if "date_dt" not in work.columns:
        work["date_dt"] = pd.to_datetime(work["date"])

    all_employees = sorted(work["from"].unique())
    neg_df = work[work["sentiment"] == "Negative"].sort_values(["from", "date_dt"]).copy()

    summary_records = []
    episode_records = []

    for emp in all_employees:
        emp_neg = neg_df[neg_df["from"] == emp]
        dates = emp_neg["date_dt"].tolist()
        n = len(dates)

        max_30d = 0
        max_31d_diff = 0
        first_trigger_date = pd.NaT
        peak_start = pd.NaT
        peak_end = pd.NaT
        trigger_episodes = 0

        left = 0
        for right in range(n):
            while (dates[right] - dates[left]).days >= window_days:
                left += 1
            count = right - left + 1
            if count > max_30d:
                max_30d = count
                peak_start = dates[left]
                peak_end = dates[right]
            if count >= threshold:
                trigger_episodes += 1
                if pd.isna(first_trigger_date):
                    first_trigger_date = dates[right]
                episode_records.append(
                    {
                        "from": emp,
                        "window_start": dates[left].strftime("%Y-%m-%d"),
                        "window_end": dates[right].strftime("%Y-%m-%d"),
                        "span_days": int((dates[right] - dates[left]).days) + 1,
                        "negative_count_in_window": count,
                    }
                )

        left2 = 0
        for right2 in range(n):
            while (dates[right2] - dates[left2]).days > window_days:
                left2 += 1
            max_31d_diff = max(max_31d_diff, right2 - left2 + 1)

        if n > 0:
            monthly_neg = emp_neg.groupby(emp_neg["date_dt"].dt.to_period("M")).size()
            flagged_months = [str(m) for m, c in monthly_neg.items() if c >= threshold]
            max_cal_month_neg = int(monthly_neg.max())
        else:
            flagged_months = []
            max_cal_month_neg = 0

        summary_records.append(
            {
                "from": emp,
                "is_flight_risk": max_30d >= threshold,
                "max_neg_in_30d": max_30d,
                "max_neg_in_31d_diff": max_31d_diff,
                "max_neg_in_calendar_month": max_cal_month_neg,
                "calendar_months_4plus_neg": ", ".join(flagged_months) if flagged_months else "None",
                "total_negative_emails": n,
                "trigger_episodes_count": trigger_episodes,
                "first_trigger_date": (
                    first_trigger_date.strftime("%Y-%m-%d")
                    if pd.notna(first_trigger_date)
                    else None
                ),
                "peak_window_start": (
                    peak_start.strftime("%Y-%m-%d") if pd.notna(peak_start) else None
                ),
                "peak_window_end": (
                    peak_end.strftime("%Y-%m-%d") if pd.notna(peak_end) else None
                ),
            }
        )

    summary_df = (
        pd.DataFrame(summary_records)
        .sort_values(
            ["is_flight_risk", "max_neg_in_30d", "total_negative_emails", "from"],
            ascending=[False, False, False, True],
        )
        .reset_index(drop=True)
    )
    episodes_df = pd.DataFrame(episode_records)
    return summary_df, episodes_df
