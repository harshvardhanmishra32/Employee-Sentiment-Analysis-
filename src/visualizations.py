"""Publication-quality visualizations saved to the `visualization/` directory."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PALETTE = {
    "Positive": "#2A9D8F",
    "Neutral": "#6C757D",
    "Negative": "#E76F51",
}


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )


def _short_emp(email: str) -> str:
    return email.split("@")[0]


def generate_all_visualizations(
    labeled_df: pd.DataFrame,
    monthly_scores: pd.DataFrame,
    top_pos_df: pd.DataFrame,
    top_neg_df: pd.DataFrame,
    overall_rankings: pd.DataFrame,
    flight_summary: pd.DataFrame,
    regression_results: Dict[str, object],
    output_dir: str | Path = "visualization",
) -> List[Path]:
    """Generate and save all 7 analytical figures to `output_dir`."""
    _configure_style()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    # 1. Sentiment Distribution & Model Confidence
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    order = ["Positive", "Neutral", "Negative"]
    counts = labeled_df["sentiment"].value_counts().reindex(order, fill_value=0)
    total = len(labeled_df)
    bars = axes[0].bar(
        counts.index,
        counts.values,
        color=[PALETTE[c] for c in counts.index],
        edgecolor="#222222",
        linewidth=0.6,
    )
    for bar, val in zip(bars, counts.values):
        pct = 100.0 * val / total
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + total * 0.015,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].set_title("Task 1: Overall Sentiment Label Distribution (N = 2,191)")
    axes[0].set_ylabel("Message Count")
    axes[0].set_ylim(0, counts.max() * 1.2)

    sns.boxplot(
        data=labeled_df,
        x="sentiment",
        y="sentiment_confidence",
        order=order,
        palette=PALETTE,
        hue="sentiment",
        legend=False,
        ax=axes[1],
        width=0.5,
    )
    axes[1].set_title("PyTorch RoBERTa Prediction Confidence by Class")
    axes[1].set_xlabel("Predicted Sentiment")
    axes[1].set_ylabel("Softmax Probability (Confidence)")
    axes[1].set_ylim(0.3, 1.04)

    fig.tight_layout()
    p1 = out_path / "01_sentiment_distribution.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. EDA Temporal Trends (2010-2011)
    monthly_counts = (
        labeled_df.groupby(["year_month", "sentiment"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["Positive", "Neutral", "Negative"], fill_value=0)
    )
    monthly_agg = (
        labeled_df.groupby("year_month", as_index=False)
        .agg(
            mean_score=("sentiment_score", "mean"),
            net_score=("sentiment_score", "sum"),
            neg_rate=("sentiment", lambda s: (s == "Negative").mean() * 100.0),
        )
        .sort_values("year_month")
    )

    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
    x = np.arange(len(monthly_counts))
    bottom = np.zeros(len(monthly_counts))
    for cls in ["Positive", "Neutral", "Negative"]:
        vals = monthly_counts[cls].to_numpy()
        axes[0].bar(x, vals, bottom=bottom, label=cls, color=PALETTE[cls], width=0.75)
        bottom += vals
    axes[0].set_title("Task 2 EDA: Monthly Message Volume by Sentiment (2010–2011)")
    axes[0].set_ylabel("Messages per Month")
    axes[0].set_ylim(0, bottom.max() * 1.18)
    axes[0].legend(loc="upper right", ncol=3, frameon=True)

    axes[1].plot(
        x,
        monthly_agg["net_score"],
        marker="o",
        color="#264653",
        linewidth=2,
        label="Monthly Net Sentiment Score",
    )
    axes[1].axhline(0, color="#999999", linestyle="--", linewidth=1)
    z = np.polyfit(x, monthly_agg["net_score"], 1)
    axes[1].plot(
        x,
        np.polyval(z, x),
        linestyle=":",
        color="#E76F51",
        linewidth=1.8,
        label=f"Linear Trend (slope = {z[0]:+.2f}/mo)",
    )
    axes[1].set_title("Monthly Aggregate Net Sentiment Score Across Organization")
    axes[1].set_ylabel("Net Sentiment Score")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(monthly_counts.index, rotation=45, ha="right")
    axes[1].legend(loc="upper right", frameon=True)

    fig.tight_layout()
    p2 = out_path / "02_eda_temporal_trends.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. EDA Employee Patterns & Word Count by Sentiment
    emp_counts = (
        labeled_df.groupby(["from", "sentiment"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["Positive", "Neutral", "Negative"], fill_value=0)
    )
    emp_counts["total"] = emp_counts.sum(axis=1)
    emp_counts = emp_counts.sort_values("total", ascending=True)
    emp_labels = [_short_emp(e) for e in emp_counts.index]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    y_pos = np.arange(len(emp_counts))
    left_cum = np.zeros(len(emp_counts))
    for cls in ["Positive", "Neutral", "Negative"]:
        vals = emp_counts[cls].to_numpy()
        axes[0].barh(y_pos, vals, left=left_cum, label=cls, color=PALETTE[cls], height=0.68)
        left_cum += vals
    for idx, total_val in enumerate(emp_counts["total"]):
        axes[0].text(total_val + 3, idx, f"{total_val}", va="center", fontsize=8.5)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(emp_labels)
    axes[0].set_xlim(0, emp_counts["total"].max() * 1.12)
    axes[0].set_title("Task 2 EDA: Message Volume & Sentiment Mix by Employee")
    axes[0].set_xlabel("Total Messages (2010–2011)")
    axes[0].legend(loc="lower right", frameon=True)

    sns.boxplot(
        data=labeled_df,
        x="sentiment",
        y="clean_body_word_count",
        order=order,
        palette=PALETTE,
        hue="sentiment",
        legend=False,
        ax=axes[1],
        showfliers=False,
    )
    axes[1].set_title("Cleaned Body Word Count by Sentiment (Outliers Hidden)")
    axes[1].set_xlabel("Sentiment")
    axes[1].set_ylabel("Word Count (Cleaned Body)")

    fig.tight_layout()
    p3 = out_path / "03_eda_employee_patterns.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. Monthly Sentiment Score Heatmap (Task 3)
    pivot = monthly_scores.pivot(index="from", columns="year_month", values="monthly_score").fillna(0)
    pivot.index = [_short_emp(i) for i in pivot.index]
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(15, 5.8))
    vmax = max(abs(float(pivot.min().min())), abs(float(pivot.max().max())), 1.0)
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".0f",
        cmap="RdYlGn",
        center=0,
        vmin=-vmax,
        vmax=vmax,
        linewidths=0.4,
        linecolor="#EAEAEA",
        cbar_kws={"label": "Monthly Sentiment Score"},
        ax=ax,
    )
    ax.set_title("Task 3: Monthly Employee Sentiment Scores (Reset Monthly, 2010–2011)")
    ax.set_xlabel("Calendar Month")
    ax.set_ylabel("Employee")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    fig.tight_layout()
    p4 = out_path / "04_monthly_sentiment_heatmap.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    # 5. Employee Rankings Summary (Task 4)
    ov = overall_rankings.sort_values("cumulative_score", ascending=True).copy()
    ov["short_name"] = ov["from"].map(_short_emp)
    top3_pos_set = set(overall_rankings.head(3)["from"])
    top3_neg_set = set(overall_rankings.tail(3)["from"])

    bar_colors = []
    for emp in ov["from"]:
        if emp in top3_pos_set:
            bar_colors.append(PALETTE["Positive"])
        elif emp in top3_neg_set:
            bar_colors.append(PALETTE["Negative"])
        else:
            bar_colors.append("#8D99AE")

    pos_appear = top_pos_df["from"].value_counts()
    neg_appear = top_neg_df["from"].value_counts()
    freq_df = pd.DataFrame(
        {
            "short_name": ov["short_name"].values,
            "Top 3 Positive Months": [pos_appear.get(e, 0) for e in ov["from"]],
            "Top 3 Negative Months": [neg_appear.get(e, 0) for e in ov["from"]],
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    bars5 = axes[0].barh(ov["short_name"], ov["cumulative_score"], color=bar_colors, height=0.65)
    axes[0].axvline(0, color="#333333", linewidth=0.9)
    for b, val in zip(bars5, ov["cumulative_score"]):
        offset = 1.2 if val >= 0 else -1.2
        ha = "left" if val >= 0 else "right"
        axes[0].text(val + offset, b.get_y() + b.get_height() / 2, f"{val:+d}", va="center", ha=ha, fontsize=8.5)
    axes[0].set_title("Task 4: Cumulative 24-Month Score (Top 3 Pos vs Bottom 3 Highlighted)")
    axes[0].set_xlabel("Cumulative Sentiment Score")
    pad = max(abs(ov["cumulative_score"].min()), abs(ov["cumulative_score"].max())) * 0.16 + 3
    axes[0].set_xlim(min(0, ov["cumulative_score"].min()) - pad, ov["cumulative_score"].max() + pad)

    y5 = np.arange(len(freq_df))
    axes[1].barh(y5 + 0.18, freq_df["Top 3 Positive Months"], height=0.35, color=PALETTE["Positive"], label="Top 3 Positive Months")
    axes[1].barh(y5 - 0.18, freq_df["Top 3 Negative Months"], height=0.35, color=PALETTE["Negative"], label="Top 3 Negative Months")
    axes[1].set_yticks(y5)
    axes[1].set_yticklabels(freq_df["short_name"])
    axes[1].set_title("Monthly Top-3 Leaderboard Appearances (Out of 24 Months)")
    axes[1].set_xlabel("Months Ranked in Top 3")
    axes[1].legend(loc="lower right", frameon=True)

    fig.tight_layout()
    p5 = out_path / "05_employee_rankings.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    # 6. Flight Risk Identification & Rolling 30-Day Timeline (Task 5)
    fs = flight_summary.sort_values(["max_neg_in_30d", "total_negative_emails"], ascending=True).copy()
    fs["short_name"] = fs["from"].map(_short_emp)

    neg_only = labeled_df[labeled_df["sentiment"] == "Negative"].copy()
    all_days = pd.date_range(labeled_df["date_dt"].min(), labeled_df["date_dt"].max(), freq="D")

    fig, axes = plt.subplots(2, 1, figsize=(13, 8.2))
    fr_colors = [PALETTE["Negative"] if flag else "#8D99AE" for flag in fs["is_flight_risk"]]
    bars6 = axes[0].barh(fs["short_name"], fs["max_neg_in_30d"], color=fr_colors, height=0.65)
    axes[0].axvline(4, color="#B00020", linestyle="--", linewidth=1.8, label="Flight Risk Threshold (≥ 4 in 30 days)")
    for b, val, tot in zip(bars6, fs["max_neg_in_30d"], fs["total_negative_emails"]):
        axes[0].text(val + 0.12, b.get_y() + b.get_height() / 2, f"peak={val} (total neg={tot})", va="center", fontsize=8.5)
    axes[0].set_xlim(0, max(fs["max_neg_in_30d"].max() + 2.2, 6))
    axes[0].set_title("Task 5: Peak Rolling 30-Day Negative Email Count per Employee")
    axes[0].set_xlabel("Maximum Negative Emails in Any Rolling 30-Day Span")
    axes[0].legend(loc="lower right", frameon=True)

    flagged_emps = flight_summary[flight_summary["is_flight_risk"]]["from"].tolist()
    plot_emps = flagged_emps if flagged_emps else flight_summary.head(3)["from"].tolist()
    cmap_lines = plt.get_cmap("tab10")
    for idx, emp in enumerate(plot_emps):
        emp_daily = (
            neg_only[neg_only["from"] == emp]
            .groupby("date_dt")
            .size()
            .reindex(all_days, fill_value=0)
        )
        rolling_30 = emp_daily.rolling("30D").sum()
        axes[1].plot(all_days, rolling_30, label=_short_emp(emp), linewidth=1.6, color=cmap_lines(idx % 10))
    axes[1].axhline(4, color="#B00020", linestyle="--", linewidth=1.5, label="Threshold = 4")
    axes[1].set_ylim(-0.1, 4.75)
    axes[1].set_title("Rolling 30-Day Negative Email Trajectory (Flagged Flight Risk Employees)")
    axes[1].set_ylabel("Negative Emails in Trailing 30 Days")
    axes[1].set_xlabel("Date")
    axes[1].legend(loc="upper right", ncol=2, frameon=True, fontsize=8.5)

    fig.tight_layout()
    p6 = out_path / "06_flight_risk_timeline.png"
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    saved.append(p6)

    # 7. Predictive Linear Regression Diagnostics (Task 6)
    test_preds: pd.DataFrame = regression_results["test_predictions"]  # type: ignore[assignment]
    coef_table: pd.DataFrame = regression_results["coef_table"]  # type: ignore[assignment]
    tm: Dict[str, float] = regression_results["test_metrics"]  # type: ignore[assignment]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9))
    y_true = test_preds["monthly_score"].to_numpy()
    y_pred = test_preds["predicted_score_lr"].to_numpy()
    resid = test_preds["residual_lr"].to_numpy()

    axes[0].scatter(y_true, y_pred, color="#264653", alpha=0.82, edgecolors="white", s=55)
    lims = [min(y_true.min(), y_pred.min()) - 1, max(y_true.max(), y_pred.max()) + 1]
    axes[0].plot(lims, lims, "r--", linewidth=1.4, label="Ideal (y = ŷ)")
    axes[0].set_xlim(lims)
    axes[0].set_ylim(lims)
    axes[0].set_title(
        f"Task 6: Actual vs Predicted (Test Set)\nR²={tm['r2']:.3f} | RMSE={tm['rmse']:.3f} | MAE={tm['mae']:.3f}"
    )
    axes[0].set_xlabel("Actual Monthly Score")
    axes[0].set_ylabel("Predicted Monthly Score")
    axes[0].legend(loc="upper left", frameon=True)

    axes[1].scatter(y_pred, resid, color="#2A9D8F", alpha=0.82, edgecolors="white", s=55)
    axes[1].axhline(0, color="#B00020", linestyle="--", linewidth=1.4)
    axes[1].set_title("Test Set Residuals vs Fitted Values")
    axes[1].set_xlabel("Predicted Monthly Score")
    axes[1].set_ylabel("Residual (Actual − Predicted)")

    pred_coefs = coef_table[coef_table["feature"] != "(Intercept)"].copy()
    pred_coefs = pred_coefs.iloc[::-1]
    c_colors = [
        "#E76F51" if sig and val < 0 else ("#2A9D8F" if sig and val >= 0 else "#ADB5BD")
        for sig, val in zip(pred_coefs["significant_05"], pred_coefs["std_coef"])
    ]
    axes[2].barh(pred_coefs["feature"], pred_coefs["std_coef"], color=c_colors, height=0.68)
    axes[2].axvline(0, color="#333333", linewidth=0.9)
    axes[2].set_title("Standardized Linear Coefficients\n(Teal/Coral: p < 0.05; Grey: p ≥ 0.05)")
    axes[2].set_xlabel("Standardized Beta Coefficient")

    fig.tight_layout()
    p7 = out_path / "07_regression_performance.png"
    fig.savefig(p7, bbox_inches="tight")
    plt.close(fig)
    saved.append(p7)

    return saved
