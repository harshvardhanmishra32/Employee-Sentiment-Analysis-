"""End-to-end reproducible pipeline for Employee Sentiment Analysis (Tasks 1-6)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd

from src.analytics import (
    compute_monthly_rankings,
    compute_monthly_scores,
    identify_flight_risks,
)
from src.modeling import build_monthly_feature_table, run_regression_analysis
from src.preprocessing import preprocess_messages
from src.sentiment import (
    compare_roberta_vs_textblob,
    compute_textblob_baseline,
    label_sentiment_roberta,
    validate_with_sklearn_probe,
)
from src.visualizations import generate_all_visualizations


def main() -> None:
    t_start = time.time()
    data_path = Path(os.getenv("DATA_PATH", "test.csv"))
    output_dir = Path(os.getenv("OUTPUT_DIR", "outputs"))
    viz_dir = Path(os.getenv("VISUALIZATION_DIR", "visualization"))
    model_name = os.getenv("SENTIMENT_MODEL_NAME", "cardiffnlp/twitter-roberta-base-sentiment-latest")
    seed = int(os.getenv("RANDOM_SEED", "42"))

    output_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Loading dataset from {data_path}...")
    raw_df = pd.read_csv(data_path)
    prep_df = preprocess_messages(raw_df)

    print(f"[2/6] Running PyTorch RoBERTa sentiment labeling ({model_name})...")
    t_lbl = time.time()
    labeled_df = label_sentiment_roberta(prep_df, model_name=model_name, seed=seed)
    labeled_df = compute_textblob_baseline(labeled_df)
    tb_cmp = compare_roberta_vs_textblob(labeled_df)
    print(f"      Labeled {len(labeled_df)} messages in {time.time() - t_lbl:.2f}s")
    print("      RoBERTa counts:", labeled_df["sentiment"].value_counts().to_dict())
    print(
        f"      TextBlob baseline counts: {tb_cmp['textblob_distribution']} "
        f"(agreement={tb_cmp['agreement']:.4f})"
    )

    print("      Running scikit-learn TF-IDF + LogisticRegression group-CV consistency probe...")
    probe_results = validate_with_sklearn_probe(labeled_df)
    print(
        f"      Group-CV Accuracy: {probe_results['cv_accuracy']:.4f}, "
        f"Macro-F1: {probe_results['cv_macro_f1']:.4f}"
    )

    augmented_cols = [
        "Subject",
        "body",
        "date",
        "from",
        "sentiment",
        "sentiment_score",
        "sentiment_confidence",
        "prob_negative",
        "prob_neutral",
        "prob_positive",
        "textblob_polarity",
        "textblob_subjectivity",
        "textblob_sentiment",
        "year_month",
        "clean_subject",
        "clean_body",
        "clean_body_char_len",
        "clean_body_word_count",
        "is_non_substantive",
    ]
    labeled_df[augmented_cols].to_csv(output_dir / "labeled_messages.csv", index=False)

    print("[3/6] Computing monthly employee sentiment scores (Task 3)...")
    monthly_scores = compute_monthly_scores(labeled_df)
    monthly_scores.to_csv(output_dir / "monthly_employee_scores.csv", index=False)

    print("[4/6] Computing monthly and overall employee rankings (Task 4)...")
    top_pos_df, top_neg_df, overall_rankings = compute_monthly_rankings(monthly_scores, top_k=3)
    top_pos_df.to_csv(output_dir / "top_3_positive_monthly.csv", index=False)
    top_neg_df.to_csv(output_dir / "top_3_negative_monthly.csv", index=False)
    overall_rankings.to_csv(output_dir / "overall_employee_rankings.csv", index=False)

    print("[5/6] Identifying rolling 30-day flight risks (Task 5)...")
    flight_summary, flight_episodes = identify_flight_risks(labeled_df, threshold=4, window_days=30)
    flight_summary.to_csv(output_dir / "flight_risk_summary.csv", index=False)
    flight_episodes.to_csv(output_dir / "flight_risk_episodes.csv", index=False)

    print("[6/6] Running predictive linear regression modeling (Task 6)...")
    feature_df = build_monthly_feature_table(labeled_df)
    feature_df.to_csv(output_dir / "monthly_features.csv", index=False)
    reg_results = run_regression_analysis(feature_df, random_state=seed)
    reg_results["coef_table"].to_csv(output_dir / "regression_coefficients.csv", index=False)
    reg_results["test_predictions"].to_csv(output_dir / "regression_test_predictions.csv", index=False)

    summary_payload = {
        "dataset_rows": int(len(labeled_df)),
        "unique_employees": int(labeled_df["from"].nunique()),
        "months_covered": int(labeled_df["year_month"].nunique()),
        "sentiment_distribution": labeled_df["sentiment"].value_counts().to_dict(),
        "textblob_baseline": {
            "distribution": tb_cmp["textblob_distribution"],
            "agreement_with_roberta": tb_cmp["agreement"],
        },
        "sklearn_probe": {
            "cv_accuracy": probe_results["cv_accuracy"],
            "cv_macro_f1": probe_results["cv_macro_f1"],
            "top_terms": probe_results["top_terms"],
        },
        "flight_risk_employees": flight_summary[flight_summary["is_flight_risk"]]["from"].tolist(),
        "regression": {
            "train_metrics": reg_results["train_metrics"],
            "test_metrics": reg_results["test_metrics"],
            "cv_r2_mean": reg_results["cv_r2_mean"],
            "cv_r2_std": reg_results["cv_r2_std"],
            "cv_rmse_mean": reg_results["cv_rmse_mean"],
            "ridge_test_metrics": reg_results["ridge_test_metrics"],
            "ridge_alpha": reg_results["ridge_alpha"],
            "temporal_2010_to_2011_metrics": reg_results["temporal_2010_to_2011_metrics"],
            "fixed_effects_test_metrics": reg_results["fixed_effects_test_metrics"],
            "full_15_feature_test_metrics": reg_results["full_15_feature_test_metrics"],
        },
    }
    (output_dir / "pipeline_summary.json").write_text(json.dumps(summary_payload, indent=2))

    print("      Generating visualizations in visualization/...")
    saved_figs = generate_all_visualizations(
        labeled_df=labeled_df,
        monthly_scores=monthly_scores,
        top_pos_df=top_pos_df,
        top_neg_df=top_neg_df,
        overall_rankings=overall_rankings,
        flight_summary=flight_summary,
        regression_results=reg_results,
        output_dir=viz_dir,
    )
    print(f"      Saved {len(saved_figs)} visualizations.")
    print(f"Pipeline completed in {time.time() - t_start:.2f}s.")


if __name__ == "__main__":
    main()
