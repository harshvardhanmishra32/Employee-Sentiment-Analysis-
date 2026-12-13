"""Predictive linear regression modeling for monthly employee sentiment trends (Task 6)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# Parsimonious non-collinear feature set (avoids char-vs-word-count & active-days redundancy)
FEATURE_COLUMNS: List[str] = [
    "message_count",
    "avg_body_word_count",
    "avg_subject_char_len",
    "no_subject_rate",
    "reply_fwd_rate",
    "avg_exclamation_count",
    "avg_question_count",
    "weekend_rate",
    "time_index",
]

FULL_FEATURE_COLUMNS: List[str] = [
    "message_count",
    "active_days",
    "avg_body_char_len",
    "total_body_char_len",
    "avg_body_word_count",
    "total_body_word_count",
    "avg_subject_char_len",
    "no_subject_rate",
    "reply_fwd_rate",
    "avg_exclamation_count",
    "avg_question_count",
    "avg_uppercase_ratio",
    "weekend_rate",
    "truncated_999_rate",
    "time_index",
]


def build_monthly_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate non-leaking independent variables at the employee-month level."""
    work = df.copy()
    if "date_dt" not in work.columns:
        work["date_dt"] = pd.to_datetime(work["date"])
    work["date_only"] = work["date_dt"].dt.date

    agg = (
        work.groupby(["year_month", "from"], as_index=False)
        .agg(
            monthly_score=("sentiment_score", "sum"),
            message_count=("sentiment_score", "count"),
            active_days=("date_only", "nunique"),
            avg_body_char_len=("clean_body_char_len", "mean"),
            total_body_char_len=("clean_body_char_len", "sum"),
            avg_body_word_count=("clean_body_word_count", "mean"),
            total_body_word_count=("clean_body_word_count", "sum"),
            avg_subject_char_len=("subject_char_len", "mean"),
            no_subject_rate=("is_no_subject", "mean"),
            reply_fwd_rate=("is_reply_or_fwd", "mean"),
            avg_exclamation_count=("exclamation_count", "mean"),
            avg_question_count=("question_count", "mean"),
            avg_uppercase_ratio=("uppercase_ratio", "mean"),
            weekend_rate=("is_weekend", "mean"),
            truncated_999_rate=("is_truncated_999", "mean"),
            year=("year", "first"),
            month=("month", "first"),
        )
        .sort_values(["year_month", "from"])
        .reset_index(drop=True)
    )
    agg["time_index"] = (agg["year"] - 2010) * 12 + (agg["month"] - 1)
    return agg


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_features: int) -> Dict[str, float]:
    n = len(y_true)
    r2 = float(r2_score(y_true, y_pred))
    adj_r2 = (
        1.0 - (1.0 - r2) * (n - 1) / (n - n_features - 1)
        if n > n_features + 1
        else float("nan")
    )
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {
        "r2": round(r2, 4),
        "adj_r2": round(adj_r2, 4),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
    }


def _ols_inference(X_scaled: np.ndarray, y: np.ndarray, feature_names: List[str]) -> pd.DataFrame:
    """Compute standardized OLS coefficients, standard errors, t-statistics, and p-values."""
    n, p = X_scaled.shape
    X_design = np.column_stack([np.ones(n), X_scaled])
    beta, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
    y_hat = X_design @ beta
    residuals = y - y_hat
    dof = max(n - p - 1, 1)
    sigma2 = float(np.sum(residuals**2) / dof)
    cov_beta = sigma2 * np.linalg.pinv(X_design.T @ X_design)
    se = np.sqrt(np.maximum(np.diag(cov_beta), 1e-12))
    t_stats = beta / se
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), df=dof))

    rows = []
    for name, b, s, t, pv in zip(["(Intercept)"] + feature_names, beta, se, t_stats, p_vals):
        rows.append(
            {
                "feature": name,
                "std_coef": round(float(b), 4),
                "std_err": round(float(s), 4),
                "t_stat": round(float(t), 4),
                "p_value": round(float(pv), 4),
                "significant_05": bool(pv < 0.05) if name != "(Intercept)" else False,
            }
        )
    coef_df = pd.DataFrame(rows)
    intercept_row = coef_df.iloc[[0]]
    pred_rows = (
        coef_df.iloc[1:]
        .assign(abs_coef=lambda d: d["std_coef"].abs())
        .sort_values("abs_coef", ascending=False)
        .drop(columns=["abs_coef"])
    )
    return pd.concat([intercept_row, pred_rows], ignore_index=True)


def run_regression_analysis(
    feature_df: pd.DataFrame,
    feature_cols: List[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, object]:
    """Train and evaluate Linear Regression (and Ridge/temporal/fixed-effect checks)."""
    cols = feature_cols or FEATURE_COLUMNS
    X = feature_df[cols].copy()
    y = feature_df["monthly_score"].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    lr_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    lr_pipe.fit(X_train, y_train)
    y_train_pred = lr_pipe.predict(X_train)
    y_test_pred = lr_pipe.predict(X_test)

    train_metrics = _regression_metrics(y_train, y_train_pred, len(cols))
    test_metrics = _regression_metrics(y_test, y_test_pred, len(cols))

    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_r2 = cross_val_score(lr_pipe, X, y, cv=cv, scoring="r2")
    cv_rmse = -cross_val_score(lr_pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error")

    ridge_pipe = Pipeline(
        [("scaler", StandardScaler()), ("model", RidgeCV(alphas=np.logspace(-2, 3, 30)))]
    )
    ridge_pipe.fit(X_train, y_train)
    ridge_test_pred = ridge_pipe.predict(X_test)
    ridge_test_metrics = _regression_metrics(y_test, ridge_test_pred, len(cols))
    ridge_alpha = float(ridge_pipe.named_steps["model"].alpha_)

    train_2010_mask = feature_df["year"] == 2010
    test_2011_mask = feature_df["year"] == 2011
    temp_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    temp_pipe.fit(X.loc[train_2010_mask], y[train_2010_mask])
    y_2011_pred = temp_pipe.predict(X.loc[test_2011_mask])
    temporal_metrics = _regression_metrics(y[test_2011_mask], y_2011_pred, len(cols))

    X_fe = pd.get_dummies(feature_df[cols + ["from"]], columns=["from"], drop_first=True, dtype=float)
    X_fe_tr, X_fe_te, y_fe_tr, y_fe_te = train_test_split(
        X_fe, y, test_size=test_size, random_state=random_state
    )
    fe_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    fe_pipe.fit(X_fe_tr, y_fe_tr)
    fe_test_metrics = _regression_metrics(y_fe_te, fe_pipe.predict(X_fe_te), X_fe.shape[1])

    # Full 15-feature collinear benchmark for comparison
    X_full_15 = feature_df[FULL_FEATURE_COLUMNS]
    X15_tr, X15_te, y15_tr, y15_te = train_test_split(
        X_full_15, y, test_size=test_size, random_state=random_state
    )
    full15_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    full15_pipe.fit(X15_tr, y15_tr)
    full15_test_metrics = _regression_metrics(y15_te, full15_pipe.predict(X15_te), len(FULL_FEATURE_COLUMNS))

    scaler_full = StandardScaler()
    X_full_scaled = scaler_full.fit_transform(X)
    coef_table = _ols_inference(X_full_scaled, y, cols)

    unscaled_lr = LinearRegression()
    unscaled_lr.fit(X_train, y_train)
    unscaled_coefs = pd.DataFrame(
        {
            "feature": cols,
            "unscaled_coef": np.round(unscaled_lr.coef_, 6),
        }
    )
    coef_table = coef_table.merge(unscaled_coefs, on="feature", how="left")

    predictions_df = feature_df.loc[X_test.index, ["year_month", "from", "monthly_score"]].copy()
    predictions_df["predicted_score_lr"] = np.round(y_test_pred, 4)
    predictions_df["predicted_score_ridge"] = np.round(ridge_test_pred, 4)
    predictions_df["residual_lr"] = predictions_df["monthly_score"] - predictions_df["predicted_score_lr"]

    return {
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "cv_r2_mean": round(float(cv_r2.mean()), 4),
        "cv_r2_std": round(float(cv_r2.std()), 4),
        "cv_rmse_mean": round(float(cv_rmse.mean()), 4),
        "ridge_test_metrics": ridge_test_metrics,
        "ridge_alpha": round(ridge_alpha, 4),
        "temporal_2010_to_2011_metrics": temporal_metrics,
        "fixed_effects_test_metrics": fe_test_metrics,
        "full_15_feature_test_metrics": full15_test_metrics,
        "coef_table": coef_table,
        "test_predictions": predictions_df.sort_values(["year_month", "from"]).reset_index(drop=True),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
