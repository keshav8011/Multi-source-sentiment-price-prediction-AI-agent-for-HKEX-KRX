from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb

FEATURE_COLS = [
    "ret_1d", "ret_2d", "ret_3d", "ret_5d", "ret_10d",
    "vol_5d", "vol_10d",
    "sma5_ratio", "sma20_ratio", "rsi_14",
    "intraday_range", "body_ret", "rel_volume",
    "social_mentions", "social_sources", "social_sent", "social_sent_raw",
    "engagement_sum", "followers_mean", "mention_zscore",
    "news_count", "news_sent", "combined_sent", "source_divergence",
    "is_hkex",
]


def _make_model() -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=5.0,
        objective="reg:squarederror",
        missing=np.nan,
        random_state=42,
        n_jobs=-1,
    )


def _eval_metrics(y_true_ret: np.ndarray, y_pred_ret: np.ndarray, close: np.ndarray) -> dict[str, float]:
    actual_close = close * (1.0 + y_true_ret)
    pred_close = close * (1.0 + y_pred_ret)
    mae = float(mean_absolute_error(actual_close, pred_close))
    rmse = float(root_mean_squared_error(actual_close, pred_close))
    mape = float(np.mean(np.abs((actual_close - pred_close) / np.where(actual_close == 0, np.nan, actual_close))) * 100.0)
    ret_mae_bps = float(mean_absolute_error(y_true_ret, y_pred_ret) * 10000.0)
    # For flat predictions (naive persistence = 0 return), compare directional accuracy against an always-up baseline
    if np.all(y_pred_ret == 0):
        dir_acc = float(np.mean(y_true_ret > 0) * 100.0)
    else:
        nz = y_true_ret != 0
        dir_acc = float(np.mean(np.sign(y_pred_ret[nz]) == np.sign(y_true_ret[nz])) * 100.0) if np.any(nz) else 0.0
    return {
        "price_mae": mae,
        "price_rmse": rmse,
        "price_mape_pct": mape,
        "ret_mae_bps": ret_mae_bps,
        "directional_acc_pct": dir_acc,
    }


def train_and_predict(
    features_df: pd.DataFrame,
    out_dir: str = "outputs",
    n_splits: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = features_df.copy().sort_values(["date", "ticker"]).reset_index(drop=True)
    # Require enough warm-up history for price features
    labeled = df.dropna(subset=["target_ret_next", "ret_10d", "sma20_ratio", "rsi_14"]).copy()
    dates = np.sort(labeled["date"].unique())
    if len(dates) < n_splits + 5:
        raise ValueError(f"Need more trading dates for {n_splits}-fold walk-forward validation (got {len(dates)}).")

    tscv = TimeSeriesSplit(n_splits=n_splits)
    oos_parts: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, Any]] = []

    for fold, (tr_idx, te_idx) in enumerate(tscv.split(dates), start=1):
        tr_dates = set(dates[tr_idx])
        te_dates = set(dates[te_idx])
        tr = labeled[labeled["date"].isin(tr_dates)]
        te = labeled[labeled["date"].isin(te_dates)].copy()

        model = _make_model()
        model.fit(tr[FEATURE_COLS], tr["target_ret_next"])
        te["pred_ret_next"] = model.predict(te[FEATURE_COLS])
        te["pred_close_next"] = te["close"] * (1.0 + te["pred_ret_next"])
        te["fold"] = fold

        m = _eval_metrics(te["target_ret_next"].to_numpy(), te["pred_ret_next"].to_numpy(), te["close"].to_numpy())
        m["fold"] = fold
        m["test_start"] = str(min(te_dates))
        m["test_end"] = str(max(te_dates))
        m["n_rows"] = int(len(te))
        fold_metrics.append(m)
        oos_parts.append(te[["date", "ticker", "exchange", "close", "target_ret_next", "target_close_next", "pred_ret_next", "pred_close_next", "fold"]])

    oos_df = pd.concat(oos_parts, ignore_index=True)
    overall = _eval_metrics(
        oos_df["target_ret_next"].to_numpy(),
        oos_df["pred_ret_next"].to_numpy(),
        oos_df["close"].to_numpy(),
    )
    baseline = _eval_metrics(
        oos_df["target_ret_next"].to_numpy(),
        np.zeros(len(oos_df)),
        oos_df["close"].to_numpy(),
    )

    # Fit final model on all labeled history and forecast n+1 on the latest bar per ticker
    final_model = _make_model()
    final_model.fit(labeled[FEATURE_COLS], labeled["target_ret_next"])
    final_model.save_model(str(out / "model.json"))

    latest = df.sort_values("date").groupby("ticker", as_index=False).last().copy()
    latest["pred_ret_next"] = final_model.predict(latest[FEATURE_COLS])
    latest["pred_close_next"] = latest["close"] * (1.0 + latest["pred_ret_next"])

    importance = (
        pd.Series(final_model.feature_importances_, index=FEATURE_COLS)
        .sort_values(ascending=False)
        .head(10)
        .round(4)
        .to_dict()
    )

    summary: dict[str, Any] = {
        "n_labeled_rows": int(len(labeled)),
        "n_unique_dates": int(len(dates)),
        "n_oos_rows": int(len(oos_df)),
        "sentiment_coverage_pct": float(labeled["combined_sent"].notna().mean() * 100.0),
        "oos_xgboost": overall,
        "oos_naive_baseline": baseline,
        "folds": fold_metrics,
        "top_features": importance,
    }

    oos_df.to_csv(out / "oos_predictions.csv", index=False)
    latest[["ticker", "exchange", "date", "close", "pred_ret_next", "pred_close_next"]].to_csv(
        out / "latest_predictions.csv", index=False
    )
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return oos_df, latest, summary


def predict_with_saved_model(
    features_df: pd.DataFrame,
    model_path: str = "outputs/model.json",
) -> pd.DataFrame:
    model = xgb.XGBRegressor()
    model.load_model(model_path)
    latest = features_df.sort_values("date").groupby("ticker", as_index=False).last().copy()
    latest["pred_ret_next"] = model.predict(latest[FEATURE_COLS])
    latest["pred_close_next"] = latest["close"] * (1.0 + latest["pred_ret_next"])
    return latest
