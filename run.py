from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from features import build_feature_table, build_ticker_snapshot
from ingest import ingest_all
from report import generate_report
from Trained_model import train_and_predict


def _load_cached(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = Path(data_dir)
    social = pd.read_csv(d / "social_posts.csv") if (d / "social_posts.csv").exists() else pd.DataFrame()
    news = pd.read_csv(d / "news.csv") if (d / "news.csv").exists() else pd.DataFrame()
    prices = pd.read_csv(d / "prices.csv")
    return social, news, prices


def main() -> None:
    parser = argparse.ArgumentParser(description="HKEX & KRX Sentiment Price Prediction Pipeline")
    parser.add_argument("--data-dir", default="data", help="Directory for ingested/cached CSV files")
    parser.add_argument("--out-dir", default="outputs", help="Directory for model, metrics, and HTML report")
    parser.add_argument("--offline", action="store_true", help="Reuse cached CSVs in --data-dir instead of scraping")
    args = parser.parse_args()

    if args.offline:
        social_df, news_df, prices_df = _load_cached(args.data_dir)
    else:
        social_df, news_df, prices_df = ingest_all(args.data_dir)

    print(f"Loaded: {len(prices_df)} price bars | {len(social_df)} social posts | {len(news_df)} news articles")

    features_df = build_feature_table(prices_df, social_df, news_df)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    features_df.to_csv(Path(args.out_dir) / "features.csv", index=False)

    oos_df, latest_preds, metrics = train_and_predict(features_df, out_dir=args.out_dir)
    snapshot_df = build_ticker_snapshot(features_df, latest_preds, news_df, social_df)
    snapshot_df.to_csv(Path(args.out_dir) / "ticker_snapshot.csv", index=False)

    report_path = generate_report(snapshot_df, oos_df, news_df, metrics, out_path=str(Path(args.out_dir) / "sentiment_report.html"))

    xgb_m = metrics["oos_xgboost"]
    base_m = metrics["oos_naive_baseline"]
    print(f"OOS XGBoost  -> DirAcc: {xgb_m['directional_acc_pct']:.2f}% | Ret MAE: {xgb_m['ret_mae_bps']:.1f} bps | MAPE: {xgb_m['price_mape_pct']:.2f}%")
    print(f"OOS Baseline -> DirAcc: {base_m['directional_acc_pct']:.2f}% | Ret MAE: {base_m['ret_mae_bps']:.1f} bps | MAPE: {base_m['price_mape_pct']:.2f}%")
    print(f"Report saved -> {report_path}")


if __name__ == "__main__":
    main()
