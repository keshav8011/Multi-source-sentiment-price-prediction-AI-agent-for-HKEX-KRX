from __future__ import annotations

import re

import numpy as np
import pandas as pd

from config import ASSETS

# Multilingual financial sentiment lexicon (EN + Traditional Chinese + Korean)
POSITIVE_EN = {
    "bull", "bullish", "buy", "long", "beat", "beats", "surge", "rally", "soar",
    "upgrade", "outperform", "growth", "profit", "strong", "breakout", "gain",
    "record", "upside", "positive", "boom", "rebound", "moon", "dividend",
}
NEGATIVE_EN = {
    "bear", "bearish", "sell", "short", "miss", "misses", "drop", "plunge", "crash",
    "downgrade", "underperform", "loss", "weak", "breakdown", "cut", "risk",
    "slump", "downside", "negative", "lawsuit", "tariff", "debt", "warning",
}
POSITIVE_CJK = {
    "升", "買", "買入", "看好", "利好", "爆升", "突破", "強勢", "反彈", "增長", "業績好", "目標價上調", "牛",
    "상승", "매수", "호재", "돌파", "강세", "반등", "성장", "흑자", "실적", "급등", "신고가", "저점", "우상향", "기대",
}
NEGATIVE_CJK = {
    "跌", "沽", "賣出", "看淡", "利淡", "急跌", "暴跌", "插水", "弱勢", "虧損", "下調", "熊", "風險", "劈價",
    "하락", "매도", "악재", "급락", "폭락", "약세", "적자", "손절", "우려", "리스크", "부진", "하향", "물렸", "거품",
}


def score_text_sentiment(text: str) -> float:
    if not isinstance(text, str) or not text.strip():
        return 0.0
    low = text.lower()
    words = set(re.findall(r"[a-z]+", low))
    pos = len(words & POSITIVE_EN) + sum(1 for t in POSITIVE_CJK if t in low)
    neg = len(words & NEGATIVE_EN) + sum(1 for t in NEGATIVE_CJK if t in low)
    total = pos + neg
    return (pos - neg) / total if total else 0.0


def _compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_feature_table(
    prices_df: pd.DataFrame,
    social_df: pd.DataFrame,
    news_df: pd.DataFrame,
) -> pd.DataFrame:
    if prices_df.empty:
        raise ValueError("prices_df is empty; cannot build features.")

    p = prices_df.copy()
    p["date"] = pd.to_datetime(p["date"], utc=True).dt.strftime("%Y-%m-%d")
    p = p.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Price & technical features per ticker (strictly past/current values only)
    g = p.groupby("ticker", group_keys=False)
    p["ret_1d"] = g["close"].pct_change(1)
    p["ret_2d"] = g["close"].pct_change(2)
    p["ret_3d"] = g["close"].pct_change(3)
    p["ret_5d"] = g["close"].pct_change(5)
    p["ret_10d"] = g["close"].pct_change(10)
    p["vol_5d"] = g["ret_1d"].transform(lambda s: s.rolling(5).std())
    p["vol_10d"] = g["ret_1d"].transform(lambda s: s.rolling(10).std())
    p["sma5_ratio"] = p["close"] / g["close"].transform(lambda s: s.rolling(5).mean()) - 1
    p["sma20_ratio"] = p["close"] / g["close"].transform(lambda s: s.rolling(20).mean()) - 1
    p["rsi_14"] = g["close"].transform(lambda s: _compute_rsi(s, 14))
    p["intraday_range"] = (p["high"] - p["low"]) / p["close"].replace(0, np.nan)
    p["body_ret"] = (p["close"] - p["open"]) / p["open"].replace(0, np.nan)
    vol_ma20 = g["volume"].transform(lambda s: s.rolling(20).mean())
    p["rel_volume"] = p["volume"] / vol_ma20.replace(0, np.nan)

    # Support & resistance (classic pivot S1/R1 + 20-day swing levels)
    pivot = (p["high"] + p["low"] + p["close"]) / 3.0
    p["support_pivot"] = 2 * pivot - p["high"]
    p["resistance_pivot"] = 2 * pivot - p["low"]
    p["support_20d"] = g["low"].transform(lambda s: s.rolling(20, min_periods=5).min())
    p["resistance_20d"] = g["high"].transform(lambda s: s.rolling(20, min_periods=5).max())

    # Target: next-day return r_{t+1} (NaN on the latest bar `n`, which we forecast!)
    p["target_ret_next"] = g["ret_1d"].shift(-1)
    p["target_close_next"] = g["close"].shift(-1)

    # Social sentiment aggregation (UTC daily alignment)
    if not social_df.empty:
        s = social_df.copy()
        s["date"] = pd.to_datetime(s["timestamp_utc"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
        s = s.dropna(subset=["date"])
        s["sent"] = s["text"].map(score_text_sentiment)
        s["engagement"] = (
            s["likes"].fillna(0).astype(float)
            + 2.0 * s["reposts"].fillna(0).astype(float)
            + np.log1p(s["views"].fillna(0).clip(lower=0).astype(float))
        )
        s["influence"] = 1.0 + 0.1 * np.log1p(s["author_followers"].fillna(0).clip(lower=0).astype(float))
        s["weight"] = (1.0 + np.log1p(s["engagement"].clip(lower=0))) * s["influence"]
        s["w_sent"] = s["sent"] * s["weight"]

        social_daily = (
            s.groupby(["ticker", "date"], as_index=False)
            .agg(
                social_mentions=("text", "count"),
                social_sources=("source", "nunique"),
                social_sent_raw=("sent", "mean"),
                w_sent_sum=("w_sent", "sum"),
                weight_sum=("weight", "sum"),
                engagement_sum=("engagement", "sum"),
                followers_mean=("author_followers", "mean"),
            )
        )
        social_daily["social_sent"] = social_daily["w_sent_sum"] / social_daily["weight_sum"].replace(0, np.nan)
        social_daily = social_daily.drop(columns=["w_sent_sum", "weight_sum"])
        p = p.merge(social_daily, on=["ticker", "date"], how="left")
    else:
        for col in ["social_mentions", "social_sources", "social_sent_raw", "engagement_sum", "followers_mean", "social_sent"]:
            p[col] = np.nan

    # News sentiment aggregation (Exa / Tavily)
    if not news_df.empty:
        n = news_df.copy()
        n["date"] = pd.to_datetime(n["timestamp_utc"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
        n = n.dropna(subset=["date"])
        n["sent"] = n["text"].map(score_text_sentiment)
        news_daily = (
            n.groupby(["ticker", "date"], as_index=False)
            .agg(news_count=("text", "count"), news_sent=("sent", "mean"))
        )
        p = p.merge(news_daily, on=["ticker", "date"], how="left")
    else:
        p["news_count"] = np.nan
        p["news_sent"] = np.nan

    # Combined alt-data features (preserve NaN where neither social nor news was observed)
    has_social = p["social_sent"].notna()
    has_news = p["news_sent"].notna()
    p["combined_sent"] = np.select(
        [has_social & has_news, has_social, has_news],
        [0.65 * p["social_sent"] + 0.35 * p["news_sent"], p["social_sent"], p["news_sent"]],
        default=np.nan,
    )
    p["source_divergence"] = p["social_sent"] - p["news_sent"]

    # Per-ticker social mention z-score across observed days
    mu = p.groupby("ticker")["social_mentions"].transform("mean")
    sd = p.groupby("ticker")["social_mentions"].transform("std").replace(0, np.nan)
    p["mention_zscore"] = (p["social_mentions"] - mu) / sd

    p["is_hkex"] = (p["exchange"] == "HKEX").astype(int)
    return p.sort_values(["ticker", "date"]).reset_index(drop=True)


def sentiment_direction(score: float, threshold: float = 0.08) -> str:
    if pd.isna(score) or abs(score) < threshold:
        return "NEUTRAL"
    return "BULLISH" if score > 0 else "BEARISH"


def signal_position(pred_ret: float, sent_score: float, ret_thresh: float = 0.002) -> str:
    s = 0.0 if pd.isna(sent_score) else float(sent_score)
    if pred_ret >= ret_thresh and s >= -0.05:
        return "LONG"
    if pred_ret <= -ret_thresh and s <= 0.05:
        return "SHORT"
    return "FLAT"


def build_ticker_snapshot(
    features_df: pd.DataFrame,
    latest_preds: pd.DataFrame,
    news_df: pd.DataFrame,
    social_df: pd.DataFrame,
) -> pd.DataFrame:
    name_map = {a.ticker: a.name for a in ASSETS}
    latest_bars = features_df.sort_values("date").groupby("ticker", as_index=False).last()
    snap = latest_bars.merge(latest_preds[["ticker", "pred_ret_next", "pred_close_next"]], on="ticker", how="left")

    # Aggregate full 10-day window stats per ticker for the report ranking
    if not social_df.empty:
        s = social_df.copy()
        s["sent"] = s["text"].map(score_text_sentiment)
        s["weight"] = 1.0 + np.log1p(
            s["likes"].fillna(0).clip(lower=0) + 2.0 * s["reposts"].fillna(0).clip(lower=0) + np.log1p(s["views"].fillna(0).clip(lower=0))
        )
        s["w_sent"] = s["sent"] * s["weight"]
        s_agg = s.groupby("ticker", as_index=False).agg(
            mentions_10d=("text", "count"),
            sources_used=("source", "nunique"),
            w_sent_sum=("w_sent", "sum"),
            w_sum=("weight", "sum"),
            engagement_10d=("likes", "sum"),
        )
        s_agg["social_sent_10d"] = s_agg["w_sent_sum"] / s_agg["w_sum"].replace(0, np.nan)
        snap = snap.merge(s_agg[["ticker", "mentions_10d", "sources_used", "social_sent_10d", "engagement_10d"]], on="ticker", how="left")
    else:
        snap["mentions_10d"], snap["sources_used"], snap["social_sent_10d"], snap["engagement_10d"] = 0, 0, np.nan, 0

    if not news_df.empty:
        n = news_df.copy()
        n["sent"] = n["text"].map(score_text_sentiment)
        n_agg = n.groupby("ticker", as_index=False).agg(
            news_10d=("text", "count"),
            news_sent_10d=("sent", "mean"),
        )
        snap = snap.merge(n_agg, on="ticker", how="left")
    else:
        snap["news_10d"], snap["news_sent_10d"] = 0, np.nan

    snap["mentions_10d"] = snap["mentions_10d"].fillna(0).astype(int)
    snap["news_10d"] = snap["news_10d"].fillna(0).astype(int)
    snap["sources_used"] = snap["sources_used"].fillna(0).astype(int)
    snap["asset_name"] = snap["ticker"].map(name_map).fillna(snap["ticker"])

    has_s = snap["social_sent_10d"].notna()
    has_n = snap["news_sent_10d"].notna()
    snap["sentiment_score"] = np.select(
        [has_s & has_n, has_s, has_n],
        [0.65 * snap["social_sent_10d"] + 0.35 * snap["news_sent_10d"], snap["social_sent_10d"], snap["news_sent_10d"]],
        default=0.0,
    )
    snap["direction"] = snap["sentiment_score"].map(sentiment_direction)
    snap["position"] = [
        signal_position(r, s) for r, s in zip(snap["pred_ret_next"].fillna(0.0), snap["sentiment_score"])
    ]
    flat_bar = (snap["support_pivot"] - snap["resistance_pivot"]).abs() < 1e-6
    snap["support"] = snap["support_pivot"].where(~flat_bar, snap["support_20d"]).combine_first(snap["support_20d"])
    snap["resistance"] = snap["resistance_pivot"].where(~flat_bar, snap["resistance_20d"]).combine_first(snap["resistance_20d"])
    snap["current_price"] = snap["close"]

    return snap.sort_values(["exchange", "mentions_10d", "sentiment_score"], ascending=[True, False, False]).reset_index(drop=True)
