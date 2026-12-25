from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config import (
    APIFY_ACTORS,
    ASSETS,
    Asset,
    NEWS_RESULTS_PER_ASSET,
    PRICE_DAYS_BACK,
    SENTIMENT_DAYS_BACK,
    TELEGRAM_CHANNELS,
)


def load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _http_json(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    timeout: int = 120,
) -> Any:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"User-Agent": "Mozilla/5.0"}
    if headers:
        req_headers.update(headers)
    if body is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=body, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _to_utc_iso(value: Any) -> str | None:
    if value is None or value == "":
        return None
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(ts):
        # Fallback for numeric unix seconds / milliseconds
        try:
            num = float(value)
            unit = "ms" if num > 1e12 else "s"
            ts = pd.to_datetime(num, unit=unit, utc=True, errors="coerce")
        except (TypeError, ValueError):
            return None
    return None if pd.isna(ts) else ts.isoformat()


def _pick(item: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        v = item.get(k)
        if v is not None and v != "":
            return v
    return default


def _to_num(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip().upper().replace(",", "")
    mult = 1.0
    if s.endswith("K"):
        mult, s = 1e3, s[:-1]
    elif s.endswith("M"):
        mult, s = 1e6, s[:-1]
    try:
        return float(s) * mult
    except ValueError:
        return 0.0


def run_apify_actor(actor_id: str, actor_input: dict[str, Any], token: str) -> list[dict[str, Any]]:
    api_id = actor_id.replace("/", "~")
    url = f"https://api.apify.com/v2/acts/{api_id}/run-sync-get-dataset-items?token={urllib.parse.quote(token)}"
    data = _http_json(url, method="POST", payload=actor_input, timeout=300)
    return data if isinstance(data, list) else []


def _match_asset(text: str, exchange: str) -> str | None:
    low = text.lower()
    for asset in ASSETS:
        if asset.exchange != exchange:
            continue
        if any(kw.lower() in low for kw in asset.keywords):
            return asset.ticker
    return None


def _normalize_post(
    item: dict[str, Any],
    source: str,
    exchange: str,
    ticker: str,
    cutoff: datetime,
) -> dict[str, Any] | None:
    if item.get("reasonCode"):
        return None
    # Support tri_angle/telegram-scraper's nested `message` object
    msg = item.get("message")
    if isinstance(msg, dict):
        merged = {**item, **msg}
        merged["text"] = msg.get("description") or msg.get("text") or ""
        merged["timestamp"] = msg.get("fulldate") or msg.get("date")
        merged["url"] = msg.get("link") or item.get("url", "")
        item = merged
    text = str(_pick(item, "text", "description", "content", "message", "body", "title", default="")).strip()
    if not text:
        return None
    title = str(item.get("title", "")).strip()
    if title and title not in text:
        text = f"{title} {text}"

    ts_iso = _to_utc_iso(
        _pick(
            item,
            "timestamp", "fulldate", "createdAt", "created_at", "writtenAt", "lastReplyAt",
            "createTime", "replyTime", "date", "postedAt", "time",
        )
    )
    if ts_iso is None:
        return None
    if pd.to_datetime(ts_iso, utc=True) < cutoff:
        return None

    return {
        "ticker": ticker,
        "exchange": exchange,
        "source": source,
        "timestamp_utc": ts_iso,
        "text": text[:2000],
        "likes": _to_num(_pick(item, "likes", "likeCount", "like_count", "agree", "upvotes", "reactions", default=0)),
        "reposts": _to_num(_pick(item, "reposts", "retweets", "shares", "forwards", "replyCount", "replies", default=0)),
        "views": _to_num(_pick(item, "views", "viewCount", "view_count", "reads", default=0)),
        "author_followers": _to_num(_pick(item, "authorFollowers", "followers", "followersCount", "subscribers", default=0)),
        "url": str(_pick(item, "url", "link", "postUrl", default="")),
    }


def fetch_social_posts(token: str, days_back: int = SENTIMENT_DAYS_BACK) -> pd.DataFrame:
    cutoff = datetime.now(timezone.utc) - timedelta(days=days_back)
    rows: list[dict[str, Any]] = []

    lihkg_actor = os.getenv("APIFY_LIHKG_ACTOR", APIFY_ACTORS["lihkg"])
    naver_actor = os.getenv("APIFY_NAVER_ACTOR", APIFY_ACTORS["naver"])
    tg_actor = os.getenv("APIFY_TELEGRAM_ACTOR", APIFY_ACTORS["telegram"])

    # 1. HKEX source 1: LIHKG Finance board (catIds=[15]) + keyword fallback
    hk_assets = [a for a in ASSETS if a.exchange == "HKEX"]
    hk_keywords = [kw for a in hk_assets for kw in (a.keywords[0], a.keywords[3])]
    try:
        items = run_apify_actor(
            lihkg_actor,
            {
                "mode": "thread-list",
                "catIds": ["15"],
                "dateFrom": f"{days_back}d",
                "maxItems": 60,
                "proxyConfiguration": {"useApifyProxy": True},
            },
            token,
        )
        if not items:
            items = run_apify_actor(
                lihkg_actor,
                {
                    "mode": "search",
                    "keywords": hk_keywords,
                    "dateFrom": f"{days_back}d",
                    "order": "desc_reply_time",
                    "maxItems": 25,
                    "proxyConfiguration": {"useApifyProxy": True},
                },
                token,
            )
        for it in items:
            if it.get("reasonCode"):
                continue
            kw_hint = str(_pick(it, "keyword", "searchKeyword", "query", default=""))
            text_blob = f"{kw_hint} {it.get('title', '')} {it.get('text', '')} {it.get('content', '')}"
            ticker = _match_asset(text_blob, "HKEX")
            if not ticker:
                continue
            row = _normalize_post(it, "lihkg", "HKEX", ticker, cutoff)
            if row:
                rows.append(row)
    except Exception as exc:
        print(f"[warn] LIHKG scrape failed: {exc}")

    # 2. KRX source 1: Naver Finance Stock Discussion Boards (종목토론실)
    kr_assets = [a for a in ASSETS if a.exchange == "KRX"]
    code_to_ticker = {a.code: a.ticker for a in kr_assets}
    try:
        items = run_apify_actor(naver_actor, {"stocks": list(code_to_ticker.keys())}, token)
        for it in items:
            code = str(_pick(it, "stockCode", "code", "stock", "ticker", default="")).strip()
            ticker = code_to_ticker.get(code)
            if not ticker:
                text_blob = f"{it.get('title', '')} {it.get('content', '')}"
                ticker = _match_asset(text_blob, "KRX")
            if not ticker:
                continue
            row = _normalize_post(it, "naver_finance", "KRX", ticker, cutoff)
            if row:
                rows.append(row)
    except Exception as exc:
        print(f"[warn] Naver Finance scrape failed: {exc}")

    # 3. Source 2 for both exchanges: Telegram public channels
    tg_config = {
        "HKEX": [c.strip() for c in os.getenv("HK_TELEGRAM_CHANNELS", ",".join(TELEGRAM_CHANNELS["HKEX"])).split(",") if c.strip()],
        "KRX": [c.strip() for c in os.getenv("KR_TELEGRAM_CHANNELS", ",".join(TELEGRAM_CHANNELS["KRX"])).split(",") if c.strip()],
    }
    for exchange, channels in tg_config.items():
        if not channels:
            continue
        try:
            items = run_apify_actor(
                tg_actor,
                {"profiles": channels, "collectMessages": True, "scrapeLastNDays": days_back},
                token,
            )
            for it in items:
                if it.get("reasonCode"):
                    continue
                msg = it.get("message")
                text_blob = str(msg.get("description") if isinstance(msg, dict) else _pick(it, "text", "message", "content", default=""))
                ticker = _match_asset(text_blob, exchange)
                if not ticker:
                    continue
                row = _normalize_post(it, "telegram", exchange, ticker, cutoff)
                if row:
                    rows.append(row)
        except Exception as exc:
            print(f"[warn] Telegram scrape failed for {exchange}: {exc}")

    cols = ["ticker", "exchange", "source", "timestamp_utc", "text", "likes", "reposts", "views", "author_followers", "url"]
    return pd.DataFrame(rows, columns=cols)


def _fetch_news_exa(asset: Asset, api_key: str, start_iso: str) -> list[dict[str, Any]]:
    query = f"{asset.name} {asset.code} stock price earnings news"
    data = _http_json(
        "https://api.exa.ai/search",
        method="POST",
        headers={"x-api-key": api_key},
        payload={
            "query": query,
            "type": "auto",
            "numResults": NEWS_RESULTS_PER_ASSET,
            "startPublishedDate": start_iso,
            "contents": {"highlights": True},
        },
        timeout=60,
    )
    out = []
    for r in data.get("results", []):
        highlights = r.get("highlights") or []
        snippet = " ".join(highlights) if isinstance(highlights, list) else str(highlights)
        text = f"{r.get('title', '')}. {snippet}".strip()
        ts = _to_utc_iso(r.get("publishedDate")) or datetime.now(timezone.utc).isoformat()
        out.append(
            {
                "ticker": asset.ticker,
                "exchange": asset.exchange,
                "source": "exa_news",
                "timestamp_utc": ts,
                "title": str(r.get("title", "")).strip(),
                "text": text[:2000],
                "url": str(r.get("url", "")),
            }
        )
    return out


def _fetch_news_tavily(asset: Asset, api_key: str, days_back: int) -> list[dict[str, Any]]:
    query = f"{asset.name} {asset.code} stock market news"
    data = _http_json(
        "https://api.tavily.com/search",
        method="POST",
        payload={
            "api_key": api_key,
            "query": query,
            "topic": "news",
            "days": days_back,
            "max_results": NEWS_RESULTS_PER_ASSET,
        },
        timeout=60,
    )
    out = []
    for r in data.get("results", []):
        text = f"{r.get('title', '')}. {r.get('content', '')}".strip()
        ts = _to_utc_iso(r.get("published_date")) or datetime.now(timezone.utc).isoformat()
        out.append(
            {
                "ticker": asset.ticker,
                "exchange": asset.exchange,
                "source": "tavily_news",
                "timestamp_utc": ts,
                "title": str(r.get("title", "")).strip(),
                "text": text[:2000],
                "url": str(r.get("url", "")),
            }
        )
    return out


def fetch_news(days_back: int = SENTIMENT_DAYS_BACK) -> pd.DataFrame:
    provider = os.getenv("NEWS_PROVIDER", "exa").strip().lower()
    start_iso = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime("%Y-%m-%dT00:00:00.000Z")
    rows: list[dict[str, Any]] = []

    if provider == "tavily":
        api_key = os.getenv("TAVILY_API_KEY", "").strip()
        if not api_key:
            raise ValueError("TAVILY_API_KEY is missing in environment/.env")
        for asset in ASSETS:
            try:
                rows.extend(_fetch_news_tavily(asset, api_key, days_back))
            except Exception as exc:
                print(f"[warn] Tavily news failed for {asset.ticker}: {exc}")
    else:
        api_key = os.getenv("EXA_API_KEY", "").strip()
        if not api_key:
            raise ValueError("EXA_API_KEY is missing in environment/.env")
        for asset in ASSETS:
            try:
                rows.extend(_fetch_news_exa(asset, api_key, start_iso))
            except Exception as exc:
                print(f"[warn] Exa news failed for {asset.ticker}: {exc}")

    cols = ["ticker", "exchange", "source", "timestamp_utc", "title", "text", "url"]
    return pd.DataFrame(rows, columns=cols)


def fetch_prices(days_back: int = PRICE_DAYS_BACK) -> pd.DataFrame:
    end_ts = int(datetime.now(timezone.utc).timestamp())
    start_ts = int((datetime.now(timezone.utc) - timedelta(days=days_back)).timestamp())
    rows: list[dict[str, Any]] = []

    for asset in ASSETS:
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/"
            f"{urllib.parse.quote(asset.ticker)}?period1={start_ts}&period2={end_ts}&interval=1d"
        )
        try:
            data = _http_json(url, timeout=30)
            result = data["chart"]["result"][0]
            timestamps = result.get("timestamp", [])
            quote = result["indicators"]["quote"][0]
            for i, ts in enumerate(timestamps):
                close = quote["close"][i]
                if close is None:
                    continue
                dt = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
                rows.append(
                    {
                        "ticker": asset.ticker,
                        "exchange": asset.exchange,
                        "date": dt,
                        "open": quote["open"][i],
                        "high": quote["high"][i],
                        "low": quote["low"][i],
                        "close": close,
                        "volume": quote["volume"][i] or 0,
                    }
                )
        except (urllib.error.URLError, KeyError, IndexError) as exc:
            print(f"[warn] Price fetch failed for {asset.ticker}: {exc}")

    df = pd.DataFrame(rows, columns=["ticker", "exchange", "date", "open", "high", "low", "close", "volume"])
    if not df.empty:
        df = df.drop_duplicates(subset=["ticker", "date"]).sort_values(["ticker", "date"]).reset_index(drop=True)
    return df


def ingest_all(out_dir: str = "data") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    load_dotenv()
    token = os.getenv("APIFY_TOKEN", "").strip()
    if not token:
        raise ValueError("APIFY_TOKEN is missing in environment/.env")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    social_df = fetch_social_posts(token)
    news_df = fetch_news()
    prices_df = fetch_prices()

    social_df.to_csv(out / "social_posts.csv", index=False)
    news_df.to_csv(out / "news.csv", index=False)
    prices_df.to_csv(out / "prices.csv", index=False)
    return social_df, news_df, prices_df
