from __future__ import annotations

import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pandas as pd

from agent import SentimentPredictionAgent

DATA_DIR = Path("data")
OUT_DIR = Path("outputs")
RUN_LOCK = threading.Lock()
ALLOW_RETRAIN = os.getenv("ALLOW_RETRAIN", "true").strip().lower() in ("1", "true", "yes")


def _safe_read_text(path: Path, default: str = "") -> str:
    return path.read_text(encoding="utf-8") if path.exists() else default


def _safe_read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def _safe_read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return json.loads(df.to_json(orient="records"))


def load_dashboard_payload() -> dict[str, Any]:
    snap = _safe_read_csv(OUT_DIR / "ticker_snapshot.csv")
    oos = _safe_read_csv(OUT_DIR / "oos_predictions.csv")
    news = _safe_read_csv(DATA_DIR / "news.csv")
    social = _safe_read_csv(DATA_DIR / "social_posts.csv")
    metrics = _safe_read_json(OUT_DIR / "metrics.json", {})
    trace = _safe_read_json(OUT_DIR / "agent_trace.json", {})
    memo = _safe_read_text(OUT_DIR / "agent_memo.md", "")
    sources = sorted({str(r.get("source")) for r in social if r.get("source")})
    news_slim = [
        {
            "ticker": r.get("ticker", ""),
            "exchange": r.get("exchange", ""),
            "title": r.get("title") or str(r.get("text", ""))[:110],
            "url": r.get("url", ""),
            "timestamp_utc": r.get("timestamp_utc", ""),
        }
        for r in news[:48]
    ]
    oos_slim = [
        {
            "ticker": r.get("ticker"),
            "date": r.get("date"),
            "exchange": r.get("exchange"),
            "target_ret_next": r.get("target_ret_next"),
            "pred_ret_next": r.get("pred_ret_next"),
        }
        for r in oos
    ]
    return {
        "tickers": snap,
        "oos": oos_slim,
        "news": news_slim,
        "sources": sources,
        "social_count": len(social),
        "news_count": len(news),
        "metrics": metrics,
        "trace": trace,
        "memo": memo,
        "model_ready": (OUT_DIR / "model.json").exists(),
        "allow_retrain": ALLOW_RETRAIN,
        "running": RUN_LOCK.locked(),
    }


INDEX_HTML = r"""<!doctype html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>HengSeng Sentiment AI — HKEX &amp; KRX Price Prediction</title>
<style>
  :root[data-theme="light"] {
    --bg: #f6f8fb;
    --surface: #ffffff;
    --surface-2: #f8fafc;
    --border: #e5e9f0;
    --border-strong: #d5dce6;
    --text: #0f172a;
    --text-2: #334155;
    --muted: #64748b;
    --accent: #1d4ed8;
    --accent-hover: #1e40af;
    --accent-soft: #eff6ff;
    --accent-border: #bfdbfe;
    --krx: #6d28d9;
    --pos: #059669;
    --pos-bg: #ecfdf5;
    --pos-border: #a7f3d0;
    --neg: #dc2626;
    --neg-bg: #fef2f2;
    --neg-border: #fecaca;
    --neu: #475569;
    --neu-bg: #f1f5f9;
    --grid: #edf1f6;
    --shadow: 0 1px 2px rgba(15,23,42,0.04), 0 4px 14px rgba(15,23,42,0.03);
  }
  :root[data-theme="dark"] {
    --bg: #0a0f1a;
    --surface: #111827;
    --surface-2: #0d1422;
    --border: #1e293b;
    --border-strong: #2d3b52;
    --text: #f1f5f9;
    --text-2: #cbd5e1;
    --muted: #94a3b8;
    --accent: #3b82f6;
    --accent-hover: #60a5fa;
    --accent-soft: rgba(59,130,246,0.12);
    --accent-border: rgba(59,130,246,0.32);
    --krx: #a78bfa;
    --pos: #34d399;
    --pos-bg: rgba(16,185,129,0.13);
    --pos-border: rgba(16,185,129,0.3);
    --neg: #f87171;
    --neg-bg: rgba(239,68,68,0.13);
    --neg-border: rgba(239,68,68,0.3);
    --neu: #cbd5e1;
    --neu-bg: rgba(148,163,184,0.13);
    --grid: #1b2538;
    --shadow: 0 1px 2px rgba(0,0,0,0.25), 0 6px 20px rgba(0,0,0,0.2);
  }

  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }

  /* Top Navigation */
  .topbar {
    position: sticky; top: 0; z-index: 30;
    background: color-mix(in srgb, var(--surface) 88%, transparent);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
  }
  .topbar-inner {
    max-width: 1280px; margin: 0 auto; padding: 12px 24px;
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 11px; }
  .mark {
    width: 34px; height: 34px; border-radius: 9px;
    background: linear-gradient(135deg, #1d4ed8, #6d28d9);
    display: grid; place-items: center; color: #fff; font-weight: 800; font-size: 13px; letter-spacing: 0.02em;
  }
  .brand-name { font-size: 15px; font-weight: 700; letter-spacing: -0.015em; }
  .brand-sub { font-size: 11.5px; color: var(--muted); }
  .nav-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }

  .status-pill {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 12px; font-weight: 600; padding: 5px 10px; border-radius: 999px;
    background: var(--pos-bg); color: var(--pos); border: 1px solid var(--pos-border);
  }
  .status-pill.warn { background: var(--neg-bg); color: var(--neg); border-color: var(--neg-border); }
  .status-dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }

  .btn, button {
    font: inherit; font-size: 13px; font-weight: 600;
    border-radius: 8px; padding: 8px 14px; border: 1px solid transparent;
    cursor: pointer; text-decoration: none;
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    transition: background 0.14s ease, border-color 0.14s ease, transform 0.06s ease;
  }
  .btn-primary { background: var(--accent); color: #fff; }
  .btn-primary:hover { background: var(--accent-hover); }
  .btn-ghost { background: var(--surface); color: var(--text-2); border-color: var(--border-strong); }
  .btn-ghost:hover { background: var(--surface-2); color: var(--text); }
  button:active, .btn:active { transform: translateY(1px); }
  button:disabled { opacity: 0.55; cursor: not-allowed; }

  /* Layout */
  .container { max-width: 1280px; margin: 0 auto; padding: 24px 24px 64px; }
  .section { margin-bottom: 20px; }
  .card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 14px; padding: 20px; box-shadow: var(--shadow);
  }
  .card-head {
    display: flex; align-items: center; justify-content: space-between;
    gap: 10px; flex-wrap: wrap; margin-bottom: 14px;
  }
  .card-title { margin: 0; font-size: 15px; font-weight: 700; letter-spacing: -0.01em; }
  .card-desc { font-size: 12.5px; color: var(--muted); }

  /* Hero Ask Box */
  .ask-card {
    background: var(--surface);
    border: 1px solid var(--border-strong);
    border-radius: 16px;
    padding: 22px 24px;
    box-shadow: var(--shadow);
  }
  .ask-top { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
  .ask-top h1 { margin: 0; font-size: 21px; font-weight: 700; letter-spacing: -0.02em; }
  .ask-meta { font-size: 12px; color: var(--muted); }
  .ask-meta code { background: var(--surface-2); border: 1px solid var(--border); padding: 1px 6px; border-radius: 5px; font-size: 11.5px; }
  .ask-form { display: flex; gap: 10px; flex-wrap: wrap; }
  .ask-input {
    flex: 1 1 320px; min-width: 0;
    padding: 11px 14px; font: inherit; font-size: 14px;
    border-radius: 10px; border: 1px solid var(--border-strong);
    background: var(--surface-2); color: var(--text); outline: none;
  }
  .ask-input:focus { border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft); }
  .chips { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 11px; }
  .chip {
    background: var(--surface-2); color: var(--text-2); border: 1px solid var(--border);
    padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 500;
  }
  .chip:hover { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }
  .ask-status { margin-top: 10px; font-size: 12.5px; color: var(--muted); display: flex; align-items: center; gap: 8px; min-height: 18px; }
  .ask-status.err { color: var(--neg); }
  .spinner {
    width: 14px; height: 14px; border: 2px solid var(--border-strong);
    border-top-color: var(--accent); border-radius: 50%;
    animation: spin 0.7s linear infinite; display: inline-block;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* Q&A Thread */
  .qa-list { margin-top: 14px; display: flex; flex-direction: column; gap: 10px; }
  .qa-item {
    border: 1px solid var(--accent-border); background: var(--accent-soft);
    border-radius: 12px; padding: 14px 16px;
  }
  .qa-q { font-size: 12px; font-weight: 700; color: var(--accent); margin-bottom: 6px; display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
  .qa-a { font-size: 13.5px; color: var(--text); line-height: 1.6; }
  .qa-a p { margin: 0 0 6px; }
  .qa-a p:last-child { margin-bottom: 0; }
  .qa-a ul { margin: 4px 0 8px; padding-left: 18px; }
  .qa-a code { background: var(--surface); border: 1px solid var(--border); padding: 1px 5px; border-radius: 4px; font-size: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }

  /* KPI Grid */
  .kpi-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; }
  .kpi {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 15px 16px; box-shadow: var(--shadow);
  }
  .kpi-label { font-size: 11.5px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi-value { font-size: 23px; font-weight: 700; letter-spacing: -0.025em; margin-top: 6px; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 3px; }
  .delta-pos { color: var(--pos); font-weight: 600; }
  .delta-neg { color: var(--neg); font-weight: 600; }

  /* Highlight Picks */
  .picks-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
  .pick {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 14px 16px; box-shadow: var(--shadow);
  }
  .pick-tag { font-size: 11px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .pick-row { display: flex; align-items: baseline; justify-content: space-between; margin-top: 6px; gap: 6px; }
  .pick-tk { font-size: 16px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .pick-ret { font-size: 13.5px; font-weight: 700; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .pick-sub { font-size: 12px; color: var(--muted); margin-top: 3px; }

  /* Controls & Table */
  .toolbar { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 14px; }
  .seg { display: inline-flex; background: var(--surface-2); border: 1px solid var(--border); border-radius: 9px; padding: 3px; gap: 2px; }
  .seg button { padding: 5px 12px; border-radius: 6px; font-size: 12.5px; background: transparent; color: var(--muted); border: 0; }
  .seg button.active { background: var(--surface); color: var(--text); box-shadow: 0 1px 2px rgba(15,23,42,0.08); }
  .filters { display: flex; gap: 8px; flex-wrap: wrap; }
  .field {
    padding: 7px 11px; border: 1px solid var(--border-strong); border-radius: 8px;
    background: var(--surface-2); color: var(--text); font: inherit; font-size: 13px;
  }

  .table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 11px 12px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; font-variant-numeric: tabular-nums; }
  th { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); background: var(--surface-2); }
  th.num, td.num { text-align: right; }
  tbody tr:last-child td { border-bottom: 0; }
  tbody tr:hover { background: var(--surface-2); }
  .tk-cell strong { display: block; font-size: 13.5px; color: var(--text); }
  .tk-cell span { font-size: 11.5px; color: var(--muted); }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .ex-tag { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 5px; background: var(--surface-2); border: 1px solid var(--border); color: var(--text-2); }
  .badge { display: inline-flex; align-items: center; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .badge.bullish, .badge.long { background: var(--pos-bg); color: var(--pos); border: 1px solid var(--pos-border); }
  .badge.bearish, .badge.short { background: var(--neg-bg); color: var(--neg); border: 1px solid var(--neg-border); }
  .badge.neutral, .badge.flat { background: var(--neu-bg); color: var(--neu); border: 1px solid var(--border); }
  .sr-wrap { min-width: 150px; }
  .sr-nums { font-size: 11.5px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--text-2); }
  .sr-track { position: relative; height: 5px; background: var(--border); border-radius: 999px; margin-top: 5px; }
  .sr-fill { position: absolute; left: 0; top: 0; height: 100%; background: linear-gradient(90deg, var(--pos), var(--accent)); border-radius: 999px; opacity: 0.45; }
  .sr-dot { position: absolute; top: -4px; width: 13px; height: 13px; border-radius: 50%; background: var(--accent); border: 2px solid var(--surface); box-shadow: 0 0 0 1px var(--accent); transform: translateX(-50%); }
  .sent-cell { min-width: 110px; }
  .sent-bar-bg { width: 72px; height: 5px; background: var(--border); border-radius: 999px; overflow: hidden; display: inline-block; vertical-align: middle; margin-left: 6px; position: relative; }
  .sent-bar-fill { position: absolute; top: 0; height: 100%; border-radius: 999px; }

  /* Two column grids */
  .two-col { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
  .chart-wrap { width: 100%; }
  svg.chart { width: 100%; height: auto; display: block; overflow: visible; }
  .legend { display: flex; gap: 14px; font-size: 12px; color: var(--muted); }
  .legend-item { display: inline-flex; align-items: center; gap: 6px; }
  .legend-dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }

  /* Formatted Memo */
  .md-body { font-size: 13.5px; color: var(--text-2); line-height: 1.6; max-height: 440px; overflow-y: auto; padding-right: 4px; }
  .md-body h1, .md-body h2, .md-body h3 { color: var(--text); margin: 14px 0 6px; line-height: 1.3; }
  .md-body h1 { font-size: 17px; margin-top: 0; }
  .md-body h2 { font-size: 15px; border-bottom: 1px solid var(--border); padding-bottom: 4px; }
  .md-body h3 { font-size: 13.5px; }
  .md-body p { margin: 0 0 8px; }
  .md-body ul { margin: 4px 0 10px; padding-left: 18px; }
  .md-body li { margin-bottom: 3px; }
  .md-body code { background: var(--surface-2); border: 1px solid var(--border); padding: 1px 5px; border-radius: 4px; font-size: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .md-body .table-wrap { margin: 8px 0 12px; }
  .md-body table { font-size: 12px; }
  .md-body th, .md-body td { padding: 6px 8px; }

  .news-list { list-style: none; margin: 0; padding: 0; max-height: 440px; overflow-y: auto; }
  .news-item { padding: 11px 0; border-bottom: 1px solid var(--border); }
  .news-item:last-child { border-bottom: 0; }
  .news-item a { color: var(--text); text-decoration: none; font-size: 13.5px; font-weight: 500; line-height: 1.4; display: inline; }
  .news-item a:hover { color: var(--accent); text-decoration: underline; }
  .news-meta { margin-top: 4px; font-size: 11.5px; color: var(--muted); display: flex; align-items: center; gap: 8px; }

  pre.trace {
    margin: 10px 0 0; padding: 12px; background: var(--surface-2); border: 1px solid var(--border);
    border-radius: 9px; font-size: 11.5px; overflow: auto; max-height: 260px; color: var(--text-2);
  }
  details summary { cursor: pointer; font-size: 12.5px; font-weight: 600; color: var(--muted); }
  .err-banner {
    display: none; margin-bottom: 16px; padding: 12px 16px; border-radius: 10px;
    background: var(--neg-bg); border: 1px solid var(--neg-border); color: var(--neg); font-size: 13px;
  }
  footer { text-align: center; font-size: 12px; color: var(--muted); margin-top: 28px; }

  @media (max-width: 1080px) {
    .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .picks-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .two-col { grid-template-columns: 1fr; }
  }
  @media (max-width: 640px) {
    .container { padding: 14px 12px 48px; }
    .topbar-inner { padding: 10px 12px; }
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .picks-grid { grid-template-columns: 1fr; }
    .ask-card { padding: 16px; }
  }
</style>
</head>
<body>
<nav class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <div class="mark">HS</div>
      <div>
        <div class="brand-name">HengSeng Sentiment AI</div>
        <div class="brand-sub">HKEX &amp; KRX · Apify + Exa + Walk-Forward XGBoost</div>
      </div>
    </div>
    <div class="nav-actions">
      <span class="status-pill" id="modelPill"><span class="status-dot"></span>Loading…</span>
      <button type="button" class="btn-ghost" id="themeBtn">Dark Mode</button>
      <a class="btn btn-ghost" href="/report" target="_blank" rel="noopener">Static Report</a>
      <a class="btn btn-ghost" href="/api/csv">Export CSV</a>
    </div>
  </div>
</nav>

<main class="container">
  <div class="err-banner" id="errBanner"></div>

  <section class="section ask-card">
    <div class="ask-top">
      <h1>Ask the Sentiment Prediction Agent</h1>
      <div class="ask-meta">Instant inference via saved <code>outputs/model.json</code> · zero retraining per query</div>
    </div>
    <form class="ask-form" id="askForm">
      <input class="ask-input" type="text" id="goalInput" placeholder="Ask about any HKEX or KRX stock (e.g., Compare Tencent vs Samsung for tomorrow)…" autocomplete="off" />
      <button type="submit" class="btn-primary" id="askBtn">Ask Agent</button>
      <button type="button" class="btn-ghost" id="retrainBtn" style="display:none;" title="Re-run training on cached CSVs">Retrain Model</button>
    </form>
    <div class="chips">
      <button type="button" class="chip" data-q="Which HKEX and KRX stocks look strongest and weakest for n+1?">Strongest vs weakest n+1</button>
      <button type="button" class="chip" data-q="Compare 0700.HK Tencent and 005930.KS Samsung price, sentiment, and support/resistance.">Tencent vs Samsung</button>
      <button type="button" class="chip" data-q="Why are the positions currently FLAT even when sentiment is bullish?">Why are positions FLAT?</button>
      <button type="button" class="chip" data-q="Give me an honest summary of the out-of-sample validation metrics vs naive baselines.">Model accuracy check</button>
    </div>
    <div class="ask-status" id="statusMsg"></div>
    <div class="qa-list" id="qaList"></div>
  </section>

  <section class="section kpi-grid" id="kpis"></section>
  <section class="section picks-grid" id="picks"></section>

  <section class="section card">
    <div class="toolbar">
      <div>
        <h2 class="card-title">Ranked Market Snapshot</h2>
        <div class="card-desc">10-day UTC-aligned social &amp; news sentiment with support/resistance and next-day forecasts</div>
      </div>
      <div class="filters">
        <div class="seg" id="exTabs">
          <button type="button" class="active" data-ex="ALL">All (10)</button>
          <button type="button" data-ex="HKEX">HKEX (5)</button>
          <button type="button" data-ex="KRX">KRX (5)</button>
        </div>
        <input class="field" id="searchBox" type="search" placeholder="Search ticker…" />
        <select class="field" id="sortBox">
          <option value="mentions">Sort: Social Mentions</option>
          <option value="sentiment">Sort: Sentiment Score</option>
          <option value="pred_ret">Sort: Predicted Return</option>
        </select>
      </div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Asset</th>
            <th>Exch</th>
            <th class="num">Price</th>
            <th class="num">Mentions (10d)</th>
            <th>Sentiment</th>
            <th>Direction</th>
            <th title="LONG/SHORT only triggers when XGBoost forecast and sentiment agree on direction">Position</th>
            <th>Support / Resistance</th>
            <th class="num">Predicted n+1</th>
          </tr>
        </thead>
        <tbody id="tickerBody"></tbody>
      </table>
    </div>
  </section>

  <section class="section two-col">
    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Sentiment Score by Ticker</h2>
          <div class="card-desc">Engagement-weighted social (65%) + news (35%), range −1 to +1</div>
        </div>
      </div>
      <div class="chart-wrap" id="sentChart"></div>
    </div>
    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Top XGBoost Feature Importances</h2>
          <div class="card-desc">Key price, technical &amp; sentiment drivers in the trained model</div>
        </div>
      </div>
      <div class="chart-wrap" id="featChart"></div>
    </div>
  </section>

  <section class="section card">
    <div class="card-head">
      <div>
        <h2 class="card-title">Out-of-Sample Walk-Forward Validation</h2>
        <div class="card-desc">5-fold expanding window split strictly by date (no look-ahead leakage)</div>
      </div>
      <div class="legend">
        <span class="legend-item"><span class="legend-dot" style="background:var(--accent);"></span>HKEX</span>
        <span class="legend-item"><span class="legend-dot" style="background:var(--krx);"></span>KRX</span>
        <span class="legend-item">Dashed line = perfect forecast</span>
      </div>
    </div>
    <div class="chart-wrap" id="oosChart"></div>
  </section>

  <section class="section two-col">
    <div class="card">
      <div class="card-head">
        <h2 class="card-title">Agent Executive Memo</h2>
        <span class="card-desc">Latest generated analysis</span>
      </div>
      <div class="md-body" id="memoBox"></div>
      <details style="margin-top:14px;">
        <summary>View Agent Tool-Call Trace</summary>
        <pre class="trace" id="traceBox"></pre>
      </details>
    </div>
    <div class="card">
      <div class="card-head">
        <h2 class="card-title">Recent News Headlines</h2>
        <span class="card-desc">Ingested via Exa.com (UTC aligned)</span>
      </div>
      <ul class="news-list" id="newsList"></ul>
    </div>
  </section>

  <footer>
    HengSeng Sentiment Price Prediction Agent · Research &amp; assessment dashboard — not financial advice.
  </footer>
</main>

<script>
let STATE = { tickers: [], oos: [], news: [], metrics: {}, trace: {}, memo: "", sources: [], social_count: 0, news_count: 0, allow_retrain: false, model_ready: false };
let EX_FILTER = "ALL";

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, function(c) {
    return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
  });
}

function inlineMd(s) {
  return s
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*([^*\n]+)\*/g, "<em>$1</em>")
    .replace(/`([^`\n]+)`/g, "<code>$1</code>");
}

function renderMarkdown(raw) {
  if (!raw) return '<p class="card-desc">No executive memo generated yet.</p>';
  const lines = esc(raw).split(/\r?\n/);
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i].trim();
    if (!line) { i++; continue; }

    // Markdown table block
    if (line.indexOf("|") !== -1 && i + 1 < lines.length && /^\|?[\s:\-|]+\|?$/.test(lines[i + 1].trim()) && lines[i + 1].indexOf("-") !== -1) {
      const splitRow = function(r) {
        return r.trim().replace(/^\||\|$/g, "").split("|").map(function(c) { return inlineMd(c.trim()); });
      };
      const headers = splitRow(line);
      let tbl = '<div class="table-wrap"><table><thead><tr>' + headers.map(function(h) { return "<th>" + h + "</th>"; }).join("") + "</tr></thead><tbody>";
      i += 2;
      while (i < lines.length && lines[i].trim().indexOf("|") !== -1) {
        const cols = splitRow(lines[i]);
        tbl += "<tr>" + cols.map(function(c) { return "<td>" + c + "</td>"; }).join("") + "</tr>";
        i++;
      }
      tbl += "</tbody></table></div>";
      out.push(tbl);
      continue;
    }

    if (/^###\s+/.test(line)) { out.push("<h3>" + inlineMd(line.replace(/^###\s+/, "")) + "</h3>"); i++; continue; }
    if (/^##\s+/.test(line))  { out.push("<h2>" + inlineMd(line.replace(/^##\s+/, "")) + "</h2>"); i++; continue; }
    if (/^#\s+/.test(line))   { out.push("<h1>" + inlineMd(line.replace(/^#\s+/, "")) + "</h1>"); i++; continue; }

    if (/^[-*]\s+/.test(line)) {
      let ul = "<ul>";
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        ul += "<li>" + inlineMd(lines[i].trim().replace(/^[-*]\s+/, "")) + "</li>";
        i++;
      }
      ul += "</ul>";
      out.push(ul);
      continue;
    }

    out.push("<p>" + inlineMd(line) + "</p>");
    i++;
  }
  return out.join("");
}

function ccy(ex) { return ex === "HKEX" ? "HK$" : "₩"; }
function fmtPx(v, ex) {
  const n = Number(v ?? 0);
  const d = ex === "KRX" ? 0 : 2;
  return ccy(ex) + n.toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
}

function filteredTickers() {
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  const sortBy = document.getElementById("sortBox").value;
  const rows = STATE.tickers.filter(function(r) {
    if (EX_FILTER !== "ALL" && r.exchange !== EX_FILTER) return false;
    if (q && (r.ticker + " " + r.asset_name).toLowerCase().indexOf(q) === -1) return false;
    return true;
  });
  rows.sort(function(a, b) {
    if (sortBy === "sentiment") return (b.sentiment_score ?? 0) - (a.sentiment_score ?? 0);
    if (sortBy === "pred_ret") return (b.pred_ret_next ?? 0) - (a.pred_ret_next ?? 0);
    return ((b.mentions_10d ?? 0) - (a.mentions_10d ?? 0)) || ((b.sentiment_score ?? 0) - (a.sentiment_score ?? 0));
  });
  return rows;
}

function renderKPIs() {
  const m = STATE.metrics || {};
  const x = m.oos_xgboost || {};
  const b = m.oos_naive_baseline || {};
  const dirDiff = (x.directional_acc_pct != null && b.directional_acc_pct != null) ? (x.directional_acc_pct - b.directional_acc_pct) : null;
  const dirSub = b.directional_acc_pct != null
    ? 'Baseline ' + b.directional_acc_pct.toFixed(1) + '% · <span class="' + (dirDiff >= 0 ? 'delta-pos' : 'delta-neg') + '">' + (dirDiff >= 0 ? '+' : '') + dirDiff.toFixed(1) + ' pp</span>'
    : '—';
  const cards = [
    ["OOS Direction Acc", x.directional_acc_pct != null ? x.directional_acc_pct.toFixed(1) + "%" : "—", dirSub],
    ["OOS Return MAE", x.ret_mae_bps != null ? x.ret_mae_bps.toFixed(1) + " bps" : "—", "Persistence: " + (b.ret_mae_bps != null ? b.ret_mae_bps.toFixed(1) + " bps" : "—")],
    ["OOS Price MAPE", x.price_mape_pct != null ? x.price_mape_pct.toFixed(2) + "%" : "—", "Persistence: " + (b.price_mape_pct != null ? b.price_mape_pct.toFixed(2) + "%" : "—")],
    ["Ingested Posts", String(Number(STATE.social_count ?? 0)) + " / " + String(Number(STATE.news_count ?? 0)), "Social (" + ((STATE.sources || []).join(", ") || "none") + ") / News"],
    ["Walk-Forward Set", String(Number(m.n_oos_rows ?? 0)) + " rows", String(Number(m.n_unique_dates ?? 0)) + " dates · " + Number(m.sentiment_coverage_pct ?? 0).toFixed(1) + "% sent"],
  ];
  document.getElementById("kpis").innerHTML = cards.map(function(c) {
    return '<div class="kpi"><div class="kpi-label">' + esc(c[0]) + '</div><div class="kpi-value">' + esc(c[1]) + '</div><div class="kpi-sub">' + c[2] + '</div></div>';
  }).join("");
}

function renderPicks() {
  const el = document.getElementById("picks");
  if (!STATE.tickers.length) { el.innerHTML = ""; return; }
  const bestFor = function(ex) {
    return STATE.tickers.filter(function(r) { return r.exchange === ex; }).sort(function(a, b) { return (b.pred_ret_next ?? -9) - (a.pred_ret_next ?? -9); })[0];
  };
  const topSent = STATE.tickers.slice().sort(function(a, b) { return (b.sentiment_score ?? -9) - (a.sentiment_score ?? -9); })[0];
  const topMent = STATE.tickers.slice().sort(function(a, b) { return (b.mentions_10d ?? 0) - (a.mentions_10d ?? 0); })[0];
  const items = [
    ["Best Forecast · HKEX", bestFor("HKEX")],
    ["Best Forecast · KRX", bestFor("KRX")],
    ["Highest Sentiment", topSent],
    ["Most Mentioned (10d)", topMent],
  ].filter(function(p) { return Boolean(p[1]); });
  el.innerHTML = items.map(function(p) {
    const r = p[1];
    const ret = Number(r.pred_ret_next ?? 0) * 100;
    const col = ret >= 0 ? "var(--pos)" : "var(--neg)";
    return '<div class="pick"><div class="pick-tag">' + esc(p[0]) + '</div>'
      + '<div class="pick-row"><span class="pick-tk">' + esc(r.ticker) + '</span>'
      + '<span class="pick-ret" style="color:' + col + ';">' + (ret >= 0 ? "+" : "") + ret.toFixed(2) + '%</span></div>'
      + '<div class="pick-sub">' + esc(r.asset_name) + ' · Sent ' + (Number(r.sentiment_score ?? 0) >= 0 ? "+" : "") + Number(r.sentiment_score ?? 0).toFixed(3) + ' · ' + Number(r.mentions_10d ?? 0) + ' mentions</div></div>';
  }).join("");
}

function renderTable() {
  const rows = filteredTickers();
  const tbody = document.getElementById("tickerBody");
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="9" class="card-desc">No matching tickers.</td></tr>';
    return;
  }
  tbody.innerHTML = rows.map(function(r) {
    const s = Number(r.support ?? 0), res = Number(r.resistance ?? 0), px = Number(r.current_price ?? 0);
    const pctPos = res > s ? Math.max(0, Math.min(100, ((px - s) / (res - s)) * 100)) : 50;
    const sc = Number(r.sentiment_score ?? 0);
    const bw = Math.min(50, Math.abs(sc) * 50);
    const bLeft = sc >= 0 ? 50 : 50 - bw;
    const bCol = sc >= 0 ? "var(--pos)" : "var(--neg)";
    const ret = Number(r.pred_ret_next ?? 0) * 100;
    const rCol = ret >= 0 ? "var(--pos)" : "var(--neg)";
    const dCls = esc(String(r.direction || "neutral").toLowerCase());
    const pCls = esc(String(r.position || "flat").toLowerCase());
    return '<tr>'
      + '<td class="tk-cell"><strong>' + esc(r.ticker) + '</strong><span>' + esc(r.asset_name) + '</span></td>'
      + '<td><span class="ex-tag">' + esc(r.exchange) + '</span></td>'
      + '<td class="num mono">' + fmtPx(px, r.exchange) + '</td>'
      + '<td class="num">' + Number(r.mentions_10d ?? 0) + ' <span class="card-desc">(' + Number(r.sources_used ?? 0) + 's · ' + Number(r.news_10d ?? 0) + 'n)</span></td>'
      + '<td class="sent-cell"><span class="mono">' + (sc >= 0 ? "+" : "") + sc.toFixed(3) + '</span>'
      + '<span class="sent-bar-bg"><span class="sent-bar-fill" style="left:' + bLeft.toFixed(1) + '%;width:' + Math.max(2, bw).toFixed(1) + '%;background:' + bCol + ';"></span></span></td>'
      + '<td><span class="badge ' + dCls + '">' + esc(r.direction) + '</span></td>'
      + '<td><span class="badge ' + pCls + '" title="Signals LONG/SHORT only when XGBoost forecast and sentiment agree">' + esc(r.position) + '</span></td>'
      + '<td class="sr-wrap"><div class="sr-nums">' + fmtPx(s, r.exchange) + ' – ' + fmtPx(res, r.exchange) + '</div>'
      + '<div class="sr-track" title="Current price at ' + pctPos.toFixed(0) + '% of S/R range"><div class="sr-fill" style="width:' + pctPos.toFixed(1) + '%;"></div><div class="sr-dot" style="left:' + pctPos.toFixed(1) + '%;"></div></div></td>'
      + '<td class="num mono"><strong>' + fmtPx(r.pred_close_next, r.exchange) + '</strong><br><span style="font-size:11.5px;color:' + rCol + ';">' + (ret >= 0 ? "+" : "") + ret.toFixed(2) + '%</span></td>'
      + '</tr>';
  }).join("");
}

function renderSentChart() {
  const rows = filteredTickers();
  const el = document.getElementById("sentChart");
  if (!rows.length) { el.innerHTML = '<p class="card-desc">No data.</p>'; return; }
  const w = 540, rowH = 30, padL = 94, padR = 62, padT = 24;
  const h = padT + rows.length * rowH + 10;
  const mid = padL + (w - padL - padR) / 2, half = (w - padL - padR) / 2;
  const parts = [
    '<svg viewBox="0 0 ' + w + ' ' + h + '" class="chart">',
    '<line x1="' + padL + '" y1="' + (padT - 4) + '" x2="' + padL + '" y2="' + (h - 6) + '" stroke="var(--grid)"/>',
    '<line x1="' + (w - padR) + '" y1="' + (padT - 4) + '" x2="' + (w - padR) + '" y2="' + (h - 6) + '" stroke="var(--grid)"/>',
    '<line x1="' + mid + '" y1="' + (padT - 4) + '" x2="' + mid + '" y2="' + (h - 6) + '" stroke="var(--border-strong)" stroke-dasharray="3,3"/>',
    '<text x="' + padL + '" y="12" font-size="10.5" fill="var(--muted)">−1.0</text>',
    '<text x="' + mid + '" y="12" font-size="10.5" fill="var(--muted)" text-anchor="middle">0.0</text>',
    '<text x="' + (w - padR) + '" y="12" font-size="10.5" fill="var(--muted)" text-anchor="end">+1.0</text>',
  ];
  rows.forEach(function(r, i) {
    const y = padT + i * rowH;
    const sc = Math.max(-1, Math.min(1, Number(r.sentiment_score ?? 0)));
    const bw = Math.max(4, Math.abs(sc) * half);
    const bx = sc >= 0 ? mid : mid - bw;
    const col = r.direction === "BULLISH" ? "var(--pos)" : (r.direction === "BEARISH" ? "var(--neg)" : "var(--muted)");
    parts.push('<text x="' + (padL - 10) + '" y="' + (y + 17) + '" font-size="11.5" font-weight="600" text-anchor="end" fill="var(--text)">' + esc(r.ticker) + '</text>');
    parts.push('<rect x="' + bx.toFixed(1) + '" y="' + (y + 5) + '" width="' + bw.toFixed(1) + '" height="17" rx="4" fill="' + col + '"><title>' + esc(r.ticker) + ': ' + sc.toFixed(3) + ' (' + Number(r.mentions_10d ?? 0) + ' mentions)</title></rect>');
    parts.push('<text x="' + (w - padR + 8) + '" y="' + (y + 17) + '" font-size="11" font-weight="700" fill="' + col + '" font-family="ui-monospace,monospace">' + (sc >= 0 ? "+" : "") + sc.toFixed(2) + '</text>');
  });
  parts.push("</svg>");
  el.innerHTML = parts.join("");
}

function renderFeatChart() {
  const el = document.getElementById("featChart");
  const entries = Object.entries((STATE.metrics || {}).top_features || {}).slice(0, 10);
  if (!entries.length) { el.innerHTML = '<p class="card-desc">No feature importance data.</p>'; return; }
  const maxV = Math.max.apply(null, entries.map(function(e) { return e[1]; }).concat([0.01]));
  const w = 540, rowH = 30, padL = 138, padR = 54, padT = 14;
  const h = padT + entries.length * rowH + 10;
  const barW = w - padL - padR;
  const parts = ['<svg viewBox="0 0 ' + w + ' ' + h + '" class="chart">'];
  entries.forEach(function(e, i) {
    const name = e[0], val = Number(e[1]);
    const y = padT + i * rowH;
    const bw = Math.max(4, (val / maxV) * barW);
    parts.push('<text x="' + (padL - 10) + '" y="' + (y + 17) + '" font-size="11" text-anchor="end" fill="var(--text-2)" font-family="ui-monospace,monospace">' + esc(name) + '</text>');
    parts.push('<rect x="' + padL + '" y="' + (y + 5) + '" width="' + barW + '" height="17" rx="4" fill="var(--grid)"/>');
    parts.push('<rect x="' + padL + '" y="' + (y + 5) + '" width="' + bw.toFixed(1) + '" height="17" rx="4" fill="var(--accent)"><title>' + esc(name) + ': ' + val.toFixed(4) + '</title></rect>');
    parts.push('<text x="' + (w - padR + 8) + '" y="' + (y + 17) + '" font-size="11" fill="var(--muted)" font-family="ui-monospace,monospace">' + val.toFixed(3) + '</text>');
  });
  parts.push("</svg>");
  el.innerHTML = parts.join("");
}

function renderOosChart() {
  const el = document.getElementById("oosChart");
  const pts = (STATE.oos || []).filter(function(p) {
    return p.target_ret_next != null && p.pred_ret_next != null && (EX_FILTER === "ALL" || p.exchange === EX_FILTER);
  });
  if (!pts.length) { el.innerHTML = '<p class="card-desc">No OOS predictions.</p>'; return; }
  const w = 1000, h = 270, padL = 54, padR = 24, padT = 18, padB = 40;
  const lim = 6.0;
  const sx = function(v) { return padL + (Math.max(-lim, Math.min(lim, v * 100)) + lim) / (2 * lim) * (w - padL - padR); };
  const sy = function(v) { return h - padB - (Math.max(-lim, Math.min(lim, v * 100)) + lim) / (2 * lim) * (h - padT - padB); };
  const ticks = [-6, -3, 0, 3, 6];
  const grid = ticks.map(function(t) {
    const gx = sx(t / 100).toFixed(1), gy = sy(t / 100).toFixed(1);
    return '<line x1="' + gx + '" y1="' + padT + '" x2="' + gx + '" y2="' + (h - padB) + '" stroke="var(--grid)"/>'
      + '<line x1="' + padL + '" y1="' + gy + '" x2="' + (w - padR) + '" y2="' + gy + '" stroke="var(--grid)"/>'
      + '<text x="' + gx + '" y="' + (h - padB + 16) + '" font-size="10.5" fill="var(--muted)" text-anchor="middle">' + (t > 0 ? "+" : "") + t + '%</text>'
      + '<text x="' + (padL - 8) + '" y="' + (Number(gy) + 4) + '" font-size="10.5" fill="var(--muted)" text-anchor="end">' + (t > 0 ? "+" : "") + t + '%</text>';
  }).join("");
  const circles = pts.map(function(p) {
    const col = p.exchange === "HKEX" ? "var(--accent)" : "var(--krx)";
    return '<circle cx="' + sx(p.target_ret_next).toFixed(1) + '" cy="' + sy(p.pred_ret_next).toFixed(1) + '" r="3" fill="' + col + '" fill-opacity="0.48">'
      + '<title>' + esc(p.ticker) + ' (' + esc(p.date) + ') · Actual: ' + (p.target_ret_next * 100).toFixed(2) + '% · Pred: ' + (p.pred_ret_next * 100).toFixed(2) + '%</title></circle>';
  }).join("");
  el.innerHTML = '<svg viewBox="0 0 ' + w + ' ' + h + '" class="chart">'
    + grid
    + '<line x1="' + padL + '" y1="' + sy(0).toFixed(1) + '" x2="' + (w - padR) + '" y2="' + sy(0).toFixed(1) + '" stroke="var(--border-strong)"/>'
    + '<line x1="' + sx(0).toFixed(1) + '" y1="' + padT + '" x2="' + sx(0).toFixed(1) + '" y2="' + (h - padB) + '" stroke="var(--border-strong)"/>'
    + '<line x1="' + padL + '" y1="' + (h - padB) + '" x2="' + (w - padR) + '" y2="' + padT + '" stroke="var(--muted)" stroke-dasharray="5,5" opacity="0.5"/>'
    + circles
    + '<text x="' + ((padL + w - padR) / 2) + '" y="' + (h - 6) + '" font-size="11" fill="var(--muted)" text-anchor="middle">Actual Next-Day Return (%)</text>'
    + '<text x="14" y="' + ((padT + h - padB) / 2) + '" font-size="11" fill="var(--muted)" text-anchor="middle" transform="rotate(-90 14 ' + ((padT + h - padB) / 2) + ')">Predicted (%)</text>'
    + '</svg>';
}

function renderNews() {
  const el = document.getElementById("newsList");
  const rows = (STATE.news || []).filter(function(n) { return EX_FILTER === "ALL" || n.exchange === EX_FILTER; }).slice(0, 18);
  if (!rows.length) { el.innerHTML = '<li class="card-desc">No news articles loaded.</li>'; return; }
  el.innerHTML = rows.map(function(n) {
    const dt = String(n.timestamp_utc || "").slice(0, 10);
    return '<li class="news-item"><a href="' + esc(n.url) + '" target="_blank" rel="noopener">' + esc(n.title) + '</a>'
      + '<div class="news-meta"><span class="ex-tag">' + esc(n.ticker) + '</span><span>' + esc(n.exchange) + '</span><span>' + esc(dt) + ' UTC</span></div></li>';
  }).join("");
}

function renderAll() {
  const pill = document.getElementById("modelPill");
  if (STATE.model_ready) {
    pill.className = "status-pill";
    pill.innerHTML = '<span class="status-dot"></span>Model Ready';
  } else {
    pill.className = "status-pill warn";
    pill.innerHTML = '<span class="status-dot"></span>Model Missing';
  }
  document.getElementById("retrainBtn").style.display = STATE.allow_retrain ? "inline-flex" : "none";
  renderKPIs(); renderPicks(); renderTable(); renderSentChart(); renderFeatChart(); renderOosChart(); renderNews();
  document.getElementById("memoBox").innerHTML = renderMarkdown(STATE.memo);
  document.getElementById("traceBox").textContent = JSON.stringify(STATE.trace || {}, null, 2);
}

async function loadData() {
  const banner = document.getElementById("errBanner");
  try {
    const res = await fetch("/api/data");
    if (!res.ok) throw new Error("HTTP " + res.status);
    STATE = await res.json();
    banner.style.display = "none";
    renderAll();
  } catch (err) {
    banner.style.display = "block";
    banner.textContent = "Failed to load dashboard data: " + err.message;
  }
}

// Theme toggle
const savedTheme = localStorage.getItem("hs_theme");
if (savedTheme === "dark" || savedTheme === "light") {
  document.documentElement.setAttribute("data-theme", savedTheme);
}
function syncTheme() {
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  document.getElementById("themeBtn").textContent = isDark ? "Light Mode" : "Dark Mode";
}
syncTheme();
document.getElementById("themeBtn").addEventListener("click", function() {
  const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("hs_theme", next);
  syncTheme();
});

// Prompt chips
document.querySelectorAll(".chip").forEach(function(ch) {
  ch.addEventListener("click", function() {
    document.getElementById("goalInput").value = ch.getAttribute("data-q");
    document.getElementById("askForm").dispatchEvent(new Event("submit", { cancelable: true }));
  });
});

// Filters
document.getElementById("exTabs").addEventListener("click", function(e) {
  if (!e.target.matches("button[data-ex]")) return;
  document.querySelectorAll("#exTabs button").forEach(function(b) { b.classList.remove("active"); });
  e.target.classList.add("active");
  EX_FILTER = e.target.getAttribute("data-ex");
  renderTable(); renderSentChart(); renderOosChart(); renderNews();
});
document.getElementById("searchBox").addEventListener("input", function() { renderTable(); renderSentChart(); });
document.getElementById("sortBox").addEventListener("change", function() { renderTable(); renderSentChart(); });

// Ask Agent (saved model only — no retraining)
document.getElementById("askForm").addEventListener("submit", async function(e) {
  e.preventDefault();
  const btn = document.getElementById("askBtn");
  const status = document.getElementById("statusMsg");
  const qaList = document.getElementById("qaList");
  const query = document.getElementById("goalInput").value.trim();
  if (!query) return;
  btn.disabled = true;
  status.className = "ask-status";
  status.innerHTML = '<span class="spinner"></span>Querying saved model (outputs/model.json) — no retraining…';
  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: query }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Query failed");
    const item = document.createElement("div");
    item.className = "qa-item";
    item.innerHTML = '<div class="qa-q"><span>Q: ' + esc(query) + '</span><span>' + esc(data.mode) + ' · retrained: ' + (data.retrained ? "yes" : "no") + '</span></div>'
      + '<div class="qa-a">' + renderMarkdown(data.answer) + '</div>';
    qaList.prepend(item);
    status.textContent = "Answered using saved trained model (zero retraining).";
  } catch (err) {
    status.className = "ask-status err";
    status.textContent = "Error: " + err.message;
  } finally {
    btn.disabled = false;
  }
});

// Explicit Retrain button
document.getElementById("retrainBtn").addEventListener("click", async function() {
  const btn = document.getElementById("retrainBtn");
  const status = document.getElementById("statusMsg");
  const goal = document.getElementById("goalInput").value.trim();
  btn.disabled = true;
  status.className = "ask-status";
  status.innerHTML = '<span class="spinner"></span>Retraining XGBoost on cached data (~15–20s)…';
  try {
    const res = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ goal: goal, offline: true }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Retrain failed");
    await loadData();
    status.textContent = "Model retrained and dashboard refreshed.";
  } catch (err) {
    status.className = "ask-status err";
    status.textContent = "Error: " + err.message;
  } finally {
    btn.disabled = false;
  }
});

loadData();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, content_type: str, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj: Any) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/data":
            self._send_json(HTTPStatus.OK, load_dashboard_payload())
            return
        if path == "/report":
            rp = OUT_DIR / "sentiment_report.html"
            if rp.exists():
                self._send(HTTPStatus.OK, rp.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(HTTPStatus.NOT_FOUND, b"Report not generated yet.", "text/plain; charset=utf-8")
            return
        if path == "/api/csv":
            cp = OUT_DIR / "ticker_snapshot.csv"
            if cp.exists():
                self._send(
                    HTTPStatus.OK,
                    cp.read_bytes(),
                    "text/csv; charset=utf-8",
                    {"Content-Disposition": 'attachment; filename="ticker_snapshot.csv"'},
                )
            else:
                self._send(HTTPStatus.NOT_FOUND, b"CSV not generated yet.", "text/plain; charset=utf-8")
            return
        self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in ("/api/run", "/api/ask"):
            self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain; charset=utf-8")
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
            return

        if path == "/api/ask":
            query = str(body.get("query", "")).strip()
            if not query:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Query cannot be empty."})
                return
            try:
                agent = SentimentPredictionAgent(data_dir=str(DATA_DIR), out_dir=str(OUT_DIR), offline=True)
                self._send_json(HTTPStatus.OK, agent.answer_query(query))
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return

        if not ALLOW_RETRAIN:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Retraining is disabled on this public instance."})
            return

        goal = str(body.get("goal", "")).strip() or "Analyze HKEX and KRX sentiment and predict n+1 prices."
        offline = bool(body.get("offline", True))

        if not RUN_LOCK.acquire(blocking=False):
            self._send_json(HTTPStatus.CONFLICT, {"error": "Agent is already running. Please wait a moment."})
            return
        try:
            agent = SentimentPredictionAgent(data_dir=str(DATA_DIR), out_dir=str(OUT_DIR), offline=offline)
            memo = agent.run(goal)
            self._send_json(HTTPStatus.OK, {"ok": True, "memo": memo})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
        finally:
            RUN_LOCK.release()

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[web] {format % args}")


def main() -> None:
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Dashboard running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()


if __name__ == "__main__":
    main()
