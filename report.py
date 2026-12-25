from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _svg_sentiment_bars(df: pd.DataFrame) -> str:
    if df.empty:
        return "<p class='muted'>No data</p>"
    w, row_h, pad_l, pad_r, pad_t = 680, 34, 150, 95, 22
    h = pad_t + len(df) * row_h + 18
    mid = pad_l + (w - pad_l - pad_r) / 2
    half_bar = (w - pad_l - pad_r) / 2

    lines = [
        f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="Sentiment score by ticker">',
        f'<line x1="{mid}" y1="{pad_t - 6}" x2="{mid}" y2="{h - 10}" stroke="#94a3b8" stroke-dasharray="3,3" />',
        f'<text x="{mid}" y="12" text-anchor="middle" class="axis">0.00</text>',
        f'<text x="{pad_l}" y="12" text-anchor="start" class="axis">-1.00 Bearish</text>',
        f'<text x="{w - pad_r}" y="12" text-anchor="end" class="axis">+1.00 Bullish</text>',
    ]
    for i, r in enumerate(df.itertuples(index=False)):
        y = pad_t + i * row_h
        score = float(np.clip(r.sentiment_score, -1.0, 1.0))
        bw = abs(score) * half_bar
        bx = mid if score >= 0 else mid - bw
        color = "#16a34a" if r.direction == "BULLISH" else ("#dc2626" if r.direction == "BEARISH" else "#64748b")
        label = html.escape(f"{r.ticker} ({int(r.mentions_10d)})")
        lines.append(f'<text x="{pad_l - 8}" y="{y + 18}" text-anchor="end" class="lbl">{label}</text>')
        lines.append(f'<rect x="{bx:.1f}" y="{y + 6}" width="{max(bw, 2):.1f}" height="18" rx="4" fill="{color}" />')
        lines.append(f'<text x="{w - pad_r + 8}" y="{y + 19}" class="val" fill="{color}">{score:+.2f}</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def _svg_oos_scatter(oos_df: pd.DataFrame) -> str:
    if oos_df.empty:
        return "<p class='muted'>No OOS predictions</p>"
    w, h, pad = 680, 260, 44
    sample = oos_df.dropna(subset=["target_ret_next", "pred_ret_next"]).copy()
    x = sample["target_ret_next"].to_numpy() * 100.0
    y = sample["pred_ret_next"].to_numpy() * 100.0
    x_lim = max(float(np.nanpercentile(np.abs(x), 98)), 1.0)
    y_lim = max(float(np.nanpercentile(np.abs(y), 98)), 1.0)
    lim = max(x_lim, y_lim)

    def sx(v: float) -> float:
        return pad + (np.clip(v, -lim, lim) + lim) / (2 * lim) * (w - 2 * pad)

    def sy(v: float) -> float:
        return h - pad - (np.clip(v, -lim, lim) + lim) / (2 * lim) * (h - 2 * pad)

    pts = []
    for xi, yi, ex in zip(x, y, sample["exchange"]):
        col = "#2563eb" if ex == "HKEX" else "#7c3aed"
        pts.append(f'<circle cx="{sx(xi):.1f}" cy="{sy(yi):.1f}" r="2.6" fill="{col}" fill-opacity="0.45" />')

    return "\n".join([
        f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="Out-of-sample actual vs predicted returns">',
        f'<line x1="{pad}" y1="{sy(0):.1f}" x2="{w - pad}" y2="{sy(0):.1f}" stroke="#cbd5e1" />',
        f'<line x1="{sx(0):.1f}" y1="{pad}" x2="{sx(0):.1f}" y2="{h - pad}" stroke="#cbd5e1" />',
        f'<line x1="{pad}" y1="{h - pad}" x2="{w - pad}" y2="{pad}" stroke="#94a3b8" stroke-dasharray="4,4" />',
        *pts,
        f'<text x="{w / 2}" y="{h - 10}" text-anchor="middle" class="axis">Actual Next-Day Return (%)</text>',
        f'<text x="14" y="{h / 2}" text-anchor="middle" transform="rotate(-90 14 {h / 2})" class="axis">Predicted (%)</text>',
        f'<text x="{w - pad}" y="18" text-anchor="end" class="axis">Blue: HKEX | Purple: KRX | Range: ±{lim:.1f}%</text>',
        "</svg>",
    ])


def _exchange_section(exchange: str, snap_df: pd.DataFrame, news_df: pd.DataFrame) -> str:
    sub = snap_df[snap_df["exchange"] == exchange].sort_values(
        ["mentions_10d", "sentiment_score"], ascending=[False, False]
    )
    ccy = "HK$" if exchange == "HKEX" else "₩"
    rows = []
    for r in sub.itertuples(index=False):
        dir_cls = r.direction.lower()
        pos_cls = r.position.lower()
        ret_pct = float(r.pred_ret_next) * 100.0 if pd.notna(r.pred_ret_next) else 0.0
        rows.append(
            f"<tr>"
            f"<td><strong>{html.escape(r.ticker)}</strong><div class='sub'>{html.escape(r.asset_name)}</div></td>"
            f"<td>{ccy}{r.current_price:,.2f}</td>"
            f"<td>{int(r.mentions_10d)} <span class='sub'>({int(r.sources_used)} src, {int(r.news_10d)} news)</span></td>"
            f"<td class='mono'>{r.sentiment_score:+.3f}</td>"
            f"<td><span class='badge {dir_cls}'>{html.escape(r.direction)}</span></td>"
            f"<td><span class='badge {pos_cls}'>{html.escape(r.position)}</span></td>"
            f"<td class='mono'>{ccy}{r.support:,.2f} / {ccy}{r.resistance:,.2f}</td>"
            f"<td class='mono'><strong>{ccy}{r.pred_close_next:,.2f}</strong> <span class='sub'>({ret_pct:+.2f}%)</span></td>"
            f"</tr>"
        )

    headlines = []
    if not news_df.empty:
        ex_news = news_df[news_df["exchange"] == exchange].head(6)
        for n in ex_news.itertuples(index=False):
            title = html.escape(str(n.title or n.text[:90]))
            url = html.escape(str(n.url or "#"))
            headlines.append(f"<li><span class='mono'>{html.escape(n.ticker)}</span> · <a href='{url}' target='_blank' rel='noopener'>{title}</a></li>")
    news_html = f"<ul class='news'>{''.join(headlines)}</ul>" if headlines else "<p class='muted'>No news articles ingested.</p>"

    return f"""
    <section class="card">
      <h2>{html.escape(exchange)} — Ranked by Social Mentions &amp; Sentiment</h2>
      {_svg_sentiment_bars(sub)}
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Ticker / Asset</th><th>Price</th><th>Mentions (10d)</th>
              <th>Sentiment</th><th>Direction</th><th>Position</th>
              <th>Support / Resistance</th><th>Predicted n+1</th>
            </tr>
          </thead>
          <tbody>{''.join(rows)}</tbody>
        </table>
      </div>
      <h3>Recent News Highlights</h3>
      {news_html}
    </section>
    """


def generate_report(
    snapshot_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    news_df: pd.DataFrame,
    metrics: dict[str, Any],
    out_path: str = "outputs/sentiment_report.html",
) -> Path:
    xgb_m = metrics["oos_xgboost"]
    base_m = metrics["oos_naive_baseline"]
    feat_items = "".join(
        f"<li><span class='mono'>{html.escape(k)}</span>: {v:.4f}</li>"
        for k, v in metrics.get("top_features", {}).items()
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Hang Seng &amp; KRX Sentiment Price Prediction Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 24px; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  header {{ margin-bottom: 20px; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; }}
  h2 {{ margin: 0 0 12px; font-size: 18px; }}
  h3 {{ margin: 16px 0 8px; font-size: 14px; color: #334155; }}
  .muted, .sub {{ color: #64748b; font-size: 12px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; }}
  .kpi .k {{ font-size: 12px; color: #64748b; }}
  .kpi .v {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 18px; margin-bottom: 18px; }}
  .chart {{ width: 100%; height: auto; display: block; margin-bottom: 12px; }}
  .axis {{ font-size: 11px; fill: #64748b; }}
  .lbl {{ font-size: 12px; fill: #0f172a; font-weight: 600; }}
  .val {{ font-size: 12px; font-weight: 700; font-family: ui-monospace, monospace; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 9px 8px; border-bottom: 1px solid #e2e8f0; }}
  th {{ font-size: 11px; text-transform: uppercase; color: #64748b; letter-spacing: 0.03em; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, monospace; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; display: inline-block; }}
  .bullish, .long {{ background: #dcfce7; color: #166534; }}
  .bearish, .short {{ background: #fee2e2; color: #991b1b; }}
  .neutral, .flat {{ background: #e2e8f0; color: #334155; }}
  .news {{ margin: 0; padding-left: 18px; font-size: 13px; line-height: 1.6; }}
  .feats {{ columns: 2; margin: 0; padding-left: 18px; font-size: 13px; line-height: 1.6; }}
  a {{ color: #2563eb; text-decoration: none; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Hang Seng (HKEX) &amp; KRX Sentiment Price Prediction Report</h1>
    <div class="muted">Sources: LIHKG + Telegram (HKEX), Naver Finance + Telegram (KRX), Exa/Tavily News, Yahoo Finance OHLCV (UTC aligned) | Model: XGBoost Walk-Forward ({len(metrics['folds'])} folds)</div>
  </header>

  <section class="grid">
    <div class="kpi"><div class="k">OOS Directional Accuracy</div><div class="v">{xgb_m['directional_acc_pct']:.1f}%</div><div class="sub">Always-up baseline: {base_m['directional_acc_pct']:.1f}%</div></div>
    <div class="kpi"><div class="k">OOS Return MAE (bps)</div><div class="v">{xgb_m['ret_mae_bps']:.1f}</div><div class="sub">Naive baseline: {base_m['ret_mae_bps']:.1f} bps</div></div>
    <div class="kpi"><div class="k">OOS Price MAPE</div><div class="v">{xgb_m['price_mape_pct']:.2f}%</div><div class="sub">Naive baseline: {base_m['price_mape_pct']:.2f}%</div></div>
    <div class="kpi"><div class="k">OOS Observations</div><div class="v">{metrics['n_oos_rows']:,}</div><div class="sub">{metrics['n_unique_dates']} trading dates</div></div>
  </section>

  {_exchange_section("HKEX", snapshot_df, news_df)}
  {_exchange_section("KRX", snapshot_df, news_df)}

  <section class="card">
    <h2>Out-of-Sample Validation — Actual vs. Predicted Next-Day Return</h2>
    {_svg_oos_scatter(oos_df)}
    <h3>Top 10 Feature Importances</h3>
    <ul class="feats">{feat_items}</ul>
  </section>
</div>
</body>
</html>"""

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(page, encoding="utf-8")
    return p
