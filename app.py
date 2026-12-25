from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agent import SentimentPredictionAgent

DATA_DIR = Path("data")
OUT_DIR = Path("outputs")

st.set_page_config(
    page_title="HengSeng Sentiment AI — HKEX & KRX",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _sync_streamlit_secrets() -> None:
    """Expose Streamlit Cloud secrets to os.environ so agent.py/ingest.py work unchanged."""
    try:
        for k, v in st.secrets.items():
            if isinstance(v, (str, int, float, bool)):
                os.environ.setdefault(str(k), str(v))
    except Exception:
        pass


_sync_streamlit_secrets()
ALLOW_RETRAIN = os.getenv("ALLOW_RETRAIN", "true").strip().lower() in ("1", "true", "yes")

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1320px; }
      div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 12px 15px;
      }
      .pick-card {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 12px 15px;
      }
      .pick-tag { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em; opacity: 0.72; font-weight: 600; }
      .pick-main { display: flex; justify-content: space-between; align-items: baseline; margin-top: 4px; }
      .pick-tk { font-size: 1.08rem; font-weight: 700; }
      .pick-sub { font-size: 0.78rem; opacity: 0.75; margin-top: 3px; }
      .news-card {
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 10px;
        padding: 10px 14px;
        margin-bottom: 8px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _fmt_price(val: Any, exchange: str) -> str:
    if pd.isna(val):
        return "—"
    v = float(val)
    return f"₩{v:,.0f}" if exchange == "KRX" else f"HK${v:,.2f}"


def load_artifacts() -> dict[str, Any]:
    return {
        "snap": _read_csv(OUT_DIR / "ticker_snapshot.csv"),
        "oos": _read_csv(OUT_DIR / "oos_predictions.csv"),
        "news": _read_csv(DATA_DIR / "news.csv"),
        "social": _read_csv(DATA_DIR / "social_posts.csv"),
        "metrics": _read_json(OUT_DIR / "metrics.json"),
        "trace": _read_json(OUT_DIR / "agent_trace.json"),
        "memo": _read_text(OUT_DIR / "agent_memo.md"),
        "report_html": _read_text(OUT_DIR / "sentiment_report.html"),
        "model_ready": (OUT_DIR / "model.json").exists(),
    }


def make_sentiment_chart(df: pd.DataFrame) -> go.Figure:
    sub = df.sort_values("sentiment_score", ascending=True)
    colors = [
        "#10b981" if d == "BULLISH" else ("#ef4444" if d == "BEARISH" else "#64748b")
        for d in sub["direction"]
    ]
    fig = go.Figure(
        go.Bar(
            x=sub["sentiment_score"],
            y=sub["ticker"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}" for v in sub["sentiment_score"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Sentiment: %{x:+.3f}<br>Mentions (10d): %{customdata[0]}<br>Direction: %{customdata[1]}<extra></extra>",
            customdata=list(zip(sub["mentions_10d"], sub["direction"])),
        )
    )
    fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="#94a3b8")
    fig.update_layout(
        title="Sentiment Score by Ticker (−1 Bearish to +1 Bullish)",
        xaxis=dict(range=[-1.05, 1.05], title="Weighted Sentiment (65% Social + 35% News)"),
        yaxis=dict(title=""),
        height=360,
        margin=dict(l=10, r=20, t=42, b=36),
    )
    return fig


def make_feature_chart(top_features: dict[str, float]) -> go.Figure:
    items = sorted(top_features.items(), key=lambda x: x[1])
    fig = go.Figure(
        go.Bar(
            x=[v for _, v in items],
            y=[k for k, _ in items],
            orientation="h",
            marker_color="#2563eb",
            text=[f"{v:.3f}" for _, v in items],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Top XGBoost Feature Importances",
        xaxis=dict(title="Gain / Weight Importance"),
        yaxis=dict(title=""),
        height=360,
        margin=dict(l=10, r=24, t=42, b=36),
    )
    return fig


def make_oos_chart(oos_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for ex, col in [("HKEX", "#2563eb"), ("KRX", "#7c3aed")]:
        sub = oos_df[oos_df["exchange"] == ex].dropna(subset=["target_ret_next", "pred_ret_next"])
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=(sub["target_ret_next"] * 100).clip(-8, 8),
                y=(sub["pred_ret_next"] * 100).clip(-8, 8),
                mode="markers",
                name=ex,
                marker=dict(size=6, color=col, opacity=0.55),
                customdata=list(zip(sub["ticker"], sub["date"], sub["target_ret_next"] * 100, sub["pred_ret_next"] * 100)),
                hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]})<br>Actual: %{customdata[2]:+.2f}%<br>Predicted: %{customdata[3]:+.2f}%<extra></extra>",
            )
        )
    fig.add_shape(type="line", x0=-6, y0=-6, x1=6, y1=6, line=dict(color="#94a3b8", dash="dash", width=1.5))
    fig.update_layout(
        title="Out-of-Sample Walk-Forward: Actual vs. Predicted Next-Day Return (%)",
        xaxis=dict(title="Actual Next-Day Return (%)", range=[-6.5, 6.5], zeroline=True),
        yaxis=dict(title="Predicted Return (%)", range=[-6.5, 6.5], zeroline=True),
        height=380,
        margin=dict(l=10, r=20, t=42, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def ask_saved_model(query: str) -> None:
    with st.spinner("Querying saved model (`outputs/model.json`) — zero retraining…"):
        agent = SentimentPredictionAgent(data_dir=str(DATA_DIR), out_dir=str(OUT_DIR), offline=True)
        res = agent.answer_query(query)
    st.session_state["qa_history"].insert(
        0,
        {
            "query": query,
            "answer": res["answer"],
            "mode": res["mode"],
            "retrained": res["retrained"],
        },
    )


def main() -> None:
    if "qa_history" not in st.session_state:
        st.session_state["qa_history"] = []

    data = load_artifacts()
    snap: pd.DataFrame = data["snap"]
    oos: pd.DataFrame = data["oos"]
    news: pd.DataFrame = data["news"]
    social: pd.DataFrame = data["social"]
    metrics: dict[str, Any] = data["metrics"]
    sources = sorted(social["source"].dropna().unique().tolist()) if not social.empty and "source" in social.columns else []

    # --- Sidebar ---
    with st.sidebar:
        st.markdown("## 📈 HengSeng AI")
        st.caption("HKEX & KRX Sentiment Price Prediction Agent · Apify + Exa + XGBoost")
        if data["model_ready"]:
            st.success("Model Ready (`outputs/model.json`)\n\nQueries reuse saved model (no retraining).")
        else:
            st.warning("No saved model yet. Run training below or add `data/` + `outputs/`.")

        st.divider()
        ex_filter = st.radio("Exchange", ["All", "HKEX", "KRX"], horizontal=True)
        search_q = st.text_input("Filter ticker or name", placeholder="e.g. 0700, Samsung…")
        sort_by = st.selectbox(
            "Sort tickers by",
            ["Social Mentions (10d)", "Sentiment Score", "Predicted Return %"],
        )

        st.divider()
        if not snap.empty:
            st.download_button(
                "⬇️ Download Snapshot CSV",
                data=snap.to_csv(index=False).encode("utf-8"),
                file_name="ticker_snapshot.csv",
                mime="text/csv",
                use_container_width=True,
            )
        if data["report_html"]:
            st.download_button(
                "⬇️ Download Static HTML Report",
                data=data["report_html"].encode("utf-8"),
                file_name="sentiment_report.html",
                mime="text/html",
                use_container_width=True,
            )

        if ALLOW_RETRAIN:
            st.divider()
            with st.expander("Admin: Retrain Model"):
                offline_mode = st.checkbox("Use cached CSVs (fast, free)", value=True)
                if st.button("Retrain XGBoost", use_container_width=True):
                    with st.spinner("Running full AI Agent & retraining model…"):
                        agent = SentimentPredictionAgent(data_dir=str(DATA_DIR), out_dir=str(OUT_DIR), offline=offline_mode)
                        agent.run("Refresh HKEX and KRX sentiment model and report.")
                    st.success("Model retrained!")
                    st.rerun()

    # --- Header ---
    st.title("HengSeng Sentiment Price Prediction Agent")
    st.caption(
        "Multi-source retail & news sentiment (LIHKG, Naver Finance, Telegram + Exa.com) "
        "aligned in UTC with 5-fold expanding walk-forward XGBoost validation."
    )

    # --- Ask the AI Agent (saved model only) ---
    with st.container(border=True):
        st.subheader("Ask the AI Agent")
        st.caption("Instant inference using the already-trained `outputs/model.json` — zero retraining per query.")

        chip_cols = st.columns(4)
        quick_prompts = [
            ("Strongest vs weakest n+1", "Which HKEX and KRX stocks look strongest and weakest for n+1?"),
            ("Tencent vs Samsung", "Compare 0700.HK Tencent and 005930.KS Samsung price, sentiment, and support/resistance."),
            ("Why are positions FLAT?", "Why are the positions currently FLAT even when sentiment is bullish?"),
            ("Model accuracy check", "Give an honest summary of the out-of-sample validation metrics vs naive baselines."),
        ]
        for col, (label, prompt) in zip(chip_cols, quick_prompts):
            if col.button(label, use_container_width=True):
                try:
                    ask_saved_model(prompt)
                except Exception as exc:
                    st.error(f"Query failed: {exc}")

        with st.form("ask_form", clear_on_submit=False):
            q_col, b_col = st.columns([5, 1])
            user_query = q_col.text_input(
                "Ask a question",
                placeholder="e.g., What is Samsung's predicted n+1 price and support/resistance?",
                label_visibility="collapsed",
            )
            submitted = b_col.form_submit_button("Ask Agent", type="primary", use_container_width=True)
        if submitted and user_query.strip():
            try:
                ask_saved_model(user_query.strip())
            except Exception as exc:
                st.error(f"Query failed: {exc}")

        for item in st.session_state["qa_history"][:5]:
            with st.chat_message("user"):
                st.write(item["query"])
            with st.chat_message("assistant"):
                st.markdown(item["answer"])
                st.caption(f"Source: `{item['mode']}` · retrained: `{item['retrained']}`")

    if snap.empty:
        st.info("No prediction snapshot found yet. Enable `Admin: Retrain Model` in the sidebar or deploy with `data/` and `outputs/`.")
        return

    # --- KPI Metrics ---
    xgb_m = metrics.get("oos_xgboost", {})
    base_m = metrics.get("oos_naive_baseline", {})
    dir_acc = xgb_m.get("directional_acc_pct")
    dir_base = base_m.get("directional_acc_pct")
    dir_delta = f"{dir_acc - dir_base:+.1f} pp vs baseline" if (dir_acc is not None and dir_base is not None) else None

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("OOS Directional Acc", f"{dir_acc:.1f}%" if dir_acc is not None else "—", dir_delta)
    k2.metric(
        "OOS Return MAE",
        f"{xgb_m['ret_mae_bps']:.1f} bps" if "ret_mae_bps" in xgb_m else "—",
        f"Base: {base_m['ret_mae_bps']:.1f} bps" if "ret_mae_bps" in base_m else None,
        delta_color="off",
    )
    k3.metric(
        "OOS Price MAPE",
        f"{xgb_m['price_mape_pct']:.2f}%" if "price_mape_pct" in xgb_m else "—",
        f"Base: {base_m['price_mape_pct']:.2f}%" if "price_mape_pct" in base_m else None,
        delta_color="off",
    )
    k4.metric("Ingested Data", f"{len(social)} / {len(news)}", ", ".join(sources) or "news only", delta_color="off")
    k5.metric(
        "OOS Sample",
        f"{metrics.get('n_oos_rows', 0)} rows",
        f"{metrics.get('n_unique_dates', 0)} dates · {metrics.get('sentiment_coverage_pct', 0):.1f}% sent",
        delta_color="off",
    )

    # --- Highlight Pick Cards ---
    st.markdown("")
    p_cols = st.columns(4)
    picks = [
        ("Best Forecast · HKEX", snap[snap["exchange"] == "HKEX"].sort_values("pred_ret_next", ascending=False).head(1)),
        ("Best Forecast · KRX", snap[snap["exchange"] == "KRX"].sort_values("pred_ret_next", ascending=False).head(1)),
        ("Highest Sentiment", snap.sort_values("sentiment_score", ascending=False).head(1)),
        ("Most Mentioned (10d)", snap.sort_values("mentions_10d", ascending=False).head(1)),
    ]
    for col, (tag, row_df) in zip(p_cols, picks):
        if row_df.empty:
            continue
        r = row_df.iloc[0]
        ret = float(r["pred_ret_next"]) * 100
        ret_col = "#10b981" if ret >= 0 else "#ef4444"
        col.markdown(
            f"""
            <div class="pick-card">
              <div class="pick-tag">{tag}</div>
              <div class="pick-main">
                <span class="pick-tk">{r['ticker']}</span>
                <span style="color:{ret_col};font-weight:700;font-family:monospace;">{ret:+.2f}%</span>
              </div>
              <div class="pick-sub">{r['asset_name']} · Sent {r['sentiment_score']:+.3f} · {int(r['mentions_10d'])} mentions</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --- Apply sidebar filters ---
    filtered = snap.copy()
    if ex_filter != "All":
        filtered = filtered[filtered["exchange"] == ex_filter]
    if search_q.strip():
        q = search_q.strip().lower()
        filtered = filtered[
            filtered["ticker"].str.lower().str.contains(q, na=False)
            | filtered["asset_name"].str.lower().str.contains(q, na=False)
        ]
    if sort_by == "Sentiment Score":
        filtered = filtered.sort_values("sentiment_score", ascending=False)
    elif sort_by == "Predicted Return %":
        filtered = filtered.sort_values("pred_ret_next", ascending=False)
    else:
        filtered = filtered.sort_values(["mentions_10d", "sentiment_score"], ascending=[False, False])

    # --- Tabs ---
    st.markdown("")
    tab_ov, tab_oos, tab_memo, tab_news = st.tabs(
        ["📊 Overview & Charts", "📈 Out-of-Sample Validation", "📝 Executive Memo & Trace", "📰 Recent News"]
    )

    with tab_ov:
        if filtered.empty:
            st.warning("No tickers match the current filter.")
        else:
            disp = pd.DataFrame({
                "Ticker": filtered["ticker"],
                "Asset": filtered["asset_name"],
                "Exchange": filtered["exchange"],
                "Price": [_fmt_price(p, ex) for p, ex in zip(filtered["current_price"], filtered["exchange"])],
                "Mentions (10d)": filtered["mentions_10d"].astype(int),
                "Sources": filtered["sources_used"].astype(int),
                "News (10d)": filtered["news_10d"].astype(int),
                "Sentiment": filtered["sentiment_score"].round(3),
                "Direction": filtered["direction"],
                "Position": filtered["position"],
                "Support / Resistance": [
                    f"{_fmt_price(s, ex)} / {_fmt_price(r, ex)}"
                    for s, r, ex in zip(filtered["support"], filtered["resistance"], filtered["exchange"])
                ],
                "Pred n+1 Close": [_fmt_price(p, ex) for p, ex in zip(filtered["pred_close_next"], filtered["exchange"])],
                "Pred Return %": (filtered["pred_ret_next"] * 100).round(2),
            })
            st.dataframe(
                disp,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Sentiment": st.column_config.NumberColumn(format="%+.3f"),
                    "Pred Return %": st.column_config.NumberColumn(format="%+.2f%%"),
                },
            )
            c1, c2 = st.columns(2)
            c1.plotly_chart(make_sentiment_chart(filtered), use_container_width=True)
            if metrics.get("top_features"):
                c2.plotly_chart(make_feature_chart(metrics["top_features"]), use_container_width=True)

    with tab_oos:
        oos_f = oos if ex_filter == "All" else oos[oos["exchange"] == ex_filter]
        if oos_f.empty:
            st.info("No out-of-sample predictions found.")
        else:
            st.plotly_chart(make_oos_chart(oos_f), use_container_width=True)
        if metrics.get("folds"):
            st.markdown("#### Walk-Forward Fold Breakdown")
            folds_df = pd.DataFrame(metrics["folds"])[
                ["fold", "test_start", "test_end", "n_rows", "directional_acc_pct", "ret_mae_bps", "price_mape_pct"]
            ].rename(
                columns={
                    "fold": "Fold",
                    "test_start": "Test Start",
                    "test_end": "Test End",
                    "n_rows": "Rows",
                    "directional_acc_pct": "Dir Acc %",
                    "ret_mae_bps": "Ret MAE (bps)",
                    "price_mape_pct": "Price MAPE %",
                }
            )
            st.dataframe(folds_df, use_container_width=True, hide_index=True)

    with tab_memo:
        if data["memo"]:
            st.markdown(data["memo"])
        else:
            st.info("No executive memo yet.")
        with st.expander("Inspect Agent Tool-Call Trace (`outputs/agent_trace.json`)"):
            st.json(data["trace"])

    with tab_news:
        news_f = news if ex_filter == "All" else news[news["exchange"] == ex_filter]
        if news_f.empty:
            st.info("No news articles ingested.")
        else:
            for r in news_f.head(25).itertuples(index=False):
                dt = str(getattr(r, "timestamp_utc", ""))[:10]
                title = getattr(r, "title", "") or str(getattr(r, "text", ""))[:100]
                url = getattr(r, "url", "#")
                st.markdown(
                    f"""<div class="news-card">
                      <strong>[{r.ticker}]</strong> <a href="{url}" target="_blank" rel="noopener">{title}</a>
                      <div style="font-size:0.78rem;opacity:0.7;margin-top:3px;">{r.exchange} · {dt} UTC · Exa.com</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

    st.divider()
    st.caption("HengSeng Sentiment Price Prediction Agent · Research & internship assessment app — not financial advice.")


if __name__ == "__main__":
    main()
