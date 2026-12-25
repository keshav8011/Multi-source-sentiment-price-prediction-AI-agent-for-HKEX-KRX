from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from features import build_feature_table, build_ticker_snapshot
from ingest import ingest_all, load_dotenv
from report import generate_report
from Trained_model import predict_with_saved_model, train_and_predict

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "ingest_market_data",
            "description": "Fetch last 10 days of social posts (Apify: LIHKG, Naver Finance, Telegram), recent news (Exa/Tavily), and OHLCV price bars (Yahoo Finance), all UTC-aligned. Set use_cache=true to load existing CSVs from data_dir.",
            "parameters": {
                "type": "object",
                "properties": {"use_cache": {"type": "boolean"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "engineer_features",
            "description": "Align social posts, news, and OHLCV bars in UTC; score multilingual sentiment (EN/ZH/KO); compute engagement-weighted sentiment, technical indicators, and pivot/20d support & resistance levels.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "train_and_validate_model",
            "description": "Train XGBoost to predict next-day (n+1) return and price using expanding-window walk-forward out-of-sample validation by date. Compares against persistence and always-up baselines.",
            "parameters": {
                "type": "object",
                "properties": {"n_splits": {"type": "integer", "minimum": 3, "maximum": 10}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_visual_report",
            "description": "Rank HKEX and KRX tickers by social mentions, sentiment score, and direction; compute LONG/SHORT/FLAT positions; and write outputs/sentiment_report.html and outputs/ticker_snapshot.csv.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]

SYSTEM_PROMPT = """You are the Hang Seng (HKEX) & KRX Sentiment Price Prediction AI Agent.
Execute your tools in order to complete the research workflow:
1. ingest_market_data (respect whether offline cache was requested)
2. engineer_features
3. train_and_validate_model
4. generate_visual_report

After inspecting the real tool outputs, write a concise executive markdown memo covering:
- Per-exchange ranked summary (HKEX & KRX): ticker, price, mentions, sentiment, direction, position, support/resistance, predicted n+1 price
- Out-of-sample validation results vs. baselines (be honest if edge is small or data coverage is partial)
- Key risks/caveats observed in the actual tool outputs (e.g., missing sources, low sentiment coverage)
Never invent numbers that did not appear in tool outputs."""


class SentimentPredictionAgent:
    def __init__(self, data_dir: str = "data", out_dir: str = "outputs", offline: bool = False) -> None:
        self.data_dir = Path(data_dir)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.offline = offline

        self.prices_df = pd.DataFrame()
        self.social_df = pd.DataFrame()
        self.news_df = pd.DataFrame()
        self.features_df = pd.DataFrame()
        self.oos_df = pd.DataFrame()
        self.latest_preds = pd.DataFrame()
        self.snapshot_df = pd.DataFrame()
        self.metrics: dict[str, Any] = {}
        self.report_path: Path | None = None
        self.trace: list[dict[str, Any]] = []

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "ingest_market_data":
            use_cache = bool(args.get("use_cache", self.offline)) or self.offline
            if use_cache:
                s_path = self.data_dir / "social_posts.csv"
                n_path = self.data_dir / "news.csv"
                p_path = self.data_dir / "prices.csv"
                self.social_df = pd.read_csv(s_path) if s_path.exists() else pd.DataFrame()
                self.news_df = pd.read_csv(n_path) if n_path.exists() else pd.DataFrame()
                self.prices_df = pd.read_csv(p_path)
            else:
                self.social_df, self.news_df, self.prices_df = ingest_all(str(self.data_dir))
            sources = sorted(self.social_df["source"].dropna().unique().tolist()) if not self.social_df.empty else []
            ex_counts = self.prices_df.groupby("exchange")["ticker"].nunique().to_dict() if not self.prices_df.empty else {}
            return {
                "mode": "cache" if use_cache else "live",
                "price_rows": int(len(self.prices_df)),
                "tickers_per_exchange": ex_counts,
                "social_posts": int(len(self.social_df)),
                "social_sources_observed": sources,
                "news_articles": int(len(self.news_df)),
            }

        if name == "engineer_features":
            if self.prices_df.empty:
                return {"error": "Run ingest_market_data first."}
            self.features_df = build_feature_table(self.prices_df, self.social_df, self.news_df)
            self.features_df.to_csv(self.out_dir / "features.csv", index=False)
            sent_cov = float(self.features_df["combined_sent"].notna().mean() * 100.0)
            return {
                "rows": int(len(self.features_df)),
                "columns": int(self.features_df.shape[1]),
                "date_min": str(self.features_df["date"].min()),
                "date_max": str(self.features_df["date"].max()),
                "sentiment_coverage_pct": round(sent_cov, 2),
                "has_social_divergence": bool(self.features_df["source_divergence"].notna().any()),
            }

        if name == "train_and_validate_model":
            if self.features_df.empty:
                return {"error": "Run engineer_features first."}
            n_splits = int(args.get("n_splits", 5))
            self.oos_df, self.latest_preds, self.metrics = train_and_predict(
                self.features_df, out_dir=str(self.out_dir), n_splits=n_splits
            )
            return {
                "n_splits": n_splits,
                "n_oos_rows": self.metrics["n_oos_rows"],
                "n_unique_dates": self.metrics["n_unique_dates"],
                "oos_xgboost": {k: round(v, 4) for k, v in self.metrics["oos_xgboost"].items()},
                "oos_baseline": {k: round(v, 4) for k, v in self.metrics["oos_naive_baseline"].items()},
                "top_features": self.metrics["top_features"],
            }

        if name == "generate_visual_report":
            if self.latest_preds.empty:
                return {"error": "Run train_and_validate_model first."}
            self.snapshot_df = build_ticker_snapshot(
                self.features_df, self.latest_preds, self.news_df, self.social_df
            )
            self.snapshot_df.to_csv(self.out_dir / "ticker_snapshot.csv", index=False)
            self.report_path = generate_report(
                self.snapshot_df,
                self.oos_df,
                self.news_df,
                self.metrics,
                out_path=str(self.out_dir / "sentiment_report.html"),
            )
            summary_rows = [
                {
                    "exchange": r.exchange,
                    "ticker": r.ticker,
                    "asset_name": r.asset_name,
                    "price": round(float(r.current_price), 2),
                    "mentions_10d": int(r.mentions_10d),
                    "sources_used": int(r.sources_used),
                    "news_10d": int(r.news_10d),
                    "sentiment": round(float(r.sentiment_score), 3),
                    "direction": r.direction,
                    "position": r.position,
                    "support": round(float(r.support), 2),
                    "resistance": round(float(r.resistance), 2),
                    "pred_close_next": round(float(r.pred_close_next), 2),
                    "pred_ret_pct": round(float(r.pred_ret_next) * 100.0, 2),
                }
                for r in self.snapshot_df.itertuples(index=False)
            ]
            return {"report_path": str(self.report_path), "rankings": summary_rows}

        return {"error": f"Unknown tool: {name}"}

    def _llm_chat(self, messages: list[dict[str, Any]], base_url: str, api_key: str, model: str) -> dict[str, Any]:
        url = f"{base_url.rstrip('/')}/chat/completions"
        payload = {"model": model, "messages": messages, "tools": TOOL_SCHEMAS, "tool_choice": "auto", "temperature": 0.1}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _record(self, step: str, args: dict[str, Any], result: dict[str, Any]) -> None:
        self.trace.append(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "tool": step,
                "args": args,
                "result": result,
            }
        )
        print(f"[agent] {step}({args}) -> {json.dumps(result, ensure_ascii=False)[:260]}")

    def _build_grounded_memo(self) -> str:
        xgb_m = self.metrics["oos_xgboost"]
        base_m = self.metrics["oos_naive_baseline"]
        dir_edge = xgb_m["directional_acc_pct"] - base_m["directional_acc_pct"]
        lines = [
            "# Hang Seng (HKEX) & KRX Sentiment Agent Memo",
            "",
            f"- Generated (UTC): `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}`",
            f"- Mode: `{'offline cache' if self.offline else 'live scrape'}`",
            f"- Visual Report: `{self.report_path}`",
            "",
            "## Out-of-Sample Validation Summary",
            f"- Walk-forward folds: `{len(self.metrics['folds'])}` across `{self.metrics['n_unique_dates']}` trading dates (`{self.metrics['n_oos_rows']}` OOS rows)",
            f"- XGBoost Directional Accuracy: **{xgb_m['directional_acc_pct']:.2f}%** vs. always-up baseline **{base_m['directional_acc_pct']:.2f}%** ({dir_edge:+.2f} pp)",
            f"- XGBoost Return MAE: **{xgb_m['ret_mae_bps']:.1f} bps** vs. persistence **{base_m['ret_mae_bps']:.1f} bps**",
            f"- XGBoost Price MAPE: **{xgb_m['price_mape_pct']:.2f}%** vs. persistence **{base_m['price_mape_pct']:.2f}%**",
            f"- Sentiment coverage across labeled history: **{self.metrics['sentiment_coverage_pct']:.1f}%**",
            "",
        ]
        for ex in ("HKEX", "KRX"):
            ccy = "HK$" if ex == "HKEX" else "₩"
            sub = self.snapshot_df[self.snapshot_df["exchange"] == ex].sort_values(
                ["mentions_10d", "sentiment_score"], ascending=[False, False]
            )
            lines.extend([
                f"## {ex} Rankings (by Social Mentions & Sentiment)",
                "| Ticker | Asset | Price | Mentions | Sentiment | Direction | Position | Support / Resistance | Pred n+1 |",
                "| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- | ---: |",
            ])
            for r in sub.itertuples(index=False):
                lines.append(
                    f"| `{r.ticker}` | {r.asset_name} | {ccy}{r.current_price:,.2f} | "
                    f"{int(r.mentions_10d)} ({int(r.sources_used)} src) | {r.sentiment_score:+.3f} | "
                    f"{r.direction} | {r.position} | {ccy}{r.support:,.2f} / {ccy}{r.resistance:,.2f} | "
                    f"{ccy}{r.pred_close_next:,.2f} ({r.pred_ret_next * 100:+.2f}%) |"
                )
            lines.append("")

        lines.extend([
            "## Diagnostics & Caveats",
            "- Only the most recent 10 days of social/news sentiment are scraped per assignment scope; older OHLCV bars stay `NaN` (handled natively by XGBoost).",
            "- Validate scraped sources directly in `data/social_posts.csv` and `data/news.csv` before acting on signals.",
        ])
        return "\n".join(lines)

    def _llm_answer(self, messages: list[dict[str, Any]], base_url: str, api_key: str, model: str) -> str:
        url = f"{base_url.rstrip('/')}/chat/completions"
        payload = {"model": model, "messages": messages, "temperature": 0.2}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return (data["choices"][0]["message"].get("content") or "").strip()

    def _deterministic_answer(self, query: str, rows: list[dict[str, Any]]) -> str:
        q = query.lower()
        matched = [
            r for r in rows
            if r["ticker"].lower() in q
            or r["asset_name"].lower() in q
            or r["ticker"].split(".")[0].lower() in q
            or (r["exchange"].lower() in q)
        ]
        target = matched or rows
        lines = ["Answer from saved model (`outputs/model.json`, no retraining):"]
        for r in target:
            ccy = "HK$" if r["exchange"] == "HKEX" else "₩"
            lines.append(
                f"- **{r['ticker']} ({r['asset_name']})**: Price {ccy}{r['price']:,.2f} | "
                f"Pred n+1 {ccy}{r['pred_close_next']:,.2f} ({r['pred_ret_pct']:+.2f}%) | "
                f"Sentiment {r['sentiment']:+.3f} ({r['direction']}, {r['mentions_10d']} mentions) | "
                f"Position: {r['position']} | S/R: {ccy}{r['support']:,.2f} / {ccy}{r['resistance']:,.2f}"
            )
        return "\n".join(lines)

    def answer_query(self, query: str) -> dict[str, Any]:
        """Answer a user query using ONLY the saved trained model (outputs/model.json) — never retrains if present."""
        load_dotenv()
        model_path = self.out_dir / "model.json"
        retrained = False

        if not model_path.exists():
            # First-time bootstrap only: train once and persist outputs/model.json
            self.run("Initial one-time training for HKEX & KRX sentiment model.")
            retrained = True

        # Load cached data & features (no live scrape, no retraining)
        s_path, n_path, p_path = self.data_dir / "social_posts.csv", self.data_dir / "news.csv", self.data_dir / "prices.csv"
        f_path, m_path = self.out_dir / "features.csv", self.out_dir / "metrics.json"
        self.social_df = pd.read_csv(s_path) if s_path.exists() else pd.DataFrame()
        self.news_df = pd.read_csv(n_path) if n_path.exists() else pd.DataFrame()
        self.prices_df = pd.read_csv(p_path) if p_path.exists() else pd.DataFrame()
        if f_path.exists():
            self.features_df = pd.read_csv(f_path)
        else:
            self.features_df = build_feature_table(self.prices_df, self.social_df, self.news_df)
            self.features_df.to_csv(f_path, index=False)
        self.metrics = json.loads(m_path.read_text(encoding="utf-8")) if m_path.exists() else {}

        # Run inference ONLY using the saved trained model
        self.latest_preds = predict_with_saved_model(self.features_df, model_path=str(model_path))
        self.snapshot_df = build_ticker_snapshot(self.features_df, self.latest_preds, self.news_df, self.social_df)

        rows = [
            {
                "exchange": r.exchange,
                "ticker": r.ticker,
                "asset_name": r.asset_name,
                "price": round(float(r.current_price), 2),
                "mentions_10d": int(r.mentions_10d),
                "sources_used": int(r.sources_used),
                "news_10d": int(r.news_10d),
                "sentiment": round(float(r.sentiment_score), 3),
                "direction": r.direction,
                "position": r.position,
                "support": round(float(r.support), 2),
                "resistance": round(float(r.resistance), 2),
                "pred_close_next": round(float(r.pred_close_next), 2),
                "pred_ret_pct": round(float(r.pred_ret_next) * 100.0, 2),
            }
            for r in self.snapshot_df.itertuples(index=False)
        ]

        api_key = os.getenv("LLM_API_KEY", "").strip()
        base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip()
        model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()

        answer = ""
        mode = "saved_model:deterministic"
        if api_key:
            context = {
                "model_file": str(model_path),
                "retrained": retrained,
                "oos_xgboost": self.metrics.get("oos_xgboost", {}),
                "oos_baseline": self.metrics.get("oos_naive_baseline", {}),
                "tickers": rows,
                "recent_news": (
                    self.news_df[["ticker", "title", "timestamp_utc"]].head(20).to_dict(orient="records")
                    if not self.news_df.empty else []
                ),
            }
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are the HKEX & KRX Sentiment Price Prediction Assistant. "
                        "Answer the user's question concisely using ONLY the provided predictions from the already-trained "
                        "XGBoost model (outputs/model.json). Include ticker, price, predicted n+1 price/return, sentiment, "
                        "direction, position, and support/resistance when relevant. Never invent numbers or unlisted tickers; "
                        "if the user asks about a ticker not in the list, politely say which 10 HKEX/KRX tickers are supported."
                    ),
                },
                {
                    "role": "user",
                    "content": f"User question: {query}\n\nSaved model predictions & context:\n{json.dumps(context, ensure_ascii=False)}",
                },
            ]
            try:
                answer = self._llm_answer(messages, base_url, api_key, model)
                mode = f"saved_model:{model}"
            except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError) as exc:
                print(f"[agent] Query LLM call failed ({exc}); using deterministic summary.")

        if not answer:
            answer = self._deterministic_answer(query, rows)

        return {"answer": answer, "mode": mode, "retrained": retrained, "tickers": rows}

    def run(self, goal: str, max_turns: int = 8) -> str:
        load_dotenv()
        api_key = os.getenv("LLM_API_KEY", "").strip()
        base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip()
        model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()

        memo = ""
        mode = "deterministic"

        if api_key:
            mode = f"llm:{model}"
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{goal}\nUse use_cache={str(self.offline).lower()} for ingest_market_data."},
            ]
            try:
                for _ in range(max_turns):
                    resp = self._llm_chat(messages, base_url, api_key, model)
                    msg = resp["choices"][0]["message"]
                    messages.append(msg)
                    tool_calls = msg.get("tool_calls") or []
                    if not tool_calls:
                        memo = (msg.get("content") or "").strip()
                        break
                    for tc in tool_calls:
                        fn_name = tc["function"]["name"]
                        fn_args = json.loads(tc["function"].get("arguments") or "{}")
                        result = self._call_tool(fn_name, fn_args)
                        self._record(fn_name, fn_args, result)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "name": fn_name,
                                "content": json.dumps(result, ensure_ascii=False),
                            }
                        )
            except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError) as exc:
                print(f"[agent] LLM loop failed ({exc}); falling back to deterministic orchestration.")
                mode = "deterministic_fallback"

        # Guarantee all required pipeline steps complete even without an LLM key or on partial LLM stop
        if self.prices_df.empty:
            self._record("ingest_market_data", {"use_cache": self.offline}, self._call_tool("ingest_market_data", {"use_cache": self.offline}))
        if self.prices_df.empty:
            raise RuntimeError("No price bars ingested; check network access or data/prices.csv.")
        if self.features_df.empty:
            self._record("engineer_features", {}, self._call_tool("engineer_features", {}))
        if self.latest_preds.empty:
            self._record("train_and_validate_model", {"n_splits": 5}, self._call_tool("train_and_validate_model", {"n_splits": 5}))
        if self.report_path is None:
            self._record("generate_visual_report", {}, self._call_tool("generate_visual_report", {}))
        if not memo:
            memo = self._build_grounded_memo()

        memo_path = self.out_dir / "agent_memo.md"
        trace_path = self.out_dir / "agent_trace.json"
        memo_path.write_text(memo, encoding="utf-8")
        trace_path.write_text(json.dumps({"mode": mode, "goal": goal, "steps": self.trace}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[agent] Done ({mode}). Memo -> {memo_path} | Trace -> {trace_path} | Report -> {self.report_path}")
        return memo


def main() -> None:
    parser = argparse.ArgumentParser(description="Tool-calling AI Agent for HKEX & KRX Sentiment Price Prediction")
    parser.add_argument("--data-dir", default="data", help="Directory for ingested/cached CSV files")
    parser.add_argument("--out-dir", default="outputs", help="Directory for report, memo, trace, and model")
    parser.add_argument("--offline", action="store_true", help="Reuse cached CSVs in --data-dir instead of live scraping")
    parser.add_argument("--ask", help="Answer a user query using ONLY the saved trained model (outputs/model.json) without retraining")
    parser.add_argument(
        "--goal",
        default="Analyze HKEX and KRX retail & news sentiment over the last 10 days, predict n+1 prices with out-of-sample validation, and produce the ranked visual report and executive memo.",
        help="Goal instruction when training/running the full pipeline",
    )
    args = parser.parse_args()

    agent = SentimentPredictionAgent(data_dir=args.data_dir, out_dir=args.out_dir, offline=args.offline)
    if args.ask:
        res = agent.answer_query(args.ask)
        print(f"[{res['mode']} | retrained={res['retrained']}]\n{res['answer']}")
    else:
        agent.run(args.goal)


if __name__ == "__main__":
    main()
