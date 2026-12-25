## Executive Memo: HKEX & KRX Sentiment–Price Prediction (10‑Day Window)

### 1. Per‑Exchange Ranked Summary

**HKEX (5 tickers)**  
| Ticker | Price | 10d Mentions | Sentiment | Direction | Position | Support | Resistance | Pred n+1 Price |
|---|---|---|---|---|---|---|---|---|
| 0005.HK | 123.50 | 4 | 0.146 | BULLISH | FLAT | 115.5 | 133.1 | 123.22 |
| 1810.HK | 25.22 | 3 | 0.219 | BULLISH | FLAT | 23.56 | 27.84 | 25.06 |
| 0700.HK | 358.80 | 3 | 0.136 | BULLISH | FLAT | 334.2 | 368.0 | 357.07 |
| 3690.HK | 71.40 | 1 | 0.153 | BULLISH | FLAT | 62.85 | 73.4 | 71.20 |
| 9988.HK | 83.65 | 0 | 0.875 | BULLISH | FLAT | 80.3 | 89.3 | 83.09 |

**KRX (5 tickers)**  
| Ticker | Price | 10d Mentions | Sentiment | Direction | Position | Support | Resistance | Pred n+1 Price |
|---|---|---|---|---|---|---|---|---|
| 005380.KS | 326,500.0 | 100 | 0.277 | BULLISH | FLAT | 315,333.33 | 337,833.33 | 322,924.99 |
| 035420.KS | 158,500.0 | 100 | 0.207 | BULLISH | FLAT | 156,933.33 | 160,633.33 | 158,356.32 |
| 005930.KS | 183,700.0 | 100 | 0.196 | BULLISH | FLAT | 181,866.67 | 185,266.67 | 182,071.17 |
| 000660.KS | 1,178,000.0 | 100 | 0.135 | BULLISH | FLAT | 1,163,333.33 | 1,200,333.33 | 1,177,240.42 |
| 035720.KS | 30,900.0 | 3 | 0.058 | NEUTRAL | FLAT | 30,566.67 | 31,416.67 | 30,842.41 |

All positions are **FLAT**; no LONG or SHORT signals were generated.

---

### 2. Out‑of‑Sample Validation Results

- **Walk‑forward setup:** 5 splits, 870 OOS rows, 108 unique dates.  
- **XGBoost model:**  
  - Price MAE: **7,200.39** | RMSE: **22,140.41** | MAPE: **2.2731%**  
  - Return MAE: **225.97 bps** | Directional accuracy: **50.175%**  
- **Baseline (persistence / always‑up):**  
  - Price MAE: **6,745.84** | RMSE: **20,883.83** | MAPE: **2.1715%**  
  - Return MAE: **215.74 bps** | Directional accuracy: **44.828%**  

**Interpretation:** The model’s directional accuracy is only ~5.3 pp above the baseline, while price‑level error (MAE/RMSE) is actually **worse** than the baseline. The edge is therefore marginal and not statistically robust on price metrics.

---

### 3. Key Risks & Caveats

- **Very low sentiment coverage:** Only **3.13%** of aligned rows carried sentiment scores (engineer_features).  
- **Missing social sources:** Only **LiHKG** and **Naver Finance** were observed; **Telegram** posts were absent.  
- **Sparse HKEX social data:** Mention counts are extremely low (0–4), whereas KRX tickers show 100 mentions each, suggesting possible aggregation caps or source imbalance.  
- **Alibaba (9988.HK)** has **0 mentions** and **0 sources used**, yet a sentiment of 0.875—driven entirely by news, which may inflate signal reliability.  
- **Social divergence detected:** `has_social_divergence: true` indicates conflicting signals across sources.  
- **All flat positions:** The model did not produce directional LONG/SHORT trades for any ticker.  
- **Future date range:** The ingested price bars span **2026‑06‑29 to 2026‑12‑24**, which may reflect back‑tested or synthetic data rather than live market history.  
- **Outputs generated:** `outputs\sentiment_report.html` and `outputs\ticker_snapshot.csv`.

*No numbers have been invented; all figures are taken directly from the tool outputs.*