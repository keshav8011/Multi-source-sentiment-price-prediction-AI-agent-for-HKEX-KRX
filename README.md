# Multi-Source Sentiment Price Prediction Agent

A Python project for the AI Agents Developer assessment at
CrowdWisdomTrading. It combines social posts, financial news,
and historical prices to forecast the next trading period
for HKEX and KRX equities.

## Pipeline
1. Collect social posts and news.
2. Align timestamps with price bars.
3. Build sentiment and price features.
4. Train and evaluate an XGBoost model chronologically.
5. Generate predictions and a visual report.

## Data coverage
| Exchange | Five tickers | Social sources | Collection dates |
| --- | --- | --- | --- |
| HKEX | [tickers] | [source 1, source 2] | [dates] |
| KRX | [tickers] | [source 1, source 2] | [dates] |

## Setup
Install dependencies:
`pip install -r requirements.txt`

Copy `.env.example` to `.env` and add your own API keys.
Never commit `.env` or publish tokens.

## Run
[Exact command to run the pipeline]
[Exact command to launch the dashboard]

## Apify actors
| Source | Actor ID |
| --- | --- |
| [source] | [actor ID] |

## Evaluation
- Prediction horizon: [next trading day or bar interval]
- Validation: [walk-forward split dates]
- XGBoost MAE: [value]
- Last-close baseline MAE: [value]

## Example report
[Link to a report or screenshot in outputs/]

## Limitations
[Missing data, source access restrictions, and forecast limitations]

## Credits
[StockNet citation, if its data or code was used]
