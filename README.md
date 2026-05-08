# Predox — ML-Based Stock Prediction and Decision Support System

> **BUY / HOLD / AVOID signals for Indian equities using multi-timeframe machine learning.**

Predox is a machine learning-based decision support system for Indian equity markets (NSE).
It does NOT predict prices. It predicts directional movement — up or down — across multiple
time horizons and synthesises those predictions into a single actionable signal.

---

## What it does

- Generates **BUY / HOLD / AVOID** signals for NSE-listed stocks
- Runs predictions across **5 timeframes**: today, weekly, monthly, quarterly, yearly
- Combines outputs using a **weighted alignment score**:
  - 40% model confidence
  - 35% cross-timeframe agreement
  - 25% sector alignment
- Defaults to **HOLD** when confidence is below 0.55 — never forces a signal
- Tracks prediction history with outcome resolution in a persistent database

---

## Models

| Timeframe | Model    | Why                                           |
|-----------|----------|-----------------------------------------------|
| Today     | XGBoost  | Fast, strong on tabular momentum features     |
| Weekly    | LSTM     | Sequence context over 20-day lookback         |
| Monthly   | LSTM     | Longer-horizon trend patterns                 |
| Quarterly | LSTM     | Structural cycle learning                     |
| Yearly    | LSTM     | Long-run regime behaviour                     |

---

## Key Technical Decisions

| Decision | Why |
|----------|-----|
| Per-symbol sequence construction | Prevents cross-stock data contamination in global training |
| Train-only scaling + scaler persistence | Eliminates leakage at training and deployment boundary |
| Walk-forward cross-validation | Correct for time-series — no future data in training folds |
| Cyclical sin/cos time encoding | Preserves calendar adjacency (Dec/Jan, Mon/Fri) |
| Universal Brain (global model) | Trains across all stocks with symbol_id + sector_id features |
| Confidence threshold (0.55) | Filters weak signals before alignment scoring |

---

## System Architecture

`
yfinance / FRED API
        |
   Data Pipeline
   (clean → indicators → trend features → timeframe features)
        |
   Model Layer
   (XGBoost for daily | LSTM for weekly/monthly/quarterly/yearly)
        |
   Alignment Service
   (confidence × 0.40 + timeframe_agreement × 0.35 + sector_alignment × 0.25)
        |
   Decision Engine → BUY / HOLD / AVOID
        |
   FastAPI REST API  ←→  Redis Cache  ←→  SQLite / PostgreSQL
        |
   Celery Workers (background retraining + pipeline)
`

---

## Performance (Simulation: 2026-05-04, 59 samples, 8 sectors)

| Industry     | Daily Acc | Weekly Acc | Monthly Acc |
|--------------|-----------|------------|-------------|
| Banking      | 60.00%    | 30.00%     | 100.00%     |
| Energy/Power | 75.00%    | 50.00%     | 66.67%      |
| Metals       | 85.71%    | 14.29%     | 85.71%      |
| Auto         | 83.33%    | 66.67%     | 83.33%      |
| IT           | 42.86%    | 28.57%     | 57.14%      |
| Pharma       | 85.71%    | 57.14%     | 28.57%      |
| Consumption  | 62.50%    | 50.00%     | 100.00%     |
| Indices      | 100.00%   | 50.00%     | 100.00%     |
| **OVERALL**  | **74.26%**| **43.33%** | **77.68%**  |

---

## Feature Categories

- **Momentum**: RSI, MACD, Williams %R, Stochastic, ROC
- **Trend**: EMA cross, lag returns (1/3/5/10/20 day), regression slope
- **Volatility**: Bollinger Bands, ATR, ATR%
- **Volume**: OBV, VWAP, volume ratio, price-volume divergence
- **Candlestick**: body size, wick ratios, doji detection
- **Time**: sin/cos encoding of month, day-of-week, quarter
- **Context**: symbol_id, sector_id (for universal model)

Total features before pruning: ~99 per timeframe
After timeframe-specific pruning: 40–99 depending on horizon

---

## Getting Started

### Prerequisites
- Python 3.11+
- Docker + Docker Compose (for full stack)
- Redis (for caching and Celery)

### Quick Start

`ash
# Clone and enter project
git clone <repo-url>
cd ai-market-predictor

# Copy environment config
cp .env.example .env
# Edit .env with your API keys (yfinance is free, FRED API key optional)

# Run with Docker
docker compose up -d

# OR run locally
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
`

### Run the Pipeline + Training

`ash
# Fetch data and engineer features
python scripts/run_pipeline.py --symbol RELIANCE.NS --timeframe today

# Train a model
python scripts/train_model.py --symbol RELIANCE.NS --timeframe today

# Run backtest
python scripts/backtest.py --symbol RELIANCE.NS --timeframe monthly --save
`

### Get a Prediction

`ash
curl http://localhost:8000/api/v1/predict/RELIANCE.NS
`

---

## Project Structure

`
ai-market-predictor/
├── app/                    # FastAPI application
│   ├── core/               # Config, constants, logger
│   ├── services/           # PredictionService, AlignmentService, ModelLoader
│   └── routers/            # API routes
├── data_pipeline/          # Data fetching and feature engineering
│   ├── fetchers/           # yfinance, FRED, news API
│   ├── processors/         # Data cleaner
│   └── feature_engineering/ # Indicators, trend, timeframe features
├── models/
│   ├── architectures/      # LSTM, Transformer definitions
│   ├── training/           # Training logic, walk-forward CV
│   ├── inference/          # Prediction engine
│   └── saved/              # Trained model weights (v2/)
├── workers/                # Celery tasks (training, pipeline, scheduler)
├── evaluation/             # Backtester, metrics, performance report
├── monitoring/             # Drift detection (KS test, PSI, CUSUM)
├── storage/                # Database models and CRUD
├── scripts/                # CLI tools (train, backtest, pipeline)
├── configs/                # YAML configuration files
└── docker/                 # Dockerfile and compose config
`

---

## Configuration

All behaviour is controlled via configs/:

- market_config.yaml — active market, symbols, schedule timings
- model_config.yaml — model architectures, hyperparameters, timeframe-model mapping
- pi_config.yaml — confidence thresholds, cache TTLs
- eatures_config.yaml — feature engineering parameters

Switching between Indian equities and other markets (crypto, US) only requires
changing ctive_market in market_config.yaml.

---

## Monitoring

The system includes a monitoring/ module with:

- **Feature drift**: Kolmogorov-Smirnov test + Population Stability Index (PSI)
- **Prediction drift**: Distribution shift in model output probabilities
- **Performance drift**: CUSUM-based accuracy degradation detection

Drift detection runs via the Celery scheduler every hour.

---

## Limitations

- Weekly predictions are weaker than daily/monthly (avg 43% in simulation)
- No awareness of macroeconomic shocks without historical precedent
- Outcome auto-resolution (comparing predictions to actual future prices) is
  implemented in schema but not yet fully automated
- Currently covers NSE equities only

---

## Future Scope

- Market regime classification (trend/sideways/volatile) using ADX/VIX context
- Automated recursive feature selection (SHAP-based, per training run)
- Sentiment scoring from financial news headlines (NewsDataFetcher is ready)
- End-to-end shadow model promotion pipeline

---

## Tech Stack

Python 3.11 | FastAPI | PyTorch | XGBoost | scikit-learn | SQLAlchemy | Redis | Celery | Docker | yfinance | pandas | numpy

---

*Developed as BCA Semester VI Major Project — Birla Institute of Technology, 2026*
