import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

from app.core.config import get_fetch_config, get_data_dirs, EnvConfig
from app.core.constants import RAW_DATA_DIR
from app.core.logger import get_logger

logger = get_logger(__name__)


class MarketDataFetcher:
    """
    Fetches OHLCV market data from yFinance (default) or Alpha Vantage.
    Saves raw data as CSV to data/raw/{symbol}.csv
    """

    def __init__(self):
        self.cfg      = get_fetch_config()
        self.source   = self.cfg.get("source", "yfinance")
        self.interval = self.cfg.get("interval", "1d")
        self.period   = self.cfg.get("period", "5y")
        self.symbols  = self.cfg.get("symbols", [])
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # ─── Public API ───────────────────────────────────────────────────────────

    def fetch(
        self, 
        symbol: str, 
        timeframe: str = "today", 
        period: str = None, 
        start_date: str = None, 
        end_date: str = None,
        use_cache: bool = False
    ) -> pd.DataFrame:
        """Fetch OHLCV data for a single symbol. Returns DataFrame."""
        from app.core.constants import DEFAULT_FETCH_PERIOD
        
        # Start/End dates take precedence over period
        if not start_date and not period:
            period = DEFAULT_FETCH_PERIOD.get(timeframe, self.period)
        
        logger.info(
            f"Fetching market data -> symbol={symbol} timeframe={timeframe} "
            f"period={period if not start_date else 'N/A'} "
            f"start={start_date} end={end_date} source={self.source}"
        )

        if self.source == "yfinance":
            df = self._fetch_yfinance(symbol, period=period, start_date=start_date, end_date=end_date)
        elif self.source == "alpha_vantage":
            df = self._fetch_alpha_vantage(symbol)
        else:
            raise ValueError(f"Unsupported source: {self.source}")

        if df.empty:
            raise ValueError(f"No data returned for symbol: {symbol}")

        df = self._standardize(df, symbol)
        self._save(df, symbol)
        logger.info(f"Fetched {len(df)} rows for {symbol}")
        return df

    def fetch_all(self) -> dict[str, pd.DataFrame]:
        """Fetch data for all symbols defined in pipeline_config.yaml."""
        results = {}
        for symbol in self.symbols:
            try:
                results[symbol] = self.fetch(symbol)
            except Exception as e:
                logger.error(f"Failed to fetch {symbol}: {e}")
        return results

    async def fetch_async(self, symbol: str) -> pd.DataFrame:
        """Async wrapper for use in async contexts."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.fetch, symbol)

    async def fetch_all_async(self) -> dict[str, pd.DataFrame]:
        """Fetch all symbols concurrently."""
        tasks = [self.fetch_async(symbol) for symbol in self.symbols]
        results_list = await asyncio.gather(*tasks, return_exceptions=True)

        results = {}
        for symbol, result in zip(self.symbols, results_list):
            if isinstance(result, Exception):
                logger.error(f"Async fetch failed for {symbol}: {result}")
            else:
                results[symbol] = result
        return results

    def load_cached(self, symbol: str) -> Optional[pd.DataFrame]:
        """Load previously saved raw data from disk."""
        path = RAW_DATA_DIR / f"{symbol}.csv"
        if not path.exists():
            return None
        df = pd.read_csv(path, index_col="date", parse_dates=True)
        logger.debug(f"Loaded cached data for {symbol} ({len(df)} rows)")
        return df

    # ─── Private Fetchers ─────────────────────────────────────────────────────

    def _fetch_yfinance(self, symbol: str, period: str = None, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        try:
            ticker = yf.Ticker(symbol)
            
            # yfinance logic: If start is provided, period is ignored
            if start_date:
                df = ticker.history(
                    start=start_date,
                    end=end_date,
                    interval=self.interval,
                    auto_adjust=True,
                )
            else:
                df = ticker.history(
                    period=period or self.period,
                    interval=self.interval,
                    auto_adjust=True,
                )
            return df
        except Exception as e:
            raise RuntimeError(f"yFinance fetch failed for {symbol}: {e}")

    def _fetch_alpha_vantage(self, symbol: str) -> pd.DataFrame:
        import requests

        api_key = EnvConfig.ALPHA_VANTAGE_KEY
        if not api_key:
            raise ValueError("ALPHA_VANTAGE_KEY not set in .env")

        url = "https://www.alphavantage.co/query"
        params = {
            "function":   "TIME_SERIES_DAILY_ADJUSTED",
            "symbol":     symbol,
            "outputsize": "full",
            "apikey":     api_key,
        }

        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()

        if "Time Series (Daily)" not in data:
            raise ValueError(f"Alpha Vantage error for {symbol}: {data.get('Note', data)}")

        ts = data["Time Series (Daily)"]
        df = pd.DataFrame.from_dict(ts, orient="index")
        df.index = pd.to_datetime(df.index)
        df = df.rename(columns={
            "1. open":             "Open",
            "2. high":             "High",
            "3. low":              "Low",
            "4. close":            "Close",
            "5. adjusted close":   "Adj Close",
            "6. volume":           "Volume",
        })
        df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        df = df.sort_index()
        return df

    # ─── Helpers ──────────────────────────────────────────────────────────────

    def _standardize(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Normalize column names and index."""
        df.index.name = "date"
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]

        # Keep only OHLCV columns
        keep = ["open", "high", "low", "close", "volume"]
        df = df[[c for c in keep if c in df.columns]]
        df["symbol"] = symbol
        df = df.dropna()
        df = df.sort_index()
        return df

    def _save(self, df: pd.DataFrame, symbol: str):
        path = RAW_DATA_DIR / f"{symbol}.csv"
        df.to_csv(path)
        logger.debug(f"Saved raw data -> {path}")
