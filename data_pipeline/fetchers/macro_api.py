import asyncio
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import requests

from app.core.config import EnvConfig
from app.core.constants import RAW_DATA_DIR
from app.core.logger import get_logger

logger = get_logger(__name__)


class MacroDataFetcher:
    """
    Fetches macroeconomic indicators:
      - Fed Funds Rate
      - CPI (Inflation)
      - GDP Growth
      - Unemployment Rate
      - Treasury Yields (10Y, 2Y)
      - VIX (Fear Index)

    Uses FRED API (St. Louis Fed) — free, no key needed for basic use.
    NOTE: Full macro integration is a future feature.
    """

    FRED_BASE_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

    # FRED series IDs for key macro indicators
    FRED_SERIES = {
        "fed_funds_rate":    "FEDFUNDS",
        "cpi":               "CPIAUCSL",
        "gdp_growth":        "A191RL1Q225SBEA",
        "unemployment_rate": "UNRATE",
        "treasury_10y":      "DGS10",
        "treasury_2y":       "DGS2",
        "vix":               "VIXCLS",
    }

    def __init__(self):
        self.macro_dir = RAW_DATA_DIR / "macro"
        self.macro_dir.mkdir(parents=True, exist_ok=True)

    # ─── Public API ───────────────────────────────────────────────────────────

    def fetch(self, indicator: str) -> pd.DataFrame:
        """
        Fetch a single macro indicator by name.
        indicator: one of FRED_SERIES keys e.g. 'vix', 'cpi'
        """
        if indicator not in self.FRED_SERIES:
            raise ValueError(
                f"Unknown indicator: {indicator}. "
                f"Available: {list(self.FRED_SERIES.keys())}"
            )

        series_id = self.FRED_SERIES[indicator]
        logger.info(f"Fetching macro indicator -> {indicator} (FRED: {series_id})")

        try:
            df = self._fetch_fred(series_id, indicator)
            self._save(df, indicator)
            logger.info(f"Fetched {len(df)} rows for {indicator}")
            return df
        except Exception as e:
            logger.error(f"Macro fetch failed for {indicator}: {e}")
            return pd.DataFrame()

    def fetch_all(self) -> dict[str, pd.DataFrame]:
        """Fetch all macro indicators."""
        results = {}
        for indicator in self.FRED_SERIES:
            results[indicator] = self.fetch(indicator)
        return results

    async def fetch_async(self, indicator: str) -> pd.DataFrame:
        """Async wrapper."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.fetch, indicator)

    async def fetch_all_async(self) -> dict[str, pd.DataFrame]:
        """Fetch all macro indicators concurrently."""
        tasks = [self.fetch_async(ind) for ind in self.FRED_SERIES]
        results_list = await asyncio.gather(*tasks, return_exceptions=True)

        results = {}
        for indicator, result in zip(self.FRED_SERIES.keys(), results_list):
            if isinstance(result, Exception):
                logger.error(f"Async macro fetch failed for {indicator}: {result}")
                results[indicator] = pd.DataFrame()
            else:
                results[indicator] = result
        return results

    def load_cached(self, indicator: str) -> Optional[pd.DataFrame]:
        """Load previously saved macro data from disk."""
        path = self.macro_dir / f"{indicator}.csv"
        if not path.exists():
            return None
        return pd.read_csv(path, index_col="date", parse_dates=True)

    def load_all_cached(self) -> dict[str, pd.DataFrame]:
        """Load all cached macro indicators."""
        return {
            ind: self.load_cached(ind)
            for ind in self.FRED_SERIES
            if self.load_cached(ind) is not None
        }

    def get_latest_snapshot(self) -> dict[str, float]:
        """
        Returns latest value of each macro indicator as a flat dict.
        Useful for injecting macro context into feature vectors.
        """
        snapshot = {}
        for indicator in self.FRED_SERIES:
            df = self.load_cached(indicator)
            if df is not None and not df.empty:
                latest = df["value"].dropna().iloc[-1]
                snapshot[indicator] = round(float(latest), 4)
            else:
                snapshot[indicator] = 0.0
        return snapshot

    # ─── Private ──────────────────────────────────────────────────────────────

    def _fetch_fred(self, series_id: str, indicator: str) -> pd.DataFrame:
        params = {"id": series_id}
        response = requests.get(
            self.FRED_BASE_URL,
            params=params,
            timeout=30,
        )
        response.raise_for_status()

        from io import StringIO
        df = pd.read_csv(StringIO(response.text))
        df.columns = ["date", "value"]
        df["date"]     = pd.to_datetime(df["date"])
        df["value"]    = pd.to_numeric(df["value"], errors="coerce")
        df["indicator"] = indicator
        df = df.set_index("date").sort_index()
        df = df.dropna(subset=["value"])
        return df

    def _save(self, df: pd.DataFrame, indicator: str):
        if df.empty:
            return
        path = self.macro_dir / f"{indicator}.csv"
        df.to_csv(path)
        logger.debug(f"Saved macro data -> {path}")
