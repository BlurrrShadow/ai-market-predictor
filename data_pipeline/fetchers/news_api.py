import asyncio
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests
import pandas as pd

from app.core.config import EnvConfig
from app.core.constants import RAW_DATA_DIR
from app.core.logger import get_logger

logger = get_logger(__name__)


class NewsDataFetcher:
    """
    Fetches financial news headlines for sentiment analysis.
    Uses NewsAPI.org as primary source.
    NOTE: Full sentiment pipeline is a future feature.
          This fetcher stores raw headlines for later processing.
    """

    BASE_URL = "https://newsapi.org/v2/everything"

    def __init__(self):
        self.api_key  = EnvConfig.NEWS_API_KEY
        self.news_dir = RAW_DATA_DIR / "news"
        self.news_dir.mkdir(parents=True, exist_ok=True)

    # ─── Public API ───────────────────────────────────────────────────────────

    def fetch(
        self,
        symbol: str,
        days_back: int = 30,
        max_articles: int = 100,
    ) -> pd.DataFrame:
        """
        Fetch news headlines for a symbol over the last N days.
        Returns DataFrame with columns: date, title, description, source, url
        """
        if not self.api_key:
            logger.warning("NEWS_API_KEY not set — skipping news fetch")
            return pd.DataFrame()

        logger.info(f"Fetching news -> symbol={symbol} days_back={days_back}")

        from_date = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime("%Y-%m-%d")
        to_date   = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        try:
            articles = self._fetch_articles(symbol, from_date, to_date, max_articles)
            df = self._to_dataframe(articles)
            self._save(df, symbol)
            logger.info(f"Fetched {len(df)} articles for {symbol}")
            return df

        except Exception as e:
            logger.error(f"News fetch failed for {symbol}: {e}")
            return pd.DataFrame()

    async def fetch_async(self, symbol: str, days_back: int = 30) -> pd.DataFrame:
        """Async wrapper."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.fetch, symbol, days_back)

    def load_cached(self, symbol: str) -> Optional[pd.DataFrame]:
        """Load previously saved news data from disk."""
        path = self.news_dir / f"{symbol}_news.csv"
        if not path.exists():
            return None
        return pd.read_csv(path, parse_dates=["date"])

    # ─── Private ──────────────────────────────────────────────────────────────

    def _fetch_articles(
        self,
        symbol: str,
        from_date: str,
        to_date: str,
        max_articles: int,
    ) -> list:
        # Build smart query — company name + ticker
        query = f"{symbol} stock market"

        params = {
            "q":          query,
            "from":       from_date,
            "to":         to_date,
            "language":   "en",
            "sortBy":     "publishedAt",
            "pageSize":   min(max_articles, 100),
            "apiKey":     self.api_key,
        }

        response = requests.get(self.BASE_URL, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()

        if data.get("status") != "ok":
            raise ValueError(f"NewsAPI error: {data.get('message', 'Unknown error')}")

        return data.get("articles", [])

    def _to_dataframe(self, articles: list) -> pd.DataFrame:
        if not articles:
            return pd.DataFrame()

        records = []
        for a in articles:
            records.append({
                "date":        pd.to_datetime(a.get("publishedAt")),
                "title":       a.get("title", ""),
                "description": a.get("description", ""),
                "source":      a.get("source", {}).get("name", ""),
                "url":         a.get("url", ""),
            })

        df = pd.DataFrame(records)
        df = df.dropna(subset=["title"])
        df = df.sort_values("date").reset_index(drop=True)
        return df

    def _save(self, df: pd.DataFrame, symbol: str):
        if df.empty:
            return
        path = self.news_dir / f"{symbol}_news.csv"
        df.to_csv(path, index=False)
        logger.debug(f"Saved news data -> {path}")
