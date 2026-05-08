import numpy as np
import pandas as pd
from typing import Optional
from app.core.logger import get_logger

logger = get_logger(__name__)


class Backtester:
    """
    Walk-forward backtester for binary market direction signals.

    Strategy:
      - BUY  when signal = UP
      - SELL when signal = DOWN
      - HOLD when signal = HOLD or confidence < threshold

    Metrics computed:
      - Total return, annualized return
      - Sharpe ratio, max drawdown
      - Win rate, profit factor
      - Buy & hold comparison
    """

    TRADING_DAYS_PER_YEAR = 252

    def __init__(
        self,
        initial_capital:      float = 100_000.0,
        confidence_threshold: float = 0.55,
        transaction_cost_pct: float = 0.001,     # 0.1% per trade
        slippage_pct:         float = 0.0005,    # 0.05% slippage
    ):
        self.initial_capital      = initial_capital
        self.confidence_threshold = confidence_threshold
        self.transaction_cost_pct = transaction_cost_pct
        self.slippage_pct         = slippage_pct

    # ─── Public API ───────────────────────────────────────────────────────────

    def run(
        self,
        prices:      pd.Series,
        signals:     np.ndarray,
        confidences: np.ndarray = None,
    ) -> dict:
        """
        Run backtest over price series + signals.

        Args:
            prices:      pd.Series of closing prices indexed by date
            signals:     np.ndarray of 0 (DOWN) or 1 (UP) per day
            confidences: np.ndarray of confidence scores (optional)

        Returns:
            Full backtest report dict
        """
        if len(prices) != len(signals):
            raise ValueError(
                f"prices and signals must be same length: "
                f"{len(prices)} vs {len(signals)}"
            )

        logger.info(
            f"Backtest starting -> "
            f"capital={self.initial_capital:,.0f} "
            f"days={len(prices)} "
            f"cost={self.transaction_cost_pct*100}%"
        )

        trades   = self._simulate(prices, signals, confidences)
        metrics  = self._compute_metrics(trades, prices)

        logger.info(
            f"Backtest complete -> "
            f"total_return={metrics['total_return_pct']}% "
            f"sharpe={metrics['sharpe_ratio']} "
            f"max_dd={metrics['max_drawdown_pct']}%"
        )
        return metrics

    def run_from_dataframe(
        self,
        df:          pd.DataFrame,
        signal_col:  str = "signal",
        price_col:   str = "close",
        conf_col:    str = "confidence",
    ) -> dict:
        """
        Convenience — run backtest from a DataFrame with signal + price columns.
        """
        if price_col not in df.columns:
            raise ValueError(f"Price column '{price_col}' not found in DataFrame")
        if signal_col not in df.columns:
            raise ValueError(f"Signal column '{signal_col}' not found in DataFrame")

        prices      = df[price_col]
        signals     = df[signal_col].values
        confidences = df[conf_col].values if conf_col in df.columns else None

        return self.run(prices, signals, confidences)

    # ─── Private: Simulation ──────────────────────────────────────────────────

    def _simulate(
        self,
        prices:      pd.Series,
        signals:     np.ndarray,
        confidences: np.ndarray = None,
    ) -> pd.DataFrame:
        """
        Simulates trading day by day.
        Returns trade log DataFrame.
        """
        capital   = self.initial_capital
        position  = 0           # shares held
        entry_price = 0.0
        records   = []

        prices_arr = prices.values
        dates      = prices.index

        for i in range(1, len(prices_arr)):
            price      = float(prices_arr[i])
            prev_price = float(prices_arr[i - 1])
            signal     = int(signals[i - 1])
            conf       = float(confidences[i - 1]) if confidences is not None else 1.0
            date       = dates[i]

            action     = "HOLD"
            trade_pnl  = 0.0
            cost       = 0.0

            # ── Confidence gate ───────────────────────────────────────────────
            if conf < self.confidence_threshold:
                signal = -1    # treat as HOLD

            # ── Signal = UP -> BUY ─────────────────────────────────────────────
            if signal == 1 and position == 0:
                cost       = capital * (self.transaction_cost_pct + self.slippage_pct)
                position   = (capital - cost) / price
                entry_price = price
                capital    -= cost
                action      = "BUY"

            # ── Signal = DOWN -> SELL ──────────────────────────────────────────
            elif signal == 0 and position > 0:
                proceeds   = position * price
                cost       = proceeds * (self.transaction_cost_pct + self.slippage_pct)
                trade_pnl  = (price - entry_price) * position - cost
                capital    = position * price - cost
                position   = 0
                entry_price = 0.0
                action      = "SELL"

            # ── Portfolio value ───────────────────────────────────────────────
            portfolio_value = capital + (position * price)

            records.append({
                "date":            date,
                "price":           round(price, 4),
                "signal":          signal,
                "confidence":      round(conf, 4),
                "action":          action,
                "position":        round(position, 4),
                "capital":         round(capital, 4),
                "portfolio_value": round(portfolio_value, 4),
                "trade_pnl":       round(trade_pnl, 4),
                "cost":            round(cost, 4),
            })

        # Close any open position at end
        if position > 0:
            last_price  = float(prices_arr[-1])
            cost        = position * last_price * (self.transaction_cost_pct + self.slippage_pct)
            trade_pnl   = (last_price - entry_price) * position - cost
            capital     = position * last_price - cost
            position    = 0
            records[-1]["action"]          = "SELL (EOD)"
            records[-1]["trade_pnl"]       = round(trade_pnl, 4)
            records[-1]["portfolio_value"] = round(capital, 4)

        return pd.DataFrame(records)

    # ─── Private: Metrics ─────────────────────────────────────────────────────

    def _compute_metrics(
        self,
        trades: pd.DataFrame,
        prices: pd.Series,
    ) -> dict:
        """Compute full performance metrics from trade log."""
        portfolio = trades["portfolio_value"].values
        returns   = np.diff(portfolio) / portfolio[:-1]
        returns   = returns[~np.isnan(returns)]

        # ── Returns ───────────────────────────────────────────────────────────
        final_value   = float(portfolio[-1])
        total_return  = (final_value - self.initial_capital) / self.initial_capital
        n_years       = len(portfolio) / self.TRADING_DAYS_PER_YEAR
        annual_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0

        # ── Risk ──────────────────────────────────────────────────────────────
        volatility    = float(np.std(returns) * np.sqrt(self.TRADING_DAYS_PER_YEAR))
        sharpe        = (
            float(np.mean(returns) / np.std(returns) * np.sqrt(self.TRADING_DAYS_PER_YEAR))
            if np.std(returns) > 0 else 0.0
        )
        max_drawdown  = self._max_drawdown(portfolio)

        # ── Trades ────────────────────────────────────────────────────────────
        sell_trades    = trades[trades["action"].str.contains("SELL")]
        total_trades   = len(sell_trades)
        winning_trades = int((sell_trades["trade_pnl"] > 0).sum())
        losing_trades  = total_trades - winning_trades
        win_rate       = winning_trades / total_trades if total_trades > 0 else 0

        gross_profit   = float(sell_trades[sell_trades["trade_pnl"] > 0]["trade_pnl"].sum())
        gross_loss     = abs(float(sell_trades[sell_trades["trade_pnl"] < 0]["trade_pnl"].sum()))
        profit_factor  = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        # ── Buy & Hold Benchmark ──────────────────────────────────────────────
        bh_return = (float(prices.iloc[-1]) - float(prices.iloc[0])) / float(prices.iloc[0])

        return {
            # Capital
            "initial_capital":    round(self.initial_capital, 2),
            "final_value":        round(final_value, 2),

            # Returns
            "total_return_pct":   round(total_return * 100, 2),
            "annual_return_pct":  round(annual_return * 100, 2),
            "buy_hold_return_pct": round(bh_return * 100, 2),
            "alpha_pct":          round((total_return - bh_return) * 100, 2),

            # Risk
            "volatility_annual":  round(volatility * 100, 2),
            "sharpe_ratio":       round(sharpe, 4),
            "max_drawdown_pct":   round(max_drawdown * 100, 2),

            # Trades
            "total_trades":       total_trades,
            "winning_trades":     winning_trades,
            "losing_trades":      losing_trades,
            "win_rate_pct":       round(win_rate * 100, 2),
            "profit_factor":      round(profit_factor, 4),
            "total_costs":        round(float(trades["cost"].sum()), 2),

            # Trade log
            "trade_log":          trades.to_dict(orient="records"),
        }

    def _max_drawdown(self, portfolio: np.ndarray) -> float:
        """Computes maximum peak-to-trough drawdown."""
        peak     = np.maximum.accumulate(portfolio)
        drawdown = (portfolio - peak) / peak
        return float(drawdown.min())
