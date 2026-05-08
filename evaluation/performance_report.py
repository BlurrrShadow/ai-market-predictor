import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from app.core.config import get_active_market_name, get_market_config
from app.core.constants import TIMEFRAMES, MODELS_DIR
from app.core.logger import get_logger
from evaluation.metrics import ModelMetrics
from evaluation.backtesting import Backtester

logger = get_logger(__name__)

REPORTS_DIR = Path("reports")


class PerformanceReport:
    """
    Generates full model performance reports combining:
      - Classification metrics (accuracy, AUC, F1)
      - Backtest results (return, Sharpe, drawdown)
      - Per-timeframe breakdown
      - Market context (active market, symbols)

    Reports saved as JSON to reports/{timeframe}/{symbol}_report.json
    """

    def __init__(self):
        self.metrics_calc = ModelMetrics()
        self.backtester   = Backtester()

    # ─── Public API ───────────────────────────────────────────────────────────

    def generate(
        self,
        symbol:      str,
        timeframe:   str,
        model_name:  str,
        y_true:      np.ndarray,
        y_pred:      np.ndarray,
        y_prob:      np.ndarray,
        prices:      pd.Series,
        confidences: np.ndarray = None,
    ) -> dict:
        """
        Generate full performance report for a model + symbol + timeframe.
        Saves report to disk and returns report dict.
        """
        logger.info(
            f"Generating report -> "
            f"symbol={symbol} "
            f"timeframe={timeframe} "
            f"model={model_name}"
        )

        # ── Classification metrics ────────────────────────────────────────────
        clf_metrics = self.metrics_calc.compute_all(y_true, y_pred, y_prob)

        # ── Confidence precision ──────────────────────────────────────────────
        conf_precision = self.metrics_calc.precision_at_confidence(
            y_true, y_pred, y_prob,
            threshold=0.65,
        )

        # ── Signal distribution ───────────────────────────────────────────────
        signal_dist = self.metrics_calc.signal_distribution(y_pred)

        # ── Backtesting ───────────────────────────────────────────────────────
        backtest_results = None
        try:
            backtest_results = self.backtester.run(
                prices      = prices,
                signals     = y_pred,
                confidences = confidences,
            )
            # Remove verbose trade log from main report
            trade_log = backtest_results.pop("trade_log", [])
        except Exception as e:
            logger.warning(f"Backtest failed for {symbol}/{timeframe}: {e}")
            trade_log = []

        # ── Build report ──────────────────────────────────────────────────────
        report = {
            "meta": {
                "symbol":       symbol,
                "timeframe":    timeframe,
                "model_name":   model_name,
                "market":       get_active_market_name(),
                "currency":     get_market_config().get("currency", "USD"),
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "n_samples":    len(y_true),
            },
            "classification": {
                "accuracy":               clf_metrics["accuracy"],
                "precision":              clf_metrics["precision"],
                "recall":                 clf_metrics["recall"],
                "f1":                     clf_metrics["f1"],
                "auc":                    clf_metrics["auc"],
                "confusion_matrix":       clf_metrics["confusion_matrix"],
                "classification_report":  clf_metrics["classification_report"],
            },
            "signal": {
                "distribution":           signal_dist,
                "precision_at_65":        conf_precision,
            },
            "backtest": backtest_results,
        }

        # ── Save to disk ──────────────────────────────────────────────────────
        report_path = self._save(report, symbol, timeframe)
        report["meta"]["report_path"] = str(report_path)

        logger.info(
            f"Report saved -> {report_path} "
            f"auc={clf_metrics['auc']} "
            f"return={backtest_results.get('total_return_pct') if backtest_results else 'N/A'}%"
        )
        return report

    def generate_for_all_timeframes(
        self,
        symbol: str,
        results_map: dict[str, dict],
    ) -> dict:
        """
        Generate summary report across all timeframes for a symbol.

        results_map: {
            "today":     {"y_true": ..., "y_pred": ..., "y_prob": ..., "prices": ...},
            "weekly":    {...},
            ...
        }
        """
        from app.core.config import get_model_for_timeframe

        summary = {
            "symbol":       symbol,
            "market":       get_active_market_name(),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "timeframes":   {},
        }

        for timeframe, data in results_map.items():
            try:
                model_name = get_model_for_timeframe(timeframe)
                report     = self.generate(
                    symbol      = symbol,
                    timeframe   = timeframe,
                    model_name  = model_name,
                    **data,
                )
                summary["timeframes"][timeframe] = {
                    "accuracy":          report["classification"]["accuracy"],
                    "auc":               report["classification"]["auc"],
                    "f1":                report["classification"]["f1"],
                    "total_return_pct":  report["backtest"]["total_return_pct"] if report["backtest"] else None,
                    "sharpe_ratio":      report["backtest"]["sharpe_ratio"] if report["backtest"] else None,
                    "max_drawdown_pct":  report["backtest"]["max_drawdown_pct"] if report["backtest"] else None,
                }
            except Exception as e:
                logger.error(f"Report failed for {symbol}/{timeframe}: {e}")
                summary["timeframes"][timeframe] = {"error": str(e)}

        # ── Save summary ──────────────────────────────────────────────────────
        path = REPORTS_DIR / f"{symbol}_summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        logger.info(f"Summary report saved -> {path}")
        return summary

    def load(self, symbol: str, timeframe: str) -> Optional[dict]:
        """Load a previously saved report from disk."""
        path = self._report_path(symbol, timeframe)
        if not path.exists():
            logger.warning(f"No report found at {path}")
            return None
        with open(path) as f:
            return json.load(f)

    def compare_models(
        self,
        symbol:    str,
        timeframe: str,
        reports:   list[dict],
    ) -> dict:
        """
        Compare multiple model reports side by side.
        Used after hyperparameter tuning or ensemble evaluation.
        """
        comparison = {
            "symbol":    symbol,
            "timeframe": timeframe,
            "models":    [],
        }

        for r in reports:
            comparison["models"].append({
                "model":             r["meta"]["model_name"],
                "accuracy":          r["classification"]["accuracy"],
                "auc":               r["classification"]["auc"],
                "f1":                r["classification"]["f1"],
                "total_return_pct":  r["backtest"]["total_return_pct"] if r["backtest"] else None,
                "sharpe_ratio":      r["backtest"]["sharpe_ratio"] if r["backtest"] else None,
            })

        # Sort by AUC descending
        comparison["models"].sort(
            key=lambda x: x.get("auc") or 0,
            reverse=True,
        )
        comparison["best_model"] = comparison["models"][0]["model"]
        return comparison

    # ─── Private ──────────────────────────────────────────────────────────────

    def _save(self, report: dict, symbol: str, timeframe: str) -> Path:
        path = self._report_path(symbol, timeframe)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        return path

    def _report_path(self, symbol: str, timeframe: str) -> Path:
        return REPORTS_DIR / timeframe / f"{symbol}_report.json"
