import json
import smtplib
import requests
from datetime import datetime, timezone
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Optional

from app.core.config import EnvConfig
from app.core.logger import get_logger

logger = get_logger(__name__)


# ─── Alert Levels ─────────────────────────────────────────────────────────────

class AlertLevel:
    INFO     = "INFO"
    WARNING  = "WARNING"
    CRITICAL = "CRITICAL"


# ─── Alert Manager ────────────────────────────────────────────────────────────

class AlertManager:
    """
    Sends alerts via multiple channels:
      - Logger   (always)
      - Slack    (if webhook configured)
      - Email    (if SMTP configured)
      - Database (always — for audit trail)

    Used by:
      - DriftDetector  -> drift alerts
      - HealthMetrics  -> system health alerts
      - Workers        -> task failure alerts
    """

    def __init__(self):
        self.slack_webhook = getattr(EnvConfig, "SLACK_WEBHOOK_URL",  None)
        self.smtp_host     = getattr(EnvConfig, "SMTP_HOST",          None)
        self.smtp_port     = getattr(EnvConfig, "SMTP_PORT",          587)
        self.smtp_user     = getattr(EnvConfig, "SMTP_USER",          None)
        self.smtp_password = getattr(EnvConfig, "SMTP_PASSWORD",      None)
        self.alert_email   = getattr(EnvConfig, "ALERT_EMAIL",        None)

    # ─── Public API ───────────────────────────────────────────────────────────

    def send(
        self,
        title:    str,
        message:  str,
        level:    str = AlertLevel.INFO,
        context:  dict = None,
    ) -> dict:
        """
        Send alert through all configured channels.

        Returns:
            {
                "logger":   True,
                "slack":    True | False | "disabled",
                "email":    True | False | "disabled",
                "database": True | False,
            }
        """
        payload = self._build_payload(title, message, level, context)
        results = {}

        # ── Logger (always) ───────────────────────────────────────────────────
        self._log(payload)
        results["logger"] = True

        # ── Slack ─────────────────────────────────────────────────────────────
        if self.slack_webhook:
            results["slack"] = self._send_slack(payload)
        else:
            results["slack"] = "disabled"

        # ── Email (only for WARNING and CRITICAL) ─────────────────────────────
        if self.smtp_host and level in (AlertLevel.WARNING, AlertLevel.CRITICAL):
            results["email"] = self._send_email(payload)
        else:
            results["email"] = "disabled"

        # ── Database ──────────────────────────────────────────────────────────
        results["database"] = self._save_to_db(payload)

        logger.debug(f"Alert sent -> channels={results}")
        return results

    def drift_alert(
        self,
        symbol:     str,
        timeframe:  str,
        drift_type: str,
        report:     dict,
    ) -> dict:
        """Send drift detection alert."""
        severity = report.get("severity", "unknown")
        level    = (
            AlertLevel.CRITICAL if severity == "critical"
            else AlertLevel.WARNING if severity == "warning"
            else AlertLevel.INFO
        )

        return self.send(
            title   = f"🔴 Drift Detected — {symbol}/{timeframe}",
            message = (
                f"Drift type: {drift_type}\n"
                f"Severity:   {severity}\n"
                f"Symbol:     {symbol}\n"
                f"Timeframe:  {timeframe}\n"
                f"Action:     {'Retrain recommended' if severity == 'critical' else 'Monitor'}"
            ),
            level   = level,
            context = {
                "symbol":    symbol,
                "timeframe": timeframe,
                "drift_type": drift_type,
                **report,
            },
        )

    def model_degradation_alert(
        self,
        symbol:    str,
        timeframe: str,
        baseline:  float,
        current:   float,
    ) -> dict:
        """Send model performance degradation alert."""
        drop = baseline - current
        return self.send(
            title   = f"⚠️  Model Degradation — {symbol}/{timeframe}",
            message = (
                f"Accuracy dropped {drop*100:.1f}%\n"
                f"Baseline: {baseline:.4f}\n"
                f"Current:  {current:.4f}\n"
                f"Action:   Retrain recommended"
            ),
            level   = AlertLevel.WARNING,
            context = {
                "symbol":    symbol,
                "timeframe": timeframe,
                "baseline":  baseline,
                "current":   current,
                "drop":      drop,
            },
        )

    def system_alert(
        self,
        component: str,
        message:   str,
        level:     str = AlertLevel.CRITICAL,
        error:     str = None,
    ) -> dict:
        """Send system health alert (DB down, cache down, worker failed)."""
        return self.send(
            title   = f"🚨 System Alert — {component}",
            message = message,
            level   = level,
            context = {
                "component": component,
                "error":     error,
            },
        )

    def training_complete_alert(
        self,
        symbol:    str,
        timeframe: str,
        metrics:   dict,
    ) -> dict:
        """Notify when model training completes successfully."""
        return self.send(
            title   = f"✅ Training Complete — {symbol}/{timeframe}",
            message = (
                f"Model:     {metrics.get('model_name')}\n"
                f"Accuracy:  {metrics.get('accuracy')}\n"
                f"AUC:       {metrics.get('auc')}\n"
                f"F1:        {metrics.get('f1')}"
            ),
            level   = AlertLevel.INFO,
            context = metrics,
        )

    # ─── Private: Channels ────────────────────────────────────────────────────

    def _send_slack(self, payload: dict) -> bool:
        """Send formatted Slack message via webhook."""
        try:
            level_emoji = {
                AlertLevel.INFO:     "ℹ️",
                AlertLevel.WARNING:  "⚠️",
                AlertLevel.CRITICAL: "🚨",
            }.get(payload["level"], "📢")

            slack_payload = {
                "text": f"{level_emoji} *{payload['title']}*",
                "attachments": [
                    {
                        "color":  self._slack_color(payload["level"]),
                        "text":   payload["message"],
                        "footer": f"AI Market Predictor | {payload['timestamp']}",
                        "fields": [
                            {"title": k, "value": str(v), "short": True}
                            for k, v in (payload.get("context") or {}).items()
                            if k not in ("trade_log",) and not isinstance(v, (list, dict))
                        ][:5],    # max 5 fields
                    }
                ],
            }

            resp = requests.post(
                self.slack_webhook,
                json    = slack_payload,
                timeout = 5,
            )
            resp.raise_for_status()
            return True

        except Exception as e:
            logger.warning(f"Slack alert failed: {e}")
            return False

    def _send_email(self, payload: dict) -> bool:
        """Send email alert via SMTP."""
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = f"[{payload['level']}] {payload['title']}"
            msg["From"]    = self.smtp_user
            msg["To"]      = self.alert_email

            body = MIMEText(
                f"{payload['message']}\n\n"
                f"Timestamp: {payload['timestamp']}\n"
                f"Level:     {payload['level']}\n"
                f"\nContext:\n{json.dumps(payload.get('context', {}), indent=2, default=str)}",
                "plain",
            )
            msg.attach(body)

            with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
                server.starttls()
                server.login(self.smtp_user, self.smtp_password)
                server.send_message(msg)

            return True

        except Exception as e:
            logger.warning(f"Email alert failed: {e}")
            return False

    def _save_to_db(self, payload: dict) -> bool:
        """Persist alert to DB for audit trail."""
        try:
            from app.dependencies.container import get_database
            db = get_database()

            # Use raw SQL via session for simplicity
            with db.get_session() as session:
                from sqlalchemy import text
                session.execute(
                    text(
                        "INSERT INTO alerts "
                        "(title, message, level, context, created_at) "
                        "VALUES (:title, :message, :level, :context, :created_at)"
                    ),
                    {
                        "title":      payload["title"],
                        "message":    payload["message"],
                        "level":      payload["level"],
                        "context":    json.dumps(payload.get("context", {}), default=str),
                        "created_at": payload["timestamp"],
                    },
                )
                session.commit()
            return True

        except Exception as e:
            logger.warning(f"Alert DB save failed: {e}")
            return False

    # ─── Private: Helpers ─────────────────────────────────────────────────────

    def _build_payload(
        self,
        title:   str,
        message: str,
        level:   str,
        context: Optional[dict],
    ) -> dict:
        return {
            "title":     title,
            "message":   message,
            "level":     level,
            "context":   context or {},
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def _log(self, payload: dict) -> None:
        msg = f"[{payload['level']}] {payload['title']} — {payload['message']}"
        if payload["level"] == AlertLevel.CRITICAL:
            logger.error(msg)
        elif payload["level"] == AlertLevel.WARNING:
            logger.warning(msg)
        else:
            logger.info(msg)

    def _slack_color(self, level: str) -> str:
        return {
            AlertLevel.INFO:     "#36a64f",    # green
            AlertLevel.WARNING:  "#ff9900",    # orange
            AlertLevel.CRITICAL: "#ff0000",    # red
        }.get(level, "#cccccc")


# ─── Singleton ────────────────────────────────────────────────────────────────
alert_manager = AlertManager()
