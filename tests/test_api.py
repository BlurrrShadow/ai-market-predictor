import pytest
import numpy as np
from unittest.mock import patch, MagicMock, AsyncMock
from fastapi.testclient import TestClient

from app.main import create_app
from app.core.constants import TIMEFRAMES


# ─── Test App Setup ───────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    """
    FastAPI test client with mocked services.
    Database, cache, and model loader are all mocked.
    """
    app = create_app()

    # Patch DB + cache so tests don't need real services
    with patch("app.dependencies.container.get_database") as mock_db, \
         patch("app.dependencies.container.get_cache")    as mock_cache, \
         patch("app.dependencies.container.get_prediction_service") as mock_pred_svc:

        mock_db.return_value.ping.return_value          = True
        mock_cache.return_value.ping.return_value       = True
        mock_cache.return_value.get.return_value        = None
        mock_cache.return_value.set.return_value        = True

        mock_pred_svc.return_value.predict = AsyncMock(
            return_value=_mock_prediction()
        )

        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


def _mock_prediction(
    symbol:    str = "RELIANCE.NS",
    timeframe: str = "today",
    signal:    str = "UP",
) -> dict:
    return {
        "symbol":      symbol,
        "timeframe":   timeframe,
        "signal":      signal,
        "confidence":  0.72,
        "probability": {"up": 0.72, "down": 0.28},
        "model_used":  "xgboost",
        "timestamp":   "2026-01-01T00:00:00+00:00",
    }


# ─── Health Endpoints ─────────────────────────────────────────────────────────

class TestHealthEndpoints:

    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_has_status_ok(self, client):
        resp = client.get("/health")
        assert resp.json()["status"] == "ok"

    def test_health_has_version(self, client):
        resp = client.get("/health")
        assert "version" in resp.json()

    def test_health_has_timestamp(self, client):
        resp = client.get("/health")
        assert "timestamp" in resp.json()

    def test_full_health_returns_200(self, client):
        resp = client.get("/health/full")
        assert resp.status_code == 200

    def test_full_health_has_all_components(self, client):
        resp = client.get("/health/full")
        data = resp.json()
        for key in ["api", "database", "cache"]:
            assert key in data


# ─── Root Endpoint ────────────────────────────────────────────────────────────

class TestRootEndpoint:

    def test_root_returns_200(self, client):
        resp = client.get("/")
        assert resp.status_code == 200

    def test_root_has_docs_url(self, client):
        resp = client.get("/")
        assert "docs" in resp.json()

    def test_root_has_predict_url(self, client):
        resp = client.get("/")
        assert "predict" in resp.json()


# ─── Prediction POST ──────────────────────────────────────────────────────────

class TestPredictPost:

    def test_predict_returns_200(self, client):
        resp = client.post(
            "/api/v1/predict",
            json={"symbol": "RELIANCE.NS", "timeframe": "today"},
        )
        assert resp.status_code == 200

    def test_predict_response_schema(self, client):
        resp = client.post(
            "/api/v1/predict",
            json={"symbol": "TCS.NS", "timeframe": "today"},
        )
        data = resp.json()
        for key in ["symbol", "timeframe", "signal", "confidence", "probability", "model_used", "timestamp"]:
            assert key in data, f"Missing key: {key}"

    def test_predict_signal_valid(self, client):
        resp = client.post(
            "/api/v1/predict",
            json={"symbol": "INFY.NS", "timeframe": "today"},
        )
        assert resp.json()["signal"] in ("UP", "DOWN", "HOLD")

    def test_predict_confidence_range(self, client):
        resp = client.post(
            "/api/v1/predict",
            json={"symbol": "HDFCBANK.NS", "timeframe": "today"},
        )
        conf = resp.json()["confidence"]
        assert 0.0 <= conf <= 1.0

    def test_predict_probability_sums_to_one(self, client):
        resp = client.post(
            "/api/v1/predict",
            json={"symbol": "SBIN.NS", "timeframe": "today"},
        )
        prob = resp.json()["probability"]
        assert abs(prob["up"] + prob["down"] - 1.0) < 0.01

    def test_predict_symbol_uppercased(self, client):
        resp = client.post(
            "/api/v1/predict",
            json={"symbol": "reliance.ns", "timeframe": "today"},
        )
        assert resp.json()["symbol"] == "RELIANCE.NS"

    def test_predict_invalid_timeframe_returns_422(self, client):
        resp = client.post(
            "/api/v1/predict",
            json={"symbol": "TCS.NS", "timeframe": "invalid_tf"},
        )
        assert resp.status_code == 422

    def test_predict_empty_symbol_returns_422(self, client):
        resp = client.post(
            "/api/v1/predict",
            json={"symbol": "", "timeframe": "today"},
        )
        assert resp.status_code == 422

    def test_predict_missing_symbol_returns_422(self, client):
        resp = client.post(
            "/api/v1/predict",
            json={"timeframe": "today"},
        )
        assert resp.status_code == 422

    @pytest.mark.parametrize("timeframe", TIMEFRAMES)
    def test_predict_all_timeframes(self, client, timeframe):
        resp = client.post(
            "/api/v1/predict",
            json={"symbol": "RELIANCE.NS", "timeframe": timeframe},
        )
        assert resp.status_code == 200


# ─── Prediction GET ───────────────────────────────────────────────────────────

class TestPredictGet:

    def test_get_predict_returns_200(self, client):
        resp = client.get("/api/v1/predict?symbol=RELIANCE.NS&timeframe=today")
        assert resp.status_code == 200

    def test_get_predict_same_as_post(self, client):
        get_resp  = client.get("/api/v1/predict?symbol=TCS.NS&timeframe=today")
        post_resp = client.post(
            "/api/v1/predict",
            json={"symbol": "TCS.NS", "timeframe": "today"},
        )
        assert get_resp.json()["signal"]    == post_resp.json()["signal"]
        assert get_resp.json()["timeframe"] == post_resp.json()["timeframe"]

    def test_get_predict_missing_symbol_returns_422(self, client):
        resp = client.get("/api/v1/predict?timeframe=today")
        assert resp.status_code == 422


# ─── Batch Prediction ─────────────────────────────────────────────────────────

class TestBatchPredict:

    def test_batch_returns_200(self, client):
        resp = client.get(
            "/api/v1/predict/batch?symbols=RELIANCE.NS,TCS.NS,INFY.NS&timeframe=today"
        )
        assert resp.status_code == 200

    def test_batch_result_count(self, client):
        resp = client.get(
            "/api/v1/predict/batch?symbols=RELIANCE.NS,TCS.NS&timeframe=today"
        )
        data = resp.json()
        assert data["count"] == 2

    def test_batch_too_many_symbols_returns_422(self, client):
        symbols = ",".join([f"SYM{i}.NS" for i in range(25)])
        resp = client.get(f"/api/v1/predict/batch?symbols={symbols}&timeframe=today")
        assert resp.status_code == 422

    def test_batch_invalid_timeframe_returns_422(self, client):
        resp = client.get(
            "/api/v1/predict/batch?symbols=RELIANCE.NS&timeframe=bad_tf"
        )
        assert resp.status_code == 422


# ─── Timeframes Endpoint ──────────────────────────────────────────────────────

class TestTimeframesEndpoint:

    def test_returns_all_timeframes(self, client):
        resp = client.get("/api/v1/predict/timeframes")
        data = resp.json()
        returned = [tf["value"] for tf in data["timeframes"]]
        for tf in TIMEFRAMES:
            assert tf in returned

    def test_each_timeframe_has_label(self, client):
        resp = client.get("/api/v1/predict/timeframes")
        for tf in resp.json()["timeframes"]:
            assert "value" in tf
            assert "label" in tf


# ─── Admin Endpoints ──────────────────────────────────────────────────────────

class TestAdminEndpoints:

    ADMIN_KEY = "dev-secret-key"

    def test_cache_flush_with_valid_key(self, client):
        with patch("app.dependencies.container.get_cache") as mock_cache:
            mock_cache.return_value.flush_all.return_value = 5
            resp = client.post(
                "/api/v1/admin/cache/flush",
                headers={"x-admin-key": self.ADMIN_KEY},
            )
            assert resp.status_code == 200

    def test_cache_flush_without_key_returns_403(self, client):
        resp = client.post("/api/v1/admin/cache/flush")
        assert resp.status_code == 403

    def test_cache_flush_wrong_key_returns_403(self, client):
        resp = client.post(
            "/api/v1/admin/cache/flush",
            headers={"x-admin-key": "wrong-key"},
        )
        assert resp.status_code == 403

    def test_list_models_requires_admin_key(self, client):
        resp = client.get("/api/v1/admin/models")
        assert resp.status_code == 403

    def test_system_info_returns_200(self, client):
        resp = client.get(
            "/api/v1/admin/info",
            headers={"x-admin-key": self.ADMIN_KEY},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "python"   in data
        assert "platform" in data
