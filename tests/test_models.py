import pytest
import numpy as np
from unittest.mock import patch, MagicMock

from models.architectures.xgboost_model import XGBoostModel
from models.architectures.lstm_model import LSTMModel
from models.architectures.transformer_model import TransformerModel
from models.architectures.ensemble_model import EnsembleModel


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def flat_data():
    """Flat feature array for XGBoost — (n_samples, n_features)."""
    np.random.seed(42)
    X = np.random.randn(200, 30).astype(np.float32)
    y = np.random.randint(0, 2, 200)
    return X, y


@pytest.fixture
def seq_data():
    """Sequence feature array for LSTM/Transformer — (n_samples, seq_len, n_features)."""
    np.random.seed(42)
    X = np.random.randn(200, 60, 20).astype(np.float32)
    y = np.random.randint(0, 2, 200)
    return X, y


@pytest.fixture
def split_flat(flat_data):
    X, y = flat_data
    return X[:160], X[160:], y[:160], y[160:]


@pytest.fixture
def split_seq(seq_data):
    X, y = seq_data
    return X[:160], X[160:], y[:160], y[160:]


# ─── XGBoostModel ─────────────────────────────────────────────────────────────

class TestXGBoostModel:

    def test_build_creates_model(self):
        model = XGBoostModel(timeframe="today")
        model.build()
        assert model.model is not None

    def test_train_returns_metrics(self, split_flat):
        X_tr, X_val, y_tr, y_val = split_flat
        model = XGBoostModel(timeframe="today")
        model.build()
        metrics = model.train(X_tr, y_tr, X_val, y_val)
        assert "train_accuracy" in metrics
        assert "val_accuracy"   in metrics

    def test_predict_shape(self, split_flat):
        X_tr, X_val, y_tr, y_val = split_flat
        model = XGBoostModel(timeframe="today")
        model.build()
        model.train(X_tr, y_tr)
        preds = model.predict(X_val)
        assert preds.shape == (len(X_val),)

    def test_predict_binary_output(self, split_flat):
        X_tr, X_val, y_tr, y_val = split_flat
        model = XGBoostModel(timeframe="today")
        model.build()
        model.train(X_tr, y_tr)
        preds = model.predict(X_val)
        assert set(preds).issubset({0, 1})

    def test_predict_proba_shape(self, split_flat):
        X_tr, X_val, y_tr, y_val = split_flat
        model = XGBoostModel(timeframe="today")
        model.build()
        model.train(X_tr, y_tr)
        proba = model.predict_proba(X_val)
        assert proba.shape == (len(X_val), 2)

    def test_predict_proba_sums_to_one(self, split_flat):
        X_tr, X_val, y_tr, y_val = split_flat
        model = XGBoostModel(timeframe="today")
        model.build()
        model.train(X_tr, y_tr)
        proba = model.predict_proba(X_val)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_predict_before_train_raises(self):
        model = XGBoostModel(timeframe="today")
        model.build()
        with pytest.raises(RuntimeError):
            model.predict(np.random.randn(5, 30))

    def test_feature_importance_returns_dict(self, split_flat):
        X_tr, _, y_tr, _ = split_flat
        model = XGBoostModel(timeframe="today")
        model.build()
        model.train(X_tr, y_tr)
        importance = model.feature_importance()
        assert isinstance(importance, dict)
        assert len(importance) == X_tr.shape[1]

    def test_save_load(self, split_flat, tmp_path):
        X_tr, X_val, y_tr, _ = split_flat
        with patch("models.base.base_model.MODELS_DIR", tmp_path):
            model = XGBoostModel(timeframe="today")
            model.save_dir = tmp_path / "today"
            model.save_dir.mkdir(parents=True, exist_ok=True)
            model.build()
            model.train(X_tr, y_tr)
            model.save()

            model2 = XGBoostModel(timeframe="today")
            model2.save_dir = tmp_path / "today"
            model2.load()
            preds = model2.predict(X_val)
            assert len(preds) == len(X_val)


# ─── LSTMModel ────────────────────────────────────────────────────────────────

class TestLSTMModel:

    def test_build_creates_network(self, seq_data):
        X, _ = seq_data
        model = LSTMModel(timeframe="monthly")
        model.build(input_size=X.shape[-1])
        assert model.network is not None

    def test_train_returns_metrics(self, split_seq):
        X_tr, X_val, y_tr, y_val = split_seq
        model = LSTMModel(timeframe="monthly")
        model.params["epochs"] = 2      # fast test
        model.build(input_size=X_tr.shape[-1])
        metrics = model.train(X_tr, y_tr, X_val, y_val)
        assert "final_train_loss" in metrics
        assert "best_val_loss"    in metrics

    def test_predict_shape(self, split_seq):
        X_tr, X_val, y_tr, _ = split_seq
        model = LSTMModel(timeframe="monthly")
        model.params["epochs"] = 2
        model.build(input_size=X_tr.shape[-1])
        model.train(X_tr, y_tr)
        preds = model.predict(X_val)
        assert preds.shape == (len(X_val),)

    def test_predict_proba_shape(self, split_seq):
        X_tr, X_val, y_tr, _ = split_seq
        model = LSTMModel(timeframe="monthly")
        model.params["epochs"] = 2
        model.build(input_size=X_tr.shape[-1])
        model.train(X_tr, y_tr)
        proba = model.predict_proba(X_val)
        assert proba.shape == (len(X_val), 2)

    def test_predict_proba_sums_to_one(self, split_seq):
        X_tr, X_val, y_tr, _ = split_seq
        model = LSTMModel(timeframe="monthly")
        model.params["epochs"] = 2
        model.build(input_size=X_tr.shape[-1])
        model.train(X_tr, y_tr)
        proba = model.predict_proba(X_val)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_predict_before_train_raises(self):
        model = LSTMModel(timeframe="monthly")
        model.build(input_size=20)
        with pytest.raises(RuntimeError):
            model.predict(np.random.randn(1, 60, 20))


# ─── TransformerModel ─────────────────────────────────────────────────────────

class TestTransformerModel:

    def test_build_creates_network(self, seq_data):
        X, _ = seq_data
        model = TransformerModel(timeframe="quarterly")
        model.build(input_size=X.shape[-1])
        assert model.network is not None

    def test_parameter_count_positive(self, seq_data):
        import torch
        X, _ = seq_data
        model = TransformerModel(timeframe="quarterly")
        model.build(input_size=X.shape[-1])
        total = sum(p.numel() for p in model.network.parameters())
        assert total > 0

    def test_train_returns_metrics(self, split_seq):
        X_tr, X_val, y_tr, y_val = split_seq
        model = TransformerModel(timeframe="quarterly")
        model.params["epochs"] = 2
        model.build(input_size=X_tr.shape[-1])
        metrics = model.train(X_tr, y_tr, X_val, y_val)
        assert "final_train_loss" in metrics

    def test_predict_proba_shape(self, split_seq):
        X_tr, X_val, y_tr, _ = split_seq
        model = TransformerModel(timeframe="quarterly")
        model.params["epochs"] = 2
        model.build(input_size=X_tr.shape[-1])
        model.train(X_tr, y_tr)
        proba = model.predict_proba(X_val)
        assert proba.shape == (len(X_val), 2)

    def test_predict_proba_sums_to_one(self, split_seq):
        X_tr, X_val, y_tr, _ = split_seq
        model = TransformerModel(timeframe="quarterly")
        model.params["epochs"] = 2
        model.build(input_size=X_tr.shape[-1])
        model.train(X_tr, y_tr)
        proba = model.predict_proba(X_val)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)


# ─── EnsembleModel ────────────────────────────────────────────────────────────

class TestEnsembleModel:

    def test_predict_proba_weighted_average(self, flat_data):
        """Ensemble output should be weighted average of sub-model outputs."""
        X, _ = flat_data

        mock_xgb  = MagicMock()
        mock_lstm = MagicMock()

        mock_xgb.predict_proba.return_value  = np.full((len(X), 2), [0.3, 0.7])
        mock_lstm.predict_proba.return_value = np.full((len(X), 2), [0.5, 0.5])

        model          = EnsembleModel(timeframe="today")
        model.models   = {"xgboost": mock_xgb, "lstm": mock_lstm}
        model.weights  = {"xgboost": 0.6, "lstm": 0.4}
        model.is_trained = True

        proba = model.predict_proba(X)

        expected_up = 0.6 * 0.7 + 0.4 * 0.5
        np.testing.assert_allclose(proba[:, 1], expected_up, atol=1e-5)

    def test_predict_returns_binary(self, flat_data):
        X, _ = flat_data
        mock_xgb  = MagicMock()
        mock_lstm = MagicMock()

        mock_xgb.predict_proba.return_value  = np.full((len(X), 2), [0.3, 0.7])
        mock_lstm.predict_proba.return_value = np.full((len(X), 2), [0.4, 0.6])

        model            = EnsembleModel(timeframe="today")
        model.models     = {"xgboost": mock_xgb, "lstm": mock_lstm}
        model.weights    = {"xgboost": 0.5, "lstm": 0.5}
        model.is_trained = True

        preds = model.predict(X)
        assert set(preds).issubset({0, 1})

    def test_update_weights_normalizes(self):
        model            = EnsembleModel(timeframe="today")
        model.models     = {"xgboost": MagicMock(), "lstm": MagicMock()}
        model.is_trained = True
        model.update_weights({"xgboost": 3, "lstm": 1})
        assert abs(sum(model.weights.values()) - 1.0) < 1e-6

    def test_predict_before_build_raises(self, flat_data):
        X, _ = flat_data
        model = EnsembleModel(timeframe="today")
        with pytest.raises(RuntimeError):
            model.predict(X)
