"""End-to-end train/eval for one symbol (used by CLI and batch jobs)."""

from __future__ import annotations

from typing import Any

from stock_prediction.data import (
    build_supervised_frame,
    chronological_split,
    fetch_history,
)
from stock_prediction.model import implied_next_close, train_gradient_boosting


def evaluate_ticker(
    ticker: str,
    period: str = "5y",
    test_ratio: float = 0.2,
    horizon: int = 1,
    fundamental_lag_days: int = 0,
    use_fundamentals: bool = True,
    market_cap_usd: int | None = None,
) -> dict[str, Any]:
    """
    Train gradient boosting on forward log returns and return metrics + one-step price hint.

    On failure (no data, too few rows), returns ``{"error": "...", "ticker": ticker, ...}``.
    """
    out: dict[str, Any] = {
        "ticker": ticker,
        "market_cap_usd": market_cap_usd,
        "error": None,
        "n_samples": None,
        "n_test": None,
        "rmse": None,
        "mae": None,
        "r2": None,
        "last_close": None,
        "pred_next_close": None,
        "feature_importance_top": None,
    }
    try:
        raw = fetch_history(ticker, period=period)
        ft = None if not use_fundamentals else ticker
        X, y, _ = build_supervised_frame(
            raw,
            horizon=horizon,
            ticker=ft,
            fundamental_lag_days=fundamental_lag_days,
        )
        split = chronological_split(X, y, test_ratio=test_ratio)
        result = train_gradient_boosting(split)
        last_close = float(raw["close"].iloc[-1])
        pred_log_ret = float(result.model.predict(split.last_row_features.to_frame().T)[0])
        next_close = implied_next_close(last_close, pred_log_ret)

        out["n_samples"] = int(len(X))
        out["n_test"] = int(len(split.y_test))
        out["rmse"] = result.metrics_test["rmse"]
        out["mae"] = result.metrics_test["mae"]
        out["r2"] = result.metrics_test["r2"]
        out["last_close"] = last_close
        out["pred_next_close"] = next_close
        out["feature_importance_top"] = list(
            result.feature_importance.head(8).items(),
        )
    except Exception as exc:  # noqa: BLE001 — surface per-ticker failures in batch runs
        out["error"] = str(exc)
    return out
