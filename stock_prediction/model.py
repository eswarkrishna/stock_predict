"""Train and evaluate a regressor on forward returns (not investment advice)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from stock_prediction.data import DatasetSplit


@dataclass
class TrainResult:
    model: GradientBoostingRegressor
    metrics_test: dict[str, float]
    predictions_test: pd.Series
    feature_importance: pd.Series


def train_gradient_boosting(
    split: DatasetSplit,
    random_state: int = 42,
) -> TrainResult:
    model = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        random_state=random_state,
    )
    model.fit(split.X_train, split.y_train)
    pred = model.predict(split.X_test)
    pred_series = pd.Series(pred, index=split.y_test.index, name="pred_log_return")

    mse = mean_squared_error(split.y_test, pred)
    metrics = {
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(split.y_test, pred)),
        "r2": float(r2_score(split.y_test, pred)),
    }
    imp = pd.Series(model.feature_importances_, index=split.feature_names).sort_values(
        ascending=False
    )
    return TrainResult(
        model=model,
        metrics_test=metrics,
        predictions_test=pred_series,
        feature_importance=imp,
    )


def implied_next_close(last_close: float, predicted_log_return: float) -> float:
    return float(last_close * np.exp(predicted_log_return))
