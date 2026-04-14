"""
Train a simple financial model on historical prices and report test metrics.

This predicts the *forward* log return (default: next trading day), not a guaranteed price.
Past performance does not imply future results; use for learning/research only.
"""

from __future__ import annotations

import argparse

from stock_prediction.pipeline import evaluate_ticker


def main() -> None:
    p = argparse.ArgumentParser(description="Stock forward-return model (sklearn + yfinance)")
    p.add_argument("--ticker", default="SPY", help="Yahoo Finance symbol, e.g. AAPL, MSFT")
    p.add_argument("--period", default="5y", help="yfinance period, e.g. 2y, 5y, max")
    p.add_argument("--test-ratio", type=float, default=0.2, help="Fraction of latest data for test")
    p.add_argument("--horizon", type=int, default=1, help="Forward days for target return")
    p.add_argument(
        "--fundamental-lag-days",
        type=int,
        default=0,
        help="Shift fundamentals forward by N days to approximate filing delay (e.g. 45)",
    )
    p.add_argument(
        "--no-fundamentals",
        action="store_true",
        help="Skip P/E, leverage, Graham, and strength features (price/volume only)",
    )
    args = p.parse_args()

    ev = evaluate_ticker(
        args.ticker,
        period=args.period,
        test_ratio=args.test_ratio,
        horizon=args.horizon,
        fundamental_lag_days=args.fundamental_lag_days,
        use_fundamentals=not args.no_fundamentals,
    )
    if ev["error"]:
        raise SystemExit(ev["error"])

    print(f"Ticker: {args.ticker}  rows (supervised): {ev['n_samples']}  test: {ev['n_test']}")
    print("Test metrics (forward log-return):")
    print(f"  rmse: {ev['rmse']:.6f}")
    print(f"  mae: {ev['mae']:.6f}")
    print(f"  r2: {ev['r2']:.6f}")
    if ev.get("feature_importance_top"):
        print("\nTop feature importances:")
        for name, val in ev["feature_importance_top"]:
            print(f"  {name}: {val:.4f}")
    print(f"\nLast close: {ev['last_close']:.4f}")
    print(
        f"Model point estimate for next close (~{args.horizon}d, from features at last bar): "
        f"{ev['pred_next_close']:.4f}"
    )
    print("(Point estimates are noisy; wide uncertainty is normal in markets.)")


if __name__ == "__main__":
    main()
