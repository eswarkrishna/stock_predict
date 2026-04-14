"""
Rank S&P 500 constituents by live market cap (Yahoo), take the top 25, and run the
forward-return model on each. Writes a CSV summary. For research only.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from stock_prediction.market_cap_rank import top_us_listed_by_market_cap
from stock_prediction.pipeline import evaluate_ticker


def main() -> None:
    p = argparse.ArgumentParser(description="Top 25 by market cap (S&P 500 universe) + model batch")
    p.add_argument("--top-n", type=int, default=25, help="How many largest names to model")
    p.add_argument("--period", default="5y", help="History window per ticker")
    p.add_argument("--test-ratio", type=float, default=0.2)
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--fundamental-lag-days", type=int, default=0)
    p.add_argument("--no-fundamentals", action="store_true")
    p.add_argument("--workers", type=int, default=10, help="Parallel threads for market-cap fetch")
    p.add_argument(
        "--output",
        type=Path,
        default=Path("top25_model_results.csv"),
        help="CSV path for summary",
    )
    args = p.parse_args()

    print("Fetching S&P 500 list and market caps from Yahoo (may take a minute)...")
    ranked = top_us_listed_by_market_cap(n=args.top_n, max_workers=args.workers)
    if ranked.empty:
        raise SystemExit("No market caps resolved; check network or try again later.")

    rows: list[dict] = []
    for i, (_, r) in enumerate(ranked.iterrows(), start=1):
        sym = str(r["ticker"])
        cap = int(r["market_cap_usd"])
        print(f"\n[{i}/{len(ranked)}] {sym}  market_cap≈${cap:,}")
        ev = evaluate_ticker(
            sym,
            period=args.period,
            test_ratio=args.test_ratio,
            horizon=args.horizon,
            fundamental_lag_days=args.fundamental_lag_days,
            use_fundamentals=not args.no_fundamentals,
            market_cap_usd=cap,
        )
        if ev["error"]:
            print(f"  ERROR: {ev['error']}")
        else:
            print(f"  n={ev['n_samples']}  RMSE={ev['rmse']:.6f}  R2={ev['r2']:.4f}  next_close≈{ev['pred_next_close']:.4f}")
        rows.append(ev)

    fieldnames = [
        "ticker",
        "market_cap_usd",
        "n_samples",
        "n_test",
        "rmse",
        "mae",
        "r2",
        "last_close",
        "pred_next_close",
        "error",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in fieldnames})

    print(f"\nWrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
