"""Resolve tickers by live market cap (Yahoo Finance) from a broad US universe."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import yfinance as yf


def sp500_tickers_wikipedia() -> list[str]:
    """S&P 500 constituents; symbols normalized for Yahoo (e.g. BRK.B -> BRK-B)."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    tables = pd.read_html(url)
    sym = tables[0]["Symbol"].astype(str).str.strip()
    return sym.str.replace(".", "-", regex=False).tolist()


def _yahoo_market_cap(symbol: str) -> tuple[str, int | None]:
    try:
        t = yf.Ticker(symbol)
        fi = getattr(t, "fast_info", {}) or {}
        mc = fi.get("market_cap") or fi.get("marketCap")
        if mc is not None and mc > 0:
            return symbol, int(mc)
        info = t.info or {}
        mc = info.get("marketCap")
        if mc is not None and mc > 0:
            return symbol, int(mc)
    except Exception:
        pass
    return symbol, None


def rank_tickers_by_market_cap(
    tickers: list[str],
    max_workers: int = 10,
) -> pd.DataFrame:
    """Fetch market cap in parallel; missing symbols are dropped."""
    rows: list[tuple[str, int]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_yahoo_market_cap, s): s for s in tickers}
        for fut in as_completed(futs):
            sym, cap = fut.result()
            if cap is not None:
                rows.append((sym, cap))
    if not rows:
        return pd.DataFrame(columns=["ticker", "market_cap_usd"])
    df = pd.DataFrame(rows, columns=["ticker", "market_cap_usd"])
    return df.sort_values("market_cap_usd", ascending=False).drop_duplicates(subset=["ticker"])


def top_us_listed_by_market_cap(n: int = 25, max_workers: int = 10) -> pd.DataFrame:
    """
    Largest `n` symbols by market cap among S&P 500 names (Yahoo data as of run time).

    Global megacaps not in the S&P 500 are excluded; this matches a typical US-equity screen.
    """
    tickers = sp500_tickers_wikipedia()
    ranked = rank_tickers_by_market_cap(tickers, max_workers=max_workers)
    return ranked.head(int(n)).reset_index(drop=True)
