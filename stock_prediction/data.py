"""Download OHLCV history and build supervised learning frames."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf


def _pick_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series | None:
    if df is None or df.empty:
        return None
    norm = {str(c).strip().lower(): c for c in df.columns}
    for name in candidates:
        key = name.strip().lower()
        if key in norm:
            return pd.to_numeric(df[norm[key]], errors="coerce")
    return None


def _transpose_statements(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    t = df.T.copy()
    t.index = pd.to_datetime(t.index, utc=True).tz_localize(None)
    t = t.sort_index()
    t.columns = [str(c).strip() for c in t.columns]
    return t


def _build_quarterly_fundamentals(ticker: str) -> pd.DataFrame | None:
    """
    Quarterly panel: EPS TTM, book value per share, leverage, liquidity, coverage.
    Row index = statement period dates (sorted ascending).
    """
    t = yf.Ticker(ticker)
    bs = _transpose_statements(t.quarterly_balance_sheet)
    inc = _transpose_statements(t.quarterly_income_stmt)
    if bs.empty and inc.empty:
        return None

    rows: dict[str, pd.Series] = {}

    if not inc.empty:
        eps = _pick_col(inc, ("Diluted EPS", "Basic EPS"))
        if eps is not None:
            rows["eps_quarterly"] = eps
        ebit = _pick_col(inc, ("EBIT", "Operating Income"))
        if ebit is not None:
            rows["ebit_quarterly"] = ebit
        interest = _pick_col(inc, ("Interest Expense", "Interest Expense Non Operating"))
        if interest is not None:
            rows["interest_expense_quarterly"] = interest.abs()

    if not bs.empty:
        equity = _pick_col(
            bs,
            (
                "Stockholders Equity",
                "Common Stock Equity",
                "Total Equity Gross Minority Interest",
                "Total Stockholder Equity",
            ),
        )
        if equity is not None:
            rows["stockholders_equity"] = equity
        debt = _pick_col(bs, ("Total Debt", "Net Debt"))
        if debt is None:
            ltd = _pick_col(bs, ("Long Term Debt",))
            std = _pick_col(bs, ("Current Debt", "Short Long Term Debt"))
            if ltd is not None or std is not None:
                idx = pd.Index([])
                if ltd is not None:
                    idx = idx.union(ltd.index)
                if std is not None:
                    idx = idx.union(std.index)
                idx = idx.sort_values()
                a = ltd.reindex(idx).fillna(0.0) if ltd is not None else pd.Series(0.0, index=idx)
                b = std.reindex(idx).fillna(0.0) if std is not None else pd.Series(0.0, index=idx)
                debt = a + b
        if debt is not None:
            rows["total_debt"] = debt
        ca = _pick_col(bs, ("Current Assets",))
        cl = _pick_col(bs, ("Current Liabilities",))
        if ca is not None and cl is not None:
            rows["current_assets"] = ca
            rows["current_liabilities"] = cl
        shares = _pick_col(
            bs,
            ("Ordinary Shares Number", "Share Issued", "Common Stock Shares Issued"),
        )
        if shares is None and not inc.empty:
            shares = _pick_col(inc, ("Diluted Average Shares", "Basic Average Shares"))
        if shares is not None:
            rows["shares_outstanding"] = shares

    if not rows:
        return None

    # Align all series on union of quarter dates, forward-fill within fundamentals timeline
    all_idx = None
    for s in rows.values():
        all_idx = s.index if all_idx is None else all_idx.union(s.index)
    all_idx = all_idx.sort_values()
    panel = pd.DataFrame({k: v.reindex(all_idx).sort_index().ffill() for k, v in rows.items()})
    panel = panel.dropna(how="all")

    if "eps_quarterly" in panel.columns:
        panel["eps_ttm"] = panel["eps_quarterly"].rolling(4, min_periods=2).sum()
    else:
        panel["eps_ttm"] = np.nan

    if "stockholders_equity" in panel.columns and "shares_outstanding" in panel.columns:
        panel["book_value_per_share"] = panel["stockholders_equity"] / (
            panel["shares_outstanding"].replace(0, np.nan) + 1e-12
        )
    else:
        panel["book_value_per_share"] = np.nan

    eq = panel.get("stockholders_equity", pd.Series(np.nan, index=panel.index))
    td = panel.get("total_debt", pd.Series(np.nan, index=panel.index))
    panel["debt_to_equity"] = td / (eq.replace(0, np.nan).abs() + 1e-12)

    if "current_assets" in panel.columns and "current_liabilities" in panel.columns:
        panel["current_ratio"] = panel["current_assets"] / (
            panel["current_liabilities"].replace(0, np.nan) + 1e-12
        )
    else:
        panel["current_ratio"] = np.nan

    ebit = panel.get("ebit_quarterly", pd.Series(np.nan, index=panel.index))
    intr = panel.get("interest_expense_quarterly", pd.Series(np.nan, index=panel.index))
    panel["interest_coverage"] = ebit / (intr + 1e-9)

    return panel


def _fundamentals_asof_daily(
    daily_index: pd.DatetimeIndex,
    ticker: str,
    lag_days: int = 0,
) -> pd.DataFrame | None:
    """
    Map latest known quarterly fundamentals onto each trading day (backward as-of).
    `lag_days` shifts the effective fundamental date forward (e.g. 45) to approximate filing delay.
    """
    panel = _build_quarterly_fundamentals(ticker)
    if panel is None or panel.empty:
        return None

    eff = panel.index + pd.Timedelta(days=int(lag_days))
    fund = panel.copy()
    fund.index = eff
    fund = fund[~fund.index.duplicated(keep="last")].sort_index()

    idx_norm = pd.to_datetime(daily_index, utc=True).tz_localize(None)
    left = pd.DataFrame({"dt": idx_norm}).sort_values("dt")
    right = fund.reset_index()
    right = right.rename(columns={right.columns[0]: "dt"}).sort_values("dt")

    use_cols = [
        "eps_ttm",
        "book_value_per_share",
        "debt_to_equity",
        "current_ratio",
        "interest_coverage",
    ]
    use_cols = [c for c in use_cols if c in right.columns]
    if not use_cols:
        return None

    merged = pd.merge_asof(
        left,
        right[["dt", *use_cols]],
        on="dt",
        direction="backward",
    )
    return merged.set_index("dt").reindex(idx_norm)


@dataclass(frozen=True)
class DatasetSplit:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    feature_names: list[str]
    last_row_features: pd.Series  # for one-step-ahead forecast from latest bar


def fetch_history(ticker: str, period: str = "5y", interval: str = "1d") -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data returned for {ticker!r}. Check the symbol or network.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    if "close" not in df.columns and "adj_close" in df.columns:
        df = df.rename(columns={"adj_close": "close"})
    required = ("open", "high", "low", "close", "volume")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns after download: {missing}. Got: {list(df.columns)}")
    return df[list(required)].dropna()


def add_features(
    df: pd.DataFrame,
    ticker: str | None = None,
    fundamental_lag_days: int = 0,
) -> pd.DataFrame:
    """
    Technical features plus optional fundamentals (via `ticker`):
    P/E, debt/equity, Graham number & price ratio, liquidity/coverage-based strength.
    Fundamentals come from quarterly statements merged with backward as-of; optional
    `fundamental_lag_days` approximates public filing delay (e.g. 45).
    """
    out = df.copy()
    out.index = pd.to_datetime(out.index, utc=True).tz_localize(None)
    c = out["close"]
    out["return_1d"] = c.pct_change()
    out["log_return_1d"] = np.log(c / c.shift(1))
    for w in (5, 10, 20, 50):
        out[f"sma_{w}"] = c.rolling(w).mean()
        out[f"ratio_close_sma_{w}"] = c / out[f"sma_{w}"] - 1.0
    out["volatility_20"] = out["return_1d"].rolling(20).std()
    out["volume_z_20"] = (out["volume"] - out["volume"].rolling(20).mean()) / (
        out["volume"].rolling(20).std() + 1e-9
    )
    out["high_low_range"] = (out["high"] - out["low"]) / (c + 1e-9)

    if ticker:
        fund = _fundamentals_asof_daily(out.index, ticker, lag_days=fundamental_lag_days)
        if fund is not None and not fund.empty:
            out = out.join(fund, how="left")
            for col in ("eps_ttm", "book_value_per_share", "debt_to_equity", "current_ratio", "interest_coverage"):
                if col in out.columns:
                    out[col] = out[col].ffill()

            if "eps_ttm" in out.columns:
                eps = out["eps_ttm"]
                out["pe_ratio"] = np.where(eps > 0, c / eps, np.nan)
            if "eps_ttm" in out.columns and "book_value_per_share" in out.columns:
                eps = out["eps_ttm"]
                bv = out["book_value_per_share"]
                intrinsic = 22.5 * eps * bv
                out["graham_number"] = np.sqrt(intrinsic.clip(lower=0.0))
                gn = out["graham_number"].replace(0.0, np.nan)
                out["graham_ratio"] = c / gn

            de = (
                out["debt_to_equity"]
                if "debt_to_equity" in out.columns
                else pd.Series(np.nan, index=out.index)
            ).replace([np.inf, -np.inf], np.nan)
            cr = out["current_ratio"] if "current_ratio" in out.columns else pd.Series(np.nan, index=out.index)
            ic = (
                out["interest_coverage"]
                if "interest_coverage" in out.columns
                else pd.Series(np.nan, index=out.index)
            ).replace([np.inf, -np.inf], np.nan)
            cr_part = (cr / 3.0).clip(0.0, 1.0).fillna(0.5)
            ic_part = (ic / 10.0).clip(0.0, 1.0).fillna(0.5)
            lev_part = (1.0 - de.abs().clip(upper=5.0) / 5.0).clip(0.0, 1.0).fillna(0.5)
            out["financial_strength_score"] = cr_part * 0.34 + ic_part * 0.33 + lev_part * 0.33

    return out


def build_supervised_frame(
    df: pd.DataFrame,
    horizon: int = 1,
    target: str = "log_return_fwd",
    ticker: str | None = None,
    fundamental_lag_days: int = 0,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """
    Predict forward log return over `horizon` days (default 1).
    Rows with NaN features or missing target are dropped.
    Pass `ticker` to attach fundamental ratios (no effect for symbols without filings).
    """
    d = add_features(df, ticker=ticker, fundamental_lag_days=fundamental_lag_days)
    d[target] = np.log(d["close"].shift(-horizon) / d["close"])
    exclude = {
        "open",
        "high",
        "low",
        "close",
        "volume",
        target,
        "return_1d",
        "eps_ttm",
        "book_value_per_share",
    }
    feature_cols = [c for c in d.columns if c not in exclude]
    d = d.dropna(subset=feature_cols + [target])
    X = d[feature_cols]
    y = d[target]
    return X, y, feature_cols


def chronological_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_ratio: float = 0.2,
) -> DatasetSplit:
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1.")
    n = len(X)
    split = int(n * (1.0 - test_ratio))
    if split < 50 or n - split < 10:
        raise ValueError("Not enough rows after split; use a longer history or smaller test_ratio.")

    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    last_features = X.iloc[-1]
    return DatasetSplit(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        feature_names=list(X.columns),
        last_row_features=last_features,
    )
