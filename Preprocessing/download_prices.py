# In this script I download the daily closing prices of all the stocks in the portfolios from Yahoo
# Finance, starting from January 2005.

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
PRICES_DIR = ROOT_DIR / "Prices"

DEFAULT_START = "2005-01-01"
LTL_PER_EUR = 3.4528

portfolios = {
    "American": [
        "AAPL",
        "MSFT",
        "NVDA",
        "GOOGL",
        "AMZN",
        "BRK-B",
        "UNH",
        "JNJ",
        "JPM",
        "XOM",
    ],
    "British": [
        "SHEL.L",
        "AZN.L",
        "ULVR.L",
        "BP.L",
        "LSEG.L",
        "RIO.L",
        "DGE.L",
        "REL.L",
        "BATS.L",
        "HSBA.L",
    ],
    "German": [
        "SAP.DE",
        "SIE.DE",
        "ALV.DE",
        "BMW.DE",
        "DTE.DE",
        "MBG.DE",
        "VOW3.DE",
        "BAS.DE",
        "ADS.DE",
        "DHL.DE",
    ],
    "French": [
        "MC.PA",
        "OR.PA",
        "TTE.PA",
        "SAN.PA",
        "AIR.PA",
        "RMS.PA",
        "SU.PA",
        "BN.PA",
        "EL.PA",
        "DG.PA",
    ],
    "Lithuanian": [
        "TEL1L.VS",
        "APG1L.VS",
        "GRG1L.VS",
        "KNE1L.VS",
        "PZV1L.VS",
        "RSU1L.VS",
        "ZMP1L.VS",
    ],
}


# Lithuanian stocks were quoted in litas before the euro was introduced in 2015. This means that the
# older prices have to be divided by the official exchange rate.
def fix_ltl_rebase(
    prices: pd.DataFrame, tol: float = 0.03, min_tickers: int = 3
) -> list[pd.Timestamp]:
  vs = [c for c in prices.columns if c.endswith(".VS")]
  if not vs:
    return []
  ret = prices[vs].ffill().pct_change()
  target = 1.0 / LTL_PER_EUR - 1.0
  hits = ((ret - target).abs() < tol).sum(axis=1)
  switch_dates = list(hits[hits >= min_tickers].index)
  for d in switch_dates:
    before = prices.index < d
    prices.loc[before, vs] = prices.loc[before, vs] / LTL_PER_EUR
  return switch_dates


# Some prices jump by more than 50% and come back within a few days. These are data errors, so they
# are removed.
def mask_reverting_glitches(
    prices: pd.DataFrame, jump: float = 0.5, window: int = 10, tol: float = 0.15
) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
  masked = []
  for col in prices.columns:
    valid = prices[col].dropna()
    if len(valid) < window + 2:
      continue
    r = valid.pct_change()
    for d in r[r.abs() > jump].index:
      i = valid.index.get_loc(d)
      base = valid.iloc[i - 1]
      seg = valid.iloc[i : i + window]
      back = [k for k in range(1, len(seg)) if abs(seg.iloc[k] / base - 1) < tol]
      if back:
        run = valid.index[i : i + back[0]]
        prices.loc[run, col] = np.nan
        masked.append((col, run[0], run[-1]))
  return masked


# Stocks that do not have data from 2005 or that have long gaps in their history are dropped.
def drop_short_history(
    prices: pd.DataFrame, start: str, tolerance_days: int = 10,
    max_gap_days: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
  cutoff = pd.Timestamp(start) + pd.Timedelta(days=tolerance_days)
  rows = []
  for c in prices.columns:
    s = prices[c]
    first = s.first_valid_index()
    if first is None:
      rows.append(dict(ticker=c, first_date=None, max_gap=None, kept=False,
                       reason="no data (possibly delisted / bad symbol)"))
      continue
    tail = s.loc[first:]
    gap = int(
        tail.isna().astype(int).groupby(tail.notna().cumsum()).sum().max()
    )
    if first > cutoff:
      reason = f"history starts {first.date()}, after {cutoff.date()}"
    elif gap > max_gap_days:
      reason = f"gap of {gap} missing days"
    else:
      reason = ""
    rows.append(dict(ticker=c, first_date=first.date(), max_gap=gap,
                     kept=reason == "", reason=reason))
  report = pd.DataFrame(rows).set_index("ticker")
  return prices[report.index[report.kept]], report


if __name__ == "__main__":
  ap = argparse.ArgumentParser(
      description="Download daily closes, repair known data errors and drop "
                  "tickers that do not reach back to --start."
  )
  ap.add_argument("--start", default=DEFAULT_START)
  ap.add_argument("--tolerance-days", type=int, default=10)
  args = ap.parse_args()

  all_tickers = [t for tickers in portfolios.values() for t in tickers]
  region_of = {t: r for r, ts in portfolios.items() for t in ts}

  df_prices = yf.download(all_tickers, start=args.start, progress=False)["Close"]
  df_prices = df_prices[all_tickers]

  switch_dates = fix_ltl_rebase(df_prices)
  for d in switch_dates:
    print(f"[fix] litas->euro rebase detected on {d.date()}: earlier .VS "
          f"prices divided by {LTL_PER_EUR}")
  for col, first, last in mask_reverting_glitches(df_prices):
    print(f"[fix] masked reverting glitch: {col} {first.date()} .. {last.date()}")

  df_kept, report = drop_short_history(df_prices, args.start, args.tolerance_days)
  report["region"] = report.index.map(region_of)
  print("\nTicker history report:")
  print(report.sort_values(["region", "kept"]).to_string())
  print(f"\nKept {df_kept.shape[1]}/{df_prices.shape[1]} tickers, "
        f"{len(df_kept)} rows ({df_kept.index.min().date()} to "
        f"{df_kept.index.max().date()})")

  year = pd.Timestamp(args.start).year
  PRICES_DIR.mkdir(exist_ok=True)
  prices_path = PRICES_DIR / f"portfolios_stocks_since_{year}.csv"
  df_kept.to_csv(prices_path)
  report.to_csv(PRICES_DIR / f"ticker_history_report_{year}.csv")

  print(f"File saved successfully to: {prices_path}")
