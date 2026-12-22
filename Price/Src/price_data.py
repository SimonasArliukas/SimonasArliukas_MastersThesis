# In this script I load the stock prices and the regional portfolio prices that are used in the
# experiments.

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Preprocessing"))
import build_portfolios

REPO_ROOT = Path(__file__).resolve().parents[2]

PRICES_CSV = REPO_ROOT / "Prices" / "portfolios_stocks_since_2005.csv"
PORTFOLIOS_PICKLE = REPO_ROOT / "Data" / "three_portfolios_returns_2005.pkl"
REGIONS = ["American", "British", "German", "French", "Lithuanian"]


def load_panels(csv_path: str | Path = PRICES_CSV) -> dict[str, pd.DataFrame]:
  _, aligned = build_portfolios.aligned_region_prices(csv_path)
  return {r: df.iloc[1:] for r, df in aligned.items()}


# A proxy for the price is constructed by compounding the daily portfolio returns, starting from
# 100.
def build_full_price_series(
    train_returns: np.ndarray,
    val_returns: np.ndarray,
    holdout_returns: np.ndarray,
    base_price: float = 100.0,
) -> np.ndarray:
  train_prices = base_price * np.cumprod(1.0 + train_returns)
  val_prices = train_prices[-1] * np.cumprod(1.0 + val_returns)
  holdout_prices = val_prices[-1] * np.cumprod(1.0 + holdout_returns)
  return np.concatenate([train_prices, val_prices, holdout_prices])


def load_portfolio_prices(pickle_path: str | Path = PORTFOLIOS_PICKLE) -> dict[str, np.ndarray]:
  with open(pickle_path, "rb") as f:
    payload = pickle.load(f)
  tr, va, ho = (payload[k] for k in ("train_portfolios", "val_portfolios", "holdout_portfolios"))
  out = {}
  for col in tr.columns:
    if "Equal-Weighted" not in col:
      continue
    out[col.replace(" (Equal-Weighted)", "")] = build_full_price_series(
        tr[col].values, va[col].values, ho[col].values)
  return out


# Expanding walk-forward validation: the first half of the data is used for training, and the rest
# is split into 5 folds.
def fold_bounds(n_total: int, initial_train_frac: float = 0.5, n_folds: int = 5):
  train_end = int(n_total * initial_train_frac)
  step = (n_total - train_end) // n_folds
  bounds = []
  for f in range(n_folds):
    val_end = train_end + step if f < n_folds - 1 else n_total
    bounds.append((train_end, val_end))
    train_end = val_end
  return bounds
