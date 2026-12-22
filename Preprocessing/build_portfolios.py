# In this script I build the 5 equal-weighted regional portfolios and split the data into the
# training, validation and holdout sets.

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from download_prices import portfolios

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "Data"
PRICES_DIR = ROOT_DIR / "Prices"

RISK_FREE_RATE = 0.02
DAILY_RF = RISK_FREE_RATE / 252
TRAIN_FRAC = 0.70
VAL_END_FRAC = 0.85

REGION_TICKERS = portfolios


def get_returns(prices: pd.DataFrame) -> pd.DataFrame:
  return prices.pct_change().dropna()


# The maximum Sharpe ratio portfolio was tried as a robustness check. However, it is not used in the
# final experiment, because it can choose only a few stocks out of 10.
def neg_sharpe_ratio(weights, mean_returns, cov_matrix, rf_daily):
  port_return = np.dot(weights, mean_returns)
  port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
  return -(port_return - rf_daily) / port_vol if port_vol > 0 else 0


# Only the dates where every stock has a price are kept, so that the portfolios are comparable with
# each other.
def aligned_region_prices(csv_path: str | Path) -> tuple[pd.DatetimeIndex, dict]:
  df = pd.read_csv(csv_path, index_col=0, parse_dates=True)

  portfolios_raw = {
      name: df[[c for c in tickers if c in df.columns]].copy()
      for name, tickers in REGION_TICKERS.items()
  }

  region_valid_dates = {
      name: raw.dropna(how="any").index for name, raw in portfolios_raw.items()
  }
  common_dates = df.index
  for valid in region_valid_dates.values():
    common_dates = common_dates.intersection(valid)
  common_dates = common_dates.sort_values()

  portfolios_dict = {
      name: raw.ffill().bfill().loc[common_dates]
      for name, raw in portfolios_raw.items()
  }
  return common_dates, portfolios_dict


# The data is split chronologically: the first 70% is used for training, the next 15% for validation
# and the last 15% for the holdout set. The weights are 1/N for every stock, since it requires no
# weight estimation.
def build_portfolios(csv_path: str | Path) -> tuple[dict, dict]:
  common_dates, portfolios_dict = aligned_region_prices(csv_path)

  n_obs = len(common_dates)
  train_end_idx = int(n_obs * TRAIN_FRAC)
  val_end_idx = int(n_obs * VAL_END_FRAC)
  train_dates = common_dates[:train_end_idx]
  val_dates = common_dates[train_end_idx:val_end_idx]
  holdout_dates = common_dates[val_end_idx:]

  train_dict, val_dict, holdout_dict = {}, {}, {}
  for region, p_df in portfolios_dict.items():
    aligned = p_df.loc[common_dates]
    train_dict[region] = aligned.loc[train_dates].copy()
    val_dict[region] = aligned.loc[val_dates].copy()
    holdout_dict[region] = aligned.loc[holdout_dates].copy()

  split_payload = {
      "train_dict": train_dict, "val_dict": val_dict, "holdout_dict": holdout_dict,
  }

  train_portfolios = pd.DataFrame()
  val_portfolios = pd.DataFrame()
  holdout_portfolios = pd.DataFrame()
  portfolio_weights = {"equal_weighted": {}, "inverse_variance": {}, "max_sharpe": {}}

  for region, price_df in train_dict.items():
    returns_df = get_returns(price_df)
    n_assets = returns_df.shape[1]

    w_eq = np.ones(n_assets) / n_assets
    portfolio_weights["equal_weighted"][region] = w_eq
    train_portfolios[f"{region} (Equal-Weighted)"] = returns_df.dot(w_eq)

    inv_var = 1.0 / returns_df.var()
    w_inv_var = (inv_var / inv_var.sum()).values
    portfolio_weights["inverse_variance"][region] = w_inv_var
    train_portfolios[f"{region} (Inverse-Variance)"] = returns_df.dot(w_inv_var)

    mean_ret, cov_mat = returns_df.mean(), returns_df.cov()
    opt_res = minimize(
        neg_sharpe_ratio,
        np.ones(n_assets) / n_assets,
        args=(mean_ret, cov_mat, DAILY_RF),
        method="SLSQP",
        bounds=tuple((0, 1) for _ in range(n_assets)),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w_sharpe = opt_res.x
    portfolio_weights["max_sharpe"][region] = w_sharpe
    train_portfolios[f"{region} (Max-Sharpe)"] = returns_df.dot(w_sharpe)

  train_portfolios.index = pd.to_datetime(train_portfolios.index)

  for region in train_dict:
    w_eq = portfolio_weights["equal_weighted"][region]
    w_inv = portfolio_weights["inverse_variance"][region]
    w_shp = portfolio_weights["max_sharpe"][region]

    val_ext = pd.concat([train_dict[region].iloc[-1:], val_dict[region]])
    val_ret = get_returns(val_ext).loc[val_dict[region].index]
    val_portfolios[f"{region} (Equal-Weighted)"] = val_ret.dot(w_eq)
    val_portfolios[f"{region} (Inverse-Variance)"] = val_ret.dot(w_inv)
    val_portfolios[f"{region} (Max-Sharpe)"] = val_ret.dot(w_shp)

    hold_ext = pd.concat([val_dict[region].iloc[-1:], holdout_dict[region]])
    hold_ret = get_returns(hold_ext).loc[holdout_dict[region].index]
    holdout_portfolios[f"{region} (Equal-Weighted)"] = hold_ret.dot(w_eq)
    holdout_portfolios[f"{region} (Inverse-Variance)"] = hold_ret.dot(w_inv)
    holdout_portfolios[f"{region} (Max-Sharpe)"] = hold_ret.dot(w_shp)

  val_portfolios.index = pd.to_datetime(val_portfolios.index)
  holdout_portfolios.index = pd.to_datetime(holdout_portfolios.index)

  output_payload = {
      "weights": portfolio_weights,
      "train_portfolios": train_portfolios,
      "val_portfolios": val_portfolios,
      "holdout_portfolios": holdout_portfolios,
  }
  return split_payload, output_payload


def describe(split_payload: dict, output_payload: dict) -> None:
  tr, va, ho = (output_payload[k] for k in
                ("train_portfolios", "val_portfolios", "holdout_portfolios"))
  n = len(tr) + len(va) + len(ho)
  print(f"Observations (returns): {n}")
  for name, d in (("Train", tr), ("Validation", va), ("Holdout", ho)):
    print(f"  {name:10s} {len(d):5d} obs  {d.index[0].date()} -> {d.index[-1].date()}")
  print("Constituents per region:")
  for region, p in split_payload["train_dict"].items():
    print(f"  {region:11s} {p.shape[1]:2d}: {', '.join(p.columns)}")


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--csv", type=Path, default=PRICES_DIR / "portfolios_stocks_since_2005.csv")
  ap.add_argument("--tag", default="2005", help="suffix for the output pickles")
  ap.add_argument("--out-dir", type=Path, default=DATA_DIR)
  ap.add_argument("--save-splits", action="store_true",
                  help="also write split_portfolios_<tag>.pkl (off by default)")
  args = ap.parse_args()

  split_payload, output_payload = build_portfolios(args.csv)
  describe(split_payload, output_payload)

  if args.save_splits:
    with open(args.out_dir / f"split_portfolios_{args.tag}.pkl", "wb") as f:
      pickle.dump(split_payload, f)
  out = args.out_dir / f"three_portfolios_returns_{args.tag}.pkl"
  with open(out, "wb") as f:
    pickle.dump(output_payload, f)
  print(f"Saved {out}")
