# In this script I build the GARCH(1,1) benchmark (equation 15). It is used because it has
# volatility clustering naturally implemented within the model.

import warnings

import numpy as np
from arch import arch_model

import volatility_data

GARCH_SCALE = 100.0
REFIT_EVERY = 21
GARCH_CFG = dict(p=1, q=1, dist="normal")


# 15 of the 20 days in the target window are already known, so GARCH only has to forecast the last 5
# days.
def realized_window_log_vol(
    full_returns: np.ndarray, origins: np.ndarray, tail_var_sum: np.ndarray,
    vol_window: int, horizon: int, eps: float = volatility_data.EPS,
) -> np.ndarray:
  r2 = np.asarray(full_returns, dtype=np.float64) ** 2
  csum = np.concatenate([[0.0], np.cumsum(r2)])
  n_known = vol_window - horizon
  known = csum[origins + 1] - csum[origins + 1 - n_known]
  var = (known + np.maximum(tail_var_sum, 0.0)) / (vol_window - 1)
  return np.log(np.sqrt(var) + eps)


def refit_points(first_origin: int, n_total: int, refit_every: int = REFIT_EVERY) -> list[int]:
  return list(range(first_origin, n_total, refit_every))


def _arch_model(returns, cfg: dict):
  return arch_model(
      returns * GARCH_SCALE, mean="Zero", vol="GARCH", p=cfg["p"], q=cfg["q"],
      dist=cfg["dist"], rescale=False)


def fit_garch(train_returns: np.ndarray, cfg: dict):
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    return _arch_model(train_returns, cfg).fit(disp="off", options={"maxiter": 500}).params


# GARCH is refitted every 21 trading days using only the returns before each refit, so there is no
# look-ahead bias.
def garch_tail_var(
    full_returns: np.ndarray, origins: np.ndarray, cfg: dict, horizon: int,
    refit_every: int | None = REFIT_EVERY,
) -> np.ndarray:
  full_returns = np.asarray(full_returns, dtype=np.float64)
  first = int(origins[0])
  starts = [first] if refit_every is None else refit_points(first, int(origins[-1]) + 1, refit_every)
  out = np.empty(len(origins))
  for k, start in enumerate(starts):
    end = starts[k + 1] if k + 1 < len(starts) else int(origins[-1]) + 1
    in_block = (origins >= start) & (origins < end)
    if not in_block.any():
      continue
    params = fit_garch(full_returns[:start], cfg)
    am = _arch_model(full_returns[:end], cfg)
    with warnings.catch_warnings():
      warnings.simplefilter("ignore")
      fc = am.forecast(params=params, horizon=horizon, start=start, reindex=False)
    var = fc.variance.values[:, :horizon].sum(axis=1) / GARCH_SCALE**2
    out[in_block] = var[origins[in_block] - start]
  return out


def split_origins(region_data: dict, val_ds, holdout_ds) -> dict:
  n_train, n_val = len(region_data["train"]), len(region_data["val"])
  return dict(val=n_train + np.arange(len(val_ds)), holdout=n_train + n_val + np.arange(len(holdout_ds)))
