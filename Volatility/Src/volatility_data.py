# In this script I prepare the data for the volatility model: the inputs of table 9, the EWMA anchor
# and the target.

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
PORTFOLIOS_PICKLE = ROOT_DIR / "Data" / "three_portfolios_returns_2005.pkl"

REGIONS = ["American", "British", "German", "French", "Lithuanian"]
VOL_WINDOW = 20
EXTRA_VOL_WINDOWS = (5, 60, 120)
FORECAST_HORIZON = 5
ABS_RET_FLOOR = 5e-4
EWMA_LAMBDA = 0.94
SIGN_WINDOWS = (5, 20)
SIGN_CLIP = 5.0
SEQ_LEN = 70
EPS = 1e-8


def load_regional_returns(pickle_path=None, price_kind: str = "Equal-Weighted") -> dict:
  pickle_path = pickle_path or PORTFOLIOS_PICKLE
  with open(pickle_path, "rb") as f:
    payload = pickle.load(f)
  train_df = payload["train_portfolios"]
  val_df = payload["val_portfolios"]
  holdout_df = payload["holdout_portfolios"]

  out = {}
  for col in train_df.columns:
    if price_kind not in col:
      continue
    region = col.replace(f" ({price_kind})", "")
    out[region] = dict(
        region=region,
        train=train_df[col].values.astype(np.float64),
        val=val_df[col].values.astype(np.float64),
        holdout=holdout_df[col].values.astype(np.float64),
        train_end=train_df.index[-1],
        val_end=val_df.index[-1],
        dates=train_df.index.append(val_df.index).append(holdout_df.index),
    )
  return out


def compute_log_vol(returns: np.ndarray, vol_window: int = VOL_WINDOW) -> np.ndarray:
  vol = pd.Series(returns).rolling(window=vol_window, min_periods=vol_window).std().values
  return np.log(vol + EPS)


# Signed variables matter for the direction of the price. For example, negative returns increase
# future volatility more than positive returns of the same size.
def compute_sign_features(returns: np.ndarray, vol_window: int = VOL_WINDOW,
                          sign_windows: tuple[int, ...] = SIGN_WINDOWS) -> np.ndarray:
  r = pd.Series(np.asarray(returns, dtype=np.float64))
  sigma = r.rolling(vol_window, min_periods=vol_window).std() + EPS
  cols = [(r / sigma).clip(-SIGN_CLIP, SIGN_CLIP)]
  down_sq = r.clip(upper=0.0) ** 2
  for w in sign_windows:
    cols.append(np.log(np.sqrt(down_sq.rolling(w, min_periods=w).mean()) + ABS_RET_FLOOR))
    cols.append((r.rolling(w, min_periods=w).sum() / (sigma * np.sqrt(w))).clip(-SIGN_CLIP, SIGN_CLIP))
  return np.stack([c.values for c in cols], axis=1).astype(np.float32)


def compute_features(returns: np.ndarray, vol_window: int = VOL_WINDOW,
                     extra_vol_windows: tuple[int, ...] = EXTRA_VOL_WINDOWS) -> np.ndarray:
  cols = [compute_log_vol(returns, vol_window)]
  cols.append(np.log(np.abs(returns) + ABS_RET_FLOOR))
  for w in extra_vol_windows:
    cols.append(compute_log_vol(returns, w))
  feats = np.stack(cols, axis=1).astype(np.float32)
  return np.concatenate([feats, compute_sign_features(returns, vol_window)], axis=1)


def ewma_forecast_var(returns: np.ndarray, horizon: int = FORECAST_HORIZON, lam: float = EWMA_LAMBDA) -> np.ndarray:
  r2 = np.asarray(returns, dtype=np.float64) ** 2
  sigma2 = np.empty_like(r2)
  s = r2[: min(VOL_WINDOW, len(r2))].mean()
  for t, x in enumerate(r2):
    s = lam * s + (1.0 - lam) * x
    sigma2[t] = s
  return horizon * sigma2


# The EWMA anchor (lambda = 0.94) combines the 15 squared returns that are already known with the
# EWMA forecast of the last 5 days.
def compute_anchor(returns: np.ndarray, forecast_var: np.ndarray, vol_window: int = VOL_WINDOW,
                   horizon: int = FORECAST_HORIZON) -> np.ndarray:
  known = pd.Series(np.asarray(returns, dtype=np.float64) ** 2).rolling(
      vol_window - horizon, min_periods=vol_window - horizon).sum().values
  var = (known + forecast_var) / (vol_window - 1)
  return np.log(np.sqrt(var) + EPS).astype(np.float32)


def max_window(vol_window: int = VOL_WINDOW, extra_vol_windows: tuple[int, ...] = EXTRA_VOL_WINDOWS) -> int:
  return max(vol_window, *extra_vol_windows)


class VolWindowDataset:

  def __init__(self, features: np.ndarray, seq_len: int = SEQ_LEN, forecast_horizon: int = FORECAST_HORIZON,
               delta_std: float | None = None, feat_mean: np.ndarray | None = None,
               feat_std: np.ndarray | None = None):
    data = np.asarray(features, dtype=np.float32)
    total_steps = len(data) - seq_len - forecast_horizon + 1
    self.feat_mean = data.mean(axis=0) if feat_mean is None else np.asarray(feat_mean, dtype=np.float32)
    self.feat_std = data.std(axis=0) + 1e-8 if feat_std is None else np.asarray(feat_std, dtype=np.float32)
    data_norm = (data - self.feat_mean) / self.feat_std

    cur_idx = np.arange(total_steps) + seq_len - 1
    y_curr = data[cur_idx, 0]
    y_next = data[cur_idx + forecast_horizon, 0]
    y_base = data[cur_idx, -1]
    resid = y_next - y_base
    self.delta_std = float(np.std(resid)) + 1e-8 if delta_std is None else float(delta_std)

    windows = np.lib.stride_tricks.sliding_window_view(data_norm, seq_len, axis=0)[:total_steps]
    self.X = torch.tensor(np.ascontiguousarray(windows.transpose(0, 2, 1)), dtype=torch.float32)
    col = lambda a: torch.tensor(a, dtype=torch.float32).unsqueeze(-1)
    self.y_curr, self.y_next, self.y_base = col(y_curr), col(y_next), col(y_base)
    self.y_target_norm = col(resid / self.delta_std)

  def __len__(self):
    return len(self.X)


class TensorLoader:
  FIELDS = ("X", "y_target_norm", "y_base")

  def __init__(self, datasets, batch_size: int = 64, shuffle: bool = False):
    datasets = [datasets] if isinstance(datasets, VolWindowDataset) else list(datasets)
    self.tensors = [torch.cat([getattr(d, f) for d in datasets]) for f in self.FIELDS]
    self.n_samples = len(self.tensors[0])
    self.batch_size, self.shuffle = batch_size, shuffle

  def __len__(self):
    return -(-self.n_samples // self.batch_size)

  def __iter__(self):
    order = torch.randperm(self.n_samples) if self.shuffle else torch.arange(self.n_samples)
    for i in range(0, self.n_samples, self.batch_size):
      idx = order[i : i + self.batch_size]
      yield tuple(t[idx] for t in self.tensors)


def _features_with_anchor(returns, forecast_var, extra=None):
  feats = compute_features(returns)
  if extra is not None:
    feats = np.concatenate([feats, extra], axis=1)
  anchor = compute_anchor(returns, forecast_var)
  return np.concatenate([feats, anchor[:, None]], axis=1)


# The training windows end 4 days early, so that no target reaches into the validation set.
def build_vol_datasets_pair(train_returns, val_returns, train_fvar, val_fvar, train_extra=None, val_extra=None,
                            delta_std=None, feat_mean=None, feat_std=None):
  mw = max_window()
  cut = slice(None, -(FORECAST_HORIZON - 1))
  train_features = _features_with_anchor(
      train_returns[cut], train_fvar[cut], train_extra[cut] if train_extra is not None else None)
  train_ds = VolWindowDataset(train_features[mw - 1:], delta_std=delta_std, feat_mean=feat_mean, feat_std=feat_std)

  warmup = (mw - 1) + (SEQ_LEN - 1)
  val_input = np.concatenate([train_returns[-warmup:], val_returns])
  val_input_fvar = np.concatenate([train_fvar[-warmup:], val_fvar])
  val_input_extra = np.concatenate([train_extra[-warmup:], val_extra]) if train_extra is not None else None
  val_features = _features_with_anchor(val_input, val_input_fvar, val_input_extra)[mw - 1:]
  val_ds = VolWindowDataset(val_features, delta_std=train_ds.delta_std,
                            feat_mean=train_ds.feat_mean, feat_std=train_ds.feat_std)
  return train_ds, val_ds


def build_vol_datasets(region_data: dict, smoothed: dict | None = None):
  train_r, val_r, holdout_r = region_data["train"], region_data["val"], region_data["holdout"]
  n_train, n_val = len(train_r), len(val_r)
  fvar = ewma_forecast_var(np.concatenate([train_r, val_r, holdout_r]))
  extra = None
  if smoothed is not None:
    extra = np.asarray(smoothed[region_data["region"]], dtype=np.float32).reshape(-1, 1)
  split_x = lambda a, b: extra[a:b] if extra is not None else None

  train_ds, val_ds = build_vol_datasets_pair(
      train_r, val_r, fvar[:n_train], fvar[n_train:n_train + n_val],
      split_x(0, n_train), split_x(n_train, n_train + n_val))
  _, holdout_ds = build_vol_datasets_pair(
      val_r, holdout_r, fvar[n_train:n_train + n_val], fvar[n_train + n_val:],
      split_x(n_train, n_train + n_val), split_x(n_train + n_val, None),
      delta_std=train_ds.delta_std, feat_mean=train_ds.feat_mean, feat_std=train_ds.feat_std)
  return train_ds, val_ds, holdout_ds


# One pooled model is used for all regions, with a one-hot encoding per region.
def build_pooled_vol_datasets(all_regions: dict, smoothed: dict | None = None) -> tuple[dict, float]:
  regions = list(all_regions)
  per_region = {r: build_vol_datasets(all_regions[r], smoothed) for r in regions}
  resid = torch.cat([tr.y_target_norm * tr.delta_std for tr, _, _ in per_region.values()])
  pooled_delta_std = float(resid.std()) + 1e-8
  for i, region in enumerate(regions):
    for ds in per_region[region]:
      ds.y_target_norm = ds.y_target_norm * ds.delta_std / pooled_delta_std
      ds.delta_std = pooled_delta_std
      onehot = torch.zeros(ds.X.shape[0], ds.X.shape[1], len(regions))
      onehot[..., i] = 1.0
      ds.X = torch.cat([ds.X, onehot], dim=-1)
  return per_region, pooled_delta_std
