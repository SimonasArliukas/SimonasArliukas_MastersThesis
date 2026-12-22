# In this script I define the statistics used in the result tables: the correlation, the moving
# block bootstrap, QLIKE and the Holm correction.

import numpy as np


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
  if np.std(a) < 1e-10 or np.std(b) < 1e-10:
    return 0.0
  return float(np.corrcoef(a, b)[0, 1])


def _rowwise_corr(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
  Xc = X - X.mean(axis=1, keepdims=True)
  Yc = Y - Y.mean(axis=1, keepdims=True)
  den = np.sqrt((Xc**2).sum(axis=1) * (Yc**2).sum(axis=1))
  return np.where(den > 1e-12, (Xc * Yc).sum(axis=1) / np.maximum(den, 1e-12), 0.0)


# Blocks of 10 days are resampled. This is done because the 5-day targets overlap, so single days
# are not independent.
def _block_indices(n: int, block_size: int, n_bootstrap: int, rng: np.random.Generator) -> np.ndarray:
  b = max(1, min(block_size, n))
  n_blocks = int(np.ceil(n / b))
  starts = rng.integers(0, n - b + 1, size=(n_bootstrap, n_blocks))
  idx = (starts[:, :, None] + np.arange(b)[None, None, :]).reshape(n_bootstrap, -1)
  return idx[:, :n]


def qlike(true_log_vol: np.ndarray, pred_log_vol: np.ndarray) -> np.ndarray:
  two_e = np.minimum(2.0 * (np.asarray(true_log_vol, dtype=np.float64) - np.asarray(pred_log_vol, dtype=np.float64)), 10.0)
  return np.exp(two_e) - two_e - 1.0


# The Holm correction adjusts the p-values because 3 models are tested at the same time.
def holm_adjust(p_values) -> np.ndarray:
  p = np.asarray(p_values, dtype=np.float64)
  order = np.argsort(p)
  m = len(p)
  adj = np.empty(m)
  running = 0.0
  for rank, i in enumerate(order):
    running = max(running, (m - rank) * p[i])
    adj[i] = min(running, 1.0)
  return adj
