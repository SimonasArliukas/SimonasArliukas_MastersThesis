# In this script I run the volatility experiment. The raw, NN-smoothed and EMA-smoothed inputs are
# compared, and every model is compared with GARCH(1,1) on the holdout set.

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

os.environ["RAUDYS_PROCESS"] = "garchvol"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Price" / "Src"))
import bootstrap_tests as V
import garch_benchmark as VB
import moving_average_comparison as R
import volatility_data
import volatility_networks

ROOT = Path(__file__).resolve().parents[2]

OUT = ROOT / "Volatility" / "Results" / "volatility_forecasting"
BACKBONES = ["gru", "lstm", "transformer"]
SEEDS = (0, 1, 2, 3, 4)
N_WORKERS = max(1, (os.cpu_count() or 2) - 1)
N_GRID = (10, 21)
H, W = volatility_data.FORECAST_HORIZON, volatility_data.VOL_WINDOW
ANNUAL = np.sqrt(252.0)
MATCH_BURN = 200
N_BOOT, BLOCK = 2000, 10


def full_returns(d: dict) -> np.ndarray:
  return np.concatenate([d["train"], d["val"], d["holdout"]])


def nn_ma(X: np.ndarray, n: int) -> np.ndarray:
  d = R.load_fits()["nn"][n]
  return R.apply_nn_smoothing(R.load_nn_smoothing(d["state"], "cpu"), X, R.CTX - 1, X.shape[1], "cpu", d["w"])


def curvature(ma: np.ndarray) -> float:
  return float(np.nanmean(np.abs(np.diff(ma[:, MATCH_BURN:], 2, axis=1))))


# The EMA is matched to the same smoothness as the NN moving average on the simulated GARCH-t
# series.
def matched_ema(n: int) -> float:
  F = R.fit_walks()
  level = curvature(nn_ma(F, n))
  lo, hi = np.log(1e-3), 0.0
  for _ in range(50):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if curvature(R.ema(F, float(np.exp(mid)))) < level else (lo, mid)
  return float(np.exp(0.5 * (lo + hi)))


# The 20-day volatility is smoothed with the NN moving average or the EMA and given to the model as
# an extra input.
def smoothed_channel(kind: str, param: float) -> dict:
  out = {}
  for r, d in volatility_data.load_regional_returns().items():
    v = pd.Series(full_returns(d)).rolling(W, min_periods=W).std().bfill().values
    ma = nn_ma(v[None], int(param))[0] if kind == "NN" else R.ema(v[None], param)[0]
    ma = np.where(np.isfinite(ma), ma, v)
    out[r] = np.log(ma + volatility_data.EPS)[:, None]
  return out


def load_config(backbone: str) -> dict:
  with open(OUT / f"hyperparameters_{backbone}.json") as f:
    return json.load(f)["hp"]


def forecaster_job(job: dict) -> dict:
  torch.set_num_threads(1)
  per_region, delta_std = volatility_data.build_pooled_vol_datasets(volatility_data.load_regional_returns(), job["smoothed"])
  train_loader = volatility_data.TensorLoader([d[0] for d in per_region.values()], batch_size=64, shuffle=True)
  loaders = {r: dict(val=volatility_data.TensorLoader(d[1], batch_size=1024), holdout=volatility_data.TensorLoader(d[2], batch_size=1024))
             for r, d in per_region.items()}
  cfg = job["cfg"]
  torch.manual_seed(job["seed"])
  np.random.seed(job["seed"])
  model = volatility_networks.VolForecaster(job["backbone"], per_region[volatility_data.REGIONS[0]][0].X.shape[-1], cfg["hidden_dim"],
                                  cfg["num_layers"], cfg["nhead"], cfg["dropout"], volatility_data.SEQ_LEN + 10)
  volatility_networks.train(model, train_loader, {r: l["val"] for r, l in loaders.items()}, cfg["forecaster_epochs"],
                  cfg["lr"], cfg["weight_decay"], delta_std)
  return {r: {sp: volatility_networks.predict(model, l[sp], delta_std) for sp in ("val", "holdout")} for r, l in loaders.items()}


def train_arm(name: str, smoothed: dict | None) -> dict:
  path = OUT / f"preds_{name}.npz"
  if not path.exists():
    print(f"\n=== training the {name} arm ===", flush=True)
    jobs = [dict(backbone=b, cfg=load_config(b), seed=s, smoothed=smoothed) for b in BACKBONES for s in SEEDS]
    with ProcessPoolExecutor(min(N_WORKERS, len(jobs)), mp_context=get_context("spawn")) as pool:
      runs = list(pool.map(forecaster_job, jobs))
    np.savez_compressed(path, **{
        f"{b}|{r}|{sp}": np.stack([run[r][sp] for job, run in zip(jobs, runs) if job["backbone"] == b])
        for b in BACKBONES for r in volatility_data.REGIONS for sp in ("val", "holdout")})
  with np.load(path) as f:
    return {k: f[k] for k in f.files}


def truth() -> dict:
  out = {}
  for r, d in volatility_data.load_regional_returns().items():
    _, val_ds, ho_ds = volatility_data.build_vol_datasets(d)
    origins = VB.split_origins(d, val_ds, ho_ds)
    full = full_returns(d)
    out[r] = {}
    for sp, ds in (("val", val_ds), ("holdout", ho_ds)):
      o = origins[sp]
      tail = VB.garch_tail_var(full, o, VB.GARCH_CFG, H)
      out[r][sp] = dict(now=ds.y_curr.numpy().ravel(), true=ds.y_next.numpy().ravel(),
                        garch=VB.realized_window_log_vol(full, o, tail, W, H))
  return out


# The forecast is converted back to the actual volatility, exp(anchor + predicted difference). IC is
# the Pearson correlation between the real and the predicted change in volatility, and RMSE is
# annualized.
def region_scores(tr: dict, pred_log: np.ndarray, idx=None) -> dict:
  vol = lambda x: np.exp(x) - volatility_data.EPS
  now, true, pred = vol(tr["now"]), vol(tr["true"]), vol(pred_log)
  ql = V.qlike(tr["true"], pred_log)
  if idx is None:
    return dict(IC=V.safe_corr(pred - now, true - now), RMSE=ANNUAL * np.sqrt(np.mean((true - pred) ** 2)), QLIKE=ql.mean())
  return dict(IC=V._rowwise_corr((pred - now)[idx], (true - now)[idx]),
              RMSE=ANNUAL * np.sqrt(np.mean(((true - pred) ** 2)[idx], axis=1)), QLIKE=ql[idx].mean(axis=1))


def evaluate(arms: dict, tr: dict) -> pd.DataFrame:
  regions = list(tr)
  n = len(tr[regions[0]]["holdout"]["true"])
  assert all(len(tr[r]["holdout"]["true"]) == n for r in regions)
  idx = V._block_indices(n, BLOCK, N_BOOT, np.random.default_rng(0))
  score = lambda preds, i=None: {m: np.mean([region_scores(tr[r]["holdout"], preds[r], i)[m] for r in regions], axis=0)
                                 for m in ("IC", "RMSE", "QLIKE")}
  garch = {r: tr[r]["holdout"]["garch"] for r in regions}
  g, g_boot = score(garch), score(garch, idx)
  rows = []
  for b in BACKBONES:
    for arm, P in arms.items():
      preds = {r: P[f"{b}|{r}|holdout"].mean(axis=0) for r in regions}
      a, a_boot = score(preds), score(preds, idx)
      for m in ("IC", "RMSE", "QLIKE"):
        d = a_boot[m] - g_boot[m]
        p = np.mean(d <= 0) if m == "IC" else np.mean(d >= 0)
        rows.append(dict(metric=m, model=b, arm=arm, value=float(a[m]), p=float(p)))
    rows += [dict(metric=m, model=b, arm="GARCH(1,1)", value=float(g[m]), p=np.nan) for m in ("IC", "RMSE", "QLIKE")]
  df = pd.DataFrame(rows)
  df["p_holm"] = np.nan
  for _, i in df[df.arm != "GARCH(1,1)"].groupby(["metric", "arm"]).groups.items():
    df.loc[i, "p_holm"] = V.holm_adjust(df.loc[i, "p"].values)
  return df


def val_qlike(P: dict, tr: dict) -> float:
  return float(np.mean([V.qlike(tr[r]["val"]["true"], P[f"{b}|{r}|val"].mean(axis=0)).mean()
                        for b in BACKBONES for r in tr]))


# The period of the NN moving average (10 or 21 days) is chosen on the validation set. The holdout
# set is used only once, for the final evaluation.
def main() -> None:
  OUT.mkdir(parents=True, exist_ok=True)
  tr = truth()
  nn = {n: train_arm(f"NN{n}", smoothed_channel("NN", n)) for n in N_GRID}
  scores = {n: val_qlike(P, tr) for n, P in nn.items()}
  n = min(scores, key=scores.get)
  print(f"\nNN MA period on validation QLIKE: {scores} -> n = {n}")
  alpha = matched_ema(n)
  json.dump(dict(n=n, val_qlike=scores, ema_alpha=alpha), open(OUT / "smoothers.json", "w"), indent=1)
  print(f"EMA alpha matched to NN MA({n}): {alpha:.4f}")
  arms = {"raw": train_arm("raw", None), "NN": nn[n], "EMA": train_arm("EMA", smoothed_channel("EMA", alpha))}
  df = evaluate(arms, tr)
  df.to_csv(OUT / "results.csv", index=False)
  pd.set_option("display.width", 200)
  for m in ("IC", "RMSE", "QLIKE"):
    d = df[df.metric == m]
    print(f"\n=== Volatility forecasts 5 days ahead, {m} (holdout; Holm p that the arm beats GARCH(1,1)) ===")
    print(d.pivot(index="model", columns="arm", values="value")[["raw", "NN", "EMA", "GARCH(1,1)"]].round(4).to_string())
    print(d[d.arm != "GARCH(1,1)"].pivot(index="model", columns="arm", values="p_holm")[["raw", "NN", "EMA"]].round(4).to_string())


if __name__ == "__main__":
  main()
