# In this script I test whether the NN-smoothed price helps to predict the price 5 days ahead,
# compared to the EMA-smoothed price and the raw price.

import functools
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Volatility" / "Src"))
import bootstrap_tests as VV
import moving_average_comparison as R
import neural_networks as M
import price_data as P

assert R.PROCESS == "gauss" and R.NN_VARIANT == "base", "run with RAUDYS_PROCESS / RAUDYS_NN unset"

OUT_DIR = R.PRICE_DIR / "Results" / "price_forecasting"
NN_DIR = OUT_DIR / "nn_smoothing"
REGIONS = P.REGIONS
SEQ, H, SMA_WINDOW = 70, 5, 50
N_GRID = (10, 21, 50)
SMOOTHERS = ["NN", "EMA", "TSEMA"]
ARMS = ["raw"] + SMOOTHERS
BACKBONES = ["gru", "lstm", "transformer"]
N_FOLDS, N_SELECT = 5, 3
SELECT_FOLDS, ALL_FOLDS = tuple(range(N_SELECT)), tuple(range(N_FOLDS))
TUNE_SEEDS, SEEDS = (0, 1, 2), (0, 1, 2, 3, 4)
N_WORKERS = max(1, (os.cpu_count() or 2) - 2)
MATCH_BURN = 200

DEFAULT_HP = {b: dict(hidden_dim=c["hidden_dim"], num_layers=c["num_layers"], dropout=c["dropout"], lr=c["lr"],
                      epochs=10, batch_size=128, weight_decay=1e-3, lambda_var=0.05)
              for b, c in M.BACKBONE_CONFIGS.items()}
SEARCH_SPACE = dict(
    hidden_dim=[16, 32, 64, 128],
    num_layers=[1, 2],
    dropout=[0.0, 0.1, 0.3],
    lr=[5e-4, 1e-3, 2e-3, 4e-3],
    epochs=[5, 10, 20],
    batch_size=[64, 128, 256],
    weight_decay=[1e-4, 1e-3, 1e-2],
    lambda_var=[0.0, 0.02, 0.05, 0.1, 0.2],
)
N_TRIALS = 12


def tsema(X: np.ndarray, a: float) -> np.ndarray:
  return R.ema(R.ema(R.ema(X, a), a), a)


def curvature(ma: np.ndarray) -> float:
  return float(np.mean(np.abs(np.diff(ma[:, MATCH_BURN:], 2, axis=1))))


def load_nn_smoothings() -> dict:
  fits = R.load_fits()["nn"]
  out = {}
  for n in N_GRID:
    own = NN_DIR / f"nn_smoothing_{n}.pt"
    if n not in fits and not own.exists():
      print(f"  fitting NN({n}) on random walks", flush=True)
      own.parent.mkdir(parents=True, exist_ok=True)
      torch.save(R.fit_nn_smoothing(n), own)
    out[n] = fits[n] if n in fits else torch.load(own, weights_only=False)
  return out


# The EMA and TSEMA are matched to the same smoothness as the NN moving average. This is done
# because a fair comparison has to be made at equal levels of smoothness.
def match_smoothers(nn_fits: dict) -> dict:
  F = R.fit_walks()
  out = {}
  for n, d in nn_fits.items():
    level = float(d["level"] * d["smo_ratio"])
    row = dict(level=level)
    for name, f in (("EMA", R.ema), ("TSEMA", tsema)):
      lo, hi = np.log(1e-3), 0.0
      for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if curvature(f(F, float(np.exp(mid)))) < level else (lo, mid)
      row[name] = float(np.exp(0.5 * (lo + hi)))
      row[f"{name}_curvature"] = curvature(f(F, row[name]))
    out[str(n)] = row
    print(f"  n={n}: level {level:.4f} | EMA alpha {row['EMA']:.4f} | TSEMA alpha {row['TSEMA']:.4f}")
  return out


def load_series() -> dict:
  return P.load_portfolio_prices()


def series_start(x: np.ndarray) -> int:
  return int(np.argmax(np.isfinite(x)))


def build_paths(nn_fits: dict, matched: dict) -> dict:
  ports = load_series()
  lengths = {len(v) for v in ports.values()}
  assert len(lengths) == 1, lengths
  T = lengths.pop()
  e0, e1 = P.fold_bounds(T, n_folds=N_FOLDS)[0][0], P.fold_bounds(T, n_folds=N_FOLDS)[N_SELECT - 1][1]
  arrays, stats = {}, []
  for r, px in ports.items():
    full = np.asarray(px, dtype=np.float64)
    s0 = series_start(full)
    X = full[None, s0:]
    assert np.all(np.isfinite(X)) and np.all(X > 0), r
    arrays[f"{r}|series"] = full
    pad = lambda ma: np.concatenate([np.full(s0, np.nan), ma[0]])
    for n, d in nn_fits.items():
      m = matched[str(n)]
      mas = {"NN": R.apply_nn_smoothing(R.load_nn_smoothing(d["state"], "cpu"), X, R.CTX - 1, X.shape[1], "cpu", d["w"]),
             "EMA": R.ema(X, m["EMA"]), "TSEMA": tsema(X, m["TSEMA"])}
      sma = R.fir(X, R.fir_weights("SMA", n))
      smo = lambda ma: float(np.mean(np.abs(np.diff(ma[0, e0 - s0:e1 - s0], 2))))
      acc = lambda ma: float(np.mean(np.abs(X[0, e0 - s0:e1 - s0] - ma[0, e0 - s0:e1 - s0])))
      for s, ma in mas.items():
        assert np.all(ma[0, R.CTX - 1:] > 0), (r, s, n)
        arrays[f"{r}|{s}|{n}"] = pad(ma)
        stats.append(dict(region=r, n=n, smoother=s, smo_vs_sma=smo(ma) / smo(sma), acc_vs_sma=acc(ma) / acc(sma)))
  np.savez_compressed(OUT_DIR / "paths.npz", **arrays)
  st = pd.DataFrame(stats)
  print(f"  on the real price series (selection folds), relative to SMA(n), region mean:")
  print(st.groupby(["n", "smoother"])[["smo_vs_sma", "acc_vs_sma"]].mean().round(3).to_string())
  return dict(T=T)


@functools.lru_cache(maxsize=None)
def paths() -> dict:
  with np.load(OUT_DIR / "paths.npz") as f:
    return {k: f[k] for k in f.files}


# The input is the 70-day path of the price (and of the smoothed price) as the log distance from
# today's price scaled by the standard deviation. The target is the 5-day price change scaled by the
# 50-day moving average.
def windows(region: str, arm: str, n: int):
  p = paths()
  px = p[f"{region}|series"]
  lp = np.log(px)
  sma = pd.Series(px).rolling(SMA_WINDOW, min_periods=SMA_WINDOW).mean().values
  t = np.arange(series_start(px) + max(R.CTX - 1 + SEQ - 1, SMA_WINDOW - 1), len(px) - H)
  W = sliding_window_view(lp, SEQ)[t - SEQ + 1]
  sig = np.diff(W, axis=1).std(axis=1, keepdims=True) + 1e-8
  chans = [(W - W[:, -1:]) / sig]
  if arm != "raw":
    Wm = sliding_window_view(np.log(p[f"{region}|{arm}|{n}"]), SEQ)[t - SEQ + 1]
    chans.insert(0, (Wm - W[:, -1:]) / sig)
  X = np.stack(chans, axis=-1).astype(np.float32)
  assert np.all(np.isfinite(X)), (region, arm)
  return t, X, (px[t + H] - px[t]) / sma[t]


@functools.lru_cache(maxsize=None)
def fold_data(fold: int, arm: str, n: int) -> dict:
  T = len(paths()[f"{REGIONS[0]}|series"])
  te, ve = P.fold_bounds(T, n_folds=N_FOLDS)[fold]
  out = {}
  for r in REGIONS:
    t, X, y = windows(r, arm, n)
    tr, va = t + H <= te - 1, (t >= te) & (t + H <= ve - 1)
    std = float(y[tr].std())
    out[r] = dict(xtr=X[tr], ytr=torch.tensor(y[tr] / std, dtype=torch.float32)[:, None], xva=X[va],
                  y=y[va], std=std)
  pooled = np.concatenate([d["xtr"] for d in out.values()]).reshape(-1, out[REGIONS[0]]["xtr"].shape[-1])
  scale = pooled.std(axis=0)
  for d in out.values():
    d["xtr"], d["xva"] = torch.tensor(d["xtr"] / scale), torch.tensor(d["xva"] / scale)
  return out


def truth(folds) -> dict:
  out = {}
  for r in REGIONS:
    parts = [fold_data(f, "raw", N_GRID[0])[r] for f in folds]
    out[r] = dict(y=np.concatenate([p["y"] for p in parts]),
                  std=np.concatenate([np.full(len(p["y"]), p["std"]) for p in parts]))
  return out


def make_backbone(backbone: str, hp: dict, input_dim: int):
  if backbone == "gru":
    return M.GRUPredictor(input_dim, hp["hidden_dim"], hp["num_layers"], hp["dropout"])
  if backbone == "lstm":
    return M.LSTMPredictor(input_dim, hp["hidden_dim"], hp["num_layers"], hp["dropout"])
  return M.TransformerPredictor(input_dim, d_model=hp["hidden_dim"], nhead=1, dim_feedforward=hp["hidden_dim"] * 2,
                                num_layers=hp["num_layers"], max_seq_len=SEQ + 10, dropout=hp["dropout"])


def _with_onehot(x: torch.Tensor, i: int) -> torch.Tensor:
  oh = torch.zeros(*x.shape[:2], len(REGIONS))
  oh[..., i] = 1.0
  return torch.cat([x, oh], dim=-1)


def forecaster_job(job: dict) -> dict:
  torch.set_num_threads(1)
  hp, seed = job["hp"], job["seed"]
  preds = {}
  for f in job["folds"]:
    data = fold_data(f, job["arm"], job["n"])
    feats = {r: (_with_onehot(d["xtr"], i), _with_onehot(d["xva"], i)) for i, (r, d) in enumerate(data.items())}
    Xtr = torch.cat([v[0] for v in feats.values()])
    Ytr = torch.cat([d["ytr"] for d in data.values()])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = make_backbone(job["backbone"], hp, Xtr.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=hp["epochs"])
    for _ in range(hp["epochs"]):
      model.train()
      for b in torch.randperm(len(Xtr)).split(hp["batch_size"]):
        opt.zero_grad()
        loss = M._predictor_loss(model(Xtr[b]), Ytr[b], hp["lambda_var"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
      sched.step()
    model.eval()
    with torch.no_grad():
      preds[f] = {r: model(feats[r][1]).numpy().ravel() * data[r]["std"] for r in data}
  return dict(backbone=job["backbone"], arm=job["arm"], n=job["n"], seed=seed, preds=preds)


def run_jobs(fn, jobs: list[dict], label: str = "") -> list[dict]:
  if not jobs:
    return []
  out = []
  with ProcessPoolExecutor(max_workers=min(N_WORKERS, len(jobs)), mp_context=get_context("spawn")) as pool:
    for i, res in enumerate(pool.map(fn, jobs), start=1):
      out.append(res)
      print(f"  [{label}] {i}/{len(jobs)} done", flush=True)
  return out


def jobs_for(backbone, hp, arm, n, seeds, folds) -> list[dict]:
  return [dict(backbone=backbone, hp=hp, arm=arm, n=n, seed=s, folds=folds) for s in seeds]


def stack(runs: list[dict], folds) -> dict:
  runs = sorted(runs, key=lambda r: r["seed"])
  return {r: np.stack([np.concatenate([run["preds"][f][r] for f in folds]) for run in runs]) for r in REGIONS}


def score(runs: list[dict], tr: dict, folds=SELECT_FOLDS) -> dict:
  pr = stack(runs, folds)
  ics = {r: VV.safe_corr(pr[r].mean(axis=0), tr[r]["y"]) for r in REGIONS}
  seed_scores = [np.mean([VV.safe_corr(pr[r][i], tr[r]["y"]) for r in REGIONS]) for i in range(len(runs))]
  return dict(score=round(float(np.mean(list(ics.values()))), 5),
              seed_score_mean=round(float(np.mean(seed_scores)), 5),
              seed_score_std=round(float(np.std(seed_scores)), 5),
              **{f"ic_{r}": round(v, 4) for r, v in ics.items()})


def _cached(path, compute):
  if path.exists():
    print(f"  [skip] {path.name} exists")
    with open(path) as f:
      return json.load(f)
  out = compute()
  with open(path, "w") as f:
    json.dump(out, f, indent=2)
  return out


def select_n() -> dict:
  tr = truth(SELECT_FOLDS)
  jobs = [j for n in N_GRID for b in BACKBONES for j in jobs_for(b, DEFAULT_HP[b], "NN", n, TUNE_SEEDS, SELECT_FOLDS)]
  results = run_jobs(forecaster_job, jobs, label="n selection")
  rows = [dict(n=n, backbone=b, **score([x for x in results if x["n"] == n and x["backbone"] == b], tr))
          for n in N_GRID for b in BACKBONES]
  df = pd.DataFrame(rows)
  print(df.to_string(index=False))
  mean = df.groupby("n").score.mean()
  print(f"  mean over backbones: {mean.round(4).to_dict()}")
  return dict(n=int(mean.idxmax()), scores={str(k): float(v) for k, v in mean.items()})


# The hyperparameters are tuned only on the NN arm. This means that any tuning advantage goes to the
# NN moving average.
def tune_nn_arm(n: int) -> dict:
  tr = truth(SELECT_FOLDS)
  best = {}
  for b in BACKBONES:
    def tune(b=b):
      rng = random.Random(0)
      configs, seen = [dict(DEFAULT_HP[b])], {json.dumps(DEFAULT_HP[b], sort_keys=True)}
      while len(configs) < N_TRIALS:
        hp = {**DEFAULT_HP[b], **{k: rng.choice(v) for k, v in SEARCH_SPACE.items()}}
        if (key := json.dumps(hp, sort_keys=True)) not in seen:
          seen.add(key)
          configs.append(hp)
      jobs = [j for hp in configs for j in jobs_for(b, hp, "NN", n, TUNE_SEEDS, SELECT_FOLDS)]
      results = run_jobs(forecaster_job, jobs, label=f"{b} tuning")
      k = len(TUNE_SEEDS)
      rows = [dict(trial=t, **hp, **score(results[t * k:(t + 1) * k], tr)) for t, hp in enumerate(configs)]
      df = pd.DataFrame(rows).sort_values("score", ascending=False)
      print(df.to_string(index=False))
      return dict(hp=configs[int(df.iloc[0].trial)], score=float(df.iloc[0].score))
    best[b] = _cached(OUT_DIR / f"hyperparameters_{b}.json", tune)["hp"]
    print(f"  {b}: {best[b]}")
  return best


def train_arms(n: int, configs: dict) -> None:
  for arm in [a for a in ARMS if not (OUT_DIR / f"preds_{a}.npz").exists()]:
    jobs = [j for b in BACKBONES for j in jobs_for(b, configs[b], arm, n, SEEDS, ALL_FOLDS)]
    results = run_jobs(forecaster_job, jobs, label=f"{arm} ensembles")
    np.savez_compressed(OUT_DIR / f"preds_{arm}.npz", **{
        f"{b}|{r}": a for b in BACKBONES
        for r, a in stack([x for x in results if x["backbone"] == b], ALL_FOLDS).items()})


# Block bootstrap: the same blocks of days are resampled in every region, because it preserves the
# dependence in the time series data.
def pooled_ic_bootstrap(y: dict, a: dict, b: dict, n_bootstrap=2000, block_size=10, seed=0) -> dict:
  regions = list(y)
  n = len(y[regions[0]])
  idx = VV._block_indices(n, block_size, n_bootstrap, np.random.default_rng(seed))
  diffs = np.mean([VV._rowwise_corr(a[r][idx], y[r][idx]) - VV._rowwise_corr(b[r][idx], y[r][idx])
                   for r in regions], axis=0)
  ic_a = float(np.mean([VV.safe_corr(a[r], y[r]) for r in regions]))
  ic_b = float(np.mean([VV.safe_corr(b[r], y[r]) for r in regions]))
  lo, hi = np.percentile(diffs, [2.5, 97.5])
  return dict(n=n, IC_a=ic_a, IC_b=ic_b, IC_diff=ic_a - ic_b, CI_low=float(lo), CI_high=float(hi),
              p_one_sided=float(np.mean(diffs <= 0)))


def pooled_rmse_bootstrap(y: dict, a: dict, b: dict, n_bootstrap=2000, block_size=10, seed=0) -> float:
  regions = list(y)
  idx = VV._block_indices(len(y[regions[0]]), block_size, n_bootstrap, np.random.default_rng(seed))
  rmse = lambda f: np.mean([np.sqrt(np.mean((y[r][idx] - f[r][idx]) ** 2, axis=1)) for r in regions], axis=0)
  return float(np.mean(rmse(a) - rmse(b) >= 0))


# The prediction is converted back to the price and compared with the random walk. The random walk
# is a martingale process, so the benchmark is just today's price.
def evaluate() -> pd.DataFrame:
  T = len(paths()[f"{REGIONS[0]}|series"])
  bounds = P.fold_bounds(T, n_folds=N_FOLDS)
  n_sel = sum(len(fold_data(f, "raw", N_GRID[0])[REGIONS[0]]["y"]) for f in SELECT_FOLDS)
  s = slice(n_sel, None)
  x0, x1, sma = {}, {}, {}
  for r in REGIONS:
    t = windows(r, "raw", N_GRID[0])[0]
    o = np.concatenate([t[(t >= te) & (t + H <= ve - 1)] for te, ve in bounds])[s]
    px = paths()[f"{r}|series"]
    x0[r], x1[r] = px[o], px[o + H]
    sma[r] = pd.Series(px).rolling(SMA_WINDOW, min_periods=SMA_WINDOW).mean().values[o]
  bench_name, bench = "Random walk", {r: np.zeros(len(x0[r])) for r in REGIONS}
  level = lambda q: {r: x0[r] + q[r] * sma[r] for r in REGIONS}
  xb = level(bench)
  metrics = ["IC", "RMSE"]

  def value(metric, xh):
    if metric == "IC":
      return float(np.mean([VV.safe_corr(xh[r], x1[r]) for r in REGIONS]))
    return float(np.mean([np.sqrt(np.mean((x1[r] - xh[r]) ** 2)) for r in REGIONS]))

  rows = []
  for b in BACKBONES:
    for arm in ARMS:
      with np.load(OUT_DIR / f"preds_{arm}.npz") as f:
        xh = level({r: f[f"{b}|{r}"][:, s].mean(axis=0) for r in REGIONS})
      for m in metrics:
        if m == "IC":
          p = pooled_ic_bootstrap(x1, xh, xb)["p_one_sided"]
        else:
          p = pooled_rmse_bootstrap(x1, xh, xb)
        rows.append(dict(metric=m, model=b, arm=arm, value=value(m, xh), p=p))
    rows += [dict(metric=m, model=b, arm=bench_name, value=value(m, xb), p=np.nan) for m in metrics]
  df = pd.DataFrame(rows)
  df["p_holm"] = np.nan
  for _, idx in df[df.arm != bench_name].groupby(["metric", "arm"]).groups.items():
    df.loc[idx, "p_holm"] = VV.holm_adjust(df.loc[idx, "p"].values)
  df.to_csv(OUT_DIR / "results.csv", index=False)

  pd.set_option("display.width", 220)
  for m in metrics:
    d = df[df.metric == m]
    print(f"\n=== Price forecasts 5 days ahead, {m} (confirm folds; Holm p that the arm beats {bench_name}) ===")
    print(d.pivot(index="model", columns="arm", values="value")[ARMS + [bench_name]].round(4).to_string())
    print(d[d.arm != bench_name].pivot(index="model", columns="arm", values="p_holm")[ARMS].round(4).to_string())
  return df


def prepare() -> None:
  OUT_DIR.mkdir(parents=True, exist_ok=True)
  if not (OUT_DIR / "paths.npz").exists():
    print(f"\n{'=' * 70}\nSmoothers: NN fits, EMA / TSEMA matched to the NN's curvature\n{'=' * 70}", flush=True)
    nn_fits = load_nn_smoothings()
    matched = _cached(OUT_DIR / "matched_smoothers.json", lambda: match_smoothers(nn_fits))
    build_paths(nn_fits, matched)


def pilot() -> None:
  tr = truth(ALL_FOLDS)
  for b in BACKBONES:
    for arm in ARMS:
      t0 = time.time()
      res = forecaster_job(jobs_for(b, DEFAULT_HP[b], arm, N_GRID[0], (0,), ALL_FOLDS)[0])
      print(f"  {b} {arm}: 5 folds in {time.time() - t0:.0f}s | region-mean IC "
            f"{score([res], tr, ALL_FOLDS)['score']:.4f}", flush=True)


if __name__ == "__main__":
  prepare()
  if sys.argv[1:] == ["pilot"]:
    pilot()
    sys.exit()
  if sys.argv[1:] != ["eval"]:
    print(f"\n{'=' * 70}\nSelecting the NN period n\n{'=' * 70}", flush=True)
    n = _cached(OUT_DIR / "selected_n.json", select_n)["n"]
    print(f"  n = {n}")
    print(f"\n{'=' * 70}\nTuning the forecasters on the NN arm\n{'=' * 70}", flush=True)
    configs = tune_nn_arm(n)
    print(f"\n{'=' * 70}\nTraining every arm ({len(SEEDS)} seeds x {N_FOLDS} folds)\n{'=' * 70}", flush=True)
    train_arms(n, configs)
  evaluate()
