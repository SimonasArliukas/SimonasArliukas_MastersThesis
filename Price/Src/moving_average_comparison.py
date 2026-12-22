# In this script I replicate the comparison of moving averages by Raudys and Pabarskaite (2018) and
# add the NN moving average. All moving averages are fitted on synthetic data only, and then they
# are compared at equal levels of smoothness on random walks and on real stocks.

import os
import sys
import time
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy.optimize import linprog
from scipy.signal import fftconvolve, lfilter

import neural_networks as M
import price_data as P

REPO_ROOT = Path(__file__).resolve().parents[2]
INK, INK2, GRID, SURF = "#1f1f1e", "#5f5e58", "#e4e3de", "#fcfcfb"

PROCESS = os.environ.get("RAUDYS_PROCESS", "gauss")
assert PROCESS in ("gauss", "garch", "garchvol"), PROCESS
VOLATILITY = PROCESS == "garchvol"
VOL_W = 20
GARCH_A, GARCH_B, GARCH_NU = 0.074, 0.915, 5.7
GARCH_BURN = 500
NN_VARIANT = os.environ.get("RAUDYS_NN", "base")
assert NN_VARIANT in ("base", "vol"), NN_VARIANT
VOL = NN_VARIANT == "vol"
LONG = 250
SMO_BETA = 0.98

PRICE_DIR = Path(__file__).resolve().parent.parent
_BASE_SUFFIX = "_garch_t" if PROCESS == "garch" else ""
_SUFFIX = _BASE_SUFFIX + ("" if NN_VARIANT == "base" else f"_{NN_VARIANT}")
SERIES_DIR = REPO_ROOT / ("Volatility" if VOLATILITY else "Price")
RESULTS_DIR = SERIES_DIR / "Results" / f"moving_average_comparison{_SUFFIX}"
PLOTS_DIR = SERIES_DIR / "Plots"
FITS = RESULTS_DIR / "fits.pt"
EVAL_NPZ = RESULTS_DIR / "evaluation.npz"

N_SELECT_FOLDS = 3
PERIODS = np.arange(1, 501)
LEVELS = [5, 10, 21, 63]
CMA_PERIODS = np.arange(1, 81)
N_RW, RW_LEN, RW_BURN = 1000, 2000, 500
RW_SEED = 2018
NN_DILATIONS = (1, 2, 4, 8, 16)
WIN = 133
CTX = LONG + 1 if VOL else WIN
CHECK_WALKS = 200 if VOL else 50
N_FIT, FIT_LEN, FIT_SEED = 20, 2500, 7
LP_STRIDE = 8
NN_PERIODS = list(range(3, 14)) + list(range(17, 27)) + list(range(56, 71))
NN_STEPS = 1000
NN_BLOCKS, NN_BLOCK_LEN = 8, 128
NN_LR, NOISE_STD, NN_L, NN_SEED = 1e-3, 0.02, 2.0, 0
N_WORKERS = int(os.environ.get("RAUDYS_WORKERS", 3))
USE_MPS = os.environ.get("RAUDYS_MPS", "0") == "1"
EVAL_CHUNK = 1024
KAMA_CHUNK = 10
CLASSIC = ["SMA", "EMA", "WMA", "SWMA", "DEMA", "TSEMA", "ZMA", "KAMA"]
FAMILIES = ["CMA", "NN"] + CLASSIC


@lru_cache(maxsize=1)
def load_groups() -> list[dict]:
  rng = np.random.default_rng(RW_SEED)
  groups = [dict(X=series(rng, N_RW, RW_BURN + RW_LEN),
                 names=[f"rw{i}" for i in range(N_RW)], kind="random", fit_end=0,
                 eval=(RW_BURN, RW_BURN + RW_LEN))]
  for region, df in P.load_panels().items():
    b = P.fold_bounds(len(df))
    X = df.values.T.astype(np.float64)
    if VOLATILITY:
      vol = pd.DataFrame(X.T).pct_change().rolling(VOL_W, min_periods=VOL_W).std().bfill()
      X = vol.values.T
    groups.append(dict(X=X, names=list(df.columns), kind="stock", dates=df.index,
                       region=region, fit_end=b[0][0], eval=(b[0][0], b[N_SELECT_FOLDS - 1][1])))
  return groups


def fir(X: np.ndarray, w: np.ndarray) -> np.ndarray:
  return fftconvolve(X, w[None, :], axes=1)[:, :X.shape[1]]


def ema(X: np.ndarray, a: float) -> np.ndarray:
  return lfilter([a], [1, a - 1], X, axis=1, zi=(1 - a) * X[:, :1])[0]


def fir_weights(fam: str, n: int) -> np.ndarray:
  i = np.arange(1, n + 1)
  w = {"SMA": np.ones(n), "WMA": i[::-1].astype(float), "SWMA": np.sin(np.pi * i / (n + 1))}[fam]
  return w / w.sum()


def kama(X: np.ndarray, ns: np.ndarray, fast: float = 0.6667, slow: float = 0.0645) -> np.ndarray:
  S, L = X.shape
  absd = np.abs(np.diff(X, axis=1, prepend=X[:, :1]))
  cum = np.cumsum(absd, axis=1)
  out = np.empty((len(ns), S, L))
  C = np.zeros((len(ns), S, L))
  for j, n in enumerate(ns):
    vol = cum[:, n:] - cum[:, :-n]
    er = np.divide(np.abs(X[:, n:] - X[:, :-n]), vol, out=np.zeros_like(vol), where=vol > 0)
    C[j, :, n:] = (er * (fast - slow) + slow) ** 2
  k = X[None, :, 0].repeat(len(ns), 0)
  out[:, :, 0] = k
  for t in range(1, L):
    k = k + C[:, :, t] * (X[None, :, t] - k)
    out[:, :, t] = k
  return out


def classic_versions(X: np.ndarray):
  for j, n in enumerate(PERIODS):
    a = 2.0 / (n + 1)
    for fam in ("SMA", "WMA", "SWMA"):
      yield fam, j, fir(X, fir_weights(fam, n))
    e1 = ema(X, a)
    e2 = ema(e1, a)
    yield "EMA", j, e1
    yield "DEMA", j, 2 * e1 - e2
    yield "TSEMA", j, ema(e2, a)
    b = 0.2
    yield "ZMA", j, lfilter([a * (1 + b)], [1, -(1 - a - a * b)], X, axis=1,
                            zi=(1 - a - a * b) * X[:, :1])[0]
  for c in range(0, len(PERIODS), KAMA_CHUNK):
    ns = PERIODS[c:c + KAMA_CHUNK]
    for j, k in enumerate(kama(X, ns)):
      yield "KAMA", c + j, k


def metrics(X: np.ndarray, MA: np.ndarray, e0: int, e1: int) -> tuple[np.ndarray, np.ndarray]:
  ma = MA[:, e0:e1]
  return np.mean(np.abs(np.diff(ma, 2, axis=1)), axis=1), np.mean(np.abs(X[:, e0:e1] - ma), axis=1)


# For volatility, GARCH-t processes are simulated instead of simple random walks. This is done
# because GARCH captures volatility clustering, while the Student's t-distribution produces heavier
# tails.
def increments(rng: np.random.Generator, k: int, length: int) -> np.ndarray:
  if PROCESS == "gauss":
    return rng.standard_normal((k, length))
  z = rng.standard_t(GARCH_NU, (k, GARCH_BURN + length)) * np.sqrt((GARCH_NU - 2) / GARCH_NU)
  r, s2 = np.empty_like(z), np.ones(k)
  for t in range(z.shape[1]):
    r[:, t] = np.sqrt(s2) * z[:, t]
    s2 = (1 - GARCH_A - GARCH_B) + GARCH_A * r[:, t] ** 2 + GARCH_B * s2
  return r[:, GARCH_BURN:]


def rolling_vol(r: np.ndarray, w: int = VOL_W) -> np.ndarray:
  c1 = np.cumsum(np.pad(r, ((0, 0), (1, 0))), axis=1)
  c2 = np.cumsum(np.pad(r ** 2, ((0, 0), (1, 0))), axis=1)
  s1, s2 = c1[:, w:] - c1[:, :-w], c2[:, w:] - c2[:, :-w]
  return np.sqrt(np.maximum(s2 - s1 ** 2 / w, 0.0) / (w - 1))


def series(rng: np.random.Generator, k: int, length: int) -> np.ndarray:
  if VOLATILITY:
    return rolling_vol(increments(rng, k, length + VOL_W - 1))
  return np.cumsum(increments(rng, k, length), axis=1)


def fit_walks() -> np.ndarray:
  return series(np.random.default_rng(FIT_SEED), N_FIT, FIT_LEN)


def sma_level(F: np.ndarray, n: int, t0: int) -> float:
  return float(np.mean(np.abs(np.diff(fir(F, fir_weights("SMA", n))[:, t0:], 2, axis=1))))


# The custom moving average (CMA) minimizes the lag for a fixed level of smoothness (equation 10).
# Here it is solved exactly as a linear program.
def cma_fit(n: int) -> dict:
  if n == 1:
    return dict(n=1, w=[1.0])
  F = fit_walks()
  t = np.arange(n + 1, FIT_LEN, LP_STRIDE)
  lag = np.concatenate([np.stack([x[t - k] for k in range(n + 2)], axis=1) for x in F])
  y, X, D = lag[:, 0], lag[:, :n], lag[:, :n] - 2 * lag[:, 1:n + 1] + lag[:, 2:n + 2]
  level = float(np.mean(np.abs(D.mean(axis=1))))
  T = len(y)
  Xs_, Ds_ = sp.csr_matrix(X), sp.csr_matrix(D)
  I = sp.identity(T, format="csr")
  Z = lambda r, c: sp.csr_matrix((r, c))
  A = sp.vstack([
      sp.hstack([-Xs_, -I, Z(T, T)]),
      sp.hstack([Xs_, -I, Z(T, T)]),
      sp.hstack([Ds_, Z(T, T), -I]),
      sp.hstack([-Ds_, Z(T, T), -I]),
      sp.hstack([Z(1, n), Z(1, T), sp.csr_matrix(np.full((1, T), 1.0 / T))]),
  ], format="csr")
  b = np.concatenate([-y, y, np.zeros(2 * T), [level]])
  c = np.concatenate([np.zeros(n), np.full(T, 1.0 / T), np.zeros(T)])
  Aeq = sp.hstack([sp.csr_matrix(np.ones((1, n))), Z(1, 2 * T)], format="csr")
  res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[1.0], bounds=(0, None), method="highs-ipm")
  assert res.status == 0, res.message
  return dict(n=int(n), w=res.x[:n].tolist(), level=level, fit_acc=float(res.fun))


def sma_rw_level(n: int) -> float:
  if PROCESS == "gauss":
    return 2.0 / (n * np.sqrt(np.pi))
  if VOLATILITY:
    e = np.diff(series(np.random.default_rng(99), 400, 20001), axis=1)
    return float(np.mean(np.abs(e[:, n:] - e[:, :-n]))) / n
  e = increments(np.random.default_rng(99), 400, 20000)
  return float(np.mean(np.abs(e[:, n:] - e[:, :-n]))) / n


def new_nn_smoothing() -> torch.nn.Module:
  net = M.NNSmoothing(hidden_dim=32, kernel_size=5, dilations=NN_DILATIONS, in_channels=3 if VOL else 1)
  assert net.receptive_field == WIN
  return net


# The NN moving average starts from the CMA and adds a non-linear correction (equation 12). The
# input window is normalized by subtracting the current value and dividing by the standard deviation
# of the daily changes.
def nn_smoothing_ma(net, W: torch.Tensor, w: torch.Tensor, noise: float = 0.0) -> torch.Tensor:
  V = W[..., -WIN:]
  last = V[..., -1:]
  s = torch.diff(V, dim=-1).std(dim=-1, keepdim=True) + 1e-6
  Z = (V - last) / s
  if noise:
    Z = Z + noise * torch.randn_like(Z)
  if VOL:
    dZ = torch.diff(Z, dim=-1, prepend=Z[..., :1]).abs()
    ctx = torch.log(s / (torch.diff(W, dim=-1).std(dim=-1, keepdim=True) + 1e-6)).expand_as(Z)
    inp = torch.stack([Z, dZ, ctx], dim=-1).reshape(-1, WIN, 3)
  else:
    inp = Z.reshape(-1, WIN, 1)
  g = net(inp.contiguous())[:, -1, 0].reshape(Z.shape[:-1])
  cma = (W.flip(-1)[..., :len(w)] * w).sum(-1)
  return cma + s[..., 0] * g


def walks(gen: torch.Generator, k: int, length: int) -> torch.Tensor:
  if PROCESS == "gauss":
    return torch.cumsum(torch.randn(k, length, generator=gen), dim=1)
  rng = np.random.default_rng(int(torch.randint(2 ** 62, (1,), generator=gen)))
  return torch.tensor(series(rng, k, length), dtype=torch.float32)


# The last layer is initialized with zeros, meaning that the network starts exactly from the CMA and
# only learns how to improve it.
def fit_nn_smoothing(n: int) -> dict:
  torch.set_num_threads(1)
  w = torch.tensor(load_fits()["cma"][n]["w"], dtype=torch.float32)
  level = sma_rw_level(n)
  torch.manual_seed(NN_SEED)
  gen = torch.Generator().manual_seed(1000 + n)
  net = new_nn_smoothing()
  last = net.decoder[-1].conv
  torch.nn.init.zeros_(last.weight)
  torch.nn.init.zeros_(last.bias)
  opt = torch.optim.Adam(net.parameters(), lr=NN_LR)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, NN_STEPS)
  t0_ = time.time()
  run = None
  for _ in range(NN_STEPS):
    X = walks(gen, NN_BLOCKS, CTX - 1 + NN_BLOCK_LEN)
    ma = nn_smoothing_ma(net, X.unfold(1, CTX, 1), w, NOISE_STD)
    acc = (X[:, CTX - 1:] - ma).abs().mean()
    smo = (ma[:, 2:] - 2 * ma[:, 1:-1] + ma[:, :-2]).abs().mean()
    if VOL:
      run = smo.detach() if run is None else SMO_BETA * run + (1 - SMO_BETA) * smo.detach()
      smo = smo + (run - smo).detach()
    loss = acc + NN_L * (smo / level - 1).abs()
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    sched.step()
  net.eval()
  X = walks(gen, CHECK_WALKS, CTX - 1 + 2000)
  with torch.no_grad():
    W = X.unfold(1, CTX, 1)
    ma = torch.cat([nn_smoothing_ma(net, W[i:i + 1], w) for i in range(len(W))]).numpy()
    cma = (W.flip(-1)[..., :len(w)] * w).sum(-1).numpy()
  x = X[:, CTX - 1:].numpy()
  smo_ = lambda m: float(np.mean(np.abs(np.diff(m, 2, axis=1))))
  r = dict(n=int(n), level=level, smo_ratio=smo_(ma) / level, cma_smo_ratio=smo_(cma) / level,
           acc=float(np.mean(np.abs(x - ma))), cma_acc=float(np.mean(np.abs(x - cma))))
  print(f"  NN({n}): smo ratio {r['smo_ratio']:.3f} (CMA {r['cma_smo_ratio']:.3f}), "
        f"acc {r['acc']:.3f} vs CMA {r['cma_acc']:.3f} ({100 * (r['acc'] / r['cma_acc'] - 1):+.2f}%), "
        f"{time.time() - t0_:.0f}s", flush=True)
  return dict(r, w=w.tolist(), state={k: v.numpy() for k, v in net.state_dict().items()})


def load_nn_smoothing(state: dict, device) -> torch.nn.Module:
  net = new_nn_smoothing()
  net.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})
  return net.to(device).eval()


def apply_nn_smoothing(net, X: np.ndarray, e0: int, e1: int, device, w) -> np.ndarray:
  out = np.full(X.shape, np.nan)
  w = torch.tensor(w, dtype=torch.float32, device=device)
  for i, x in enumerate(X):
    assert e0 >= CTX - 1, (e0, CTX)
    W = np.lib.stride_tricks.sliding_window_view(x, CTX)[e0 - CTX + 1: e1 - CTX + 1]
    with torch.no_grad():
      out[i, e0:e1] = torch.cat([nn_smoothing_ma(net, c, w) for c in torch.tensor(
          np.ascontiguousarray(W), dtype=torch.float32, device=device).split(EVAL_CHUNK)]).cpu().numpy()
  return out


def classic_job(job) -> dict:
  gi, rows = job
  g = load_groups()[gi]
  X, (e0, e1) = g["X"][rows], g["eval"]
  smo = {f: np.empty((len(PERIODS), len(X))) for f in CLASSIC}
  acc = {f: np.empty((len(PERIODS), len(X))) for f in CLASSIC}
  for fam, j, ma in classic_versions(X):
    smo[fam][j], acc[fam][j] = metrics(X, ma, e0, e1)
  return dict(smo=smo, acc=acc)


def load_fits() -> dict:
  return torch.load(FITS, weights_only=False)


# Firstly, the CMA and the NN moving average are fitted. After that, every moving average is
# evaluated on the random walks and on the stocks.
def run_experiment() -> None:
  groups = load_groups()
  RESULTS_DIR.mkdir(parents=True, exist_ok=True)
  ctx = get_context("spawn")
  t0 = time.time()
  fits = load_fits() if FITS.exists() else {"cma": {}, "nn": {}}
  missing_cma = [n for n in CMA_PERIODS if n not in fits["cma"]]
  if missing_cma:
    with ProcessPoolExecutor(N_WORKERS, mp_context=ctx) as ex:
      for n, r in zip(missing_cma, ex.map(cma_fit, missing_cma)):
        fits["cma"][n] = r
    torch.save(fits, FITS)
  todo = [n for n in NN_PERIODS if n not in fits["nn"]]
  print(f"{len(todo)} NN fits to run ({len(NN_PERIODS) - len(todo)} already saved), "
        f"NN_STEPS={NN_STEPS}", flush=True)
  with ProcessPoolExecutor(N_WORKERS, mp_context=ctx) as ex:
    fut = {ex.submit(fit_nn_smoothing, n): n for n in todo}
    for f in as_completed(fut):
      fits["nn"][fut[f]] = f.result()
      torch.save(fits, FITS)
  cmas = [fits["cma"][n] for n in CMA_PERIODS]
  nn_fits = [fits["nn"][n] for n in NN_PERIODS]
  print(f"fits done in {time.time() - t0:.0f}s", flush=True)

  jobs = [(gi, slice(r, r + 100)) for gi, g in enumerate(groups) for r in range(0, len(g["X"]), 100)]
  with ProcessPoolExecutor(N_WORKERS, mp_context=ctx) as ex:
    classic = list(ex.map(classic_job, jobs))
  print(f"classical MAs done in {time.time() - t0:.0f}s", flush=True)

  device = torch.device("mps" if USE_MPS and torch.backends.mps.is_available() else "cpu")
  torch.set_num_threads(N_WORKERS)
  out = {}
  for f in CLASSIC:
    out[f"smo_{f}"] = np.hstack([c["smo"][f] for c in classic])
    out[f"acc_{f}"] = np.hstack([c["acc"][f] for c in classic])
  for name, versions in [("CMA", [np.array(c["w"]) for c in cmas]), ("NN", nn_fits)]:
    smo, acc = [], []
    for v in versions:
      net = load_nn_smoothing(v["state"], device) if name == "NN" else None
      s_, a_ = [], []
      for g in groups:
        e0, e1 = g["eval"]
        ma = fir(g["X"], v) if name == "CMA" else apply_nn_smoothing(net, g["X"], e0, e1, device, v["w"])
        s, a = metrics(g["X"], ma, e0, e1)
        s_.append(s); a_.append(a)
      smo.append(np.concatenate(s_)); acc.append(np.concatenate(a_))
    out[f"smo_{name}"], out[f"acc_{name}"] = np.array(smo), np.array(acc)
    print(f"{name} evaluated in {time.time() - t0:.0f}s", flush=True)
  out["names"] = np.array([n for g in groups for n in g["names"]])
  out["kind"] = np.array([g["kind"] for g in groups for _ in g["names"]])
  out["nn_periods"] = np.array(NN_PERIODS)
  np.savez_compressed(EVAL_NPZ, **out)


# For every level of smoothness, each moving average uses its version with the largest smoothness
# that does not exceed this level. In essence, this makes the comparison fair.
def select(E: dict) -> pd.DataFrame:
  sma_j = {p: int(np.where(PERIODS == p)[0][0]) for p in LEVELS}
  rows = []
  for p in LEVELS:
    target = E["smo_SMA"][sma_j[p]]
    for f in FAMILIES:
      smo, acc = E[f"smo_{f}"], E[f"acc_{f}"]
      ok = smo <= target[None, :] * (1 + 1e-12)
      key = np.where(ok, smo, -np.inf)
      j = key.argmax(axis=0)
      cols = np.arange(smo.shape[1])
      valid = ok.any(axis=0)
      rows.append(pd.DataFrame(dict(series=E["names"], kind=E["kind"], level=f"P{p}", family=f,
                                    version=j, smo=np.where(valid, smo[j, cols], np.nan),
                                    target=target, acc=np.where(valid, acc[j, cols], np.nan))))
  return pd.concat(rows, ignore_index=True)


def interpolate(E: dict) -> pd.DataFrame:
  rows = []
  for p in LEVELS:
    target = E["smo_SMA"][p - 1]
    for f in FAMILIES:
      S, A = E[f"smo_{f}"], E[f"acc_{f}"]
      v = np.full(S.shape[1], np.nan)
      for i in range(S.shape[1]):
        o = np.argsort(S[:, i])
        s_, a_ = S[o, i], A[o, i]
        if s_[0] <= target[i] <= s_[-1]:
          v[i] = np.interp(np.log(target[i]), np.log(s_), a_)
      rows.append(pd.DataFrame(dict(kind=E["kind"], series=E["names"], level=f"P{p}", family=f, acc=v)))
  return pd.concat(rows).pivot_table(index=["kind", "series", "level"], columns="family", values="acc")


def summarize(piv: pd.DataFrame, kind: str, label: str, tag: str) -> None:
  lv = [f"P{p}" for p in LEVELS]
  pv = piv.loc[kind]
  w = pv.idxmin(axis=1)
  t = pd.crosstab(w, w.index.get_level_values("level")).reindex(index=FAMILIES, columns=lv, fill_value=0)
  t["Total"] = t.sum(axis=1)
  t["percent"] = (100 * t.Total / t.Total.sum()).round(1)
  t = t.sort_values("Total", ascending=False)
  print(f"\n{label}: number of times each moving average was the most accurate\n{t.to_string()}")
  h2h = (pv.NN < pv.CMA).groupby(level="level").mean().mul(100).reindex(lv)
  print(f"NN more accurate than CMA, %: {h2h.round(1).to_dict()}")
  rel = pv.div(pv.SMA, axis=0).groupby(level="level").median()[FAMILIES].T[lv]
  print(f"median accuracy / SMA accuracy at the same smoothness:\n{rel.round(3).to_string()}")


def report(E: dict) -> None:
  sel = select(E)
  piv = sel.pivot_table(index=["kind", "series", "level"], columns="family", values="acc")
  pd.set_option("display.width", 200)
  print("=== Strict paper rule: each family's version with the largest smoothness <= the level ===")
  summarize(piv, "random", "Table 3 -- random walks", "")
  summarize(piv, "stock", "Table 4 -- stocks", "")
  print("\n=== Accuracy interpolated at exactly the level's smoothness ===")
  ipiv = interpolate(E)
  summarize(ipiv, "random", "Table 3 -- random walks", "_interpolated")
  summarize(ipiv, "stock", "Table 4 -- stocks", "_interpolated")
  rows = []
  for f, periods in [("CMA", list(CMA_PERIODS)), ("NN", list(E["nn_periods"]))]:
    for p_ in LEVELS:
      ratio = E[f"smo_{f}"][periods.index(p_)] / E["smo_SMA"][p_ - 1]
      for kind in ["random", "stock"]:
        rows.append(dict(family=f, level=f"P{p_}", kind=kind, median_ratio=np.median(ratio[E["kind"] == kind])))
  ach = pd.DataFrame(rows).pivot_table(index=["kind", "family"], columns="level", values="median_ratio")
  ach = ach[[f"P{p_}" for p_ in LEVELS]]
  print(f"\nAchieved smoothness of CMA(n) / NN(n) relative to SMA(n) (median; 1 = on target):\n{ach.round(3).to_string()}")
  figures(E)


FIG_STOCK = "BP.L"


def fig_style():
  matplotlib.use("Agg")
  plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
                       "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
  fig, ax = plt.subplots(figsize=(8, 5.5), facecolor=SURF)
  ax.set_facecolor(SURF)
  ax.grid(True, color=GRID, lw=0.8)
  ax.set_axisbelow(True)
  for sp_ in ["top", "right"]:
    ax.spines[sp_].set_visible(False)
  return plt, fig, ax


def fig_save(plt, fig, ax, name: str, title: str, subtitle: str) -> None:
  ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold", pad=22 if subtitle else 10)
  if subtitle:
    ax.text(0, 1.01, subtitle, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
  ax.legend(frameon=False, fontsize=10)
  fig.tight_layout()
  PLOTS_DIR.mkdir(parents=True, exist_ok=True)
  fig.savefig(PLOTS_DIR / name, dpi=200, facecolor=SURF)
  plt.close(fig)


COL = {"SMA": "#1f1f1e", "EMA": "#2a78d6", "WMA": "#8a8984", "TSEMA": "#eda100",
       "CMA": "#eb6834", "NN": "#1baf7a"}
LABEL = {"CMA": "CMA (Raudys)", "NN": "NN MA"}


def frontier(ax, E: dict, fams: list[str]) -> None:
  i = int(np.where(E["names"] == FIG_STOCK)[0][0])
  lo, hi = E["smo_SMA"][69, i], E["smo_SMA"][3, i]
  for f in fams:
    s_, a_ = E[f"smo_{f}"][:, i], E[f"acc_{f}"][:, i]
    if f == "NN":
      ns = np.array(E["nn_periods"])
      runs = np.split(np.arange(len(ns)), np.where(np.diff(ns) > 1)[0] + 1)
      for r, idx in enumerate(runs):
        k = idx[(s_[idx] >= lo) & (s_[idx] <= hi)]
        ax.plot(s_[k], a_[k], color=COL[f], lw=2, marker="o", ms=5, label=LABEL[f] if r == 0 else None)
      continue
    k = (s_ >= lo) & (s_ <= hi)
    o = np.argsort(s_[k])
    ax.plot(s_[k][o], a_[k][o], color=COL[f], lw=2, label=LABEL.get(f, f))
  for p_ in LEVELS:
    v = E["smo_SMA"][p_ - 1, i]
    ax.axvline(v, color=INK2, lw=0.8, ls=":", zorder=1)
    ax.text(v, 1.0, f" P{p_}", transform=ax.get_xaxis_transform(), color=INK2, fontsize=9, va="top")
  ax.set_xlim(lo, hi)
  ax.set_xlabel("Smoothness  (← smoother)")
  ax.set_ylabel("Accuracy  (↓ more accurate)")


def fig_combined(E: dict) -> None:
  plt, fig, ax = fig_style()
  frontier(ax, E, ["SMA", "EMA", "WMA", "TSEMA", "CMA", "NN"])
  fig_save(plt, fig, ax, f"figure4_moving_average_comparison{_SUFFIX}.png",
           "Comparing moving averages based on smoothness-lag ratio", "")


def figures(E: dict) -> None:
  fig_combined(E)


if __name__ == "__main__":
  if "--report" not in sys.argv:
    run_experiment()
  report(dict(np.load(EVAL_NPZ)))
