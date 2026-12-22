# In this script I run the robustness checks of section 4.9. Firstly, the NN moving average is
# evolved with a genetic algorithm (multi-criterion optimization). Secondly, the network is trained
# to predict the moving average a few days ahead to remove its lag.

import functools
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

import moving_average_comparison as R

assert R.PROCESS == "gauss", "price only"

K = 80
OUT = R.PRICE_DIR / "Results" / "robustness_checks"
AHEAD_FITS = OUT / "ahead_fits.pt"
LVL = [f"P{p}" for p in R.LEVELS]
THREADS = int(os.environ.get("NMA_THREADS", 4))

J = 17
GA_HIDDEN, POP = 8, 128
GENS = int(os.environ.get("NMA_GENS", 3000))
CMA_N = (2, 80)
GA_WALKS, GA_SEED = 12, 11
SMO_RANGE = (70, 3)
DE_F, DE_CR, NEIGH = 0.5, 0.9, 6

AHEAD_N = [4, 5, 6, 9, 10, 11, 19, 21, 23, 57, 63, 69]
AHEAD_H = [1, 2, 3, 5, "full"]
AHEAD_HIDDEN, AHEAD_STEPS, AHEAD_LR, AHEAD_L = 16, 3000, 3e-3, 2.0
AHEAD_BLOCKS, AHEAD_LEN = 16, 256
CUT = 35
CLASSIC_N = np.arange(1, 201)


def basis() -> torch.Tensor:
  u = np.log1p(np.arange(K))
  c = np.linspace(0, u[-1], J - 1)
  return torch.tensor(np.hstack([np.exp(-0.5 * ((u[:, None] - c) / (c[1] - c[0])) ** 2),
                                 np.arange(K)[:, None] / (K - 1)]), dtype=torch.float32)


PHI = basis()
PHI_IN = PHI / PHI.sum(0)


def n_net(H: int) -> int:
  return 2 * H * J + H


def windows(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  V = X.unfold(1, K, 1).flip(-1)
  s = torch.diff(V, dim=-1).std(dim=-1, keepdim=True) + 1e-6
  return V, (V - V[..., :1]) / s


def nma(P: torch.Tensor, H: int, V: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
  W1 = P[:, K:K + H * J].reshape(-1, H, J)
  c1 = P[:, K + H * J:K + H * J + H]
  W2 = P[:, K + H * J + H:].reshape(-1, J, H)
  h = torch.tanh(torch.einsum("nj,phj->pnh", Z @ PHI_IN, W1) + c1[:, None, :])
  logits = P[:, None, :K] + torch.einsum("pnh,pjh,kj->pnk", h, W2, PHI)
  return (torch.softmax(logits, -1) * V).sum(-1)


def log_weights(w: np.ndarray) -> np.ndarray:
  return np.log(np.pad(w, (0, K - len(w))) + 1e-6)


def init_net(rng: np.random.Generator, H: int) -> np.ndarray:
  return np.concatenate([rng.normal(0, 1, H * J), np.zeros(H), rng.normal(0, 0.002, J * H)])


def apply_nma(P: np.ndarray, H: int, X: np.ndarray, e0: int, e1: int, chunk: int = 50) -> np.ndarray:
  P = torch.tensor(P, dtype=torch.float32)
  out = np.empty((len(P), len(X), e1 - e0), dtype=np.float64)
  with torch.no_grad():
    for i in range(0, len(X), chunk):
      V, Z = windows(torch.tensor(X[i:i + chunk, e0 - K + 1:e1], dtype=torch.float32))
      S, T = V.shape[:2]
      for j in range(0, len(P), 8):
        out[j:j + 8, i:i + chunk] = nma(P[j:j + 8], H, V.reshape(-1, K), Z.reshape(-1, K)).reshape(-1, S, T).numpy()
  return out


def raudys(x: np.ndarray, ma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  return np.mean(np.abs(np.diff(ma, 2, axis=-1)), axis=-1), np.mean(np.abs(x - ma), axis=-1)


def at_smoothness(S: np.ndarray, A: np.ndarray, target: np.ndarray) -> np.ndarray:
  v = np.full(S.shape[1], np.nan)
  for i in range(S.shape[1]):
    ok = np.isfinite(S[:, i])
    o = np.argsort(S[ok, i])
    s_, a_ = S[ok, i][o], A[ok, i][o]
    if len(s_) > 1 and s_[0] <= target[i] <= s_[-1]:
      v[i] = np.interp(np.log(target[i]), np.log(s_), a_)
  return v


def ranks(F: np.ndarray, viol: np.ndarray) -> np.ndarray:
  feas = viol == 0
  dom = np.all(F[:, None] <= F[None], -1) & np.any(F[:, None] < F[None], -1) & feas[:, None] & feas[None]
  dom |= feas[:, None] & ~feas[None]
  dom |= ~feas[:, None] & ~feas[None] & (viol[:, None] < viol[None])
  rank, cnt, left, r = np.full(len(F), -1), dom.sum(0), np.ones(len(F), bool), 0
  while left.any():
    front = left & (cnt == 0)
    rank[front] = r
    left &= ~front
    cnt = cnt - dom[front].sum(0)
    r += 1
  return rank


def survivors(F: np.ndarray, viol: np.ndarray, k: int) -> np.ndarray:
  rank = ranks(F, viol)
  keep = []
  for r in range(rank.max() + 1):
    idx = np.where(rank == r)[0]
    if len(keep) + len(idx) <= k:
      keep += list(idx)
      continue
    if r > 0 or not (viol[idx] == 0).all():
      keep += list(idx[np.lexsort((F[idx, 0], viol[idx]))][:k - len(keep)])
      break
    idx = list(idx[np.argsort(F[idx, 0])])
    while len(keep) + len(idx) > k:
      f = F[idx]
      hv = (f[2:, 0] - f[1:-1, 0]) * (f[:-2, 1] - f[1:-1, 1])
      idx.pop(1 + int(np.argmin(hv)))
    keep += idx
    break
  return np.array(keep)


def ga_data():
  F = R.fit_walks()[:GA_WALKS]
  V, Z = windows(torch.tensor(F, dtype=torch.float32))
  lo, hi = (R.sma_level(F, n, K - 1) for n in SMO_RANGE)
  return F, V.reshape(-1, K), Z.reshape(-1, K), V.shape[:2], (lo, hi)


def cma_weights() -> list[np.ndarray]:
  fits = R.load_fits()
  return [np.array(fits["cma"][n]["w"]) for n in R.CMA_PERIODS]


@functools.lru_cache(maxsize=1)
def cma_logw() -> np.ndarray:
  return np.stack([log_weights(w) for w in cma_weights()])


def expand(G: np.ndarray) -> np.ndarray:
  n = np.clip(np.round(G[:, 0]), *CMA_N).astype(int)
  return np.hstack([cma_logw()[n - 1], G[:, 1:]])


def ga_objectives(G: np.ndarray, V, Z, shape, bounds) -> tuple[np.ndarray, np.ndarray]:
  with torch.no_grad():
    out = []
    for c in torch.tensor(expand(G), dtype=torch.float32).split(16):
      ma = nma(c, GA_HIDDEN, V, Z).reshape(len(c), *shape)
      acc = (ma - V[:, 0].reshape(shape)).abs().mean((1, 2))
      smo = (ma[..., 2:] - 2 * ma[..., 1:-1] + ma[..., :-2]).abs().mean((1, 2))
      out.append(torch.stack([acc, smo], 1))
  F = np.log(torch.cat(out).double().numpy())
  lo, hi = np.log(bounds)
  return F, np.maximum(0, np.maximum(lo - F[:, 1], F[:, 1] - hi))


def cma_fit_curve(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  s, a = zip(*[raudys(F[:, K - 1:], R.fir(F, w)[:, K - 1:]) for w in cma_weights()])
  return np.array(s).mean(1), np.array(a).mean(1)


def gap_to_cma(F: np.ndarray, viol: np.ndarray, rank: np.ndarray, cma: tuple, levels: list) -> list:
  f = (rank == 0) & (viol == 0)
  s, a = np.exp(F[f, 1]), np.exp(F[f, 0])
  o = np.argsort(s)
  co = np.argsort(cma[0])
  return [np.interp(np.log(L), np.log(s[o]), a[o], left=np.nan, right=np.nan)
          / np.interp(np.log(L), np.log(cma[0][co]), cma[1][co]) - 1 for L in levels]


# The genetic algorithm minimizes the lag and the smoothness at the same time, so one run gives the
# whole smoothness-lag frontier.
def run_ga() -> None:
  ck = OUT / "ga_nn.pt"
  Fw, V, Z, shape, bounds = ga_data()
  levels = [R.sma_level(Fw, p, K - 1) for p in R.LEVELS]
  cma = cma_fit_curve(Fw)
  rng = np.random.default_rng(GA_SEED)
  if ck.exists():
    st = torch.load(ck, weights_only=False)
    G, g0, rng, log = st["G"], st["gen"], st["rng"], st["log"]
  else:
    G = np.stack([np.r_[n, init_net(rng, GA_HIDDEN)] for n in np.geomspace(*CMA_N, POP)])
    g0, log = 0, []
  F, viol = ga_objectives(G, V, Z, shape, bounds)
  t0 = time.time()
  for gen in range(g0, GENS):
    by_pos = np.argsort(F[:, 1])
    pos = np.empty(POP, int)
    pos[by_pos] = np.arange(POP)
    off = np.stack([rng.choice(np.r_[-NEIGH:0, 1:NEIGH + 1], 3, replace=False) for _ in range(POP)])
    r0, r1, r2 = by_pos[np.clip(pos[:, None] + off, 0, POP - 1)].T
    step = DE_F * (G[r1] - G[r2])
    cross = rng.random(G.shape) < DE_CR
    cross[np.arange(POP), rng.integers(G.shape[1], size=POP)] = True
    C = np.where(cross, G[r0] + step, G)
    C[:, 0] = np.clip(C[:, 0], *CMA_N)
    Fc, vc = ga_objectives(C, V, Z, shape, bounds)
    G, F, viol = np.vstack([G, C]), np.vstack([F, Fc]), np.concatenate([viol, vc])
    keep = survivors(F, viol, POP)
    G, F, viol = G[keep], F[keep], viol[keep]
    if (gen + 1) % 100 == 0 or gen + 1 == GENS:
      rank = ranks(F, viol)
      gap = gap_to_cma(F, viol, rank, cma, levels)
      log.append(dict(gen=gen + 1, front=int((rank == 0).sum()), step=float(np.median(np.linalg.norm(step[:, 1:], axis=1))),
                      **{f"gap_{l}": g for l, g in zip(LVL, gap)}))
      print(f"gen {gen + 1}: front {log[-1]['front']}, step {log[-1]['step']:.4f}, "
            f"acc vs LP CMA at " + ", ".join(f"{l} {100 * g:+.2f}%" for l, g in zip(LVL, gap))
            + f"  ({time.time() - t0:.0f}s)", flush=True)
      torch.save(dict(G=G, gen=gen + 1, rng=rng, log=log, F=F, viol=viol), ck)


def eval_ga() -> None:
  st = torch.load(OUT / "ga_nn.pt", weights_only=False)
  rank = ranks(st["F"], st["viol"])
  f = np.where((rank == 0) & (st["viol"] == 0))[0]
  f = f[np.argsort(st["F"][f, 1])]
  P = expand(st["G"][f])
  S, A = [], []
  for g in R.load_groups():
    e0, e1 = g["eval"]
    for i in range(0, len(g["X"]), 50):
      X = g["X"][i:i + 50]
      s, a = raudys(X[None, :, e0:e1], apply_nma(P, GA_HIDDEN, X, e0, e1))
      S.append(s); A.append(a)
  np.savez_compressed(OUT / "ga_evaluation.npz", **{"smo_GA-NMA": np.hstack(S), "acc_GA-NMA": np.hstack(A),
                                                    "genomes": st["G"][f]})
  print(f"GA front: {len(f)} members evaluated", flush=True)


def ahead_list() -> list[tuple[int, float]]:
  jobs = []
  for n in AHEAD_N:
    for h in AHEAD_H:
      h = (n - 1) / 2 if h == "full" else float(h)
      if h <= (n - 1) / 2 and (n, h) not in jobs:
        jobs.append((n, h))
  return jobs


def shifted(S: torch.Tensor, h: float, T: int) -> torch.Tensor:
  i, f = int(np.floor(h)), h - np.floor(h)
  return (1 - f) * S[..., i:i + T] + f * S[..., i + 1:i + 1 + T] if f else S[..., i:i + T]


# The network predicts the SMA h days ahead while keeping the smoothness of the SMA. The logic is
# that if the lag is h days, then the current smoothed value without the lag is predicted.
def ahead_fit(n: int, h: float) -> dict:
  torch.manual_seed(0)
  gen = torch.Generator().manual_seed(int(1000 * n + 10 * h))
  rng = np.random.default_rng(n)
  P = torch.tensor(np.r_[log_weights(R.fir_weights("SMA", n)), init_net(rng, AHEAD_HIDDEN)][None],
                   dtype=torch.float32, requires_grad=True)
  opt = torch.optim.Adam([P], lr=AHEAD_LR)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, AHEAD_STEPS)
  level, hc = R.sma_rw_level(n), int(np.ceil(h))
  for _ in range(AHEAD_STEPS):
    X = torch.cumsum(torch.randn(AHEAD_BLOCKS, K - 1 + AHEAD_LEN + hc, generator=gen), dim=1)
    V, Z = windows(X[:, :K - 1 + AHEAD_LEN])
    ma = nma(P, AHEAD_HIDDEN, V.reshape(-1, K), Z.reshape(-1, K)).reshape(AHEAD_BLOCKS, AHEAD_LEN)
    sma = X[:, K - n:].unfold(1, n, 1).mean(-1)
    acc = (ma - shifted(sma, h, AHEAD_LEN)).abs().mean()
    smo = (ma[:, 2:] - 2 * ma[:, 1:-1] + ma[:, :-2]).abs().mean()
    loss = acc + AHEAD_L * (smo / level - 1).abs()
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
  return dict(n=n, h=h, genome=P.detach().numpy()[0], fit_acc=float(acc.detach()), fit_smo_ratio=float(smo.detach() / level))


def centred(X: np.ndarray, p: int) -> np.ndarray:
  s = R.fir(X, R.fir_weights("SMA", p))
  h = (p - 1) / 2
  i, f = int(np.floor(h)), h - np.floor(h)
  out = np.full(X.shape, np.nan)
  out[:, :X.shape[1] - i - 1] = (1 - f) * s[:, i:-1] + f * s[:, i + 1:]
  return out


def ahead_eval() -> None:
  saved = torch.load(AHEAD_FITS, weights_only=False)
  fits = [saved[(n, h)] for n, h in ahead_list()]
  cw = cma_weights()
  rec = {}
  for g in R.load_groups():
    X, (e0, e1) = g["X"], g["eval"]
    e1 -= CUT
    x = X[:, e0:e1]
    ref = {p: centred(X, p)[:, e0:e1] for p in R.LEVELS}
    def put(fam, ver, ma):
      s, a = raudys(x, ma)
      d = {p: np.mean(np.abs(ma - ref[p]), axis=-1) for p in R.LEVELS}
      rec.setdefault(fam, {}).setdefault(ver, []).append(np.stack([s, a] + [d[p] for p in R.LEVELS]))
    for n in CLASSIC_N:
      a = 2 / (n + 1)
      e = R.ema(X, a)
      put("SMA", n, R.fir(X, R.fir_weights("SMA", n))[:, e0:e1])
      put("EMA", n, e[:, e0:e1])
      put("TSEMA", n, R.ema(R.ema(e, a), a)[:, e0:e1])
    for n, w in enumerate(cw, 1):
      put("CMA", n, R.fir(X, w)[:, e0:e1])
    for hk in AHEAD_H:
      sel = [f for f in fits if (f["h"] == (f["n"] - 1) / 2 if hk == "full" else f["h"] == hk)]
      mas = apply_nma(np.stack([f["genome"] for f in sel]), AHEAD_HIDDEN, X, e0, e1)
      for f, ma in zip(sel, mas):
        put(f"NMA-h{hk}", f["n"], ma)
    print(f"  {g['kind']} {g.get('region', '')}: {len(X)} series", flush=True)
  out = {"names": np.array([n for g in R.load_groups() for n in g["names"]]),
         "kind": np.array([g["kind"] for g in R.load_groups() for _ in g["names"]])}
  for fam, vers in rec.items():
    out[f"{fam}"] = np.stack([np.hstack(v) for v in vers.values()])
    out[f"{fam}_n"] = np.array(list(vers))
  np.savez_compressed(OUT / "ahead_evaluation.npz", **out)


# Every method is compared with the CMA at the same smoothness, and the Wilcoxon test checks whether
# the difference is significant.
def compare(table: dict, kind: np.ndarray, base: str, label: str) -> pd.DataFrame:
  rows = []
  for k in ["random", "stock"]:
    m = kind == k
    for fam, per in table.items():
      for l in LVL:
        a, b = per[l][m], table[base][l][m]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 5:
          continue
        r = a[ok] / b[ok] - 1
        p = wilcoxon(a[ok], b[ok]).pvalue if fam != base else np.nan
        rows.append(dict(kind=k, family=fam, level=l, n=int(ok.sum()), median_pct=100 * np.median(r),
                         mean_pct=100 * np.mean(r), better_pct=100 * np.mean(r < 0), p=p))
  d = pd.DataFrame(rows)
  print(f"\n{label} -- vs {base}, at each level's smoothness (median % difference per series; <0 = better)")
  for k in ["random", "stock"]:
    t = d[d.kind == k].pivot(index="family", columns="level", values="median_pct")[LVL]
    b = d[d.kind == k].pivot(index="family", columns="level", values="better_pct")[LVL]
    print(f"[{k}] median %:\n{t.round(2).to_string()}\n[{k}] % of series better than {base}:\n{b.round(0).to_string()}")
  return d


def hull_at_smoothness(S: np.ndarray, A: np.ndarray, target: np.ndarray) -> np.ndarray:
  v = np.full(S.shape[1], np.nan)
  for i in range(S.shape[1]):
    ok = np.isfinite(S[:, i])
    o = np.argsort(S[ok, i])
    x, y = np.log(S[ok, i][o]), A[ok, i][o]
    h = []
    for j in range(len(x)):
      while len(h) > 1 and (x[h[-1]] - x[h[-2]]) * (y[j] - y[h[-2]]) - (y[h[-1]] - y[h[-2]]) * (x[j] - x[h[-2]]) <= 0:
        h.pop()
      h.append(j)
    if len(h) > 1 and x[h[0]] <= np.log(target[i]) <= x[h[-1]]:
      v[i] = np.interp(np.log(target[i]), x[h], y[h])
  return v


def member_gaps(E: dict) -> pd.DataFrame:
  Sg, Ag = E["smo_GA-NMA"], E["acc_GA-NMA"]
  Sc, Ac = E["smo_CMA"][1:], E["acc_CMA"][1:]
  gap = np.full(Sg.shape, np.nan)
  for i in range(Sg.shape[1]):
    o = np.argsort(Sc[:, i])
    ok = (Sg[:, i] >= Sc[o[0], i]) & (Sg[:, i] <= Sc[o[-1], i])
    gap[ok, i] = Ag[ok, i] / np.interp(np.log(Sg[ok, i]), np.log(Sc[o, i]), Ac[o, i]) - 1
  G = E["genomes"]
  w2 = np.abs(G[:, 1 + GA_HIDDEN * J + GA_HIDDEN:]).max(1)
  rows = []
  for m in range(len(G)):
    r = dict(member=m, n=int(np.clip(np.round(G[m, 0]), *CMA_N)), network=float(w2[m]))
    for k in ["random", "stock"]:
      g = gap[m, E["kind"] == k]
      r[f"smo_{k}"] = float(np.median(Sg[m, E["kind"] == k]))
      r[f"gap_{k}_median_pct"] = 100 * float(np.nanmedian(g))
      r[f"better_{k}_pct"] = 100 * float(np.nanmean(g < 0))
    rows.append(r)
  d = pd.DataFrame(rows)
  act = d.network > 0.02
  print(f"\nExperiment 1 -- each GA front member vs the CMA at its own smoothness ({len(d)} members, "
        f"{act.sum()} with an active network, max|W2| > 0.02):")
  for k in ["random", "stock"]:
    g = d.loc[act, f"gap_{k}_median_pct"]
    print(f"  [{k}] active-network members: median gap {g.median():+.2f}%, best {g.min():+.2f}%, "
          f"{(g < 0).sum()} of {act.sum()} below the CMA; network-off members: median "
          f"{d.loc[~act, f'gap_{k}_median_pct'].median():+.3f}%")
  return d


def report_ga() -> None:
  E = dict(np.load(R.EVAL_NPZ, allow_pickle=True))
  E.update(dict(np.load(OUT / "ga_evaluation.npz")))
  fams = ["SMA", "EMA", "TSEMA", "CMA", "NN", "GA-NMA"]
  table = {f: {f"P{p}": hull_at_smoothness(E[f"smo_{f}"], E[f"acc_{f}"], E["smo_SMA"][p - 1]) for p in R.LEVELS}
           for f in fams}
  compare(table, E["kind"], "CMA", "Experiment 1 -- Raudys accuracy (lower convex envelope of each family)")
  member_gaps(E)


def report_ahead() -> None:
  A = dict(np.load(OUT / "ahead_evaluation.npz", allow_pickle=True))
  fams = ["SMA", "EMA", "TSEMA", "CMA"] + [f"NMA-h{h}" for h in AHEAD_H]
  sma_s = {p: A["SMA"][list(A["SMA_n"]).index(p), 0] for p in R.LEVELS}
  for j, (metric, label) in enumerate([("centred", "distance to the centred SMA(p)"), ("acc", "Raudys accuracy")]):
    table = {f: {f"P{p}": at_smoothness(A[f][:, 0], A[f][:, 2 + R.LEVELS.index(p) if metric == "centred" else 1],
                                        sma_s[p]) for p in R.LEVELS} for f in fams}
    compare(table, A["kind"], "CMA", f"Experiment 2 -- {label}")


if __name__ == "__main__":
  torch.set_num_threads(THREADS)
  OUT.mkdir(parents=True, exist_ok=True)
  mode = sys.argv[1] if len(sys.argv) > 1 else "report"
  if mode == "ga":
    run_ga()
    eval_ga()
    report_ga()
  elif mode == "ahead":
    saved = torch.load(AHEAD_FITS, weights_only=False) if AHEAD_FITS.exists() else {}
    t0 = time.time()
    for n, h in ahead_list():
      if (n, h) not in saved:
        r = saved[(n, h)] = ahead_fit(n, h)
        torch.save(saved, AHEAD_FITS)
        print(f"  NMA ahead n={n} h={h:g}: fit dist {r['fit_acc']:.3f}, smo ratio {r['fit_smo_ratio']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    ahead_eval()
    report_ahead()
  else:
    report_ga()
    report_ahead()
