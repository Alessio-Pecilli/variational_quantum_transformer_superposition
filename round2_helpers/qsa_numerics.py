"""Numerics helpers for the PRX Intelligence resubmission of LP18695 (QSA).

Framework-agnostic: numpy in, numpy out, so it sits beside the PennyLane/JAX code.
Three uses:

  1. Log the training signal along a run          -> TrajectoryLog
  2. Turn the log into the quantities of the new
     propositions (mu_eff, signal floor, T*, map)  -> effective_signal, t_star, advantage_table
  3. Emulate finite-shot training                 -> shift_ratio, sampled_grad, gaussian_shot_grad

Notation follows SM_resub.tex:
  mu, zeta  branch-I / branch-II probabilities,   F = (T+1)/(2T) mu/zeta,   L_qsa = -log2 F
  kappa_i   shift ratio, [sum_s c_s^2 mu(theta + s e_i)] / [mu(theta) sum_s c_s^2];
            kappa_i = 1 when the shifted probabilities average to the unshifted one
  mu_eff    effective training signal, harmonic mean of mu_t / kappa_t along the run
  T*        crossover sequence length, c k^2 log2(d) / mu_eff

`python qsa_numerics.py` runs a self-test on a 3-qubit TOY circuit. The toy is not QSA and
its numbers mean nothing for the paper; it only shows that every function runs end to end.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import comb, log2
from typing import Callable, Sequence

import numpy as np

# ----------------------------------------------------------------------------- core quantities


def m_k(d: int, k: int) -> int:
    """Dimension of the degree-k symmetric feature map, C(d+k-1, k)."""
    return comb(d + k - 1, k)


def fidelity(mu, zeta, T: int):
    """F = (T+1)/(2T) * mu/zeta  (Eq. 39 of the SM)."""
    return (T + 1) / (2 * T) * np.asarray(mu) / np.asarray(zeta)


def effective_signal(mu: Sequence[float], kappa: Sequence[float] | None = None) -> dict:
    """Effective training signal of a run (Definition 4 / Proposition 2 of the SM).

    mu[t]     branch-I probability at optimizer step t
    kappa[t]  shift ratio at step t (max or mean over parameters); 1 if not logged
    """
    mu = np.asarray(mu, float)
    kappa = np.ones_like(mu) if kappa is None else np.asarray(kappa, float)
    inv = kappa / mu
    return dict(mu_eff=1.0 / inv.mean(), mu_harmonic=1.0 / (1.0 / mu).mean(),
                mu_min=mu.min(), mu_final=mu[-1], kappa_max=kappa.max(),
                final_over_eff=mu[-1] * inv.mean(),
                cost_share_first_10pct=inv[: max(1, len(mu) // 10)].sum() / inv.sum())


def signal_floor(zeta: Sequence[float], loss0: float, T: int) -> float:
    """Worst-case floor 2T/(T+1) * zeta_min * 2^{-L_qsa(theta_0)}  (Proposition 3 of the SM)."""
    return 2 * T / (T + 1) * float(np.min(zeta)) * 2.0 ** (-loss0)


def t_star(mu_eff: float, d: int, k: int, c: float = 1.0, base: str = "e") -> float:
    """Crossover sequence length T* = c k^2 log(d) / mu_eff  (Theorem 5 of the SM).
    base="e" (default) matches qsa_bench_25_08.mu_advantage, which uses the natural
    logarithm; base="2" uses log2. Use the same convention as in Fig. 3."""
    lg = np.log(d) if base == "e" else log2(d)
    return c * k ** 2 * lg / mu_eff


def advantage_table(mu_eff: dict, c: float = 1.0) -> list[dict]:
    """mu_eff: {(d, k): value}. Advantage needs T >= T* AND m_k >= T*."""
    rows = []
    for (d, k), m in sorted(mu_eff.items()):
        ts = t_star(m, d, k, c)
        rows.append(dict(d=d, k=k, mu_eff=m, T_star=ts, m_k=m_k(d, k), window_open=m_k(d, k) >= ts))
    return rows


# ------------------------------------------------------------------- shift rule and shot noise

TWO_TERM = ((+np.pi / 2, +0.5), (-np.pi / 2, -0.5))   # (shift, coefficient) for one occurrence


def shift_ratio(prob_fn: Callable[[np.ndarray], float], theta: np.ndarray, i: int,
                rule=TWO_TERM) -> tuple[float, float]:
    """Return (kappa_i, exact d_i prob) for parameter i.

    For a parameter that appears in m gates, pass the rule for all occurrences (2m terms):
    kappa_i is then the c_s^2-weighted mean of the 2m shifted probabilities over prob.
    """
    p0 = prob_fn(theta)
    acc_k, acc_g, c2 = 0.0, 0.0, 0.0
    for s, c in rule:
        th = theta.copy(); th[i] += s
        ps = prob_fn(th)
        acc_k += c * c * ps; acc_g += c * ps; c2 += c * c
    return acc_k / (p0 * c2), acc_g


def shots_needed(mu: float, kappa: float, eps: float, c2: float = 0.5) -> int:
    """Shots per shifted circuit for additive error eps on d_i mu / mu  (Lemma 3 of the SM):
    N = |c|^2 kappa / (eps^2 mu), with |c|^2 = sum_s c_s^2 (1/2 for the two-term rule)."""
    return int(np.ceil(c2 * kappa / (eps ** 2 * mu)))


def sampled_grad(mu_fn, zeta_fn, theta, eps: float, rng, params: Sequence[int] | None = None,
                 rule=TWO_TERM, n0: int | None = None):
    """Finite-shot estimate of grad L_qsa = (-grad mu/mu + grad zeta/zeta)/ln 2.

    Every probability, including mu and zeta themselves, is replaced by a binomial frequency.
    Shots per shifted circuit follow Lemma 3 of the SM, separately for the two branches, with kappa, mu
    and zeta taken from the exact values; this stands in for the pilot estimate one would
    carry over from the previous step.
    Returns (gradient estimate, total shots used, max kappa over the parameters).
    """
    params = range(len(theta)) if params is None else params
    mu0, z0 = mu_fn(theta), zeta_fn(theta)
    n0 = n0 or int(np.ceil(4 / (eps ** 2 * mu0)))
    mu_hat = max(rng.binomial(n0, mu0), 1) / n0
    z_hat = max(rng.binomial(n0, z0), 1) / n0
    grad = np.zeros(len(theta)); shots = 2 * n0; kmax = 0.0
    c2 = sum(c * c for _, c in rule)
    for i in params:
        mus = [mu_fn(_shift(theta, i, s)) for s, _ in rule]
        zs = [zeta_fn(_shift(theta, i, s)) for s, _ in rule]
        kap = sum(c * c * m for (_, c), m in zip(rule, mus)) / (mu0 * c2)
        kap_z = sum(c * c * z for (_, c), z in zip(rule, zs)) / (z0 * c2)
        # half of the error budget eps^2 to each branch (Lemma 3 of the SM)
        n_mu = shots_needed(mu0, kap, eps / np.sqrt(2), c2)
        n_z = shots_needed(z0, kap_z, eps / np.sqrt(2), c2)
        kmax = max(kmax, kap)
        dmu = sum(c * rng.binomial(n_mu, m) / n_mu for (_, c), m in zip(rule, mus))
        dz = sum(c * rng.binomial(n_z, z) / n_z for (_, c), z in zip(rule, zs))
        shots += len(rule) * (n_mu + n_z)
        grad[i] = (-dmu / mu_hat + dz / z_hat) / np.log(2)
    return grad, shots, kmax


def gaussian_shot_grad(exact_grad, mu: float, kappa: float, n_shots: int, rng, c2: float = 0.5):
    """Cheap emulation for full-size runs: exact (autodiff) gradient plus Gaussian noise with
    the variance of Lemma 3 of the SM, |c|^2 kappa/(N mu) per component. Calibrate kappa with shift_ratio
    on a random subset of parameters; say in the paper that this is an emulation."""
    g = np.asarray(exact_grad, float)
    return g + rng.normal(size=g.shape) * np.sqrt(c2 * kappa / (n_shots * mu)) / np.log(2)


def _shift(theta, i, s):
    th = np.array(theta, float); th[i] += s
    return th



# ------------------------------------------------------- growth of norms with position (Step 3)


def fit_growth(j, y):
    """Fit y_j = c + a*j + b*j^2 with c, a, b >= 0 (y = mean over sequences of w_j^2 or |A_j|^2).
    c: the self term (i = j); a: the incoherent part (sum of |K_ij|^2); b: the coherent part
    (squared norm of the kernel-weighted mean token). A plateau of zeta and mu in T exists
    iff b > 0. Relative least squares; non-negativity by trying all subsets of the 3 terms.
    Returns dict(c, a, b, rel_rms)."""
    from itertools import combinations
    j = np.asarray(j, float); y = np.asarray(y, float)
    X = np.vstack([np.ones_like(j), j, j ** 2]).T / y[:, None]
    best = None
    for n in (3, 2, 1):
        for cols in combinations(range(3), n):
            coef = np.zeros(3)
            sol, *_ = np.linalg.lstsq(X[:, cols], np.ones_like(y), rcond=None)
            if np.any(sol < 0):
                continue
            coef[list(cols)] = sol
            rms = float(np.sqrt(np.mean((X @ coef - 1.0) ** 2)))
            if best is None or rms < best[1] - 1e-12:
                best = (coef, rms)
        if best is not None:
            break
    coef, rms = best
    return dict(c=float(coef[0]), a=float(coef[1]), b=float(coef[2]), rel_rms=rms)


def zeta_from_growth(T, c, a, b, lam):
    """zeta(T) for w_j^2 = c + a j + b j^2:
    [2c/(T+1) + a + b (2T+1)/3] / (lam^2 T).  Limit: 2b/(3 lam^2)."""
    T = np.asarray(T, float)
    return (2 * c / (T + 1) + a + b * (2 * T + 1) / 3) / (lam ** 2 * T)


def mu_from_growth(T, c, a, b, lam):
    """Phase-aligned mu(T) for |A_j| = sqrt(c + a j + b j^2):  (sum_j |A_j|)^2 / (lam N)^2.
    Limit: b / lam^2."""
    out = []
    for t in np.atleast_1d(T):
        jj = np.arange(1, int(t) + 1, dtype=float)
        N = t * (t + 1) / 2
        out.append(np.sum(np.sqrt(c + a * jj + b * jj ** 2)) ** 2 / (lam * N) ** 2)
    return np.array(out)


def _selftest_growth():
    """Synthetic check: tokens with a common mean direction, exponential kernel, W = V = 1.
    Fit (a, b) on positions j <= 32 and predict zeta at T = 256 and 512."""
    rng = np.random.default_rng(5)
    d, beta, nseq, Tmax = 16, 4.0, 200, 512
    lam = np.exp(beta)
    u0 = np.zeros(d); u0[0] = 1.0

    def seqs(T):
        X = 0.45 * u0 + rng.normal(size=(nseq, T, d)) / np.sqrt(d)
        return X / np.linalg.norm(X, axis=2, keepdims=True)

    def w2(X):
        S = np.einsum("njd,nid->nji", X, X)                      # s_ij = <xi_j|xi_i>
        K = np.exp(beta * S) * np.tril(np.ones(S.shape[1:]))      # i <= j
        Z = np.einsum("nji,nid->njd", K, X)
        return np.sum(Z ** 2, axis=2)                             # (nseq, T)

    y = w2(seqs(32)).mean(axis=0)
    fit = fit_growth(np.arange(1, 33), y)
    for T in (64, 256, Tmax):
        wT = w2(seqs(T))
        direct = np.mean(wT.sum(axis=1)) / (lam ** 2 * T * T * (T + 1) / 2)
        pred = float(zeta_from_growth(T, fit["c"], fit["a"], fit["b"], lam))
        print(f"[growth] T={T:3d}: zeta direct {direct:.3e}, predicted from j<=32 {pred:.3e}")
        assert abs(pred / direct - 1) < 0.15
    print(f"[growth] c={fit['c']:.3g}, a={fit['a']:.3g}, b={fit['b']:.3g}, rel_rms={fit['rel_rms']:.3f}, plateau 2b/(3 lam^2)={2*fit['b']/(3*lam**2):.3e}")

# --------------------------------------------------------------------------------- logging


@dataclass
class TrajectoryLog:
    """Append once per optimizer step (or per epoch, then pass weights=steps per epoch)."""
    T: int
    step: list = field(default_factory=list)
    mu: list = field(default_factory=list)
    zeta: list = field(default_factory=list)
    kappa: list = field(default_factory=list)

    def append(self, step, mu, zeta, kappa=np.nan):
        self.step.append(step); self.mu.append(float(mu)); self.zeta.append(float(zeta))
        self.kappa.append(float(kappa))

    def arrays(self):
        k = np.asarray(self.kappa)
        k = np.where(np.isnan(k), np.nanmax(k) if np.any(~np.isnan(k)) else 1.0, k)
        return np.asarray(self.step), np.asarray(self.mu), np.asarray(self.zeta), k

    def summary(self) -> dict:
        _, mu, zeta, k = self.arrays()
        F = fidelity(mu, zeta, self.T)
        out = effective_signal(mu, k)
        out.update(zeta_min=zeta.min(), F0=F[0], F_final=F[-1],
                   floor=signal_floor(zeta, -np.log2(F[0]), self.T),
                   loss_monotone=bool(np.all(F >= F[0] * (1 - 1e-9))))
        return out

    def save(self, path):
        s, mu, zeta, k = self.arrays()
        np.savez(path, T=self.T, step=s, mu=mu, zeta=zeta, kappa=k)


# --------------------------------------------------------------------------------- figures

INK, GRID = "#222222", "#DDDDDD"
C_Q, C_C, C_AUX = "#0072B2", "#D55E00", "#009E73"     # validated colour-blind-safe triple


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.tick_params(which="both", colors=INK, labelsize=8)


def fig_trajectory(log: TrajectoryLog, path: str, T: int, d: int, k: int, c: float = 1.0):
    """Two stacked panels, one y-axis each: (a) mu_t, mu_t/kappa_t (whose harmonic mean is
    mu_eff), zeta_t and the floor; (b) cumulative
    cost of QSA against the classical evaluation, both in units of the per-step classical cost."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s, mu, zeta, kap = log.arrays()
    summ = log.summary()
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 4.2), sharex=True, constrained_layout=True)
    a.semilogy(s, mu, color=C_Q, lw=1.6, label=r"$\mu_t$")
    a.semilogy(s, mu / kap, color=C_C, lw=1.2, label=r"$\mu_t/\kappa_t$")
    a.semilogy(s, zeta, color=C_AUX, lw=1.6, ls="--", label=r"$\zeta_t$")
    a.axhline(summ["mu_eff"], color=C_C, lw=0.8, ls=":")
    a.annotate(r"$\mu_{\rm eff}$", (s[len(s) // 2], summ["mu_eff"]), xytext=(0, -10),
               textcoords="offset points", ha="center", fontsize=8, color=INK)
    a.axhline(summ["floor"], color=INK, lw=0.8, ls=":")
    a.annotate("signal floor", (s[-1], summ["floor"]), xytext=(-2, 3),
               textcoords="offset points", ha="right", fontsize=8, color=INK)
    a.set_ylabel("measured probability", fontsize=9, color=INK)
    a.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    # cost per step relative to the classical one: [c k^2 log d * kappa_t/mu_t] / min(T, m_k)
    rel = c * k ** 2 * np.log(d) * kap / mu / min(T, m_k(d, k))
    b.semilogy(s, np.cumsum(rel), color=C_Q, lw=1.6, label="QSA")
    b.semilogy(s, np.arange(1, len(s) + 1), color=C_C, lw=1.6, label="classical twin")
    b.set_xlabel("optimizer step", fontsize=9, color=INK)
    b.set_ylabel("cumulative cost (classical steps)", fontsize=9, color=INK)
    b.legend(frameon=False, fontsize=8)
    for ax in (a, b):
        _style(ax)
    fig.savefig(path, dpi=300); plt.close(fig)


def fig_advantage_map(rows: list[dict], path: str):
    """T* against d, one line per k, with m_k as the ceiling of each window (same colour,
    dashed). Advantage for a given k: sequence lengths between the solid and the dashed line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = sorted({r["k"] for r in rows})
    if len(ks) > 3:
        raise ValueError("show at most three k per panel; use small multiples for more")
    fig, ax = plt.subplots(figsize=(3.4, 2.8), constrained_layout=True)
    for col, k in zip((C_Q, C_C, C_AUX), ks):
        sel = [r for r in rows if r["k"] == k]
        d = [r["d"] for r in sel]
        ax.loglog(d, [r["T_star"] for r in sel], color=col, lw=1.6, marker="o", ms=4,
                  label=rf"$T^*$, $k={k}$")
        ax.loglog(d, [r["m_k"] for r in sel], color=col, lw=1.0, ls="--")
        ax.annotate(rf"$m_{{{k}}}$", (d[-1], sel[-1]["m_k"]), xytext=(3, 0),
                    textcoords="offset points", fontsize=8, color=INK, va="center")
    ax.set_xlabel("embedding size $d$", fontsize=9, color=INK)
    ax.set_ylabel("sequence length", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8); _style(ax)
    ds = sorted({r["d"] for r in rows})
    ax.set_xticks(ds); ax.set_xticklabels([str(x) for x in ds]); ax.minorticks_off()
    ax.set_yscale("log")
    fig.savefig(path, dpi=300); plt.close(fig)


# ------------------------------------------------------------------------------- self-test


def _toy_model(n=3, layers=2, seed=0):
    """TOY, not QSA: RY/CZ circuit on n qubits. mu = zeta0 * F(theta) * 2T/(T+1) with constant
    zeta0, F = |<target|U(theta)|0>|^2. Each angle enters one gate, so the two-term rule holds."""
    rng = np.random.default_rng(seed)
    dim = 2 ** n
    tgt = rng.normal(size=dim); tgt /= np.linalg.norm(tgt)
    cz = np.ones(dim)
    for q in range(n - 1):
        for b in range(dim):
            if (b >> q) & 1 and (b >> (q + 1)) & 1:
                cz[b] *= -1

    def state(theta):
        psi = np.zeros(dim); psi[0] = 1.0
        th = np.asarray(theta).reshape(layers, n)
        for l in range(layers):
            for q in range(n):
                c, s = np.cos(th[l, q] / 2), np.sin(th[l, q] / 2)
                psi = psi.reshape([2] * n); psi = np.moveaxis(psi, n - 1 - q, 0)
                psi = np.stack([c * psi[0] - s * psi[1], s * psi[0] + c * psi[1]])
                psi = np.moveaxis(psi, 0, n - 1 - q).reshape(dim)
            psi = psi * cz
        return psi

    T, zeta0 = 16, 0.3
    F = lambda th: float(np.dot(tgt, state(th)) ** 2)
    mu_fn = lambda th: 2 * T / (T + 1) * zeta0 * F(th)
    zeta_fn = lambda th: zeta0
    return mu_fn, zeta_fn, T, layers * n


def _selftest():
    rng = np.random.default_rng(1)
    mu_fn, zeta_fn, T, P = _toy_model()
    theta0 = rng.uniform(0, 2 * np.pi, P)

    # (1) the sampled gradient has the error promised by Lemma 3 of the SM
    eps = 0.2
    exact = np.array([-shift_ratio(mu_fn, theta0, i)[1] / mu_fn(theta0) / np.log(2) for i in range(P)])
    big = int(1e4 / (eps ** 2 * mu_fn(theta0)))          # denominators essentially exact
    for label, n0 in (("numerators only", big), ("with sampled mu, zeta", None)):
        est = np.array([sampled_grad(mu_fn, zeta_fn, theta0, eps, rng, n0=n0)[0] for _ in range(400)])
        rms = np.sqrt(((est - exact) ** 2).mean(axis=0)) * np.log(2)
        print(f"[toy] rms error per component, {label}: max {rms.max():.3f} (eps = {eps})")
        if n0:
            assert rms.max() < 1.15 * eps

    # (2) exact and finite-shot descent, logged
    runs = {}
    for name in ("exact", "shots"):
        th = theta0.copy(); log = TrajectoryLog(T); shots = 0
        for t in range(150):
            kap = max(shift_ratio(mu_fn, th, i)[0] for i in range(P))
            log.append(t, mu_fn(th), zeta_fn(th), kap)
            if name == "exact":
                g = np.array([-shift_ratio(mu_fn, th, i)[1] / mu_fn(th) / np.log(2) for i in range(P)])
            else:
                g, n, _ = sampled_grad(mu_fn, zeta_fn, th, eps, rng); shots += n
            th = th - 0.15 * g
        runs[name] = (log, shots)
        s = log.summary()
        print(f"[toy] {name:5s}: F {s['F0']:.3f} -> {s['F_final']:.3f}, mu_final/mu_eff = "
              f"{s['final_over_eff']:.2f}, kappa_max = {s['kappa_max']:.2f}, "
              f"floor/mu_min = {s['floor']/s['mu_min']:.2f}, shots = {shots:.2e}")
        assert s["floor"] <= s["mu_min"] * (1 + 1e-9) or not s["loss_monotone"]
        assert s["mu_min"] <= s["mu_eff"] * max(1.0, s["kappa_max"]) + 1e-12

    # (3) figures render (written to a temp dir; SYNTHETIC values, never for the paper)
    import os, tempfile
    out = tempfile.mkdtemp(prefix="qsa_selftest_")
    fig_trajectory(runs["shots"][0], os.path.join(out, "trajectory.png"), T=T, d=8, k=2)
    synth = {(d, k): 0.3 * d ** (-0.4 * k) for d in (4, 8, 16, 32, 64) for k in (2, 3, 5)}
    rows = advantage_table(synth)
    fig_advantage_map(rows, os.path.join(out, "map.png"))
    print(f"[toy] figures written to {out}")
    assert abs(t_star(0.01, 32, 7, base="2") - 24500.0) < 1e-6 and m_k(32, 7) == 12620256
    print("self-test passed")
    return out


if __name__ == "__main__":
    _selftest()
    _selftest_growth()
