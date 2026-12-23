"""End-of-run diagnostics N2-N4 of numerics_instructions.pdf (QSA resubmission). Natural logs.

N2  n2_summary      : mu_eff (kappa=1) = 1 / mean_n <1/mu>_batch,n-1 from the per-step history.
N3  shift_ratios    : shift-rule probabilities for 16 V angles + 16 W angles on 8 sequences,
                      validated against jax.grad of mu, then kappa_i, kappa^zeta_i, r_i, kappa.
N4  bound_constants : per-sequence rho_min, D1(u_T||q), a_A/a_min and the two loss bounds.
Here a_j is the target leverage alpha_{j+1} (a_A = alpha_ar = its mean, a_min = its minimum):
with this reading both bounds follow from Cauchy-Schwarz and the chord bound on -log rho.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

import qsa_bench_25_08 as qb

jax.config.update("jax_enable_x64", True)

CP = (math.sqrt(2) + 1) / (4 * math.sqrt(2))
CM = (math.sqrt(2) - 1) / (4 * math.sqrt(2))
TWO_TERM = ((math.pi / 2, 0.5), (-math.pi / 2, -0.5))
FOUR_TERM = ((math.pi / 2, CP), (-math.pi / 2, -CP), (3 * math.pi / 2, -CM), (-3 * math.pi / 2, CM))


def _stats(x):
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "max": float(np.max(x)), "min": float(np.min(x)),
            "mean": float(np.mean(x))}


# ------------------------------------------------------------------ N2
def n2_summary(loss_hist, aux_hist, final_train_m, T):
    inv = np.asarray(aux_hist["inv_mu"], float)
    zeta = np.asarray(aux_hist["zeta"], float)
    L = np.asarray(loss_hist, float)
    mu_eff = 1.0 / float(inv.mean())
    zmin, Lmax = float(zeta.min()), float(L.max())
    return {"mu_final": float(final_train_m["mu"]), "mu_eff": mu_eff,
            "mu_final_over_mu_eff": float(final_train_m["mu"]) / mu_eff,
            "zeta_min": zmin, "zeta_final": float(final_train_m["zeta"]), "L_max": Lmax,
            "floor": 2 * T / (T + 1) * zmin * math.exp(-Lmax), "n_steps": int(L.size)}


# ------------------------------------------------------------------ N3
def _obs(K, X, Y, V, at, lam, phi):
    """mu with the phases phi held fixed (valid shift rule), zeta; same prefactors as qb.observables."""
    T = X.shape[0]
    Ntri = T * (T + 1) / 2
    Z = K @ (X @ V.T)
    A = np.sum(np.conj(Y) * Z, axis=1) * np.sqrt(at)
    mu = np.abs(np.sum(np.exp(1j * phi) * A)) ** 2 / (lam * Ntri) ** 2
    zeta = np.sum(np.abs(Z) ** 2) / (lam ** 2 * T * Ntri)
    return float(mu), float(zeta)


def _kernel_shifted(S, Ss, kind, k, beta, c):
    """Kernel with copy c (1..k) of W replaced by the shifted one (S -> Ss in that copy)."""
    if kind == "mono":
        return S ** (k - 1) * Ss
    cp = qb.lcu_coeffs(k, beta)
    return (sum(cp[p] * S ** p for p in range(c))
            + sum(cp[p] * S ** (p - 1) * Ss for p in range(c, k + 1)))


def shift_ratios(model, circ, Xs, Ys, ats, seed, n_seq=8, n_angles=16, atol=1e-8):
    """N3 on the first n_seq sequences. circ: circuit angles (W half, then V half)."""
    if not model.ansatz:
        return None
    circ = np.asarray(circ, float)
    half, k, kind = model.n_par // 2, model.k, model.kernel
    rng = np.random.default_rng(1000 + int(seed))
    n_angles = min(n_angles, half)
    # k = 0 (constant kernel): W does not enter mu, only the V angles have a shift rule
    angles = ([("W", int(j)) for j in rng.choice(half, n_angles, replace=False)] * (k > 0)
              + [("V", int(j)) for j in half + rng.choice(half, n_angles, replace=False)])
    W, V = model.build(circ)
    T = Xs.shape[1]
    mask = np.tril(np.ones((T, T)))
    rule = FOUR_TERM if kind == "poly" else TWO_TERM
    shifted = {}
    for which, j in angles:
        for s, _ in (rule if which == "W" else TWO_TERM):
            v = circ.copy()
            v[j] += s
            shifted[(j, s)] = model.build(v)[0 if which == "W" else 1]

    def mu_jax(cv, X, Y, at):
        Wj, Vj = model.build(cv, xp=jnp)
        A, w, f, lm = qb.forward(X, Y, Wj, Vj, kind, k, model.beta, jnp.asarray(mask), xp=jnp, alpha_t=at)
        return qb.observables(A, w, lm, T, None, xp=jnp)[0]

    grad_fn = jax.grad(mu_jax)  # eager: a jit of the unrolled ansatz costs minutes to compile
    per_seq, errs, rel = [], [], []
    for X, Y, at in list(zip(Xs, Ys, ats))[:n_seq]:
        X, Y, at = np.asarray(X), np.asarray(Y), np.asarray(at, float)
        S = np.conj(X) @ (W @ X.T)
        K0, lam = qb.kernel_and_lambda(S, kind, k, model.beta, mask)
        A0, w0, _, _ = qb.forward(X, Y, W, V, kind, k, model.beta, mask, alpha_t=at)
        phi = -np.angle(A0)
        mu, zeta = _obs(K0, X, Y, V, at, lam, phi)
        ref_mu, ref_zeta, _ = qb.observables(A0, w0, lam, T)
        assert math.isclose(mu, float(ref_mu), rel_tol=1e-9), (mu, ref_mu)
        assert math.isclose(zeta, float(ref_zeta), rel_tol=1e-9), (zeta, ref_zeta)
        grad = np.asarray(grad_fn(jnp.asarray(circ), jnp.asarray(X), jnp.asarray(Y), jnp.asarray(at)))
        F = (T + 1) / (2 * T) * mu / zeta
        rows = []
        for which, j in angles:
            terms = []  # (c_s, mu_s, zeta_s), one entry per shifted circuit
            if which == "V":
                for s, c in TWO_TERM:
                    terms.append((c, *_obs(K0, X, Y, shifted[(j, s)], at, lam, phi)))
            elif kind == "mono":
                # all k copies give the same value: compute once, 2k terms with c = +-1/2
                for s, c in rule:
                    Ss = np.conj(X) @ (shifted[(j, s)] @ X.T)
                    val = _obs(_kernel_shifted(S, Ss, kind, k, model.beta, 1) * mask, X, Y, V, at, lam, phi)
                    terms += [(c, *val)] * k
            else:
                for cc in range(1, k + 1):
                    for s, c in rule:
                        Ss = np.conj(X) @ (shifted[(j, s)] @ X.T)
                        Kc = _kernel_shifted(S, Ss, kind, k, model.beta, cc) * mask
                        terms.append((c, *_obs(Kc, X, Y, V, at, lam, phi)))
            if not terms:  # k = 0: W does not enter the constant kernel, its gradient must vanish
                errs.append(abs(grad[j]))
                rel.append(0.0)
                continue
            c = np.array([t[0] for t in terms])
            ms = np.array([t[1] for t in terms])
            zs = np.array([t[2] for t in terms])
            g_rule = float(np.sum(c * ms))
            errs.append(abs(g_rule - grad[j]))
            rel.append(abs(g_rule - grad[j]) / max(abs(grad[j]), 1e-300))
            kap = float(np.sum(c * c * ms) / (mu * np.sum(c * c)))
            kz = float(np.sum(c * c * zs) / (zeta * np.sum(c * c)))
            rows.append({"which": which, "kappa_i": kap, "kappa_zeta_i": kz,
                         "r_i": float(np.max(zs) / zeta), "tot": kap + mu / zeta * kz})
        r = max(x["r_i"] for x in rows)
        kappa = max(x["tot"] for x in rows)
        bound = r * (1 / F + 2)
        per_seq.append({"mu": mu, "zeta": zeta, "F": F, "kappa": kappa, "r": r, "bound": bound,
                        "bound_ok": bool(kappa <= bound * (1 + 1e-9)),
                        "kappa_i": [x["kappa_i"] for x in rows], "r_i": [x["r_i"] for x in rows]})
    which = [w for w, _ in angles]
    ki = [v for p in per_seq for v in p["kappa_i"]]
    kiV = [v for p in per_seq for v, w in zip(p["kappa_i"], which) if w == "V"]
    kiW = [v for p in per_seq for v, w in zip(p["kappa_i"], which) if w == "W"]
    return {"validation": {"max_abs_err": float(max(errs)), "max_rel_err": float(max(rel)),
                           "pass": bool(max(errs) <= atol)},
            "kappa_i": _stats(ki), "kappa_i_V": _stats(kiV), "kappa_i_W": _stats(kiW) if kiW else None,
            "r_i": _stats([v for p in per_seq for v in p["r_i"]]),
            "kappa": _stats([p["kappa"] for p in per_seq]),
            "bound_ok_all": all(p["bound_ok"] for p in per_seq),
            "max_kappa_over_bound": float(max(p["kappa"] / p["bound"] for p in per_seq)),
            "per_sequence": per_seq, "angles": [f"{w}{j}" for w, j in angles]}


def kappa_trajectory(model, snaps, seqs_at, seed, n_inner=4):
    """kappa along training (round 2): shift_ratios at the first snapshot, the last one and n_inner
    snapshots evenly spaced in between. snaps: [(step, params)], seqs_at(params) -> (circ, X, Y, alpha).
    kappa_t used in mu_eff: median over the 8 sequences of max_i kappa_i (max over the 32 angles)."""
    if not model.ansatz:
        return None
    n = len(snaps)
    picks = sorted({0, n - 1} | {int(round(i * (n - 1) / (n_inner + 1))) for i in range(1, n_inner + 1)})
    return kappa_samples(model, [snaps[i] for i in picks], seqs_at, seed)


def kappa_samples(model, snaps, seqs_at, seed):
    """kappa at each given snapshot [(step, params)]. kappa_t (the value entering mu_eff) is the median over
    the 8 sequences of the per-sequence kappa of the SM, max_i [kappa_i + (mu/zeta) kappa_i^zeta].
    Round 2 used instead the median of max_i kappa_i (the first term only, ~1), while the kappa it reported
    (kappa_median) was the SM one: that mismatch is why mu_eff with kappa came out above mu_eff without.
    The first-term value is kept as kappa_mu_part_t."""
    if not model.ansatz:
        return None
    rows = []
    for step, p in snaps:
        circ, X, Y, at = seqs_at(p)
        r = shift_ratios(model, circ, X, Y, at, seed)
        kmax = [max(ps["kappa_i"]) for ps in r["per_sequence"]]
        rows.append({"step": int(step), "kappa_t": r["kappa"]["median"],
                     "kappa_mu_part_t": float(np.median(kmax)),
                     "kappa_i_max": float(np.max(kmax)), "kappa_i_median": r["kappa_i"]["median"],
                     "kappa_median": r["kappa"]["median"], "kappa_max": r["kappa"]["max"],
                     "bound_ok_all": r["bound_ok_all"], "validation_pass": r["validation"]["pass"],
                     "validation_max_rel_err": r["validation"]["max_rel_err"]})
    return rows


# ------------------------------------------------------------------ N4
def bound_constants(model, circ, Xs, Ys, ats):
    W, V = model.build(np.asarray(circ, float))
    T = Xs.shape[1]
    mask = np.tril(np.ones((T, T)))
    rows = []
    for i, (X, Y) in enumerate(zip(Xs, Ys)):
        at = None if ats is None else np.asarray(ats[i], float)
        A, w, f, lam = qb.forward(np.asarray(X), np.asarray(Y), W, V, model.kernel, model.k,
                                  model.beta, mask, alpha_t=at)
        m = qb.metrics(A, w, f, lam, T, None, alpha_t=at)
        aA, amin, rmin = float(m["alpha_ar"]), float(m["a_min"]), float(m["rho_min"])
        LBx, L1x, pbar = float(m["LB_excess"]), float(m["L1_excess"]), float(m["pbar"])
        chord = math.log(1 / rmin) / (1 - rmin) if rmin < 1 - 1e-15 else 1.0
        rhs2 = aA / amin * chord * LBx
        lhs1, rhs1 = 1 - pbar / aA, 1 - math.exp(-LBx)
        rows.append({"rho_min": rmin, "p_min": float(m["p_min"]), "D1_uq": float(m["D1_uq"]), "aA_over_amin": aA / amin,
                     "b1": (lhs1, rhs1), "b2": (L1x, rhs2)})
    med = lambda key: float(np.median([r[key] for r in rows]))
    ok1 = [r["b1"][0] <= r["b1"][1] + 1e-12 for r in rows]
    ok2 = [r["b2"][0] <= r["b2"][1] * (1 + 1e-10) + 1e-12 for r in rows]
    return {"n_seq": len(rows), "p_min": {"median": med("p_min")},
            "bound1_fraction_ok": float(np.mean(ok1)), "bound2_fraction_ok": float(np.mean(ok2)),
            "rho_min": {"median": med("rho_min"), "worst": float(min(r["rho_min"] for r in rows))},
            "D1_uq": {"median": med("D1_uq"), "worst": float(max(r["D1_uq"] for r in rows))},
            "aA_over_amin": {"median": med("aA_over_amin"), "worst": float(max(r["aA_over_amin"] for r in rows))},
            "bound1_all_ok": all(r["b1"][0] <= r["b1"][1] + 1e-12 for r in rows),
            "bound2_all_ok": all(r["b2"][0] <= r["b2"][1] * (1 + 1e-10) + 1e-12 for r in rows),
            "bound1_max_lhs_minus_rhs": float(max(r["b1"][0] - r["b1"][1] for r in rows)),
            "bound2_max_lhs_over_rhs": float(max(r["b2"][0] / max(r["b2"][1], 1e-300) for r in rows))}
