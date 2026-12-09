#!/usr/bin/env python3
"""Round-2 cells (numerics_round2_plan.pdf): one cell = (world, d, T, k, kernel, beta, layers), 10 seeds.

  classical: PTB windows of T+1 tokens (B1), 256/128 sequences, trainable embedding
  quantum  : TFIM trajectories (one (J,h) per sequence, uniform in [0.2, 2]), no embedding

Per seed it stores mu, zeta, F, losses at the best checkpoint and at the last step, the per-step
batch means (mu, zeta, 1/mu, F), kappa at the start, the end and 4 steps in between, and the final
and best parameters (npz, for the inference of B3/C1). Natural logs. Usage: see README of round 2.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

import qsa_bench_25_08 as qb
import run_qsa_bench_2508_campaign as rc

sys.path.insert(0, str(Path(__file__).resolve().parent / "round2_helpers"))
import qsa_numerics as qn  # noqa: E402  (the professor's helper, unchanged)


def lam_of(kernel, k, beta):
    return float(np.sum(np.abs(qb.lcu_coeffs(k, beta)))) if kernel == "poly" else 1.0


def mu_eff_with_kappa(inv_mu_hist, traj):
    """mu_eff = 1/mean_t(kappa_t <1/mu>_t); kappa_t linearly interpolated between the logged steps."""
    inv = np.asarray(inv_mu_hist, float)
    if not traj:
        return float("nan"), None
    steps = np.array([r["step"] for r in traj], float)
    kap = np.array([r["kappa_t"] for r in traj], float)
    t = np.arange(len(inv), dtype=float)          # inv[t] is at the parameters after t updates
    kt = np.interp(t, steps, kap)
    return float(1.0 / np.mean(kt * inv)), kt


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--world", choices=("classical", "quantum"), required=True)
    p.add_argument("--d", type=int, default=16)
    p.add_argument("--T", type=int, default=32)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--kernel", choices=("poly", "mono"), default="poly")
    p.add_argument("--beta", type=float, default=None, help="kernel scale; default sqrt(d)")
    p.add_argument("--layers", type=int, default=4, help="0 = parameter-matched")
    p.add_argument("--steps", type=int, default=450, help="maximum number of Adam steps")
    p.add_argument("--early-stop", action="store_true", help="stop on the patience criterion")
    p.add_argument("--min-epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--train-size", type=int, default=256)
    p.add_argument("--test-size", type=int, default=128)
    p.add_argument("--n-seeds", type=int, default=10)
    p.add_argument("--model-seed-base", type=int, default=42)
    p.add_argument("--data-seed", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--dt", type=float, default=0.35)
    p.add_argument("--kappa-points", type=int, default=4, help="kappa at start, end and N in between")
    p.add_argument("--out", required=True, help="cell folder")
    a = p.parse_args(argv)

    out = Path(a.out)
    (out / "params").mkdir(parents=True, exist_ok=True)
    cell_json = out / "cell.json"
    done = json.loads(cell_json.read_text())["runs"] if cell_json.is_file() else []
    beta = a.beta if a.beta is not None else math.sqrt(a.d)
    name = f"kqsa-{a.kernel}"
    patience = a.patience if a.early_stop else 10 ** 9
    meta = {k: v for k, v in vars(a).items()}
    meta.update(beta=beta, lam=lam_of(a.kernel, a.k, beta), m_k=math.comb(a.d + a.k - 1, a.k),
                log="natural", commit=os.popen("git rev-parse HEAD").read().strip())

    if a.world == "classical":
        idx_tr, idx_te, D, _enc, n_distinct = rc.generate_ptb_windows(
            a.train_size, a.test_size, a.d, a.T, a.data_seed)
        meta.update(vocab_D=D, n_distinct_windows=n_distinct)
        np.savez(out / "params" / "data_idx.npz", idx_tr=idx_tr, idx_te=idx_te)
    else:
        n_q = int(round(math.log2(a.d)))
        assert 2 ** n_q == a.d
        Xtr, Ytr, Xte, Yte = rc.generate_quantum_xy(a.train_size, a.test_size, n_q, a.T, a.dt, a.data_seed)
        meta.update(n_qubits=n_q, hamiltonians="one (J, h) per sequence, J, h uniform in [0.2, 2]")
    print(json.dumps(meta), flush=True)

    runs = list(done)
    for s in range(len(done), a.n_seeds):
        seed = a.model_seed_base + s
        model = rc.make_model(name, a.kernel, a.d, a.k, a.layers if a.layers > 0 else
                              qb.qsa_layers_matching_csa(a.d)[0], "L_B")
        model.beta = beta
        t0 = time.time()
        kw = dict(max_epochs=a.steps, lr=a.lr, seed=seed, batch_size=a.batch_size,
                  min_epochs=a.min_epochs, patience=patience, loss_rel_tol=1e-4, eval_every=20,
                  verbose=True, kappa_points=a.kappa_points, keep_params=True)
        if a.world == "classical":
            r = rc.train_adam_tokens(model, idx_tr, idx_te, D, **kw)
        else:
            r = rc.train_adam_states(model, Xtr, Ytr, Xte, Yte, **kw)
        prm = r.pop("_params")
        np.savez(out / "params" / f"seed{seed}.npz", **prm)
        inv = np.asarray(r["inv_mu_hist"])
        es = qn.effective_signal(1.0 / inv)            # the professor's function, kappa = 1
        mine = 1.0 / inv.mean()
        assert math.isclose(es["mu_eff"], mine, rel_tol=1e-12), (es["mu_eff"], mine)
        mk_eff, _ = mu_eff_with_kappa(inv, r.get("kappa_traj"))
        r.update(layers=model.layers, mu_eff=mine, mu_eff_kappa=mk_eff,
                 mu_eff_batch_arith=qn.effective_signal(r["mu_hist"])["mu_eff"],
                 mu_final_over_mu_eff=r["train_mu_final"] / mine,
                 zeta_min_hist=float(np.min(r["zeta_hist"])), seconds=time.time() - t0)
        runs.append(r)
        cell_json.write_text(json.dumps({"meta": meta, "runs": runs}, default=float) + "\n")
        print(f"  seed {seed}: mu best {r['train_mu']:.3e} last {r['train_mu_final']:.3e} "
              f"mu_eff {mine:.3e} (kappa {mk_eff:.3e}) L1x {r['train_L1_excess']:.3f}/"
              f"{r['test_L1_excess']:.3f} steps {r['epochs_run']} {r['stop_reason']} "
              f"({r['seconds']:.0f}s)", flush=True)
    # summary over seeds (population std); T* = k^2 ln d / mu
    S = {}
    for key in ("train_mu", "test_mu", "train_mu_final", "test_mu_final", "train_zeta", "test_zeta",
                "train_zeta_final", "test_zeta_final", "train_L1_excess", "test_L1_excess",
                "train_LB_excess", "test_LB_excess", "mu_eff", "mu_eff_kappa", "mu_final_over_mu_eff",
                "epochs_run"):
        x = np.array([r[key] for r in runs], float)
        S[key] = [float(np.nanmean(x)), float(np.nanstd(x))]
    num = a.k ** 2 * math.log(a.d)
    for lab, key in (("best", "train_mu"), ("final", "train_mu_final"), ("eff", "mu_eff"),
                     ("eff_kappa", "mu_eff_kappa")):
        S[f"T_star_{lab}"] = num / S[key][0]
        S[f"T_star_over_mk_{lab}"] = num / S[key][0] / meta["m_k"]
    S["stop_reasons"] = sorted({r["stop_reason"] for r in runs})
    kt = [r.get("kappa_traj") or [] for r in runs]
    S["kappa_end_median"] = float(np.median([t[-1]["kappa_median"] for t in kt if t])) if any(kt) else None
    S["kappa_end_max"] = float(np.max([t[-1]["kappa_max"] for t in kt if t])) if any(kt) else None
    S["kappa_validation_all_pass"] = all(x["validation_pass"] for t in kt for x in t)
    cell_json.write_text(json.dumps({"meta": meta, "summary": S, "runs": runs}, default=float) + "\n")
    print("SUMMARY", json.dumps(S), flush=True)


if __name__ == "__main__":
    main()
