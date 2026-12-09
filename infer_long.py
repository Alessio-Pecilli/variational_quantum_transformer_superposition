#!/usr/bin/env python3
"""B3 / C1: long sequences by inference, no training (numerics_round2_plan.pdf).

For each seed of a trained round-2 cell, load the FINAL parameters and evaluate mu, zeta, F on
T_eval = 64, 128, 256, 512 (32 sequences each):
  classical: each sequence is the model's own training sequences, concatenated in a random order
             (seeded), cut to T_eval+1 tokens, so every token is in the embedding;
  quantum  : the first 32 training trajectories (same initial states and (J, h)), evolved longer.
From the same forward passes store <w_j^2> and <|A_j|^2> per position, fit <w_j^2> = c + a j + b j^2
with qsa_numerics.fit_growth on the T_eval = 512 positions, error of b by bootstrap over the
32 sequences, predicted plateau zeta_inf = 2b/(3 lam^2) (qsa_numerics.zeta_from_growth).
Pass (plan): b > 0 by three standard deviations; local slope of zeta between 256 and 512 in [-0.15, 0].
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

import qsa_bench_25_08 as qb
import run_qsa_bench_2508_campaign as rc

sys.path.insert(0, str(Path(__file__).resolve().parent / "round2_helpers"))
import qsa_numerics as qn  # noqa: E402


def per_position(model, circ, X, Y, at):
    """mean over sequences of w_j^2 and |A_j|^2, plus batch metrics."""
    W, V = model.build(circ)
    T = X.shape[1]
    mask = np.tril(np.ones((T, T)))
    w2, a2 = [], []
    for i in range(X.shape[0]):
        A, w, f, lam = qb.forward(X[i], Y[i], W, V, model.kernel, model.k, model.beta, mask,
                                  alpha_t=None if at is None else at[i])
        w2.append(np.asarray(w) ** 2)
        a2.append(np.abs(np.asarray(A)) ** 2)
    m = qb.batch_metrics(X, Y, W, V, model.kernel, model.k, model.beta, alpha_t=at)
    return np.array(w2), np.array(a2), {k: float(m[k]) for k in ("mu", "zeta", "F", "L1_excess")}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--cell", required=True)
    p.add_argument("--Tevals", default="64,128,256,512")
    p.add_argument("--n-seq", type=int, default=32)
    p.add_argument("--n-boot", type=int, default=200)
    a = p.parse_args(argv)
    cell = Path(a.cell)
    C = json.loads((cell / "cell.json").read_text())
    meta = C["meta"]
    Tevals = [int(x) for x in a.Tevals.split(",")]
    lam = meta["lam"]
    out = {"meta": meta, "Tevals": Tevals, "seeds": []}
    if meta["world"] == "classical":
        idx_tr = np.load(cell / "params" / "data_idx.npz")["idx_tr"]
    else:
        n_q = meta["n_qubits"]
        Q = {T: rc.generate_quantum_xy(meta["train_size"], meta["test_size"], n_q, T, meta["dt"],
                                       meta["data_seed"]) for T in Tevals}
    for r in C["runs"]:
        seed = r["seed"]
        model = rc.make_model(f"kqsa-{meta['kernel']}", meta["kernel"], meta["d"], meta["k"],
                              r["layers"], "L_B")
        model.beta = meta["beta"]
        prm = np.load(cell / "params" / f"seed{seed}.npz")
        circ = prm["final_circuit"]
        rows, w2_last = [], None
        for T in Tevals:
            if meta["world"] == "classical":
                rng = np.random.default_rng(1000 + seed)
                seqs = [np.concatenate(idx_tr[rng.permutation(len(idx_tr))])[:T + 1]
                        for _ in range(a.n_seq)]
                X, Y, at = qb.sequences_from_vocab(prm["final_emb"], np.array(seqs))
            else:
                X, Y = Q[T][0][:a.n_seq], Q[T][1][:a.n_seq]
                at = None
            w2, a2, m = per_position(model, circ, X, Y, at)
            rows.append(dict(T=T, **m))
            w2_last, a2_last = w2, a2
        j = np.arange(1, w2_last.shape[1] + 1)
        fit = qn.fit_growth(j, w2_last.mean(0))
        fit_a = qn.fit_growth(j, a2_last.mean(0))
        rng = np.random.default_rng(seed)
        bs = [qn.fit_growth(j, w2_last[rng.integers(0, len(w2_last), len(w2_last))].mean(0))["b"]
              for _ in range(a.n_boot)]
        b_err = float(np.std(bs))
        z = {x["T"]: x["zeta"] for x in rows}
        slope = math.log(z[512] / z[256]) / math.log(2) if 256 in z and 512 in z else float("nan")
        Tgrid = np.unique(np.round(np.geomspace(2, max(Tevals), 40)).astype(int))
        out["seeds"].append(dict(
            seed=seed, inference=rows, fit_w2=fit, fit_A2=fit_a, b=fit["b"], b_err=b_err,
            zeta_inf=2 * fit["b"] / (3 * lam ** 2), mu_inf_phase_aligned=fit_a["b"] / lam ** 2,
            slope_zeta_256_512=slope,
            pass_b=bool(fit["b"] > 3 * b_err), pass_slope=bool(-0.15 <= slope <= 0.0),
            pred_T=Tgrid.tolist(),
            pred_zeta=qn.zeta_from_growth(Tgrid, fit["c"], fit["a"], fit["b"], lam).tolist(),
            w2_mean_512=w2_last.mean(0).tolist(), A2_mean_512=a2_last.mean(0).tolist()))
        print(f"seed {seed}: " + " ".join(f"T={x['T']} zeta={x['zeta']:.3e} mu={x['mu']:.3e}" for x in rows)
              + f" | b={fit['b']:.3e}±{b_err:.1e} slope={slope:.3f}", flush=True)
    S = out["seeds"]
    out["summary"] = dict(
        pass_b_all=all(s["pass_b"] for s in S), pass_slope_all=all(s["pass_slope"] for s in S),
        slope_mean=float(np.mean([s["slope_zeta_256_512"] for s in S])),
        slope_std=float(np.std([s["slope_zeta_256_512"] for s in S])),
        b_over_err_min=float(min(s["b"] / max(s["b_err"], 1e-300) for s in S)),
        zeta_inf_mean=float(np.mean([s["zeta_inf"] for s in S])),
        zeta_inf_std=float(np.std([s["zeta_inf"] for s in S])))
    (cell / "infer.json").write_text(json.dumps(out) + "\n")
    print("SUMMARY", json.dumps(out["summary"]), flush=True)


if __name__ == "__main__":
    main()
