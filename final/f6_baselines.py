#!/usr/bin/env python3
"""F6 (numerics_final_runs.pdf): context-free baselines on the held-out quantum trajectories of the previous
campaign (4 spins, T = 32, data seed 107 = --seed 7 + 100 as in main() of the campaign, 256 training + 128 held-out, dt = 0.35), no training.

  copy   : |psi_{j+1}> predicted by |psi_j>
  mean_H : |psi_{j+1}> predicted by exp(-i H(Jbar, hbar) dt) |psi_j>, Jbar = hbar = 1.1

Fidelity |<pred|psi_{j+1}>|^2; L1 = -mean of ln fidelity over positions and sequences; std over sequences of the
per-sequence means. Trained models of Fig. 2b at k = 6: from the saved aggregates of the previous campaign
(their parameters were not saved, so the spread is over seeds, not over sequences).
Usage: python final/f6_baselines.py --fig2-aggregates <dir> --out F6_quantum_baselines.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_qsa_bench_2508_campaign as rc  # noqa: E402

N_Q, T, DT, SEED, N_TR, N_TE, JBAR, HBAR = 4, 32, 0.35, 107, 256, 128, 1.1, 1.1


def per_sequence(fid):
    """fid: (n_seq, T) fidelities -> mean fidelity, L1 with std over sequences."""
    f_seq = fid.mean(1)
    l_seq = -np.log(np.clip(fid, 1e-300, None)).mean(1)
    return float(f_seq.mean()), float(f_seq.std()), float(l_seq.mean()), float(l_seq.std())


def baselines():
    _, _, Xte, Yte = rc.generate_quantum_xy(N_TR, N_TE, N_Q, T, DT, SEED)
    U = rc._unitary_from_h(rc.build_tfim_hamiltonian(N_Q, JBAR, HBAR), DT)
    fid = lambda P: np.abs(np.einsum("ntd,ntd->nt", P.conj(), Yte)) ** 2
    return {"copy": fid(Xte), "mean_H": fid(np.einsum("ij,ntj->nti", U, Xte))}, Xte, Yte


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--fig2-aggregates", default=None, help="quantum aggregates of the previous campaign")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    fids, Xte, Yte = baselines()
    # self-check: the held-out set is the exact Ising evolution of its own first state
    assert np.allclose(np.abs(np.einsum("ntd,ntd->nt", Xte[:, 1:].conj(), Yte[:, :-1])), 1, atol=1e-10)
    rows = []
    for name, f in fids.items():
        fm, fs, lm, ls = per_sequence(f)
        rows.append(dict(predictor=name, mean_fidelity=fm, mean_fidelity_std=fs, L1=lm, L1_std=ls,
                         std_over="sequences", n_sequences=len(f), source="no training, held-out trajectories"))
    if a.fig2_aggregates:
        for fn, name in (("kqsa_poly_k6", "poly-QSA k=6"), ("kqsa_mono_k6", "mono-QSA k=6"),
                         ("nlcsa_iso", "nl-CSA iso"), ("nlcsa_gen", "nl-CSA gen")):
            A = json.loads((Path(a.fig2_aggregates) / f"{fn}.json").read_text())
            f = np.array([r["test_rho_mean"] for r in A["runs"]])
            l1 = np.array([r["test_L1"] for r in A["runs"]])
            rows.append(dict(predictor=name, mean_fidelity=float(f.mean()), mean_fidelity_std=float(f.std()),
                             L1=float(l1.mean()), L1_std=float(l1.std()), std_over="seeds", n_sequences=N_TE,
                             source=f"previous campaign, L={A['layers']}, {A['n_seeds']} seeds"))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['predictor']:>14}: fidelity {r['mean_fidelity']:.4f} ± {r['mean_fidelity_std']:.4f}  "
              f"L1 {r['L1']:.4f} ± {r['L1_std']:.4f}  ({r['std_over']})")


if __name__ == "__main__":
    main()
