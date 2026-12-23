#!/usr/bin/env python3
"""README.md of the final campaign, written by the final job from what is on disk (no hand-typed numbers).

    python final/make_readme.py --res final_results [--final]
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def cells_of(res, f):
    p = res / f
    if not p.is_file():
        return []
    return [ln.split()[0] for ln in p.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def status(res, cell):
    p = res / cell / "cell.json"
    if not p.is_file():
        return "missing (no cell.json: never started or failed before the first seed)", None
    c = json.loads(p.read_text())
    m = c["meta"]
    if m.get("dropped"):
        return f"dropped: {m['dropped']}", c
    if not m.get("complete"):
        return f"incomplete: {len(c['runs'])} of {m.get('n_seeds_target')} seeds", c
    return ("complete" + (f", reduced: {m['reduced']}" if m.get("reduced") else "")), c


def b2_identity(res, r2):
    """Redone round-2 B2 cells: same data, model, seeds and optimiser; the training loss must coincide step by step."""
    out = []
    for d in (8, 16):
        for T in (2, 4, 8, 16, 64):
            new, old = res / "F3" / f"d{d}_T{T}", r2 / "B2" / f"d{d}_T{T}" / "cell.json"
            if not (new / "cell.json").is_file() or not old.is_file():
                out.append(f"| {d} | {T} | not available | | |")
                continue
            O = {r["seed"]: r for r in json.loads(old.read_text())["runs"]}
            N = json.loads((new / "cell.json").read_text())["runs"]
            dev, ns, mu_new, mu_old = 0.0, 0, [], []
            for r in N:
                if r["seed"] not in O:
                    continue
                h = np.load(new / "hist" / f"seed{r['seed']}.npz")["loss"]
                o = np.asarray(O[r["seed"]]["loss_hist"], float)
                n = min(len(h), len(o))
                dev = max(dev, float(np.max(np.abs(h[:n] - o[:n]))))
                ns += 1
                mu_new.append(r["mu_train"])
                mu_old.append(O[r["seed"]]["train_mu"])
            out.append(f"| {d} | {T} | {ns} | {dev:.1e} | {np.mean(mu_new):.4g} / {np.mean(mu_old):.4g} |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="final_results")
    ap.add_argument("--round2", default="results/round2")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    res = Path(a.res)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    L = ["# QSA, final runs (numerics_final_runs.pdf)", "",
         f"Code: branch numerics-resub-diagnostics, commit {commit} (folder final/). CSV names and columns as in",
         "guide_figures_final.pdf Sec. 1; figures by make_figs_final.py, unchanged.", ""]
    jid = res / "job_ids.txt"
    if jid.is_file():
        # "F1b=" with no id = sbatch failed in the control job; the relaunch is on a later line
        L += ["Slurm jobs: " + "; ".join(l.strip() for l in jid.read_text().splitlines()
                                         if l.strip() and not l.strip().endswith("=")), ""]

    # ---- cells
    L += ["## Cells", "", "| block | cell | status |", "|---|---|---|"]
    missing = []
    for f in ("cells_F1.txt", "cells_F1b.txt", "cells_F1c.txt", "cells_F1d.txt", "cells_F2.txt", "cells_F3.txt",
              "cells_F5.txt"):
        for cell in cells_of(res, f):
            s, _ = status(res, cell)
            if s != "complete":
                L.append(f"| {f[6:-4]} | {cell} | {s} |")
                if not s.startswith("complete"):
                    missing.append(cell)
    L += ["", f"Cells not complete: {len(missing)}" + (f" ({', '.join(missing)})" if missing else
          " (every other cell is complete with 10 seeds)."), ""]

    # ---- F1b / F1c rules
    ctl = res / "control_F1.json"
    if ctl.is_file():
        o = json.loads(ctl.read_text())
        L += ["## F1b and F1c (rules of the plan, applied by a job after F1)", "",
              f"- matched degree k_m(d) at beta = sqrt(d)/4: {o['k_m_quarter']}",
              f"- F1b: {'run' if o['F1b'] else 'not run'} ({o['F1b_reason']})",
              f"- F1c: {'run, k = ' + str(o.get('F1c_k')) if o['F1c'] else 'not run'} ({o['F1c_reason']})",
              "- hours of the d = 64 cells: " + ", ".join(f"{k} {v:.1f} h" for k, v in o["hours_d64_cells"].items()), ""]
    st = res / "csv" / "status.json"
    if st.is_file():
        s = json.loads(st.read_text())
        L += [f"Matched degree in the final CSV: {s.get('k_m_quarter')}" +
              (f"; beta = sqrt(d)/2: {s['k_m_half']}" if "k_m_half" in s else ""), ""]

    p = res / "csv" / "F1d_matched_degree.csv"
    if p.is_file():
        rows = p.read_text().splitlines()
        km = [dict(zip(rows[0].split(","), r.split(","))) for r in rows[1:]]
        L += ["## F1d (added after the plan, 24/12)", "",
              "- d = 128 at both kernel scales with every degree of F1/F1b and 10 seeds (the two F1c cells were extended",
              "  from seeds 42-46 to 42-51), so that k_m(128) follows from the rule of the plan.",
              "- d = 64, beta = sqrt(d)/4, k = 1, 2, 3, 7 continued to 15000 steps (same data and seeds, early stopping off;",
              "  the training loss must coincide with that of the F1 cell over the first 4500 steps: column",
              "  max_loss_diff_vs_F1_first_4500 of F1d_convergence.csv). Matched degree over k = 1, 2, 3, 7: " +
              ", ".join(f"{r['steps']} steps k_m = {r['k_m']}" for r in km), ""]

    # ---- kappa check
    ks, k0 = [], []
    for c in sorted((res / "F1").glob("*/hist/seed*.npz")):
        h = np.load(c)
        if len(h["kappa"]):
            ks.append(float(np.min(h["kappa"])))
            k0.append(float(h["kappa"][0]))
    L += ["## kappa", "",
          "kappa_t is the full kappa of the SM (Eq. 39, max_i [kappa_i + (mu/zeta) kappa_i^zeta], median over the",
          "training sequences) at 20 log-spaced steps plus the last; mu_eff interpolates it linearly in ln t. In round 2",
          "mu_eff used only max_i kappa_i (about 1): the round-2 A2_d_sweep.csv is given as it was (csv/, figures/) and",
          "with the full kappa (csv_kappa_completo/, figures_kappa_completo/); the choice is yours."]
    if ks:
        L += ["", f"kappa_t below 1: at step 0 the median over F1 runs is {np.median(k0):.3f} (range {min(k0):.3f}-{max(k0):.3f});",
              f"the smallest sampled value is {min(ks):.3f}. At the first steps mu is small and dominates the harmonic mean,",
              "so mu_eff can come out above the value without kappa in a few cells."]
    L += [""]

    # ---- F3 notes
    L += ["## F3", "",
          "- T = 32 comes from F1 (k = 7). d = 8, 16 at T <= 64 are the round-2 B2 cells rerun with the final code (only",
          "  kappa changes; same data, seeds and optimiser). Check, max |loss difference| over all steps and the mean",
          "  mu_train new / round 2:", "", "| d | T | seeds | max loss diff | mu_train new / round 2 |", "|---|---|---|---|---|"]
    L += b2_identity(res, Path(a.round2))
    L += ["", "- Evaluation at fixed parameters (best checkpoint, as in training) on 128 windows of T_eval + 1 consecutive",
          "  words of the text that do not overlap the training windows. Words outside the model vocabulary get the",
          "  treatment held-out words never seen in training already have: an untrained random embedding row (random",
          "  direction seeded by the model seed, median norm of the untrained rows). Fraction of such words:"]
    oov = {}
    for p in sorted((res / "F3eval").glob("*.json")):
        o = json.loads(p.read_text())
        oov[f"d={o['d']} T_train={o['T_train']}"] = o["oov"]
    for k, v in oov.items():
        L.append(f"  - {k}: " + ", ".join(f"T_eval {t}: {100 * x:.1f}%" for t, x in v.items()))
    L += ["- Growth fit at T_eval = 1024 (fit_growth, non-negative c0 + c1 j + c2 j^2 on the mean of w_j^2), errors by",
          "  bootstrap over the 128 sequences; zeta_inf = 2 c2/(3 lambda^2); zeta_slope = local exponent 512 -> 1024.",
          "- The evaluation line at T_eval = T_train is compared with mu_heldout of the trained cell (the training points",
          "  are on the training windows, so mu_train is higher).", ""]

    # ---- F6
    L += ["## F6", "",
          "Same trajectories as Fig. 2(b): 4 spins, T = 32, data seed 107 (the campaign passes --seed 7 + 100), 128",
          "held-out trajectories. H = -J sum Z_i Z_{i+1} - h sum X_i, open chain, (J, h) uniform in [0.2, 2] per",
          "sequence, dt = 0.35, Haar initial states. copy: predicts the current state; mean_H: evolves with",
          "J = h = 1.1 (mean of the range). Trained models: aggregates of the original campaign (L = 43, std over seeds).", ""]

    # ---- notes of make_figs_final
    for name in ("figures_log.txt", "figures_kappa_completo_log.txt"):
        p = res / name
        if p.is_file():
            notes = [ln for ln in p.read_text().splitlines() if "NOTE" in ln or "WARNING" in ln or "k_m(d)" in ln]
            L += [f"## Messages of make_figs_final.py ({name})", ""] + [f"    {n.strip()}" for n in notes] + [""]
    L += ["Degree and kernel scale are not chosen here: the messages above are reported as printed."]
    (res / "README.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
