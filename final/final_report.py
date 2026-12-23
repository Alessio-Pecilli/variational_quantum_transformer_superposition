#!/usr/bin/env python3
"""CSV files of the final campaign (numerics_final_runs.pdf, names of guide_figures_final.pdf Sec. 1).

    python final/final_report.py [--res final_results] [--out final_results/csv]

Reads final_results/<block>/<cell>/{cell.json, hist/, params/} written by final_cell.py, round-2 cells in
results/round2 (F3 fallback for d = 8, 16, T <= 64) and writes F1-F5 CSVs. F3_eval/F3_growth come from
f3_eval.py, F6 from f6_baselines.py. Population std over seeds (ddof = 0) for the summaries; the standard error
of a paired difference (matched degree) uses ddof = 1. Natural logarithms; T* = k^2 ln d/mu (ln d/mu for k = 0).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

F1_KS = (0, 1, 2, 3, 4, 5, 7)
F1_DS = (8, 16, 32, 64, 128)   # d = 128: F1c, only k_m(64) and k_m(64)+1 (no matched degree there)
QTY = ("mu_train", "mu_heldout", "zeta_train", "F_train", "mu_eff", "mu_eff_nokappa", "kappa_end_median",
       "kappa_end_max", "L1ex_train", "L1ex_heldout", "Lqsa_train", "Lqsa_heldout", "steps")


def load(cell):
    p = Path(cell) / "cell.json"
    if not p.is_file():
        return None
    c = json.loads(p.read_text())
    return c if c.get("runs") else None


def complete(c):
    return c is not None and c["meta"].get("complete") and not c["meta"].get("dropped")


def write(path, rows):
    if not rows:   # no file: make_figs_final.py then skips that figure instead of stopping
        print(f"no rows for {path.name}, not written")
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def ms(runs, key):
    x = np.array([r[key] for r in runs], float)
    return float(np.nanmean(x)), float(np.nanstd(x))


def tstar(k, d, signal):
    return max(k, 1) ** 2 * math.log(d) / signal


# ------------------------------------------------------------------------------------------------ F1
def f1(res, out, scale):
    F1_KS = (0, 1, 2, 3, 4, 5, 7) if scale == "quarter" else (1, 2, 3, 4, 5, 7)   # F1b has no k = 0
    cells = {(d, k): load(res / "F1" / f"{scale}_d{d}_k{k}") for d in F1_DS for k in F1_KS}
    for p in (res / "F1").glob(f"{scale}_d128_k*"):   # F1c may use k = 8 (k_m(64) + 1)
        cells[(128, int(p.name.rsplit("_k", 1)[1]))] = load(p)
    # plan: if a d = 64 cell ran with 5 seeds, d = 64 uses seeds 42-46 in every cell
    red64 = any(c is not None and c["meta"].get("reduced") for (d, _), c in cells.items() if d == 64)
    per_seed, summ, notes = [], [], []
    for (d, k), c in sorted(cells.items()):
        if c is None:
            continue
        m = c["meta"]
        runs = [r for r in c["runs"] if not (d == 64 and red64 and r["seed"] > 46)]
        for r in runs:
            per_seed.append(dict(beta_scale=scale, beta=m["beta"], d=d, T=m["T"], k=k, L=m["L"], seed=r["seed"],
                                 n_angles=m["n_angles"], m_k=m["m_k"], lambda2=m["lambda2"], steps=r["steps"],
                                 stop_reason=r["stop_reason"],
                                 **{q: r[q] for q in QTY if q != "steps"}))
        row = dict(beta_scale=scale, beta=m["beta"], d=d, T=m["T"], k=k, L=m["L"], n_angles=m["n_angles"],
                   m_k=m["m_k"], lambda2=m["lambda2"], n_seeds=len(runs), complete=bool(complete(c)))
        for q in QTY:
            row[f"{q}_mean"], row[f"{q}_std"] = ms(runs, q)
        row["Tstar_step"] = tstar(k, d, row["mu_train_mean"])
        row["Tstar_run"] = tstar(k, d, row["mu_eff_mean"])
        row["R_step"] = row["Tstar_step"] / m["m_k"]
        row["R_run"] = row["Tstar_run"] / m["m_k"]
        row["kappa_min_sampled_min"] = float(np.nanmin([r["kappa_min_sampled"] for r in runs]))
        row["stop_reasons"] = ";".join(sorted({r["stop_reason"] for r in runs}))
        row["note"] = (m.get("reduced") or "") if d == 64 else ""
        summ.append(row)
        if len(runs) < 10:
            notes.append(f"F1 {scale} d={d} k={k}: {len(runs)} seeds")
    # matched degree
    md = []
    for d in F1_DS:
        if not all(cells.get((d, k)) is not None and complete(cells[(d, k)]) for k in F1_KS if (d, k) in cells):
            continue
        by = {k: {r["seed"]: r for r in cells[(d, k)]["runs"] if not (d == 64 and red64 and r["seed"] > 46)}
              for k in F1_KS}
        row = dict(beta_scale=scale, d=d)
        row["k_m"] = km_rule(by, F1_KS, row)
        md.append(row)
    return per_seed, summ, md, {r["d"]: r["k_m"] for r in md}, notes


def km_rule(by, ks, row):
    """Matched degree of the plan: the smallest k such that every tested k' >= k has |L1ex(k') - L1ex(7)| <= max(0.02, 2 SE)
    on both splits (paired over seeds). by[k] = {seed: run}; the differences go into row."""
    ok = {}
    for k in ks:
        good = True
        for split in ("train", "heldout"):
            seeds = sorted(set(by[k]) & set(by[7]))
            diff = np.array([by[k][s][f"L1ex_{split}"] - by[7][s][f"L1ex_{split}"] for s in seeds])
            se = float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else float("nan")
            mean = float(diff.mean())
            row[f"diff_{split}_k{k}"], row[f"se_{split}_k{k}"] = mean, se
            good &= abs(mean) <= max(0.02, 2 * se) if k != 7 else True
        ok[k] = good
    return next(k for k in ks if all(ok[kk] for kk in ks if kk >= k))


def f1d(res, out):
    """F1d: d = 64, beta = sqrt(d)/4, k = 1, 2, 3, 7 continued to 15000 steps, against the same seeds of F1 (4500 steps)."""
    KS = (1, 2, 3, 7)
    new = {k: load(res / "F1d" / f"quarter_d64_k{k}_15000") for k in KS}
    if not all(complete(c) for c in new.values()):
        return
    old = {k: load(res / "F1" / f"quarter_d64_k{k}") for k in KS}
    rows, md = [], []
    for steps, cells in ((4500, old), (15000, new)):
        by = {k: {r["seed"]: r for r in cells[k]["runs"]} for k in KS}
        for k in KS:
            runs = list(by[k].values())
            row = dict(steps=steps, d=64, k=k, n_seeds=len(runs))
            for q in ("L1ex_train", "L1ex_heldout", "mu_train", "mu_eff"):
                row[f"{q}_mean"], row[f"{q}_std"] = ms(runs, q)
            if steps == 15000:   # same run up to step 4500: the training loss must coincide with that of the F1 cell
                dev = 0.0
                for s in by[k]:
                    h = np.load(res / "F1d" / f"quarter_d64_k{k}_15000" / "hist" / f"seed{s}.npz")["loss"]
                    o = np.load(res / "F1" / f"quarter_d64_k{k}" / "hist" / f"seed{s}.npz")["loss"]
                    n = min(len(h), len(o))
                    dev = max(dev, float(np.max(np.abs(h[:n] - o[:n]))))
                row["max_loss_diff_vs_F1_first_4500"] = dev
            rows.append(row)
        m = dict(steps=steps, d=64)
        m["k_m"] = km_rule(by, KS, m)
        md.append(m)
    write(out / "F1d_convergence.csv", rows)
    write(out / "F1d_matched_degree.csv", md)


# ------------------------------------------------------------------------------------------------ F2
F2_NAMES = {"kqsa-poly": "poly-QSA", "kqsa-mono": "mono-QSA", "kcsa-poly": "poly-CSA", "kcsa-mono": "mono-CSA",
            "nlcsa-gen": "nl-CSA", "nlcsa-iso": "nl-CSA-iso"}


def f2_cells(res):
    cells = [load(res / "F1" / f"quarter_d16_k{k}") for k in (1, 2, 3, 4, 5)]
    cells += [load(p.parent) for p in sorted((res / "F2").glob("*/cell.json"))]
    return [(c, p) for c, p in zip(cells, [res / "F1" / f"quarter_d16_k{k}" for k in (1, 2, 3, 4, 5)]
                                    + [p.parent for p in sorted((res / "F2").glob("*/cell.json"))]) if c]


def f2(res, out):
    rows, per = [], []
    for c, path in f2_cells(res):
        m = c["meta"]
        name = F2_NAMES[m["model"]]
        soft = m["kernel"] == "soft"
        L = m["L"] if m["model"].startswith("kqsa") else None
        for r in c["runs"]:
            per.append(dict(model=name, L=L, k=None if soft else m["k"], seed=r["seed"], n_params=m["n_angles"],
                            steps=r["steps"], stop_reason=r["stop_reason"], L1ex_train=r["L1ex_train"],
                            L1ex_heldout=r["L1ex_heldout"], mu_train=r["mu_train"], mu_heldout=r["mu_heldout"]))
        row = dict(model=name, L=L, k=None if soft else m["k"], n_params=m["n_angles"], n_seeds=len(c["runs"]),
                   complete=bool(complete(c)), beta=m["beta"])
        for q in ("L1ex_train", "L1ex_heldout", "mu_train", "steps"):
            row[f"{q}_mean"], row[f"{q}_std"] = ms(c["runs"], q)
        rows.append(row)
    write(out / "F2_fig2_classical.csv", rows)
    write(out / "F2_per_seed.csv", per)


def f2_bounds(res, out):
    import qsa_bench_25_08 as qb
    import qsa_diagnostics as qd
    import run_qsa_bench_2508_campaign as rc
    idx_tr, idx_te, D, _e, _n = rc.generate_ptb_windows(256, 128, 16, 32, 7)
    rows = []
    for k in range(1, 7):
        path = res / ("F1" if k <= 5 else "F2") / (f"quarter_d16_k{k}" if k <= 5 else "kqsa-poly_L4_k6")
        c = load(path)
        if not complete(c):
            continue
        model = rc.make_model("kqsa-poly", "poly", 16, k, 4, "L_B")
        model.beta = c["meta"]["beta"]
        for split, idx in (("training", idx_tr), ("held-out", idx_te)):
            per = []
            for r in c["runs"]:
                p = np.load(path / "params" / f"seed{r['seed']}.npz")
                X, Y, at = qb.sequences_from_vocab(p["best_emb"], idx)
                per.append(qd.bound_constants(model, p["best_circuit"], X, Y, at))
            rows.append(dict(model="poly-QSA", L=4, k=k, split=split, n_seeds=len(per),
                             p_min_median=float(np.median([b["p_min"]["median"] for b in per])),
                             rho_min_median=float(np.median([b["rho_min"]["median"] for b in per])),
                             D1_uq_median=float(np.median([b["D1_uq"]["median"] for b in per])),
                             aA_over_amin_median=float(np.median([b["aA_over_amin"]["median"] for b in per])),
                             bound1_fraction_ok=float(np.mean([b["bound1_fraction_ok"] for b in per])),
                             bound2_fraction_ok=float(np.mean([b["bound2_fraction_ok"] for b in per])),
                             upper_bound_max_lhs_over_rhs=float(max(b["bound2_max_lhs_over_rhs"] for b in per))))
    write(out / "F2_bounds.csv", rows)


# ------------------------------------------------------------------------------------------------ F3
def round2_mu_eff_full_kappa(r):
    """Round-2 run: mu_eff with the SM kappa (kappa_median of the saved trajectory), linear in ln t."""
    inv = np.asarray(r["inv_mu_hist"], float)
    tr = r["kappa_traj"]
    t = np.arange(1, len(inv) + 1, dtype=float)
    kt = np.interp(np.log(t), np.log(np.array([x["step"] for x in tr], float) + 1),
                   [x["kappa_median"] for x in tr])
    return float(1 / np.mean(kt * inv))


def f3_trained(res, out, r2):
    rows = []
    for d in (8, 16, 32):
        for T in (2, 4, 8, 16, 32, 64, 128):
            c = load(res / "F1" / f"quarter_d{d}_k7") if T == 32 else load(res / "F3" / f"d{d}_T{T}")
            src = "F1" if T == 32 else "F3"
            if complete(c):
                runs = c["runs"]
                row = dict(d=d, T=T, n_seeds=len(runs), source=src)
                for q, key in (("mu_train", "mu_train"), ("zeta_train", "zeta_train"), ("F_train", "F_train"),
                               ("mu_eff", "mu_eff"), ("mu_eff_nokappa", "mu_eff_nokappa"),
                               ("L1ex_heldout", "L1ex_heldout"), ("mu_heldout", "mu_heldout")):
                    row[f"{q}_mean"], row[f"{q}_std"] = ms(runs, key)
            elif d in (8, 16) and T <= 64 and (r2 / "B2" / f"d{d}_T{T}" / "cell.json").is_file():
                runs = json.loads((r2 / "B2" / f"d{d}_T{T}" / "cell.json").read_text())["runs"]
                for r in runs:
                    r["mu_eff_full"] = round2_mu_eff_full_kappa(r)
                row = dict(d=d, T=T, n_seeds=len(runs), source="B2")
                for q, key in (("mu_train", "train_mu"), ("zeta_train", "train_zeta"), ("F_train", "train_F"),
                               ("mu_eff", "mu_eff_full"), ("mu_eff_nokappa", "mu_eff"),
                               ("L1ex_heldout", "test_L1_excess"), ("mu_heldout", "test_mu")):
                    row[f"{q}_mean"], row[f"{q}_std"] = ms(runs, key)
            else:
                dropped = c is not None and c["meta"].get("dropped")
                if dropped:
                    print(f"F3 d={d} T={T} dropped: {dropped}")
                continue
            rows.append(row)
    write(out / "F3_trained.csv", rows)


# ------------------------------------------------------------------------------------------------ F4
def f4(res, out):
    summ = []
    for d, k in ((16, 3), (16, 7), (64, 3)):
        path = res / "F1" / f"quarter_d{d}_k{k}"
        c = load(path)
        if not complete(c):
            continue
        H = [np.load(path / "hist" / f"seed{r['seed']}.npz") for r in c["runs"]]
        if any(len(h["kappa_step"]) == 0 for h in H):
            print(f"F4 d={d} k={k}: no kappa samples, skipped")
            continue
        n = max(len(h["mu"]) for h in H)
        pad = lambda a: np.concatenate([a, np.full(n - len(a), np.nan)])
        shares, kint = [], []
        for h in H:
            t = np.arange(1, len(h["inv_mu"]) + 1, dtype=float)
            kt = np.interp(np.log(t), np.log(h["kappa_step"] + 1), h["kappa"])
            cost = np.cumsum(kt * h["inv_mu"])
            sh = cost / cost[-1]
            shares.append(np.concatenate([sh, np.ones(n - len(sh))]))   # a finished run has spent all its cost
            kint.append((h["kappa_step"], h["kappa"], len(t)))
        sampled = sorted({int(s) + 1 for h in H for s in h["kappa_step"]})    # evaluation index t = step + 1
        kmed = {}
        for t in sampled:
            vals = [np.interp(math.log(t), np.log(ks + 1), kv) for ks, kv, nt in kint if t <= nt + 1]
            kmed[t] = float(np.median(vals)) if vals else np.nan
        share = np.mean(shares, axis=0)
        st = lambda key: np.array([pad(np.asarray(h[key], float)) for h in H])
        rows = []
        for i in range(n):
            t = i + 1
            row = dict(step=t, n_runs=int(sum(len(h["mu"]) >= t for h in H)))
            for key in ("mu", "zeta", "F", "loss"):
                a = st(key)[:, i]
                row[f"{key if key != 'loss' else 'train_loss'}_mean"] = float(np.nanmean(a))
                row[f"{key if key != 'loss' else 'train_loss'}_std"] = float(np.nanstd(a))
            row["kappa_median"] = kmed.get(t, "")
            row["cost_share"] = float(share[i])
            rows.append(row)
        write(out / f"F4_traj_d{d}_k{k}.csv", rows)
        summ.append(dict(d=d, k=k, n_seeds=len(H), step_half=int(np.argmax(share >= 0.5) + 1),
                         step_90=int(np.argmax(share >= 0.9) + 1)))
    write(out / "F4_summary.csv", summ)


# ------------------------------------------------------------------------------------------------ F5
def f5(res, out):
    import qsa_bench_25_08 as qb
    import run_qsa_bench_2508_campaign as rc
    path = res / "F5" / "d16_k3_15000"
    c = load(path)
    if not complete(c):
        return
    idx_tr, idx_te, D, _e, _n = rc.generate_ptb_windows(256, 128, 16, 32, 7)
    model = rc.make_model("kqsa-poly", "poly", 16, 3, 4, "L_B")
    model.beta = c["meta"]["beta"]
    r4500, rend = [], []
    ak = next(k for k in c["runs"][0] if k.startswith("at") and k[2:].isdigit())   # at4500 in the campaign
    for r in c["runs"]:
        r4500.append(r[ak])
        p = np.load(path / "params" / f"seed{r['seed']}.npz")
        mtr = rc._full_metrics_tokens(model, p["final_circuit"], p["final_emb"], idx_tr)
        mte = rc._full_metrics_tokens(model, p["final_circuit"], p["final_emb"], idx_te)
        rend.append(dict(mu_train=mtr["mu"], mu_eff=r["mu_eff"], mu_eff_nokappa=r["mu_eff_nokappa"],
                         L1ex_train=mtr["L1_excess"], L1ex_heldout=mte["L1_excess"]))
    rows = []
    for step, rr in ((int(ak[2:]), r4500), (c["meta"]["steps_cap"], rend)):
        row = dict(step=step, n_seeds=len(rr), params="parameters after that many steps")
        for q in ("mu_train", "mu_eff", "mu_eff_nokappa", "L1ex_train", "L1ex_heldout"):
            row[f"{q}_mean"], row[f"{q}_std"] = ms(rr, q)
        rows.append(row)
    write(out / "F5_convergence.csv", rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="final_results")
    ap.add_argument("--out", default="final_results/csv")
    ap.add_argument("--round2", default="results/round2")
    ap.add_argument("--skip-bounds", action="store_true")
    a = ap.parse_args(argv)
    res, out = Path(a.res), Path(a.out)
    P, S, M, status = [], [], [], {"fewer_seeds": []}
    for scale in ("quarter", "half"):   # F1b (half) only if it was run; both scales share the three files
        if any((res / "F1").glob(f"{scale}_*/cell.json")):
            p_, s_, m_, km, notes = f1(res, out, scale)
            P += p_; S += s_; M += m_
            status[f"k_m_{scale}"] = km
            status["fewer_seeds"] += notes
    write(out / "F1_per_seed.csv", P)
    write(out / "F1_summary.csv", S)
    write(out / "F1_matched_degree.csv", M)
    f2(res, out)
    if not a.skip_bounds:
        f2_bounds(res, out)
    f3_trained(res, out, Path(a.round2))
    f4(res, out)
    f5(res, out)
    f1d(res, out)
    (out / "status.json").write_text(json.dumps(status, indent=1) + "\n")
    print("STATUS", json.dumps(status))


if __name__ == "__main__":
    main()
