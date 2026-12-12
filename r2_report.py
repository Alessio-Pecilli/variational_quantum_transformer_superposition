#!/usr/bin/env python3
"""Round-2 report: tables (CSV) and figures (PDF) per block from results/round2/*/cell.json (+ infer.json).
Run from qsa-diag-bb15753 on the login node. Mean ± population std over seeds; natural logs."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path("results/round2")
OUT = R / "report"
COL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]


def load(sub):
    p = R / sub / "cell.json"
    if not p.is_file():
        return None
    c = json.loads(p.read_text())
    return c if "summary" in c else None


def ms(c, key):
    return c["summary"][key]


def row(c, extra=None):
    m, S = c["meta"], c["summary"]
    r = dict(world=m["world"], d=m["d"], T=m["T"], k=m["k"], kernel=m["kernel"], beta=m["beta"],
             lam2=m["lam"] ** 2, layers=c["runs"][0]["layers"], n_seeds=len(c["runs"]), m_k=m["m_k"],
             steps_mean=S["epochs_run"][0], stop=";".join(S["stop_reasons"]))
    for key in ("train_mu", "test_mu", "train_mu_final", "train_zeta", "test_zeta", "train_zeta_final",
                "train_L1_excess", "test_L1_excess", "mu_eff", "mu_eff_kappa", "mu_final_over_mu_eff"):
        r[key], r[key + "_std"] = S[key]
    for lab in ("best", "final", "eff", "eff_kappa"):
        r[f"T_star_{lab}"], r[f"T_star_over_mk_{lab}"] = S[f"T_star_{lab}"], S[f"T_star_over_mk_{lab}"]
    r["kappa_end_median"], r["kappa_end_max"] = S["kappa_end_median"], S["kappa_end_max"]
    r["kappa_validation_all_pass"] = S["kappa_validation_all_pass"]
    if m["world"] == "quantum":
        for sp in ("train", "test"):
            x = [q[f"{sp}_rho_mean"] for q in c["runs"]]
            r[f"{sp}_pbar"], r[f"{sp}_pbar_std"] = float(np.mean(x)), float(np.std(x))
    if m.get("vocab_D"):
        r["vocab_D"], r["n_distinct_windows"] = m["vocab_D"], m["n_distinct_windows"]
    r.update(extra or {})
    return r


def write(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def eb(ax, xs, ys, es, **kw):
    ax.errorbar(xs, ys, yerr=es, capsize=2, **{"marker": "o", "ms": 4, "lw": 1.4, **kw})


def fig(n=1, w=4.0, h=3.2):
    f, ax = plt.subplots(1, n, figsize=(w * n, h), layout="constrained")
    for a in np.atleast_1d(ax):
        a.grid(alpha=0.25, which="both")
    return f, ax


def loglog_fit(x, y):
    b, a = np.polyfit(np.log(x), np.log(y), 1)
    return float(b), float(a)


report = {}

# ---------------------------------------------------------------- A1
A1 = [c for b in (1, 2, 4) for k in (3, 4, 5, 6, 7, 9) if (c := load(f"A1/b{b}_k{k}"))]
rows = [row(c) for c in A1]
matched = {}
for b in sorted({r["beta"] for r in rows}):
    rs = sorted((r for r in rows if r["beta"] == b), key=lambda r: r["k"])
    # matched degree: smallest k whose mu and held-out loss are within 1 std (seed) of the next k
    for r0, r1 in zip(rs, rs[1:]):
        if (abs(r0["train_mu"] - r1["train_mu"]) <= max(r0["train_mu_std"], r1["train_mu_std"])
                and abs(r0["test_L1_excess"] - r1["test_L1_excess"]) <= max(r0["test_L1_excess_std"], r1["test_L1_excess_std"])):
            matched[b] = r0["k"]
            break
for r in rows:
    r["matched_degree_for_beta"] = matched.get(r["beta"])
    r["is_matched_degree"] = matched.get(r["beta"]) == r["k"]
write(OUT / "A_beta" / "A1_beta_sweep.csv", rows)
report["A1_matched_degree"] = matched
if rows:
    f, ax = fig(3, 3.6)
    for i, b in enumerate(sorted({r["beta"] for r in rows})):
        rs = sorted((r for r in rows if r["beta"] == b), key=lambda r: r["k"])
        ks = [r["k"] for r in rs]
        eb(ax[0], ks, [r["train_mu"] for r in rs], [r["train_mu_std"] for r in rs], color=COL[i], label=f"β={b:g} training")
        eb(ax[0], ks, [r["test_mu"] for r in rs], [r["test_mu_std"] for r in rs], color=COL[i], mfc="none", ls="--", label=f"β={b:g} held-out")
        eb(ax[1], ks, [r["test_L1_excess"] for r in rs], [r["test_L1_excess_std"] for r in rs], color=COL[i], label=f"β={b:g} held-out")
        eb(ax[1], ks, [r["train_L1_excess"] for r in rs], [r["train_L1_excess_std"] for r in rs], color=COL[i], mfc="none", ls="--", label=f"β={b:g} training")
        ax[2].plot(ks, [r["T_star_over_mk_best"] for r in rs], "o-", color=COL[i], label=f"β={b:g}")
        if b in matched:
            r = next(r for r in rs if r["k"] == matched[b])
            ax[2].plot([r["k"]], [r["T_star_over_mk_best"]], "s", ms=10, mfc="none", color=COL[i])
    ax[0].set(yscale="log", xlabel="k", ylabel="μ (best checkpoint)")
    ax[1].set(xlabel="k", ylabel=r"$\mathcal{L}_1^{\rm ex}$")
    ax[2].axhline(1, color="k", lw=0.8, ls=":")
    ax[2].set(yscale="log", xlabel="k", ylabel=r"$T^*/m_k$ (training μ)", title="square = matched degree")
    for a in ax:
        a.legend(frameon=False, fontsize=6)
    f.suptitle("A1: poly-QSA, PTB windows, d=16, T=32, L=4, 450 steps", fontsize=9)
    f.savefig(OUT / "A_beta" / "A1_beta_sweep.pdf")
    plt.close(f)

# ---------------------------------------------------------------- A2
A2rows = []
for tag in sorted({p.parent.name.split("_d")[0] for p in (R / "A2").glob("*/cell.json")}):
    cs = sorted((c for d in (8, 16, 32) if (c := load(f"A2/{tag}_d{d}"))), key=lambda c: c["meta"]["d"])
    for c in cs:
        A2rows.append(row(c, {"scaling": tag}))
    if len(cs) >= 2:
        ds = [c["meta"]["d"] for c in cs]
        for lab in ("final", "eff"):
            Rs = [c["summary"][f"T_star_over_mk_{lab}"] for c in cs]
            ex, ic = loglog_fit(ds, Rs)
            dstar = math.exp(-ic / ex) if ex < 0 else float("nan")
            report[f"A2_{tag}_{lab}"] = {"R": dict(zip(ds, Rs)), "exponent_R_d": ex, "crossing_d_star": dstar}
write(OUT / "A_beta" / "A2_d_sweep.csv", A2rows)
if A2rows:
    f, ax = fig(1, 4.6, 3.4)
    for i, tag in enumerate(sorted({r["scaling"] for r in A2rows})):
        rs = sorted((r for r in A2rows if r["scaling"] == tag), key=lambda r: r["d"])
        for lab, ls in (("final", "-"), ("eff", "--")):
            ax.plot([r["d"] for r in rs], [r[f"T_star_over_mk_{lab}"] for r in rs], "o" + ls, color=COL[i],
                    label=f"{tag}, μ {'final' if lab == 'final' else 'eff'}")
    ax.axhline(1, color="k", lw=0.8, ls=":")
    ax.set(xscale="log", yscale="log", xlabel="d", ylabel=r"$R=T^*/m_k$", title="A2: k=7, T=32, L=4")
    ax.legend(frameon=False, fontsize=7)
    f.savefig(OUT / "A_beta" / "A2_R_vs_d.pdf")
    plt.close(f)


# ---------------------------------------------------------------- B2/B3 and C1 (mu, zeta vs T + inference)
def t_block(prefix, label, outdir, extra_key):
    groups = {}
    for p in sorted((R / prefix).glob("*/cell.json")):
        c = load(str(p.parent.relative_to(R)))
        if c:
            groups.setdefault(p.parent.name.rsplit("_T", 1)[0], []).append(c)
    allrows = []
    for g, cs in groups.items():
        cs.sort(key=lambda c: c["meta"]["T"])
        rs = [row(c, {"group": g}) for c in cs]
        allrows += rs
        Ts = np.array([r["T"] for r in rs], float)
        mu = np.array([r["train_mu"] for r in rs])
        if len(Ts) >= 3:
            Am = np.vstack([np.ones_like(Ts), 1 / Ts]).T
            (minf, A), *_ = np.linalg.lstsq(Am, mu, rcond=None)
            mu32 = next((r["train_mu"] for r in rs if r["T"] == 32), float("nan"))
            sel = Ts >= 16  # power law on the large-T points only
            p_mu, a_mu = loglog_fit(Ts[sel], mu[sel])
            report[f"{label}_{g}_fit"] = {"mu_inf": float(minf), "A": float(A), "mu32_over_mu_inf": mu32 / minf,
                                         "fit_inv_T_points": Ts.astype(int).tolist(),
                                         "power_law_exponent_mu": p_mu, "power_law_points": Ts[sel].astype(int).tolist()}
        f, ax = fig(2, 4.2)
        eb(ax[0], Ts, [r["train_zeta"] for r in rs], [r["train_zeta_std"] for r in rs], color=COL[0], label="trained at each T (best checkpoint)")
        eb(ax[1], Ts, mu, [r["train_mu_std"] for r in rs], color=COL[0], label="trained at each T (best checkpoint)")
        if len(Ts) >= 3:
            tt = np.geomspace(Ts.min(), 512, 60)
            ax[1].plot(tt, minf + A / tt, color="0.5", lw=1, ls="-.", label=f"fit μ∞ + A/T (T={int(Ts.min())}..{int(Ts.max())})")
            ts = np.geomspace(16, 512, 40)
            ax[1].plot(ts, np.exp(a_mu) * ts ** p_mu, color="k", lw=1, ls=":",
                       label=f"fit μ ∝ T^{p_mu:.2f} (T={int(Ts[sel].min())}..{int(Ts.max())})")
        INF_STYLE = [(COL[1], "s"), (COL[3], "^"), (COL[2], "D")]
        n_inf = 0
        for j, c in enumerate(cs):
            ip = R / prefix / f"{g}_T{c['meta']['T']}" / "infer.json"
            if not ip.is_file():
                continue
            I = json.loads(ip.read_text())
            TE = I["Tevals"]
            ic, im = INF_STYLE[n_inf % 3]
            n_inf += 1
            for ax_i, key in ((0, "zeta"), (1, "mu")):
                v = np.array([[x[key] for x in s["inference"]] for s in I["seeds"]])
                eb(ax[ax_i], TE, v.mean(0), v.std(0), color=ic, marker=im, mfc="none", ls="--",
                   label=f"inference, model trained at T={c['meta']['T']}")
            pz = np.array([s["pred_zeta"] for s in I["seeds"]])
            ax[0].plot(I["seeds"][0]["pred_T"], pz.mean(0), ":", color=ic,
                       label=f"prediction 2b/(3λ²) fit, T={c['meta']['T']} model")
            S = I["summary"]
            report[f"{label}_{g}_T{c['meta']['T']}_infer"] = S
        ax[0].set(xscale="log", yscale="log", xlabel="T", ylabel="ζ")
        ax[1].set(xscale="log", yscale="log", xlabel="T", ylabel="μ")
        for a in ax:
            a.legend(frameon=False, fontsize=6)
        f.suptitle(f"{label}: {g}", fontsize=9)
        f.savefig(OUT / outdir / f"{label}_{g}_vs_T.pdf")
        plt.close(f)
    write(OUT / outdir / f"{label}_vs_T.csv", allrows)


(OUT / "B_T_saturation").mkdir(parents=True, exist_ok=True)
(OUT / "C_quantum").mkdir(parents=True, exist_ok=True)
t_block("B2", "B2", "B_T_saturation", None)
t_block("C1", "C1", "C_quantum", None)

# ---------------------------------------------------------------- C0, C2, C3, C4
for name, glob in (("C0_depth", "C0/*"), ("C2_system_size", "C2/*"), ("C3_degree", "C3/*"), ("C4_hamiltonians", "C4/*")):
    rs = [row(c, {"cell": p.parent.name}) for p in sorted(R.glob(glob + "/cell.json"))
          if (c := load(str(p.parent.relative_to(R))))]
    write(OUT / "C_quantum" / f"{name}.csv", rs)
    if name == "C2_system_size" and len(rs) >= 2:
        rs.sort(key=lambda r: r["d"])
        report["C2_exponent_mu_d"] = loglog_fit([r["d"] for r in rs], [r["train_mu"] for r in rs])[0]
        report["C2_exponent_mu_eff_d"] = loglog_fit([r["d"] for r in rs], [r["mu_eff"] for r in rs])[0]
    if name == "C3_degree" and rs:
        f, ax = fig(3, 3.6)
        for i, (b, kern) in enumerate(sorted({(r["beta"], r["kernel"]) for r in rs})):
            q = sorted((r for r in rs if r["beta"] == b and r["kernel"] == kern), key=lambda r: r["k"])
            ks = [r["k"] for r in q]
            sty = dict(color=COL[i % 6], ls="-" if kern == "poly" else "--", label=f"{kern} β={b:g}")
            eb(ax[0], ks, [r["train_mu"] for r in q], [r["train_mu_std"] for r in q], **sty)
            eb(ax[1], ks, [r["test_L1_excess"] for r in q], [r["test_L1_excess_std"] for r in q], **sty)
            eb(ax[2], ks, [r["test_pbar"] for r in q], [r["test_pbar_std"] for r in q], **sty)
        ax[0].set(yscale="log", xlabel="k", ylabel="μ (training)")
        ax[1].set(xlabel="k", ylabel=r"$\mathcal{L}_1^{\rm ex}$ held-out")
        ax[2].set(xlabel="k", ylabel=r"next-state fidelity $\bar p$ held-out")
        for a in ax:
            a.legend(frameon=False, fontsize=6)
        f.suptitle("C3: quantum sequences, 4 qubits, T=32, L=4", fontsize=9)
        f.savefig(OUT / "C_quantum" / "C3_degree.pdf")
        plt.close(f)

(OUT / "round2_report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
print(json.dumps(report, indent=1, default=float))
