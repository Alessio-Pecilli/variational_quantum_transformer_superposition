#!/usr/bin/env python3
"""One classical cell of the final campaign (numerics_final_runs.pdf): (model, d, T, k, beta, L), seeds 42-51.

Common settings (Section 0): PTB windows of T+1 words without repetitions, 256 training / 128 held-out, data
seed 7, Adam lr 2e-3, batch 16, at most 4500 steps, early stopping as in round 2 (min 40 steps, patience 30
evaluations every 20 steps, rel. tol 1e-4), best checkpoint as in round 2. Natural logarithms.

Per seed it saves
  hist/seed<s>.npz  : per-step mu_t, zeta_t, F_t = 2^-Lqsa = exp(-L_B,t), F_mean_t, train loss L_B,t, <1/mu>_t
                      (batch means over the 16 sequences of step t, at the parameters before update t), and the
                      kappa samples (step, kappa_t, kappa max over sequences, first-term kappa);
  params/seed<s>.npz: best and final embedding and circuit (and the parameters at --extra-snaps steps);
  cell.json         : one record per seed (written after every seed, so a requeued job resumes).

kappa_t: 20 log-spaced steps plus the last one. kappa_t is the median over 8 training sequences of the SM kappa,
max_i [kappa_i + (mu/zeta) kappa_i^zeta]. mu_eff = harmonic mean of mu_t/kappa_t over all steps, i.e.
1 / mean_t (kappa_t <1/mu>_t), kappa_t interpolated linearly in ln t between the sampled steps (evaluation t uses
the parameters after t-1 updates, so a sample taken after s updates sits at t = s+1). mu_eff_nokappa: kappa = 1.

Seed rules of the plan: --reduce-hours H: if the projected time of the full cell exceeds H, stop at 5 seeds
(42-46); --drop-hours H: if after the first seed the projected time exceeds H, the cell is dropped.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import qsa_bench_25_08 as qb  # noqa: E402
import qsa_diagnostics as qd  # noqa: E402
import run_qsa_bench_2508_campaign as rc  # noqa: E402

MODELS = {  # name -> (kernel, loss, v_isometric)
    "kqsa-poly": ("poly", "L_B", True), "kqsa-mono": ("mono", "L_B", True),
    "kcsa-poly": ("poly", "L_B", True), "kcsa-mono": ("mono", "L_B", True),
    "nlcsa-iso": ("soft", "L1", True), "nlcsa-gen": ("soft", "L1", False),
}
N_KAPPA = 20


def lam2_of(kernel, k, beta):
    return float(np.sum(np.abs(qb.lcu_coeffs(k, beta)))) ** 2 if kernel == "poly" else 1.0


def kappa_pick(steps_avail, n_last, n=N_KAPPA):
    """Steps (updates) closest in ln(s+1) to n log-spaced points in [1, n_last+1], plus the last step."""
    avail = np.array(sorted(s for s in steps_avail if s <= n_last))
    targets = np.geomspace(1, n_last + 1, n)
    la = np.log(avail + 1.0)
    pick = {int(avail[np.argmin(np.abs(la - np.log(t)))]) for t in targets}
    return sorted(pick | {int(n_last)})


def mu_eff_from(inv_mu, k_steps=None, k_vals=None, upto=None):
    """1/mean_t(kappa_t <1/mu>_t) over evaluations t = 1..upto; kappa_t linear in ln t between samples."""
    inv = np.asarray(inv_mu, float)[:upto]
    if k_steps is None:
        return float(1.0 / inv.mean())
    t = np.arange(1, len(inv) + 1, dtype=float)
    kt = np.interp(np.log(t), np.log(np.asarray(k_steps, float) + 1.0), np.asarray(k_vals, float))
    return float(1.0 / np.mean(kt * inv))


def full_metrics(model, p, D, d, idx):
    Xv, cv = qb.unpack_params(np.asarray(p), D, d, model.n_par)
    return rc._full_metrics_tokens(model, cv, Xv, idx)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="kqsa-poly", choices=sorted(MODELS))
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--beta-scale", choices=("quarter", "half", "sqrtd"), default="quarter",
                    help="beta = sqrt(d)/4, sqrt(d)/2 or sqrt(d) (poly kernels; nl-CSA keeps its default)")
    ap.add_argument("--layers", type=int, default=4, help="0 = parameter-matched depth")
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--extend-seeds", action="store_true",
                    help="raise the seed target of an existing cell to --n-seeds (F1d: d = 128 from 5 to 10 seeds)")
    ap.add_argument("--model-seed-base", type=int, default=42)
    ap.add_argument("--data-seed", type=int, default=7)
    ap.add_argument("--extra-snaps", default="", help="comma-separated steps whose parameters are kept (F5)")
    ap.add_argument("--no-kappa", action="store_true", help="skip kappa_t (F2: only losses and parameters)")
    ap.add_argument("--reduce-hours", type=float, default=0.0)
    ap.add_argument("--drop-hours", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    out = Path(a.out)
    for sub in ("params", "hist"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    cj = out / "cell.json"
    prev = json.loads(cj.read_text()) if cj.is_file() else {}
    runs = prev.get("runs", [])
    kernel, loss, v_iso = MODELS[a.model]
    k = a.k if kernel != "soft" else 1
    beta = math.sqrt(a.d) * {"quarter": 0.25, "half": 0.5, "sqrtd": 1.0}[a.beta_scale]
    layers = a.layers if a.layers > 0 else qb.qsa_layers_matching_csa(a.d)[0]
    extra = sorted({int(x) for x in a.extra_snaps.split(",") if x})
    idx_tr, idx_te, D, _enc, n_distinct = rc.generate_ptb_windows(256, 128, a.d, a.T, a.data_seed)
    model0 = rc.make_model(a.model, kernel, a.d, k, layers, loss, v_isometric=v_iso)
    meta = dict(prev.get("meta", {}))
    meta.update(model=a.model, kernel=kernel, d=a.d, T=a.T, k=k, L=layers if model0.ansatz else None,
                beta_scale=a.beta_scale if kernel == "poly" else None,
                beta=beta if kernel == "poly" else model0.beta, lambda2=lam2_of(kernel, k, beta),
                m_k=math.comb(a.d + k - 1, k), n_angles=model0.n_par, steps_cap=a.steps,
                early_stopping=not a.no_early_stop, vocab_D=D, n_distinct_windows=n_distinct,
                data_seed=a.data_seed, commit=os.popen(f"git -C {ROOT} rev-parse HEAD").read().strip(),
                argv=sys.argv[1:])
    meta.setdefault("n_seeds_target", a.n_seeds)
    if a.extend_seeds and a.n_seeds > meta["n_seeds_target"]:
        meta["n_seeds_target"] = a.n_seeds
        meta["complete"] = False
    if meta.get("dropped"):
        print("cell dropped earlier:", meta["dropped"], flush=True)
        return
    print(json.dumps(meta), flush=True)
    cand = set(np.unique(np.round(np.geomspace(1, a.steps, 80)).astype(int)).tolist()) | set(extra)

    def save():
        cj.write_text(json.dumps({"meta": meta, "runs": runs}, default=float) + "\n")

    for s in range(len(runs), meta["n_seeds_target"]):
        if len(runs) >= meta["n_seeds_target"]:
            break
        seed = a.model_seed_base + s
        model = rc.make_model(a.model, kernel, a.d, k, layers, loss, v_isometric=v_iso)
        if kernel == "poly":
            model.beta = beta
        t0 = time.time()
        r = rc.train_adam_tokens(
            model, idx_tr, idx_te, D, max_epochs=a.steps, lr=2e-3, seed=seed, batch_size=16,
            min_epochs=40, patience=10 ** 9 if a.no_early_stop else 30, loss_rel_tol=1e-4,
            eval_every=20, verbose=False, keep_params=True, snap_at=cand)
        t_train = time.time() - t0
        snaps = dict(r.pop("_snaps"))
        prm = r.pop("_params")
        n_steps = r["epochs_run"]
        ks, kv, kmax, kmu = None, None, None, None
        if model.ansatz and not a.no_kappa:
            pick = kappa_pick(snaps, n_steps)

            def seqs_at(p):
                Xv, cv = qb.unpack_params(np.asarray(p), D, a.d, model.n_par)
                Xq, Yq, aq = qb.sequences_from_vocab(Xv, idx_tr)
                return cv, Xq, Yq, aq
            kr = qd.kappa_samples(model, [(st, snaps[st]) for st in pick], seqs_at, seed)
            ks = [x["step"] for x in kr]
            kv = [x["kappa_t"] for x in kr]
            kmax = [x["kappa_max"] for x in kr]
            kmu = [x["kappa_mu_part_t"] for x in kr]
            r["kappa_validation_all_pass"] = all(x["validation_pass"] for x in kr)
            r["kappa_bound_ok_all"] = all(x["bound_ok_all"] for x in kr)
        inv = np.asarray(r["inv_mu_hist"], float)
        rec = dict(seed=seed, steps=n_steps, best_step=r["best_epoch"], stop_reason=r["stop_reason"],
                   mu_train=r["train_mu"], mu_heldout=r["test_mu"], zeta_train=r["train_zeta"],
                   zeta_heldout=r["test_zeta"], F_train=r["train_F"], F_heldout=r["test_F"],
                   L1ex_train=r["train_L1_excess"], L1ex_heldout=r["test_L1_excess"],
                   Lqsa_train=r["train_LB"] / math.log(2), Lqsa_heldout=r["test_LB"] / math.log(2),
                   mu_train_final=r["train_mu_final"],
                   mu_eff_nokappa=mu_eff_from(inv),
                   mu_eff=mu_eff_from(inv, ks, kv) if ks else float("nan"),
                   kappa_end_median=kv[-1] if kv else float("nan"),
                   kappa_end_max=kmax[-1] if kmax else float("nan"),
                   kappa_min_sampled=min(kv) if kv else float("nan"),
                   kappa_validation_all_pass=r.get("kappa_validation_all_pass"),
                   kappa_bound_ok_all=r.get("kappa_bound_ok_all"),
                   seconds_train=t_train)
        extra_prm = {}
        for st in extra:   # F5: metrics at the parameters after st updates, mu_eff up to st
            if st in snaps and st <= n_steps:
                mtr = full_metrics(model, snaps[st], D, a.d, idx_tr)
                mte = full_metrics(model, snaps[st], D, a.d, idx_te)
                ksel = [i for i, x in enumerate(ks or []) if x <= st] if ks else []
                rec[f"at{st}"] = dict(mu_train=mtr["mu"], L1ex_train=mtr["L1_excess"],
                                      L1ex_heldout=mte["L1_excess"], mu_eff_nokappa=mu_eff_from(inv, upto=st),
                                      mu_eff=mu_eff_from(inv, [ks[i] for i in ksel] + [st],
                                                         [kv[i] for i in ksel] + [kv[ksel[-1]]], upto=st)
                                      if ksel else float("nan"))
                extra_prm[f"step{st}"] = np.asarray(snaps[st])
        np.savez_compressed(out / "params" / f"seed{seed}.npz", **prm, **extra_prm)
        np.savez_compressed(
            out / "hist" / f"seed{seed}.npz", step=np.arange(1, n_steps + 1),
            mu=np.asarray(r["mu_hist"]), zeta=np.asarray(r["zeta_hist"]), F_mean=np.asarray(r["F_hist"]),
            loss=np.asarray(r["loss_hist"]), F=np.exp(-np.asarray(r["loss_hist"])) if loss == "L_B"
            else np.full(n_steps, np.nan), inv_mu=inv,
            kappa_step=np.asarray(ks if ks else [], float), kappa=np.asarray(kv if kv else [], float),
            kappa_max=np.asarray(kmax if kmax else [], float), kappa_mu_part=np.asarray(kmu if kmu else [], float))
        rec["seconds"] = time.time() - t0
        runs.append(rec)
        save()
        print(f"seed {seed}: steps {n_steps} ({rec['stop_reason']}) mu {rec['mu_train']:.3e}/{rec['mu_heldout']:.3e} "
              f"mu_eff {rec['mu_eff']:.3e} (no kappa {rec['mu_eff_nokappa']:.3e}) kappa_end {rec['kappa_end_median']:.3f} "
              f"L1ex {rec['L1ex_train']:.3f}/{rec['L1ex_heldout']:.3f} {rec['seconds']:.0f}s", flush=True)
        proj_h = np.mean([x["seconds"] for x in runs]) * meta["n_seeds_target"] / 3600
        if a.drop_hours and len(runs) == 1 and proj_h > a.drop_hours:
            meta["dropped"] = f"projected {proj_h:.1f} h > {a.drop_hours} h after the first seed"
            save()
            print("DROPPED:", meta["dropped"], flush=True)
            return
        if a.reduce_hours and meta["n_seeds_target"] > 5 and proj_h > a.reduce_hours:
            meta["n_seeds_target"] = 5
            meta["reduced"] = f"projected {proj_h:.1f} h > {a.reduce_hours} h: seeds 42-46 only"
            save()
            print("REDUCED:", meta["reduced"], flush=True)
            if len(runs) >= 5:
                break
    meta["complete"] = True
    save()
    print("CELL-DONE", flush=True)


if __name__ == "__main__":
    main()
