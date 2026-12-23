#!/usr/bin/env python3
"""F3, evaluation at fixed parameters (numerics_final_runs.pdf).

    python final/f3_eval.py --d D --T-train T      # one model (every seed) -> final_results/F3eval/dD_TT.json
    python final/f3_eval.py --merge                # -> final_results/csv/F3_eval.csv, F3_growth.csv

Models (k = 7, beta = sqrt(d)/4, best checkpoint as everywhere): T_train = 32 from F1, 64 and 128 from F3;
for d = 8, 16 at T = 64 the round-2 B2 parameters are used if the F3 cell is not there.
Evaluation data: 128 held-out windows of T_eval + 1 consecutive words of the PTB text (no concatenation): the text
is cut into non-overlapping windows of T_eval + 1 words, windows that overlap a training window of the model are
removed, 128 are drawn with the data seed 7 (same windows for every seed of a model).
Words outside the model vocabulary get the treatment that held-out words never seen in training already have:
an untrained random embedding row. Their rows are random directions (seeded by the model seed) with the median
norm of the model's untrained rows, which are still at their initialisation. The fraction of such words is
reported per T_eval.
Growth fit at T_eval = 1024: mean over sequences of w_j^2 against c0 + c1 j + c2 j^2 with non-negative
coefficients (fit_growth of qsa_numerics.py); errors by bootstrap over the 128 sequences (200 resamples);
zeta_inf = 2 c2/(3 lambda^2); zeta_slope = ln(zeta(1024)/zeta(512))/ln 2.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "round2_helpers"))
import qsa_bench_25_08 as qb  # noqa: E402
import qsa_numerics as qn  # noqa: E402
import run_qsa_bench_2508_campaign as rc  # noqa: E402

T_EVALS = (32, 64, 128, 256, 512, 1024)
N_SEQ, N_BOOT, DATA_SEED = 128, 200, 7


def model_source(d, T):
    """(cell folder, runs, beta, source) of the model trained at (d, T)."""
    cands = [ROOT / "final_results" / "F1" / f"quarter_d{d}_k7"] if T == 32 else [ROOT / "final_results" / "F3" / f"d{d}_T{T}"]
    if T == 64 and d in (8, 16):
        cands.append(ROOT / "results" / "round2" / "B2" / f"d{d}_T{T}")
    for c in cands:
        p = c / "cell.json"
        if p.is_file():
            C = json.loads(p.read_text())
            if C.get("meta", {}).get("complete") or ("summary" in C):      # round-2 cells have a summary when done
                return c, C["runs"], C["meta"]["beta"], c.parent.name
    return None


def eval_windows(T_train, T_eval):
    words = (ROOT / "ptb_sentences.txt").read_text(encoding="utf-8").split()
    L = T_train + 1
    wins = [" ".join(words[i:i + L]) for i in range(0, len(words) - L + 1, L)]
    first = {}
    for i, w in enumerate(wins):
        first.setdefault(w, i)
    chosen = random.Random(DATA_SEED).sample(list(dict.fromkeys(wins)), 384)   # as generate_ptb_windows
    train_spans = sorted((first[w] * L, first[w] * L + L) for w in chosen[:256])
    Le = T_eval + 1
    cand = []
    for j in range(0, len(words) - Le + 1, Le):
        if not any(a < j + Le and j < b for a, b in train_spans):
            cand.append(words[j:j + Le])
    return random.Random(DATA_SEED).sample(cand, N_SEQ), len(cand)


def per_position(model, circ, X, Y, at):
    W, V = model.build(circ)
    T = X.shape[1]
    mask = np.tril(np.ones((T, T)))
    w2 = []
    for i in range(X.shape[0]):
        A, w, f, lam = qb.forward(X[i], Y[i], W, V, model.kernel, model.k, model.beta, mask, alpha_t=at[i])
        w2.append(np.asarray(w) ** 2)
    m = qb.batch_metrics(X, Y, W, V, model.kernel, model.k, model.beta, alpha_t=at)
    return np.array(w2), {k: float(m[k]) for k in ("mu", "zeta", "F", "L1_excess")}


def run_one(d, T_train):
    src = model_source(d, T_train)
    if src is None:
        print(f"no complete model for d={d} T={T_train}")
        return
    cell, runs, beta, source = src
    idx_tr, idx_te, D, enc, _n = rc.generate_ptb_windows(256, 128, d, T_train, DATA_SEED)
    vocab = enc.vocabulary
    trained = np.zeros(D, bool)
    trained[np.unique(idx_tr)] = True
    model = rc.make_model("kqsa-poly", "poly", d, 7, 4, "L_B")
    model.beta = beta
    lam2 = float(np.sum(qb.lcu_coeffs(7, beta))) ** 2
    wins = {Te: eval_windows(T_train, Te) for Te in T_EVALS}
    out = {"d": d, "T_train": T_train, "source": str(cell.relative_to(ROOT)), "lambda2": lam2, "rows": [], "growth": [],
           "oov": {}, "candidates": {Te: n for Te, (_, n) in wins.items()}}
    for r in runs:
        seed = r["seed"]
        p = np.load(cell / "params" / f"seed{seed}.npz")
        emb, circ = np.asarray(p["best_emb"], float), np.asarray(p["best_circuit"], float)
        norm_ref = float(np.median(np.linalg.norm(emb[~trained], axis=1))) if (~trained).any() else \
            float(np.median(np.linalg.norm(emb, axis=1)))
        for Te in T_EVALS:
            seqs, _ = wins[Te]
            oov = sorted({w for s in seqs for w in s if w not in vocab})
            o_id = {w: D + i for i, w in enumerate(oov)}
            ids = np.array([[vocab[w] if w in vocab else o_id[w] for w in s] for s in seqs])
            rng = np.random.default_rng(seed + 7919)
            extra = rng.standard_normal((len(oov), d))
            extra *= norm_ref / np.linalg.norm(extra, axis=1, keepdims=True)
            X, Y, at = qb.sequences_from_vocab(np.vstack([emb, extra]), ids)
            w2, m = per_position(model, circ, X, Y, at)
            out["rows"].append(dict(d=d, T_train=T_train, seed=seed, T_eval=Te, **m, oov_fraction=float(np.mean(ids >= D))))
            out["oov"][Te] = float(np.mean(ids >= D))
            if Te == 1024:
                j = np.arange(1, w2.shape[1] + 1)
                fit = qn.fit_growth(j, w2.mean(0))
                b = np.random.default_rng(seed)
                bs = [qn.fit_growth(j, w2[b.integers(0, len(w2), len(w2))].mean(0)) for _ in range(N_BOOT)]
                g = dict(d=d, T_train=T_train, seed=seed, c0=fit["c"], c1=fit["a"], c2=fit["b"],
                         c0_err=float(np.std([x["c"] for x in bs])), c1_err=float(np.std([x["a"] for x in bs])),
                         c2_err=float(np.std([x["b"] for x in bs])), fit_rel_rms=fit.get("rel_rms"),
                         zeta_inf=2 * fit["b"] / (3 * lam2), lambda2=lam2)
                out["growth"].append(g)
        z = {x["T_eval"]: x["zeta"] for x in out["rows"] if x["seed"] == seed}
        out["growth"][-1]["zeta_slope"] = math.log(z[1024] / z[512]) / math.log(2)
        print(f"d={d} T_train={T_train} seed {seed}: " + " ".join(
            f"{x['T_eval']}:{x['mu']:.2e}/{x['zeta']:.2e}" for x in out["rows"] if x["seed"] == seed)
            + f" | c2={out['growth'][-1]['c2']:.3e}±{out['growth'][-1]['c2_err']:.1e} slope={out['growth'][-1]['zeta_slope']:.3f}",
            flush=True)
    dst = ROOT / "final_results" / "F3eval"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / f"d{d}_T{T_train}.json").write_text(json.dumps(out, default=float) + "\n")


def merge(csv_dir):
    rows, growth = [], []
    for p in sorted((ROOT / "final_results" / "F3eval").glob("*.json")):
        o = json.loads(p.read_text())
        rows += [dict(r, source=o["source"]) for r in o["rows"]]
        growth += [dict(g, source=o["source"]) for g in o["growth"]]
    for name, rr in (("F3_eval.csv", rows), ("F3_growth.csv", growth)):
        if rr:
            with (csv_dir / name).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rr[0]))
                w.writeheader()
                w.writerows(rr)
            print("wrote", csv_dir / name, len(rr))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int)
    ap.add_argument("--T-train", type=int)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--csv", default=str(ROOT / "final_results" / "csv"))
    a = ap.parse_args()
    if a.merge:
        Path(a.csv).mkdir(parents=True, exist_ok=True)
        merge(Path(a.csv))
    else:
        run_one(a.d, a.T_train)
