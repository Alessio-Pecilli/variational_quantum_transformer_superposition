"""Smoke test of the N2-N4 diagnostics on a tiny cell (poly and mono). Asserts the shift-rule validation."""
import os
import sys

os.environ["QSA_DIAG"] = "1"
sys.path.insert(0, os.getcwd())
import run_qsa_bench_2508_campaign as C  # noqa: E402

d, T, k = int(sys.argv[1]) if len(sys.argv) > 1 else 4, 6, 3
idx_tr, idx_te, D, _ = C.generate_ptb_indices(8, 4, d, T, 11)
for name, kern in (("kqsa-poly", "poly"), ("kqsa-mono", "mono")):
    model = C.make_model(name, kern, d, k, 2, "L_B")
    r = C.train_adam_tokens(model, idx_tr, idx_te, D, max_epochs=6, lr=2e-3, seed=42, batch_size=4,
                            min_epochs=6, patience=30, loss_rel_tol=1e-4, eval_every=3, verbose=False)
    n3 = r["n3"]
    print(name, "N2", {kk: round(v, 6) for kk, v in r["n2"].items()})
    for when in ("init", "final"):
        print(name, when, "N3 valid", n3[when]["validation"], "kappa", n3[when]["kappa"],
              "bound_ok", n3[when]["bound_ok_all"])
        assert n3[when]["validation"]["max_rel_err"] < 1e-6, n3[when]["validation"]
    print(name, "N4", r["n4"]["training"])
    assert r["n4"]["training"]["bound1_all_ok"] and r["n4"]["training"]["bound2_all_ok"]
    assert len(r["mu_hist"]) == len(r["loss_hist"]) == 6
print("SMOKE OK")
