#!/usr/bin/env python3
"""F1 follow-up rules of numerics_final_runs.pdf, applied after F1 has finished.

    python final/control_f1.py --csv final_results/csv_control --res final_results

Reads F1_matched_degree.csv (rule of the plan, computed by final_report.py) and the F1 cell timings, writes
    final_results/cells_F1b.txt   if k_m <= 2 at d = 32 or d = 64: beta = sqrt(d)/2, k in {1,2,3,4,5,7}, d in {8,16,32,64}
    final_results/cells_F1c.txt   if a d = 64 cell ran in under 3 h: d = 128, k in {k_m(64), k_m(64)+1}, 5 seeds
and final_results/control_F1.json with the decision and its inputs. No file = rule not triggered.
"""
import argparse
import csv
import json
from pathlib import Path


def decide(csv_dir, res):
    km = {}
    p = Path(csv_dir) / "F1_matched_degree.csv"
    if p.is_file():
        for r in csv.DictReader(p.open()):
            if r["beta_scale"] == "quarter":
                km[int(r["d"])] = int(r["k_m"])
    hours64 = {}
    for c in sorted(Path(res, "F1").glob("quarter_d64_k*/cell.json")):
        C = json.loads(c.read_text())
        if C.get("meta", {}).get("complete"):
            hours64[c.parent.name] = sum(r["seconds"] for r in C["runs"]) / 3600
    out = {"k_m_quarter": km, "hours_d64_cells": hours64}
    trig_b = [d for d in (32, 64) if d in km and km[d] <= 2]
    out["F1b"] = bool(trig_b)
    out["F1b_reason"] = (f"k_m <= 2 at d = {trig_b}" if trig_b else
                         f"k_m(32) = {km.get(32)}, k_m(64) = {km.get(64)}: rule not triggered")
    fast = {k: h for k, h in hours64.items() if h < 3}
    if fast and 64 in km:
        out["F1c"] = True
        out["F1c_k"] = [km[64], km[64] + 1]
        out["F1c_reason"] = f"d = 64 cells under 3 h: {sorted(fast)}; k_m(64) = {km[64]}"
    else:
        out["F1c"] = False
        out["F1c_reason"] = ("no d = 64 cell under 3 h" if not fast else "k_m(64) not available (d = 64 incomplete)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--res", default="final_results")
    a = ap.parse_args()
    res = Path(a.res)
    o = decide(a.csv, res)
    for f in ("cells_F1b.txt", "cells_F1c.txt"):
        (res / f).unlink(missing_ok=True)
    if o["F1b"]:
        lines = ["# F1b: beta = sqrt(d)/2, T = 32, L = 4 (" + o["F1b_reason"] + ")"]
        lines += [f"F1/half_d{d}_k{k} --d {d} --T 32 --k {k} --beta-scale half" + (" --reduce-hours 6" if d == 64 else "")
                  for d in (8, 16, 32, 64) for k in (1, 2, 3, 4, 5, 7)]
        (res / "cells_F1b.txt").write_text("\n".join(lines) + "\n")
    if o["F1c"]:
        lines = ["# F1c: d = 128, beta = sqrt(d)/4, 5 seeds (" + o["F1c_reason"] + ")"]
        lines += [f"F1/quarter_d128_k{k} --d 128 --T 32 --k {k} --beta-scale quarter --n-seeds 5" for k in o["F1c_k"]]
        (res / "cells_F1c.txt").write_text("\n".join(lines) + "\n")
    (res / "control_F1.json").write_text(json.dumps(o, indent=1) + "\n")
    print(json.dumps(o))


if __name__ == "__main__":
    main()
