"""Checkpoint A / H1: is the 4-parameter spline worth its bytes on full data?

Full-scan builds (exact counts, shapes from the full column). Compares, per
column and bucket count B:
  EW(B)              classical equi-width, equal bucket count
  EW(B') f32/u8      classical equi-width at the serialized size of the spline histogram
  Quantile-Full(B)   spline knots at bucket quantiles
  DirectFit-Full(B)  spline knots from per-bucket optimization (representation ceiling)
  ED(B')             equi-depth at the same bytes (external)
Spline methods are evaluated in float32 and uint8.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from common import ExactColumn, pct, qerrors, save_json, synthetic_columns, workload_for
from aegram import EquiDepthHistogram, EquiWidthHistogram
from aegram.budget import max_buckets_for_budget
from training.datagen import columns


def run(args):
    rows = []
    fams = list(columns.FAMILIES)
    t0 = time.time()
    for fam, seed, x in synthetic_columns(fams, range(args.seeds), args.N):
        ex = ExactColumn(x)
        w = workload_for(ex, args.queries, seed + 7)
        truth = ex.count_batch(w["lo"], w["hi"], w["lo_inc"], w["hi_inc"])
        for B in args.buckets:
            rec = {"family": fam, "seed": seed, "B": B}
            ew = EquiWidthHistogram.build(x, B)
            rec["EW_B"] = (ew.nbytes, qerrors(ew, w, truth))
            for shape in ("quantile", "directfit"):
                for dt in ("float32", "uint8"):
                    h = EquiWidthHistogram.build(x, B, shape=shape, param_dtype=dt)
                    rec[f"{shape}_{dt}"] = (h.nbytes, qerrors(h, w, truth))
            for dt in ("float32", "uint8"):
                budget = rec[f"directfit_{dt}"][0]
                Bp, hp = max_buckets_for_budget(lambda b: EquiWidthHistogram.build(x, b), budget)
                rec[f"EW_Bp_{dt}"] = (hp.nbytes, qerrors(hp, w, truth), Bp)
                Bd, hd = max_buckets_for_budget(lambda b: EquiDepthHistogram.build(x, b), budget)
                rec[f"ED_Bp_{dt}"] = (hd.nbytes, qerrors(hd, w, truth), Bd)
            rows.append(rec)
        print(f"{fam:15s} seed={seed} done ({time.time() - t0:.0f}s)", flush=True)
    return rows


def summarize(rows, buckets):
    methods = ["EW_B", "EW_Bp_float32", "ED_Bp_float32", "quantile_float32", "directfit_float32",
               "EW_Bp_uint8", "ED_Bp_uint8", "quantile_uint8", "directfit_uint8"]
    out = {}
    for B in buckets:
        rs = [r for r in rows if r["B"] == B]
        tab = {}
        for m in methods:
            p95 = np.array([pct(r[m][1], 95) for r in rs])
            p99 = np.array([pct(r[m][1], 99) for r in rs])
            p50 = np.array([pct(r[m][1], 50) for r in rs])
            tab[m] = {
                "bytes_median": float(np.median([r[m][0] for r in rs])),
                "colmedian_p50": float(np.median(p50)),
                "colmedian_p95": float(np.median(p95)),
                "colmedian_p99": float(np.median(p99)),
                "colgmean_p95": float(np.exp(np.mean(np.log(p95)))),
            }
        for dt in ("float32", "uint8"):
            a = np.array([pct(r[f"directfit_{dt}"][1], 95) for r in rs])
            b = np.array([pct(r[f"EW_Bp_{dt}"][1], 95) for r in rs])
            tab[f"directfit_vs_EWBp_{dt}_p95_winrate"] = float(np.mean(a < b))
            a2 = np.array([pct(r[f"quantile_{dt}"][1], 95) for r in rs])
            tab[f"quantile_vs_EWBp_{dt}_p95_winrate"] = float(np.mean(a2 < b))
        out[B] = tab
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=200_000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--queries", type=int, default=2000)
    ap.add_argument("--buckets", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    args = ap.parse_args()
    rows = run(args)
    summ = summarize(rows, args.buckets)
    save_json({"args": vars(args), "summary": summ}, "h1_representation.json")
    for B, tab in summ.items():
        print(f"\n=== B = {B} ===")
        print(f"{'method':22s} {'bytes':>7s} {'p50':>7s} {'p95':>7s} {'p99':>8s} {'gm_p95':>7s}")
        for m, s in tab.items():
            if isinstance(s, dict):
                print(f"{m:22s} {s['bytes_median']:7.0f} {s['colmedian_p50']:7.3f} {s['colmedian_p95']:7.3f} "
                      f"{s['colmedian_p99']:8.2f} {s['colgmean_p95']:7.3f}")
        for k, v in tab.items():
            if not isinstance(v, dict):
                print(f"  {k}: {v:.2f}")


if __name__ == "__main__":
    main()
