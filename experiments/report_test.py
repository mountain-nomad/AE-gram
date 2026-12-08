"""Report the separate test-set comparison (results/test_v1/*.pkl).

    python experiments/report_test.py [--methods ...] [--ref quantile] [--out results/test_v1_report.txt]
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

import common  # noqa: F401
from compare_test import OUT, load_testset
from report import GROUP_OF, gm, paired, table

ROOT = Path(__file__).resolve().parents[1]


def load_all(methods=None):
    res = {}
    for p in sorted(OUT.glob("*.pkl")):
        d = pickle.loads(p.read_bytes())
        res[d["name"]] = d["rows"]
    if methods:
        res = {m: res[m] for m in methods if m in res}
    return res


def short(name):
    base, _, suf = name.partition("@")
    base = base.split("=")[0]
    return base + (("@" + suf) if suf else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--ref", nargs="*", default=["quantile"])
    ap.add_argument("--out", default=str(ROOT / "results" / "test_v1_report.txt"))
    a = ap.parse_args()
    cols = load_testset()
    res = load_all(a.methods)
    names = list(res)
    first = res[names[0]]
    meta = []
    for r in first:
        fam = cols[r["ci"]]["family"]
        meta.append({"family": fam, "group": GROUP_OF[fam], "f": r["f"], "B": r["B"],
                     "group_f": f"{GROUP_OF[fam][:3]}{r['f']:g}"})
    for m in names:
        assert [(r["ci"], r["f"], r["B"]) for r in res[m]] == [(r["ci"], r["f"], r["B"]) for r in first], m
    stats = {short(m): {k: np.array([r[k] for r in res[m]]) for k in ("p50", "p95", "p99", "mlq", "nbytes",
                                                                         "build_s", "B_eff")}
             for m in names}
    show = list(stats)
    lines = [f"test set: {len(cols)} columns, {len(first)} histograms; methods: {len(show)}", ""]
    for key in ("p95", "p99", "p50"):
        lines += [table(stats, meta, key, None, show), ""]
    for by in ("group", "f", "B", "family"):
        lines += [table(stats, meta, "p95", by, show), ""]
    lines += [table(stats, meta, "p95", "group_f", show), ""]
    lines += [table(stats, meta, "p99", "group", show), ""]
    lines.append("serialized bytes (mean) / build ms (median, contended machine; see build_time.json for clean timings)")
    for m in show:
        lines.append(f"  {m:<28} bytes={stats[m]['nbytes'].mean():9.0f}  build_ms={1e3 * np.median(stats[m]['build_s']):8.2f}"
                     f"  B_eff(mean)={stats[m]['B_eff'].mean():7.1f}")
    lines.append("")
    groups = {"all": None, **{g: np.array([x["group"] == g for x in meta]) for g in ("smooth", "atomic", "intlike")}}
    for ref in a.ref:
        ref = short(ref)
        if ref not in stats:
            continue
        lines.append(f"paired vs {ref} (gm ratio of per-histogram p95, bootstrap 95% CI, Wilcoxon p, win/tie/loss)")
        for m in show:
            if m == ref:
                continue
            row = f"  {m:<28}"
            for g, mask in groups.items():
                r = paired(stats, m, ref, "p95", mask=mask)
                row += f" {g}: {r['ratio']:.3f} [{r['ci'][0]:.3f},{r['ci'][1]:.3f}] p={r['p']:.1e} {r['win']}/{r['tie']}/{r['loss']} |"
            lines.append(row)
            rc = paired(stats, m, ref, "p95", clusters=[r["ci"] for r in first])
            lines.append(f"  {'':<28} column-level (28 columns): {rc['ratio']:.3f} [{rc['ci'][0]:.3f},{rc['ci'][1]:.3f}] "
                         f"p={rc['p']:.1e} {rc['win']}/{rc['tie']}/{rc['loss']}")
        lines.append("")
    text = "\n".join(lines)
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
