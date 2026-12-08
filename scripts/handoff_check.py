"""Handoff check: the installed ``aegram`` package works on its own, without torch.

Run it against an installed package, not the source tree:

    python -I scripts/handoff_check.py                  # check (fails if torch is importable)
    python -I scripts/handoff_check.py --allow-torch    # check inside the dev environment
    python -I scripts/handoff_check.py --generate       # dev only: rewrite the reference fixture

What it checks, for each bundled model (aegram-v1, aegram-v1-routed,
aegram-exp-free-k128), each knot precision (float32 / float16 / uint8) and
four columns (float with NULLs and an atom, int64 Zipf, uint64 keys near
2**64, int64 with a span above 2**53):

1. Loading. ``available_models()``; ``load_encoder`` checks sha256. A tampered
   weights file is rejected. Loading by manifest path works, including the
   routed manifest that shares ``aegram-v1.npz``.
2. The low-level pipeline gives the same result as ``EquiWidthHistogram.build``.
   - Pipeline: ``BucketInputs`` → ``encode_buckets`` → ``quantize`` →
     ``check_valid`` → ``dequantize`` → ``pl_cdf``.
   - Stored codes must be bitwise equal.
3. Serialization. ``to_bytes`` → ``from_bytes`` returns identical bytes and
   identical estimates.
4. Reference fixture (dev environment). These must match:
   - knots (≤ 1e-9);
   - stored codes and serialized bytes (bitwise; a difference at a rounding
     boundary is only a warning);
   - decoder values and estimates.
5. Optional: Numba ``FastEstimator`` matches ``estimate_batch``.
6. torch is never imported (and must not be installed unless --allow-torch).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

FIXTURE = Path(__file__).with_name("handoff_expected.npz")
MODELS = ["aegram-v1", "aegram-v1-routed", "aegram-exp-free-k128"]
DTYPES = ["float32", "float16", "uint8"]
EXTRA_SHAPES = ["none", "quantile"]  # classical EW and the exact quantile spline (no encoder)
T_GRID = np.linspace(0.0, 1.0, 17)
QUANTUM = {"float32": 2.0**-23, "float16": 2.0**-11, "uint8": 1.0 / 255.0}

# column name -> (n_buckets, table_rows); sample_fraction = sample rows / table rows
COLUMNS = {
    "float_mix_nulls": (64, 1_000_000),
    "int64_zipf": (64, 200_000),
    "uint64_keys": (256, 20_000),  # full data (f = 1)
    "int64_wide": (16, 1_000_000),
}


class Report:
    def __init__(self):
        self.fails, self.warns, self.n_ok = [], [], 0

    def ok(self, cond: bool, msg: str):
        if cond:
            self.n_ok += 1
        else:
            self.fails.append(msg)
            print("FAIL:", msg)

    def warn(self, msg: str):
        self.warns.append(msg)
        print("WARN:", msg)


# ---------------------------------------------------------------- data (dev)
def make_columns(seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    cols = {}
    # float: two normals + 3% exact atom at 1.5 + 2% NaN (NULL); 20k sample of 1M rows
    n = 20_000
    x = np.where(rng.random(n) < 0.6, rng.normal(0.0, 1.0, n), rng.normal(4.0, 0.5, n))
    x[rng.random(n) < 0.03] = 1.5
    x[rng.random(n) < 0.02] = np.nan
    cols["float_mix_nulls"] = x
    # int64 Zipf shifted to negative values; 20k sample of 200k rows
    z = np.minimum(rng.zipf(1.3, 20_000), 10**6).astype(np.int64) - 10**12
    cols["int64_zipf"] = z
    # uint64 sorted keys with irregular gaps ending just below 2**64 - 1 (full data)
    gaps = rng.integers(1, 2**40, 20_000, dtype=np.uint64)
    gaps[rng.random(20_000) < 0.01] = np.uint64(2**52)
    keys = np.uint64(2**64 - 1) - np.cumsum(gaps[::-1], dtype=np.uint64)
    cols["uint64_keys"] = keys
    # int64 spanning ~ -2**62 .. 2**62 (span > 2**53), clustered; 5k sample of 1M rows
    c = rng.choice(np.array([-(2**62), -(2**40), 0, 2**61], dtype=np.int64), 5_000)
    w = rng.integers(0, 2**58, 5_000, dtype=np.int64)
    cols["int64_wide"] = c + w
    return cols


def make_queries(col, kind, seed):
    from aegram.eval import make_workload

    v = np.sort(col[~np.isnan(col)]) if kind == "float" else np.sort(col)
    rng = np.random.default_rng(seed)
    q = make_workload(v, kind, 300, rng)
    q["lo_inc"] = rng.random(300) >= 0.3
    q["hi_inc"] = rng.random(300) >= 0.3
    return q


# ------------------------------------------------------------- computations
def low_level(col, enc, B, f):
    """Same steps as EquiWidthHistogram.build, spelled out with the public API."""
    from aegram import BucketInputs
    from aegram.domain import FloatDomain, IntDomain, column_kind
    from aegram.features import effective_n

    kind = column_kind(col)
    v = np.sort(col[~np.isnan(col)]) if kind == "float" else np.sort(col)
    dom = FloatDomain(v[0], v[-1], B) if kind == "float" else IntDomain(int(v[0]), int(v[-1]), B, kind)
    pos, starts, ends = dom.bucket_ranges(v)
    buckets = np.flatnonzero(ends > starts)
    n = (ends - starts)[buckets].astype(np.float64)
    inp = BucketInputs(dom, v, pos, starts, ends, buckets, effective_n(n, f))
    return enc.encode_buckets(inp)


def run_all(models, rep: Report | None):
    """Compute every checked quantity. Returns a flat dict of arrays."""
    import aegram
    from aegram import EquiWidthHistogram, check_valid, dequantize, pl_cdf, quantize
    from aegram.domain import column_kind
    from aegram.eval import ExactColumn, q_error

    out = {}
    cols = _COLS
    have_numba = importlib.util.find_spec("numba") is not None
    for cname, (B, N) in COLUMNS.items():
        col = cols[f"col/{cname}"]
        kind = column_kind(col)
        q = {k: cols[f"q/{cname}/{k}"] for k in ("lo", "hi", "lo_inc", "hi_inc")}
        sample_rows = len(col)
        f = sample_rows / N
        configs = [(m, dt) for m in models for dt in DTYPES] + [(s, "float32") for s in EXTRA_SHAPES]
        for name, dt in configs:
            key = f"{cname}/{name}/{dt}"
            if name in EXTRA_SHAPES:
                h = EquiWidthHistogram.build(col, B, table_rows=N, shape=name, param_dtype=dt)
            else:
                enc = models[name]
                knots = low_level(col, enc, B, f)
                stored = quantize(knots, dt)
                check_valid(stored, dt)
                deq = dequantize(stored, dt)
                F = pl_cdf(T_GRID[None, :], deq[:, None, :])
                out[f"knots/{key}"] = knots
                out[f"stored/{key}"] = stored
                out[f"F/{key}"] = F
                h = EquiWidthHistogram.build(col, B, table_rows=N, encoder=enc, param_dtype=dt)
                if rep is not None:
                    rep.ok(h._stored.dtype == stored.dtype and np.array_equal(h._stored, stored),
                           f"{key}: build() codes != low-level pipeline codes")
                    rep.ok(bool(np.all(F[:, 0] == 0.0) and np.all(F[:, -1] == 1.0)), f"{key}: F(0)=0 / F(1)=1 not exact")
                    rep.ok(bool(np.all(np.diff(F, axis=1) >= 0)), f"{key}: decoded CDF not monotone")
            est = h.estimate_batch(q["lo"], q["hi"], q["lo_inc"], q["hi_inc"])
            blob = h.to_bytes()
            h2 = EquiWidthHistogram.from_bytes(blob)
            est2 = h2.estimate_batch(q["lo"], q["hi"], q["lo_inc"], q["hi_inc"])
            out[f"est/{key}"] = est
            out[f"bytes/{key}"] = np.frombuffer(blob, dtype=np.uint8)
            if rep is not None:
                rep.ok(h2.to_bytes() == blob, f"{key}: from_bytes(to_bytes()) not byte-identical")
                rep.ok(np.array_equal(est, est2), f"{key}: reloaded histogram gives different estimates")
                rep.ok(len(blob) == h.nbytes, f"{key}: nbytes != len(to_bytes())")
                full = h.estimate(None, None)
                rep.ok(abs(full - h.n_nonnull) <= 1e-6 * max(h.n_nonnull, 1), f"{key}: full-range estimate != non-null rows")
                if have_numba and h.layout == "buckets":
                    from aegram.kernels import FastEstimator

                    fe = FastEstimator(h).estimate_batch(q["lo"], q["hi"], q["lo_inc"], q["hi_inc"])
                    rep.ok(np.allclose(fe, est, rtol=1e-9, atol=1e-6), f"{key}: FastEstimator != estimate_batch")
        # q-error sanity on the sample treated as the full table (10% sub-sample build)
        if "aegram-v1" in models:
            truth = ExactColumn(col).count_batch(q["lo"], q["hi"], q["lo_inc"], q["hi_inc"])
            sub = col[np.random.default_rng(1).random(len(col)) < 0.1]
            for name in ("none", "aegram-v1"):
                kw = {"shape": "none"} if name == "none" else {"encoder": models[name]}
                hs = EquiWidthHistogram.build(sub, B, table_rows=len(col), **kw)
                qe = q_error(hs.estimate_batch(q["lo"], q["hi"], q["lo_inc"], q["hi_inc"]), truth)
                out[f"qerr_p95/{cname}/{name}"] = np.array([np.percentile(qe, 95)])
    out["meta/version"] = np.array([aegram.__version__])
    return out


# --------------------------------------------------------------------- main
_COLS: dict = {}


def check_loading(rep: Report):
    import aegram

    rep.ok(aegram.__version__ == "1.0.0", f"version {aegram.__version__} != 1.0.0")
    names = aegram.available_models()
    rep.ok(names == sorted(MODELS), f"available_models() = {names}")
    rep.ok(aegram.DEFAULT_MODEL == "aegram-v1", "default model is not aegram-v1")
    models = {m: aegram.load_encoder(m) for m in MODELS}
    rep.ok(type(models["aegram-v1"]).__name__ == "ResidualEncoder", "aegram-v1 is not a ResidualEncoder")
    rep.ok(type(models["aegram-v1-routed"]).__name__ == "RoutedEncoder", "aegram-v1-routed is not a RoutedEncoder")
    rep.ok(type(models["aegram-exp-free-k128"]).__name__ == "Encoder", "aegram-exp-free-k128 is not a free Encoder")
    r = models["aegram-v1-routed"].routing
    rep.ok((r["tau_j"], r["m_min"], r["u_min"], r["n_min"]) == (0.5, 2, None, None), f"routing {r}")
    m1, mr = aegram.model_manifest("aegram-v1"), aegram.model_manifest("aegram-v1-routed")
    rep.ok(mr["weights_file"] == "aegram-v1.npz" and mr["weights_sha256"] == m1["weights_sha256"],
           "routed manifest does not share aegram-v1 weights")
    for m in MODELS:
        man = aegram.model_manifest(m)
        rep.ok("in-distribution" in json.dumps(man.get("scope", "")), f"{m}: manifest lacks the scope statement")
    # load by path, and reject tampered weights
    wdir = Path(aegram.__file__).parent / "weights"
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for fn in ["aegram-v1.npz", "aegram-v1.json", "aegram-v1-routed.json"]:
            shutil.copy(wdir / fn, td / fn)
        e = aegram.load_encoder(td / "aegram-v1-routed.json")
        rep.ok(type(e).__name__ == "RoutedEncoder", "loading routed manifest by path failed")
        raw = bytearray((td / "aegram-v1.npz").read_bytes())
        raw[len(raw) // 2] ^= 0x01
        (td / "aegram-v1.npz").write_bytes(bytes(raw))
        try:
            aegram.load_encoder(td / "aegram-v1.json")
            rep.ok(False, "tampered weights were accepted")
        except ValueError:
            rep.ok(True, "")
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true", help="dev only: write the reference fixture")
    ap.add_argument("--allow-torch", action="store_true", help="do not fail if torch is installed")
    args = ap.parse_args()

    import aegram

    print(f"aegram {aegram.__version__} from {Path(aegram.__file__).parent}")
    print(f"numpy {np.__version__}, python {sys.version.split()[0]}, numba: "
          f"{'yes' if importlib.util.find_spec('numba') else 'no'}")
    rep = Report()
    torch_installed = importlib.util.find_spec("torch") is not None
    if not (args.allow_torch or args.generate):
        rep.ok(not torch_installed, "torch is installed in this environment (use --allow-torch in dev)")

    if args.generate:
        cols = make_columns()
        data = {}
        for cname, x in cols.items():
            data[f"col/{cname}"] = x
            kind = "float" if x.dtype.kind == "f" else x.dtype.name
            for k, val in make_queries(x, kind, seed=100 + list(cols).index(cname)).items():
                if k != "qtype":
                    data[f"q/{cname}/{k}"] = val
        _COLS.update(data)
        models = {m: aegram.load_encoder(m) for m in MODELS}
        out = run_all(models, None)
        np.savez_compressed(FIXTURE, **data, **{f"exp/{k}": v for k, v in out.items()})
        print(f"wrote {FIXTURE} ({FIXTURE.stat().st_size} bytes, {len(out)} reference arrays)")
        rep.ok("torch" not in sys.modules, "torch was imported")
        return 0

    with np.load(FIXTURE, allow_pickle=False) as z:
        fx = {k: z[k] for k in z.files}
    _COLS.update({k: v for k, v in fx.items() if k.startswith(("col/", "q/"))})
    models = check_loading(rep)
    out = run_all(models, rep)

    exp = {k[4:]: v for k, v in fx.items() if k.startswith("exp/")}
    rep.ok(set(exp) == set(out), f"fixture keys differ: {sorted(set(exp) ^ set(out))[:5]}")
    bitwise, code_flips, knot_dev = True, {}, 0.0
    for k in sorted(k for k in set(exp) & set(out) if k.startswith("stored/")):
        a, b = out[k], exp[k]
        dt = k.split("/")[-1]
        if a.dtype == b.dtype and np.array_equal(a, b):
            continue
        bitwise = False
        from aegram import dequantize

        same_shape = a.shape == b.shape and a.dtype == b.dtype
        diff = np.abs(dequantize(a, dt) - dequantize(b, dt)) if same_shape else np.array([np.inf])
        n_flip = int(np.sum(diff > 0))
        code_flips[k.split("/", 1)[1]] = n_flip
        rep.ok(same_shape and float(diff.max()) <= QUANTUM[dt] * 1.0001 and n_flip <= max(2, a.size // 500),
               f"{k}: stored codes differ beyond one rounding step ({n_flip} values)")
    for k in sorted(set(exp) & set(out)):
        a, b = out[k], exp[k]
        kind, cfg = k.split("/", 1)
        if kind == "stored":
            continue
        same = a.dtype == b.dtype and np.array_equal(a, b)
        if kind == "knots":  # float64 encoder output: may differ by ~1 ulp across numpy/BLAS builds
            knot_dev = max(knot_dev, float(np.max(np.abs(a - b))) if a.shape == b.shape and a.size else np.inf)
        else:
            bitwise &= same
        if same:
            rep.ok(True, "")
        elif kind == "meta":
            rep.ok(False, f"{k}: {a} != {b}")
        elif kind == "knots":
            d = float(np.max(np.abs(a - b))) if a.shape == b.shape and a.size else np.inf
            rep.ok(d <= 1e-9, f"{k}: knots differ by {d:.3g}")
        elif kind == "qerr_p95":
            rep.warn(f"{k}: {a[0]:.6g} vs reference {b[0]:.6g}")
        elif cfg in code_flips:
            pass  # a code flipped at a rounding boundary: F / estimates / bytes may move by one step
        elif kind == "bytes":
            rep.ok(False, f"{k}: serialized bytes differ from reference")
        else:  # F, est
            rel = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1.0))) if a.shape == b.shape else np.inf
            rep.ok(rel <= 1e-9, f"{k}: differs from reference (max rel {rel:.3g})")
    if code_flips:
        rep.warn(f"stored codes differ at a rounding boundary in {len(code_flips)} configs "
                 f"(different numpy/BLAS): {code_flips}")
    rep.ok("torch" not in sys.modules, "torch was imported")

    print("\nq-error p95 on the bundled columns (10% sample, 300 queries) — classical EW vs aegram-v1:")
    for cname in COLUMNS:
        a, b = out[f"qerr_p95/{cname}/none"][0], out[f"qerr_p95/{cname}/aegram-v1"][0]
        print(f"  {cname:16s}  ew {a:8.3f}   aegram-v1 {b:8.3f}")
    print(f"\nchecks passed: {rep.n_ok}, failed: {len(rep.fails)}, warnings: {len(rep.warns)}; "
          f"stored codes / bytes / decoder / estimates bitwise identical to reference: {bitwise}; "
          f"max float64 knot deviation: {knot_dev:.2g}; torch installed: {torch_installed}, imported: {'torch' in sys.modules}")
    print("HANDOFF CHECK:", "PASS" if not rep.fails else "FAIL")
    return 0 if not rep.fails else 1


if __name__ == "__main__":
    sys.exit(main())
