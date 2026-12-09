# AE-gram formats and conventions (format version 1)

This document specifies everything needed to use the frozen encoder and the
serialized histograms, or to reimplement them in another language.

## 1. Bucket shape and decoder

A non-empty bucket stores four knots `p = [x1, y1, x2, y2]`. With fixed end
points `(0,0)` and `(1,1)` they define a continuous, monotone, 3-segment
piecewise-linear CDF `F` on the normalized bucket domain `[0, 1]`.

Invariants (checked on load; violations raise, nothing is repaired):

| precision | x ordering | minimum x-gap guaranteed | y |
|---|---|---|---|
| in-memory float64 | `0 < x1 < x2 < 1` | `1/255 - 2^-40` | `0 <= y1 <= y2 <= 1` |
| float32 | strict | `1/255 - 2^-23` | same |
| float16 | strict | `1/255 - 2^-11` (~0.0034) | same |
| uint8 (codes `q`, value `q/255`) | `1 <= qx1 < qx2 <= 254` | 1 code (exact, on integers) | `qy1 <= qy2` |

The x-gaps are the three segment widths `x1`, `x2 - x1`, `1 - x2`. Because
they are strictly positive, the decoder never divides by zero (no epsilon).

**Query-time decoder** (`aegram.spline.pl_cdf`, `aegram.kernels._pl`):

```
F(t) = 0                                   if t <= 0
       1                                   if t >= 1
       clamp(y1 * (t / x1), 0, y1)          if t < x1
       clamp(y1 + (y2-y1)*((t-x1)/(x2-x1)), y1, y2)   if t < x2
       clamp(y2 + (1-y2)*((t-x2)/(1-x2)), y2, 1)      otherwise
```

`F(0) = 0` and `F(1) = 1` hold exactly; clamping each segment to its own
`[y_{j-1}, y_j]` keeps `F` monotone in floating point. The training form
`sum_j dy_j * clamp((t - X_{j-1}) / dx_j, 0, 1)` is mathematically identical
(tests check agreement within 1e-12) but is not used at query time, because
`y1 + (y2-y1) + (1-y2)` can round below 1.

## 2. Quantization

* **uint8**: `q = floor(255*x + 0.5)` (round-half-up; NumPy `rint` rounds half
  to even and would break `q(x + 1/255) = q(x) + 1`), then the deterministic
  clamp `qx1 in [1, 253]`, `qx2 in [qx1+1, 254]` (fires only in floating-point
  edge cases; moves a code by at most 1). y codes: same rounding, `qy2 = max(qy2, qy1)`.
* **float16 / float32**: round-to-nearest cast, then a strictness guard
  (`nextafter`) that in practice never fires because the gap is far larger
  than one ulp.

## 3. Encoders

Every encoder maps the per-bucket inputs of one build to four valid knots per
non-empty bucket (`encode_buckets(inputs)`); the stored histogram and the
decoder are the same for all of them. The manifest field `encoder_type`
selects the class (`"free"` when absent).

### 3.1 Per-bucket inputs (`aegram.inputs.BucketInputs`, closed form)

Computed lazily during the build (their time is part of the build time) and
by the same code in the training corpus.

* **ECDF**: right-continuous sample ECDF on the normalized bucket domain at any
  grid; integer columns spread each value `v` uniformly over `[v, v+1)`.
* **Exact quantile knots** `q = make_valid([q(1/3), 1/3, q(2/3), 2/3])`. With
  `c = j n / 3` (`j = 1, 2`), element `i = ceil(c) - 1` (0-based, in sorted
  order) is the one whose ECDF step contains level `c / n`:
  * float columns: type-1 sample quantile, `q = t_i`;
  * integer columns: exact inverse of the unit-spread ECDF,
    `q = (rel_i + (c - L) / m) / w` with `L` = bucket values below `v_i`, `m` =
    multiplicity of `v_i`, `rel_i` = exact integer offset of `v_i` from the
    bucket start, `w` = bucket width.
* **Atom statistics**: `J` = largest share of the bucket sample held by one
  exact value; `J n` its multiplicity; `u` = normalized width of one value's
  unit (`1/w` for integer columns, 0 for float columns).
* `n` (sample rows in the bucket) and `n_eff` (section 3.2).

**Projection `make_valid`** (used for quantile knots, the residual head and the
direct fit): if `x2 - x1 < d` (`d = 1/255`), both x knots move apart
symmetrically around their midpoint to `mid -/+ d/2` (the Euclidean projection
onto `x2 - x1 >= d`; when both quantiles fall on one atom the steep segment is
centered on it); then `x1 = clip(x1, d, 1-2d)`, `x2 = clip(x2, x1+d, 1-d)`,
`y` clipped to `[0, 1]` and ordered. Valid knots are returned bit for bit
(the symmetric step only fires for gaps below `d (1 - 1e-9)`).

### 3.2 Free encoder (`encoder_type = "free"`)

Input features (`aegram.features.encoder_features`):

* `K` midpoints `g_k = (k + 0.5) / K` (`K` from the manifest); ECDF at `g_k`,
  fed as `F_hat(g_k) - g_k`.
* `log(n_eff) / log(1e6)` and `1 / sqrt(n_eff)`, where
  `n_eff = n / (1 - f)` (`n` = sample rows in the bucket, `f` = sample rows /
  table rows), `n_eff = 1e6` for a full-data build (`f >= 1`), clipped to `[1, 1e6]`.

Network: MLP `K+2 -> hidden... -> 6`, activation GELU (tanh approximation:
`0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`), `h = act(x W_i + b_i)`
with `W_i` of shape `[in, out]`. Head with `d = 1/255`:

```
dx = d + (1 - 3d) * softmax(o[0:3]);  dy = softmax(o[3:6])
x1 = dx0;  x2 = dx0 + dx1;  y1 = clamp(dy0, 0, 1);  y2 = clamp(dy0 + dy1, y1, 1)
```

Zero weights in the last layer give uniform knots `(1/3,1/3), (2/3,2/3)`,
i.e. the classical equi-width histogram.

### 3.3 Quantile-residual encoder (`encoder_type = "quantile_residual"`)

Features (`aegram.features.residual_features`): the free-encoder features,
then `x1 - 1/3`, `x2 - 2/3` of the quantile knots `q`, `log(dx_j)/log(d)` for
the three x-gaps of `q`, and (if `features.atoms` is set) `J`,
`log1p(255 u)/log(256)`, `min(log(J n)/log(1e6), 1)`.
Network as above with 4 outputs; head

```
knots = make_valid(q + tanh(o[0:4]))
```

A zero last layer returns `q` exactly (bit for bit), i.e. the exact quantile
spline.

### 3.4 Routed encoder (`encoder_type = "routed"`)

`routing = {tau_j, m_min, u_min, n_min}` (each may be null = off) and an
`inner` manifest (free or quantile-residual; weights in the same `.npz`). A
bucket takes the quantile knots `q` if
`(J >= tau_j and J n >= m_min) or u >= u_min or n_eff >= n_min`, otherwise
the inner encoder's knots.

### 3.5 Weights

`<name>.npz` with float64 arrays `W0, b0, W1, b1, ...`; manifest
`<name>.json` with `weights_sha256` (verified on load), `encoder_type`,
`architecture`, `min_knot_gap`, `features` (must match the package),
training configuration and its hash, git commit and validation metrics.

## 4. Equi-width histogram serialization (`EquiWidthHistogram.to_bytes`)

Little endian. Header (53 bytes, `struct "<4sBBBBBI8s8sddd"`):

| field | type | meaning |
|---|---|---|
| magic | 4s | `b"AEGW"` |
| version | u8 | 1 |
| kind | u8 | 1 float, 2 int64, 3 uint64 |
| layout | u8 | 0 buckets, 1 constant (point mass), 2 empty |
| param_dtype | u8 | 0 none, 1 float32, 2 float16, 3 uint8 |
| shape | u8 | 0 none, 1 aegram, 2 quantile, 3 shrink, 4 directfit |
| B | u32 | number of buckets (0 for constant/empty) |
| lo | 8 bytes | domain minimum, raw in the column's native type (constant: the value) |
| hi | 8 bytes | domain maximum, raw native |
| table_rows | f64 | N, all rows incl. NULLs |
| null_rows | f64 | estimated NULL rows |
| nonnull_rows | f64 | estimated non-null rows |

Then `B` float32 counts, then (if `shape != none`) the knots of buckets with
`count > 0`, in bucket order, 4 values each in `param_dtype`. Empty buckets
store no knots. On load a `slot[B]` index (packed row, or a sentinel pointing
to a uniform row) is rebuilt in O(B), giving O(1) parameter access per query.
`nbytes` is the serialized size; `memory_nbytes` adds prefix sums, decoded
knots, the slot index and integer edges.

Equi-depth (`b"AEGD"`, 51-byte header without the shape/dtype bytes) stores
`B` native 8-byte bucket starts and `B` float32 counts.

## 5. Domain and query semantics

* **NULLs**: never match a range predicate. All estimates (including the
  full-domain and the constant-column estimate) count non-null rows only.
  NaN in float input is NULL; `null_count=` adds NULLs not present in the input.
* **Float columns**: `w = (hi - lo) / B`, `pos = clip((v - lo)/w, 0, B)`,
  bucket `min(floor(pos), B-1)`, `t = pos - bucket`. Continuous semantics:
  inclusive and exclusive bounds give the same estimate.
* **Integer columns** (int64/uint64; bool and datetime64 map to int64): the
  domain is `[lo, hi+1)`, value `v` owns `[v, v+1)`. `span = hi - lo + 1`
  (up to 2^64, Python integer). Bucket starts (offsets from `lo`) are
  `o_i = floor(i * span / B)` computed exactly; `B = min(B, span)`. Offsets
  `v - lo` are computed in uint64 wrap-around arithmetic, never via float;
  only an offset inside one bucket becomes float64. Bounds are exact:
  `x >= a` uses the mass below `a`, `x > a` the mass up to and including `a`.
  Non-integer bounds are rounded inward (`x >= 3.5` is `x >= 4`).
* **Constant column**: one distinct non-null value; estimate is the non-null
  row count if the value satisfies both bounds, else 0.

## 6. Error metrics

Evaluation q-error: `q = max(e,t)/min(e,t)` with `e = max(est,1)`, `t = max(true,1)` rows.

Training surrogate (not the metric): `s = log((rows*m_hat + 1)/(rows*m* + 1))`
on one bucket's partial range. Since `max(x,1) <= x+1 <= 2 max(x,1)`,
`| |s| - log q | <= log 2` for the same counts. Model selection and early
stopping use the evaluation q-error.

Training ranges (`training/losses.py`): ranges on the target grid
(left-anchored, right-anchored, two-sided) and, when `anchor_mu > 0`,
data-anchored ranges: 16 population values per bucket drawn uniformly over
rows, each with its exclusive and inclusive true shares (`< v`, `<= v`), used
for inclusive one-sided ranges, all pairs `[v_i, v_j]` and an L1 term. Grid
points almost never coincide with atoms, so a grid-only loss cannot see where
a steep segment sits relative to an atom, while queries whose bounds are data
values evaluate exactly there.
