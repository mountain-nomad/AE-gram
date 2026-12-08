"""NumPy-only inference for the frozen AE-gram shape encoders.

Weights ship as ``<name>.npz`` plus a JSON manifest ``<name>.json``. The
manifest records the encoder type, feature specification, architecture,
minimum knot gap and the sha256 of the ``.npz`` file, which is verified on
load. No torch needed. Every encoder maps a :class:`aegram.inputs.BucketInputs`
to four valid knots per bucket via ``encode_buckets``; nothing changes in the
stored histogram or the decoder.

Encoder types (``manifest["encoder_type"]``):

* ``"free"`` (:class:`Encoder`) - MLP ``K + 2 -> hidden... -> 6`` with
  tanh-approximated GELU, then the gap head::

      dx = MIN_KNOT_GAP + (1 - 3 * MIN_KNOT_GAP) * softmax(out[:, 0:3])
      dy = softmax(out[:, 3:6])
      x1, x2 = dx0, dx0 + dx1 ;  y1, y2 = dy0, dy0 + dy1

  A zero final layer gives uniform knots (classical equi-width).
* ``"quantile_residual"`` (:class:`ResidualEncoder`) - MLP on the residual
  features (:func:`aegram.features.residual_features`) with 4 outputs::

      knots = make_valid(q + tanh(out))

  where ``q`` are the exact sample quantile knots. ``make_valid`` is the
  identity on valid knots, so a zero final layer reproduces the quantile
  spline bit for bit.
* ``"routed"`` (:class:`RoutedEncoder`) - a fixed rule sends a bucket to the
  quantile knots (e.g. when it holds an atom) and every other bucket to an
  inner encoder.
"""

from __future__ import annotations

import hashlib
import json
from importlib import resources
from pathlib import Path

import numpy as np

from . import features as feat
from .spline import MIN_KNOT_GAP, check_valid, make_valid, params_from_gaps

DEFAULT_MODEL = "aegram-v1"
_SQRT_2_OVER_PI = float(np.sqrt(2.0 / np.pi))


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * x**3)))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def head_to_params(out: np.ndarray, min_gap: float = MIN_KNOT_GAP) -> np.ndarray:
    """Map raw head outputs ``[m, 6]`` to valid knots ``[m, 4]`` (float64)."""
    out = np.asarray(out, dtype=np.float64)
    dx = min_gap + (1.0 - 3.0 * min_gap) * _softmax(out[:, 0:3])
    dy = _softmax(out[:, 3:6])
    return params_from_gaps(dx, dy)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _MLP:
    def __init__(self, weights: dict, manifest: dict, n_in: int, n_out: int):
        self.manifest = manifest
        arch = manifest["architecture"]
        n_layers = len(arch["hidden"]) + 1
        self.W = [np.asarray(weights[f"W{i}"], dtype=np.float64) for i in range(n_layers)]
        self.b = [np.asarray(weights[f"b{i}"], dtype=np.float64) for i in range(n_layers)]
        self.min_gap = float(manifest.get("min_knot_gap", MIN_KNOT_GAP))
        if abs(self.min_gap - MIN_KNOT_GAP) > 1e-15:
            raise ValueError("manifest min_knot_gap differs from this package's MIN_KNOT_GAP")
        if self.W[0].shape[0] != n_in or self.W[-1].shape[1] != n_out:
            raise ValueError("weight shapes do not match the feature/head specification")
        self.name = manifest.get("name", "unknown")

    def _forward(self, X: np.ndarray) -> np.ndarray:
        h = np.asarray(X, dtype=np.float64)
        for i in range(len(self.W) - 1):
            h = gelu_tanh(h @ self.W[i] + self.b[i])
        return h @ self.W[-1] + self.b[-1]

    @property
    def n_parameters(self) -> int:
        return int(sum(w.size + b.size for w, b in zip(self.W, self.b)))


class Encoder(_MLP):
    """Free shape encoder (gap head). ``encode(X)`` maps features to knots."""

    encoder_type = "free"

    def __init__(self, weights: dict, manifest: dict):
        spec = manifest["features"]
        self.K = int(spec["K"])
        if spec != feat.feature_spec(self.K):
            raise ValueError("manifest feature spec does not match this package version")
        super().__init__(weights, manifest, feat.n_features(self.K), 6)
        self.grid = feat.midpoint_grid(self.K)

    def encode(self, X: np.ndarray) -> np.ndarray:
        p = head_to_params(self._forward(X), self.min_gap)
        check_valid(p, "float64")
        return p

    def encode_ecdf(self, ecdf_grid: np.ndarray, n_eff: np.ndarray) -> np.ndarray:
        return self.encode(feat.encoder_features(ecdf_grid, n_eff))

    def encode_buckets(self, inputs) -> np.ndarray:
        return self.encode_ecdf(inputs.ecdf(self.grid), inputs.n_eff)


def residual_head(base: np.ndarray, out: np.ndarray) -> np.ndarray:
    """``make_valid(base + tanh(out))``; exactly ``base`` when ``out == 0``."""
    p = make_valid(np.asarray(base, dtype=np.float64) + np.tanh(np.asarray(out, dtype=np.float64)))
    check_valid(p, "float64")
    return p


class ResidualEncoder(_MLP):
    """Quantile-residual encoder: constrained corrections of the exact quantile knots."""

    encoder_type = "quantile_residual"

    def __init__(self, weights: dict, manifest: dict):
        spec = manifest["features"]
        self.K = int(spec["K"])
        self.atoms = spec.get("atoms") is not None
        if spec != feat.residual_feature_spec(self.K, self.atoms):
            raise ValueError("manifest feature spec does not match this package version")
        super().__init__(weights, manifest, feat.n_residual_features(self.K, self.atoms), 4)
        self.grid = feat.midpoint_grid(self.K)

    def features(self, inputs) -> np.ndarray:
        J, u = inputs.atom_stats() if self.atoms else (None, None)
        return feat.residual_features(inputs.ecdf(self.grid), inputs.n_eff, inputs.quantile_knots(), J, u, inputs.n)

    def encode_features(self, X: np.ndarray, base: np.ndarray) -> np.ndarray:
        return residual_head(base, self._forward(X))

    def encode_buckets(self, inputs) -> np.ndarray:
        return self.encode_features(self.features(inputs), inputs.quantile_knots())


class RoutedEncoder:
    """Rule-based routing: quantile knots for buckets matching the rule, else ``inner``.

    A bucket is routed to the exact quantile knots when any enabled condition
    holds:

    * atom: ``J >= tau_j`` and ``J * n >= m_min`` (one exact value holds at
      least that share of the bucket sample and really repeats; without the
      multiplicity condition every tiny bucket would look atomic);
    * ``u >= u_min`` (integer units at least that wide: few distinct values
      fit in the bucket);
    * ``n_eff >= n_min`` (large samples, where sample quantiles are reliable).

    A condition set to ``None`` is disabled.
    """

    encoder_type = "routed"

    def __init__(self, inner, tau_j=None, u_min=None, n_min=None, m_min=2, name="routed"):
        self.inner = inner
        self.tau_j, self.u_min, self.n_min, self.m_min = tau_j, u_min, n_min, m_min
        self.name = name

    @property
    def routing(self) -> dict:
        return {"tau_j": self.tau_j, "m_min": self.m_min, "u_min": self.u_min, "n_min": self.n_min,
                "rule": "quantile knots if (J >= tau_j and J*n >= m_min) or u >= u_min or n_eff >= n_min "
                        "(None = off)"}

    def route_mask(self, inputs) -> np.ndarray:
        m = np.zeros(len(inputs), dtype=bool)
        if self.tau_j is not None or self.u_min is not None:
            J, u = inputs.atom_stats()
            if self.tau_j is not None:
                m |= (J >= self.tau_j) & (J * inputs.n >= self.m_min - 1e-9)
            if self.u_min is not None:
                m |= u >= self.u_min
        if self.n_min is not None:
            m |= inputs.n_eff >= self.n_min
        return m

    def encode_buckets(self, inputs) -> np.ndarray:
        m = self.route_mask(inputs)
        out = np.array(inputs.quantile_knots(), dtype=np.float64, copy=True) if m.any() else np.empty((len(inputs), 4))
        if not m.all():
            out[~m] = self.inner.encode_buckets(inputs.subset(~m))
        check_valid(out, "float64")
        return out

    @property
    def n_parameters(self) -> int:
        return self.inner.n_parameters


def encoder_from_manifest(weights: dict, manifest: dict):
    et = manifest.get("encoder_type", "free")
    if et == "free":
        return Encoder(weights, manifest)
    if et == "quantile_residual":
        return ResidualEncoder(weights, manifest)
    if et == "routed":
        inner = encoder_from_manifest(weights, manifest["inner"])
        r = manifest["routing"]
        return RoutedEncoder(inner, r.get("tau_j"), r.get("u_min"), r.get("n_min"), r.get("m_min", 2),
                             manifest.get("name", "routed"))
    raise ValueError(f"unknown encoder_type {et!r}")


def uniform_encoder(k: int = feat.K) -> Encoder:
    """The untrained (zero-initialized) encoder: always returns uniform knots."""
    hidden = [8]
    weights = {
        "W0": np.zeros((feat.n_features(k), 8)), "b0": np.zeros(8),
        "W1": np.zeros((8, 6)), "b1": np.zeros(6),
    }
    manifest = {
        "name": "uniform", "architecture": {"hidden": hidden, "activation": "gelu_tanh"},
        "min_knot_gap": MIN_KNOT_GAP, "features": feat.feature_spec(k),
    }
    return Encoder(weights, manifest)


def zero_residual_encoder(k: int = feat.K, atoms: bool = True) -> ResidualEncoder:
    """Zero-initialized quantile-residual encoder: reproduces the exact quantile spline."""
    weights = {
        "W0": np.zeros((feat.n_residual_features(k, atoms), 8)), "b0": np.zeros(8),
        "W1": np.zeros((8, 4)), "b1": np.zeros(4),
    }
    manifest = {
        "name": "zero_residual", "encoder_type": "quantile_residual",
        "architecture": {"hidden": [8], "activation": "gelu_tanh"},
        "min_knot_gap": MIN_KNOT_GAP, "features": feat.residual_feature_spec(k, atoms),
    }
    return ResidualEncoder(weights, manifest)


def _weights_dir() -> Path:
    return Path(str(resources.files("aegram") / "weights"))


def available_models() -> list[str]:
    """Names of the bundled frozen encoders (manifests in ``aegram/weights``)."""
    d = _weights_dir()
    return sorted(p.stem for p in d.glob("*.json")) if d.exists() else []


def model_manifest(name_or_path: str | Path = DEFAULT_MODEL) -> dict:
    """The JSON manifest of a bundled model or of a manifest/weights path."""
    return json.loads(_resolve(name_or_path)[0].read_text())


def _resolve(name_or_path):
    """-> (manifest path, weights path). The manifest may name shared weights
    (``weights_file``, relative to the manifest), e.g. two configurations of
    the same frozen weights."""
    p = Path(str(name_or_path))
    if p.suffix in (".npz", ".json") and p.exists():
        json_path = p.with_suffix(".json")
    else:
        json_path = _weights_dir() / f"{name_or_path}.json"
    if not json_path.exists():
        raise FileNotFoundError(f"encoder manifest not found: {json_path} (bundled: {available_models()})")
    manifest = json.loads(json_path.read_text())
    npz_path = json_path.parent / manifest.get("weights_file", json_path.with_suffix(".npz").name)
    return json_path, npz_path


def load_encoder(name_or_path: str | Path = DEFAULT_MODEL, verify: bool = True):
    """Load a frozen encoder.

    ``name_or_path`` is the name of a bundled model (``available_models()``,
    default ``"aegram-v1"``) or a path to a ``.json`` manifest / ``.npz``
    weights file with a sibling manifest. The sha256 of the weights is checked
    against the manifest.
    """
    json_path, npz_path = _resolve(name_or_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"encoder weights not found: {npz_path}")
    manifest = json.loads(json_path.read_text())
    if verify:
        digest = sha256_file(npz_path)
        if digest != manifest["weights_sha256"]:
            raise ValueError(f"sha256 mismatch for {npz_path}: {digest} != {manifest['weights_sha256']}")
    with np.load(npz_path) as z:
        weights = {k: z[k] for k in z.files}
    return encoder_from_manifest(weights, manifest)
