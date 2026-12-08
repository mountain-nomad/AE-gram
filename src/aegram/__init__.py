"""AE-gram: equi-width histograms with pretrained piecewise-linear bucket shapes.

Quick start::

    from aegram import EquiWidthHistogram, load_encoder
    enc = load_encoder()                     # frozen "aegram-v1"
    h = EquiWidthHistogram.build(sample, 64, table_rows=N, encoder=enc, param_dtype="uint8")
    h.estimate(lo, hi)

See README.md and docs/FORMAT.md.
"""

from .encoder import (
    DEFAULT_MODEL, Encoder, ResidualEncoder, RoutedEncoder, available_models, load_encoder, model_manifest,
    uniform_encoder, zero_residual_encoder,
)
from .equidepth import EquiDepthHistogram
from .equiwidth import EquiWidthHistogram
from .features import encoder_features, residual_features
from .inputs import BucketInputs, PrecomputedInputs
from .spline import MIN_KNOT_GAP, PARAM_DTYPES, check_valid, dequantize, make_valid, pl_cdf, quantize

__version__ = "1.0.0"
__all__ = [
    "EquiWidthHistogram", "EquiDepthHistogram",
    "load_encoder", "available_models", "model_manifest", "DEFAULT_MODEL",
    "Encoder", "ResidualEncoder", "RoutedEncoder", "uniform_encoder", "zero_residual_encoder",
    "BucketInputs", "PrecomputedInputs", "encoder_features", "residual_features",
    "pl_cdf", "make_valid", "check_valid", "quantize", "dequantize", "MIN_KNOT_GAP", "PARAM_DTYPES",
    "__version__",
]
