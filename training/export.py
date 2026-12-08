"""Export a trained run to frozen NumPy weights + JSON manifest.

    python -m training.export --run runs/<name> --name aegram-v1 [--out src/aegram/weights]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from aegram.encoder import load_encoder, sha256_file
from aegram.features import feature_spec, residual_feature_spec
from aegram.spline import MIN_KNOT_GAP
from training.model import QResNet, n_parameters, to_numpy_weights
from training.train import make_model

ROOT = Path(__file__).resolve().parents[1]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def export(run_dir: Path, name: str, out_dir: Path, extra: dict | None = None, routing: dict | None = None,
           weights_from: str | None = None) -> Path:
    """Export a run. ``routing`` (tau_j, m_min, u_min, n_min) wraps the model in a RoutedEncoder.
    ``weights_from`` names an existing export in ``out_dir`` whose ``.npz`` this
    manifest reuses (same frozen weights, different configuration); the weights
    must be identical to this run's."""
    result = json.loads((run_dir / "result.json").read_text())
    cfg = result["config"]
    model = make_model(cfg)
    model.load_state_dict(torch.load(run_dir / "best.pt", weights_only=True))
    weights = to_numpy_weights(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    if weights_from is None:
        npz = out_dir / f"{name}.npz"
        np.savez(npz, **{k: v.astype(np.float64) for k, v in weights.items()})
    else:
        npz = out_dir / f"{weights_from}.npz"
        with np.load(npz) as z:
            if set(z.files) != set(weights) or any(not np.array_equal(z[k], weights[k]) for k in weights):
                raise ValueError(f"{npz} does not hold this run's weights")
    if isinstance(model, QResNet):
        etype, spec = "quantile_residual", residual_feature_spec(model.k, model.atoms)
        head = "knots = make_valid(q + tanh(o[0:4])), q = exact sample quantile knots"
    else:
        etype, spec = "free", feature_spec(model.k)
        head = "softmax gaps: dx = d + (1-3d) softmax(o[0:3]); dy = softmax(o[3:6])"
    core = {
        "encoder_type": etype,
        "architecture": {"type": "mlp", "hidden": list(cfg["hidden"]), "activation": "gelu_tanh",
                         "head": head, "n_parameters": n_parameters(model)},
        "min_knot_gap": MIN_KNOT_GAP,
        "features": spec,
    }
    manifest = {
        "name": name,
        "format_version": 1,
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        **core,
        **({"weights_file": npz.name} if weights_from is not None else {}),
        "weights_sha256": sha256_file(npz),
        "training": {"config": cfg, "config_hash": result["config_hash"], "best_epoch": result["best"]["epoch"],
                     "train_seconds": result["train_seconds"], "git_commit": git_commit(),
                     "data": "synthetic only (training/datagen)"},
        "validation": {"best": result["best"],
                       "epoch0_baseline": result.get("baseline_epoch0", result.get("baseline_uniform"))},
    }
    if routing is not None:
        manifest["encoder_type"] = "routed"
        manifest["routing"] = routing
        manifest["inner"] = {"name": name + "-inner", **core}
    if extra:
        manifest.update(extra)
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(manifest, indent=1))
    load_encoder(path)  # verifies sha256, shapes and feature spec
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=str(ROOT / "src" / "aegram" / "weights"))
    a = ap.parse_args()
    print(export(Path(a.run), a.name, Path(a.out)))


if __name__ == "__main__":
    main()
