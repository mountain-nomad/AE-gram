"""Train the AE-gram shape encoder on CPU.

    python -m training.train --config training/configs/base.yaml [--set key=value ...]

Selection / early stopping use the end-to-end validation q-error (geometric
mean over validation histograms of the per-histogram p95), not the loss.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from aegram.encoder import Encoder, ResidualEncoder, RoutedEncoder
from aegram.features import (
    FINE_GRID, N_EFF_MAX, encoder_features, feature_spec, fine_index_of_midpoints, residual_feature_spec,
    residual_features,
)
from aegram.spline import MIN_KNOT_GAP
from training import valsets
from training.datagen import columns, corpus
from training.losses import anchor_loss, hybrid_loss
from training.model import (
    EncoderNet, QResNet, correction_penalty, decode_points, decode_sum_form, n_parameters, to_numpy_weights,
)

ROOT = Path(__file__).resolve().parents[1]


def corpus_n_eff(d: dict, raw_n: bool) -> np.ndarray:
    return d["n"] if raw_n else np.where(d["f"] >= 1.0, N_EFF_MAX, effective_n_vec(d["n"], d["f"]))


def features_from_corpus(d: dict, k: int, raw_n: bool, model_type: str = "free", atoms: bool = True) -> np.ndarray:
    E = d["ecdf_f"][:, fine_index_of_midpoints(k)]
    n_eff = corpus_n_eff(d, raw_n)
    if model_type == "free":
        return encoder_features(E, n_eff, dtype=np.float32)
    J, u = (d["J"], d["u"]) if atoms else (None, None)
    return residual_features(E, n_eff, d["base"], J, u, d["n"], dtype=np.float32)


def target_index(m: int) -> np.ndarray:
    """Subsample the 513-point fine grid to an M-point target grid (M-1 divides 512)."""
    if 512 % (m - 1):
        raise ValueError("M - 1 must divide 512")
    return np.arange(0, 513, 512 // (m - 1))


def effective_n_vec(n, f):
    f = np.minimum(f, 1.0 - 1e-12)
    return np.clip(n / (1.0 - f), 1.0, N_EFF_MAX)


def numpy_encoder(model, name: str = "candidate"):
    arch = {"hidden": list(model.hidden), "activation": "gelu_tanh"}
    if isinstance(model, QResNet):
        manifest = {"architecture": arch, "encoder_type": "quantile_residual", "min_knot_gap": MIN_KNOT_GAP,
                    "features": residual_feature_spec(model.k, model.atoms), "name": name}
        return ResidualEncoder(to_numpy_weights(model), manifest)
    manifest = {"architecture": arch, "min_knot_gap": MIN_KNOT_GAP, "features": feature_spec(model.k), "name": name}
    return Encoder(to_numpy_weights(model), manifest)


def make_model(cfg: dict):
    k = int(cfg.get("K", 32))
    if cfg.get("model", "free") == "qres":
        return QResNet(tuple(cfg["hidden"]), k=k, atoms=bool(cfg.get("atoms", True)))
    return EncoderNet(tuple(cfg["hidden"]), k=k)


def load_run_encoder(run_dir, name=None, ckpt="best.pt"):
    """NumPy encoder of a finished run's checkpoint (default: best)."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    model = make_model(cfg)
    model.load_state_dict(torch.load(run_dir / ckpt, weights_only=True))
    return numpy_encoder(model, name or run_dir.name)


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def train(cfg: dict) -> dict:
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.set_num_threads(cfg.get("threads", 6))
    run_dir = ROOT / "runs" / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=1))

    t0 = time.time()
    tr = corpus.load(ROOT / cfg["corpus"], cfg.get("n_train"), seed=cfg.get("corpus_seed"))
    va = corpus.load(ROOT / cfg["val_corpus"], cfg.get("n_val", 20000))
    raw_n = cfg.get("raw_n", False)
    drop = cfg.get("train_drop_routed")  # {tau_j, m_min}: drop training buckets the router sends to quantile
    if drop:
        keep = ~((tr["J"] >= drop["tau_j"]) & (tr["J"] * tr["n"] >= drop.get("m_min", 2) - 1e-9))
        tr = {k: v[keep] for k, v in tr.items()}
        print(f"train_drop_routed: kept {int(keep.sum())} of {len(keep)}", flush=True)
    k = int(cfg.get("K", 32))
    ti = target_index(int(cfg.get("M", 129)))
    tgt_key = "target_f" if cfg.get("target", "population") == "population" else "ecdf_f"
    mt = cfg.get("model", "free")
    atoms = bool(cfg.get("atoms", True))
    rho, gamma = float(cfg.get("rho", 0.0)), float(cfg.get("gamma", 10.0))
    mu = float(cfg.get("anchor_mu", 0.0))  # weight of the data-anchored loss (corpus v4)

    def tensors(d, tkey):
        X = torch.from_numpy(features_from_corpus(d, k, raw_n, mt, atoms))
        T = torch.from_numpy(np.ascontiguousarray(d[tkey][:, ti]).astype(np.float32))
        R = torch.from_numpy(d["rows"].astype(np.float32))
        base = torch.from_numpy(d["base"].astype(np.float32)) if mt == "qres" else None
        J = torch.from_numpy(d["J"].astype(np.float32)) if mt == "qres" else None
        A = tuple(torch.from_numpy(d[k].astype(np.float32)) for k in ("a_tlo", "a_thi", "a_flo", "a_fhi")) \
            if mu > 0 else None
        return X, T, R, base, J, A

    Xtr, Ttr, Rtr, Btr, Jtr, Atr = tensors(tr, tgt_key)
    Xva, Tva, Rva, Bva, Jva, Ava = tensors(va, "target_f")  # vs population
    grid = torch.from_numpy(FINE_GRID[ti].astype(np.float32))
    del tr, va
    exclude = cfg.get("exclude", [])
    fams = columns.train_families(exclude)
    items = valsets.cached_items(ROOT / cfg["valset"], fams, cfg.get("valset_seeds", [0, 1]))
    print(f"data: train={len(Xtr)} val={len(Xva)} valset_items={len(items)} ({time.time() - t0:.0f}s)", flush=True)

    def fwd(m, X, base):
        if mt == "qres":
            _, dx, dy, delta = m(X, base)
            return dx, dy, delta
        _, dx, dy = m(X)
        return dx, dy, None

    model = make_model(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    epochs = cfg["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=cfg["lr"] * 0.05)
    lam = float(cfg["lam"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    bs = cfg["batch"]
    hist = []

    rule = cfg.get("select_routing")  # e.g. {tau_j: 0.5, m_min: 2}: select the model as used behind the router

    def e2e(m):
        enc = numpy_encoder(m)
        if rule:
            enc = RoutedEncoder(enc, rule.get("tau_j"), rule.get("u_min"), rule.get("n_min"), rule.get("m_min", 2))
        return valsets.evaluate_encoder(items, enc, raw_n)

    base = e2e(model)  # zero-init == classical equi-width (free) / exact quantile spline (qres)
    print(f"epoch 0 ({'quantile' if mt == 'qres' else 'uniform'}) val_e2e gm_p95={base['gm_p95']:.4f} pooled_p95={base['pooled_p95']:.3f}", flush=True)
    best = {"gm_p95": base["gm_p95"], "epoch": 0}
    torch.save(model.state_dict(), run_dir / "best.pt")
    bad = 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        tl, n = 0.0, 0
        te = time.time()
        for s in range(0, len(perm), bs):
            idx = perm[s : s + bs]
            dx, dy, delta = fwd(model, Xtr[idx], None if Btr is None else Btr[idx])
            F = decode_sum_form(grid, dx, dy)
            loss, _, _ = hybrid_loss(F, Ttr[idx], Rtr[idx], lam, gen)
            if mu > 0:
                Flo, Fhi = decode_points(Atr[0][idx], dx, dy), decode_points(Atr[1][idx], dx, dy)
                la, _, _ = anchor_loss(Flo, Fhi, Atr[2][idx], Atr[3][idx], Rtr[idx], lam)
                loss = loss + mu * la
            if delta is not None and rho > 0:
                loss = loss + rho * correction_penalty(delta, Jtr[idx], gamma)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(idx)
            n += len(idx)
        sched.step()
        model.eval()
        with torch.no_grad():
            vgen = torch.Generator().manual_seed(12345)
            dx, dy, delta = fwd(model, Xva, Bva)
            vpen = float(correction_penalty(delta, Jva, gamma)) if delta is not None else 0.0
            van = float(anchor_loss(decode_points(Ava[0], dx, dy), decode_points(Ava[1], dx, dy), Ava[2], Ava[3],
                                    Rva, 0.3)[0]) if mu > 0 else 0.0
            vloss, vl1, vlr = hybrid_loss(decode_sum_form(grid, dx, dy), Tva, Rva, lam if lam > 0 else 0.3, vgen)
        ev = e2e(model)
        rec = {"epoch": ep, "train_loss": tl / n, "val_loss": float(vloss), "val_l1": float(vl1),
               "val_range": float(vlr), "val_corr": vpen, "val_anchor": van, **{f"e2e_{k}": v for k, v in ev.items()}, "sec": time.time() - te}
        hist.append(rec)
        flag = ""
        if ev["gm_p95"] < best["gm_p95"] - 1e-6:
            best = {"gm_p95": ev["gm_p95"], "epoch": ep, **ev}
            torch.save(model.state_dict(), run_dir / "best.pt")
            bad = 0
            flag = " *"
        else:
            bad += 1
        grp = " ".join(f"{k[7:]}={v:.3f}" for k, v in ev.items() if k.startswith("gm_p95_"))
        print(f"epoch {ep} loss={tl / n:.5f} val_l1={float(vl1):.5f} val_range={float(vlr):.4f} corr={vpen:.4f} anc={van:.4f} "
              f"e2e gm_p95={ev['gm_p95']:.4f} [{grp}] pooled_p95={ev['pooled_p95']:.3f} p99={ev['pooled_p99']:.2f} "
              f"({rec['sec']:.0f}s){flag}", flush=True)
        if cfg.get("save_last", False):
            torch.save(model.state_dict(), run_dir / "last.pt")
        if bad >= cfg.get("patience", 6):
            break
    result = {"config": cfg, "config_hash": config_hash(cfg), "baseline_epoch0": base, "best": best,
              "history": hist, "n_parameters": n_parameters(model), "train_seconds": time.time() - t0}
    (run_dir / "result.json").write_text(json.dumps(result, indent=1))
    return result


def load_config(path, overrides):
    cfg = yaml.safe_load(Path(path).read_text())
    for kv in overrides:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    res = train(load_config(a.config, a.set))
    print(json.dumps({"best": res["best"], "baseline_epoch0": res["baseline_epoch0"]}, indent=1))


if __name__ == "__main__":
    main()
