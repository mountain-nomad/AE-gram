"""Torch training twin vs NumPy inference: encoder and decoder parity."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from aegram.features import DENSE_GRID, N_FEATURES  # noqa: E402
from aegram.spline import check_valid, pl_cdf  # noqa: E402
from training.export import export  # noqa: F401,E402
from training.model import EncoderNet, decode_sum_form  # noqa: E402
from training.train import numpy_encoder  # noqa: E402


def trained_like_model(seed=0):
    torch.manual_seed(seed)
    m = EncoderNet((64, 64))
    with torch.no_grad():  # non-zero head so knots are not uniform
        m.head.weight.normal_(0, 0.5)
        m.head.bias.normal_(0, 0.5)
    return m.double()


def test_encoder_and_decoder_parity():
    m = trained_like_model()
    X = np.random.default_rng(0).normal(0, 1, (5000, N_FEATURES))
    with torch.no_grad():
        p_t, dx, dy = m(torch.from_numpy(X))
        F_t = decode_sum_form(torch.from_numpy(DENSE_GRID), dx, dy).numpy()
    enc = numpy_encoder(m)
    p_n = enc.encode(X)
    np.testing.assert_allclose(p_t.numpy(), p_n, atol=1e-5)
    check_valid(p_n, "float64")
    F_n = pl_cdf(DENSE_GRID[None, :], p_n[:, None, :])
    np.testing.assert_allclose(F_t, F_n, atol=1e-5)


def test_zero_init_model_is_uniform():
    m = EncoderNet((32,)).double()
    X = torch.randn(10, N_FEATURES, dtype=torch.float64)
    p, _, _ = m(X)
    np.testing.assert_allclose(p.detach().numpy(), np.tile([1 / 3, 1 / 3, 2 / 3, 2 / 3], (10, 1)), atol=1e-12)


def test_decoder_gradcheck():
    torch.manual_seed(1)
    logits = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)

    def f(lg):
        dx = (1 / 255) + (1 - 3 / 255) * torch.softmax(lg[:, :3], 1)
        dy = torch.softmax(lg[:, 3:], 1)
        t = torch.linspace(0.013, 0.987, 37, dtype=torch.float64)
        return decode_sum_form(t, dx, dy)

    assert torch.autograd.gradcheck(f, (logits,), eps=1e-6, atol=1e-5)


def _residual_batch(n=4000, k=32, seed=0):
    from aegram.features import residual_features
    from aegram.spline import make_valid

    rng = np.random.default_rng(seed)
    E = np.sort(rng.uniform(size=(n, k)), axis=1)
    base = make_valid(np.stack([rng.uniform(0, 0.6, n), np.full(n, 1 / 3), rng.uniform(0.3, 1, n),
                                np.full(n, 2 / 3)], axis=1))
    base[:50, 2] = base[:50, 0] + 1 / 255  # atom-like: x-gap at the minimum
    base = make_valid(base)
    J, u, nn = rng.uniform(size=n), rng.choice([0.0, 0.01, 0.5], n), rng.integers(1, 5000, n).astype(float)
    X = residual_features(E, rng.uniform(1, 1e5, n), base, J, u, nn)
    return X, base


@pytest.mark.parametrize("atoms", [True, False])
def test_qres_parity_and_zero_identity(atoms):
    from training.model import QResNet

    X, base = _residual_batch()
    if not atoms:
        X = X[:, :-3]
    m = QResNet((48, 48), k=32, atoms=atoms).double()
    with torch.no_grad():
        p0, _, _, d0 = m(torch.from_numpy(X), torch.from_numpy(base))
    assert np.array_equal(p0.numpy(), base) and float(d0.abs().max()) == 0.0
    enc0 = numpy_encoder(m)
    assert np.array_equal(enc0.encode_features(X, base), base)
    with torch.no_grad():
        m.head.weight.normal_(0, 0.5)
        m.head.bias.normal_(0, 0.5)
        p_t, dx, dy, _ = m(torch.from_numpy(X), torch.from_numpy(base))
        F_t = decode_sum_form(torch.from_numpy(DENSE_GRID), dx, dy).numpy()
    p_n = numpy_encoder(m).encode_features(X, base)
    np.testing.assert_allclose(p_t.numpy(), p_n, atol=1e-10)
    check_valid(p_n, "float64")
    np.testing.assert_allclose(F_t, pl_cdf(DENSE_GRID[None, :], p_n[:, None, :]), atol=1e-10)


def test_qres_export_roundtrip(tmp_path):
    import json

    from aegram.encoder import RoutedEncoder, ResidualEncoder, load_encoder
    from training.model import QResNet

    m = QResNet((16,), k=32, atoms=True)
    with torch.no_grad():
        m.head.weight.normal_(0, 0.3)
    run = tmp_path / "run"
    run.mkdir()
    torch.save(m.state_dict(), run / "best.pt")
    cfg = {"model": "qres", "atoms": True, "K": 32, "hidden": [16]}
    (run / "config.json").write_text(json.dumps(cfg))
    (run / "result.json").write_text(json.dumps({"config": cfg, "config_hash": "x", "best": {"epoch": 1},
                                                 "train_seconds": 0, "baseline_epoch0": {}}))
    enc = load_encoder(export(run, "q", tmp_path / "w"))
    assert isinstance(enc, ResidualEncoder)
    X, base = _residual_batch(200)
    np.testing.assert_allclose(enc.encode_features(X, base), numpy_encoder(m.double()).encode_features(X, base))
    r = load_encoder(export(run, "r", tmp_path / "w", routing={"tau_j": 0.2, "m_min": 2, "u_min": None, "n_min": None}))
    assert isinstance(r, RoutedEncoder) and isinstance(r.inner, ResidualEncoder) and r.tau_j == 0.2
    # a second configuration over the same weights file
    shared = export(run, "q-routed", tmp_path / "w", routing={"tau_j": 0.5, "m_min": 2, "u_min": None, "n_min": None},
                    weights_from="q")
    man = json.loads(shared.read_text())
    assert man["weights_file"] == "q.npz" and not (tmp_path / "w" / "q-routed.npz").exists()
    rs = load_encoder(shared)
    np.testing.assert_array_equal(rs.inner.encode_features(X, base), enc.encode_features(X, base))
    other = QResNet((16,), k=32, atoms=True)
    torch.save(other.state_dict(), run / "best.pt")
    with pytest.raises(ValueError):
        export(run, "bad", tmp_path / "w", weights_from="q")


def test_decode_points_matches_grid_decoder():
    from training.model import decode_points

    torch.manual_seed(3)
    lg = torch.randn(7, 6, dtype=torch.float64)
    dx = (1 / 255) + (1 - 3 / 255) * torch.softmax(lg[:, :3], 1)
    dy = torch.softmax(lg[:, 3:], 1)
    t = torch.from_numpy(DENSE_GRID)
    np.testing.assert_allclose(decode_points(t.expand(7, -1), dx, dy).numpy(), decode_sum_form(t, dx, dy).numpy())


@pytest.mark.parametrize("kind", ["float", "int64"])
def test_corpus_anchors_brute_force(kind):
    from aegram.domain import FloatDomain, IntDomain
    from training.datagen.corpus import _anchors

    rng = np.random.default_rng(0)
    if kind == "float":
        p = np.sort(np.concatenate([rng.uniform(0, 10, 300), np.full(200, 4.0)]))
        dom = FloatDomain(p[0], p[-1], 5)
    else:
        p = np.sort(rng.zipf(1.6, 500).astype(np.int64) % 97)
        dom = IntDomain(int(p[0]), int(p[-1]), 5, "int64")
    pos, st, en = dom.bucket_ranges(p)
    ne = np.flatnonzero(en > st)
    a = _anchors(np.random.default_rng(1), dom, p, pos, st, en, ne)
    for r, b in enumerate(ne):
        seg = p[st[b]:en[b]]
        F = dom.ecdf_on_grid(pos, st, en, np.array([b]), np.concatenate([a["a_tlo"][r], a["a_thi"][r]]))[0]
        k = a["a_tlo"].shape[1]
        assert np.all(a["a_flo"][r] <= a["a_fhi"][r])
        if kind == "int64":  # unit-spread ECDF is continuous: shares equal the ECDF at unit start / end
            np.testing.assert_allclose(F[:k], a["a_flo"][r], atol=1e-12)
            np.testing.assert_allclose(F[k:], a["a_fhi"][r], atol=1e-12)
        else:  # right-continuous ECDF at the value = share <= v
            np.testing.assert_allclose(F[k:], a["a_fhi"][r], atol=1e-12)
            for t, flo in zip(a["a_tlo"][r], a["a_flo"][r]):
                v = seg[np.argmin(np.abs(dom.pos(seg) - b - t))]
                assert flo == np.mean(seg < v)
