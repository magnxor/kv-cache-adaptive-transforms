"""Unit tests: transform invertibility, quantization round-trip, numerical sanity, split separation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from adaptive_transforms import (  # noqa: E402
    apply_inverse_transform,
    apply_transform,
    condition_number,
    mse_optimal_clip_quant,
    normalized_hadamard,
    randomized_hadamard,
    rms_symmetric_quant,
    second_moment_adaptive_transform,
    uniform_affine_quant,
)

D = 128


def _spd(seed: int, scale_outliers: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(400, D, generator=g, dtype=torch.float64)
    if scale_outliers:
        x[:, [3, 17, 90]] *= 25.0
    w = torch.randn(D, 2 * D, generator=g, dtype=torch.float64)
    w[5] *= 10.0
    return x.T @ x, 2.0 * w @ w.T


def test_hadamard_is_orthogonal():
    h = normalized_hadamard(D)
    assert torch.allclose(h @ h.T, torch.eye(D, dtype=torch.float64), atol=1e-12)
    r = randomized_hadamard(D, 0)
    assert torch.allclose(r @ r.T, torch.eye(D, dtype=torch.float64), atol=1e-12)
    assert abs(condition_number(r) - 1.0) < 1e-9


def test_adaptive_transform_roundtrip_inverse():
    m, h = _spd(1)
    t = second_moment_adaptive_transform(m, h, gamma=1e-2)
    g = torch.Generator().manual_seed(7)
    x = torch.randn(64, D, generator=g, dtype=torch.float64)
    x[:, 3] *= 25.0
    y = apply_transform(x, t)
    xr = apply_inverse_transform(y, t)
    assert torch.allclose(xr, x, atol=1e-9, rtol=1e-9)
    # non-symmetric transform: catches a transposed inverse
    assert not torch.allclose(t, t.T)


def test_conditioning_controlled_by_damping():
    m, h = _spd(2)
    # rank-deficient inputs stay invertible thanks to damping
    m_sing = m.clone()
    m_sing[:, 0] = 0
    m_sing[0, :] = 0
    t = second_moment_adaptive_transform(m_sing, h, gamma=1e-2)
    c = condition_number(t)
    assert torch.isfinite(torch.tensor(c)) and c < 1e6
    t_small = second_moment_adaptive_transform(m_sing, h, gamma=1e-4)
    assert condition_number(t_small) >= c * 0.5  # less damping does not improve conditioning drastically


def test_scale_invariance():
    m, h = _spd(3)
    t1 = second_moment_adaptive_transform(m, h)
    t2 = second_moment_adaptive_transform(5.0 * m, 0.1 * h)
    assert torch.allclose(t1, t2, atol=1e-9, rtol=1e-9)


def test_norm_preservation_without_damping():
    m, h = _spd(4)
    t = second_moment_adaptive_transform(m, h, gamma=0.0)
    # ||T X||_F^2 = tr(T M T^T) should equal tr(M) = ||X||_F^2
    lhs = torch.trace(t @ m @ t.T)
    assert abs(lhs.item() / torch.trace(m).item() - 1.0) < 1e-8


def test_sensitivity_balancing_without_damping():
    m, h = _spd(5)
    t = second_moment_adaptive_transform(m, h, gamma=0.0)
    tinv = torch.linalg.inv(t)
    s = tinv.T @ h @ tinv
    diag = torch.diagonal(s)
    assert (diag.max() / diag.min()).item() < 1.0 + 1e-6


def test_quantizer_roundtrip_high_bits():
    g = torch.Generator().manual_seed(11)
    x = torch.randn(32, D, generator=g, dtype=torch.float64)
    e8 = ((uniform_affine_quant(x, 8) - x) ** 2).mean()
    e4 = ((uniform_affine_quant(x, 4) - x) ** 2).mean()
    assert e8 < e4
    assert e8 < 1e-3
    # MSE-optimal clipping never worse than min-max (kappa=1.0 is in the grid)
    xo = x.clone()
    xo[:, 0] *= 30
    assert ((mse_optimal_clip_quant(xo, 3) - xo) ** 2).mean() <= ((uniform_affine_quant(xo, 3) - xo) ** 2).mean() + 1e-12
    assert torch.isfinite(rms_symmetric_quant(x, 2, 1.25)).all()


def test_transform_quantization_roundtrip_improves_outlier_vectors():
    m, h = _spd(6)
    g = torch.Generator().manual_seed(12)
    x = torch.randn(512, D, generator=g, dtype=torch.float64)
    x[:, [3, 17, 90]] *= 25.0
    t = second_moment_adaptive_transform(m, h)
    rec_id = uniform_affine_quant(x, 2)
    rec_t = apply_inverse_transform(uniform_affine_quant(apply_transform(x, t), 2), t)
    err_id = ((rec_id - x) ** 2).sum()
    err_t = ((rec_t - x) ** 2).sum()
    assert err_t < err_id


def test_calibration_eval_split_disjoint():
    passages = json.loads((ROOT / "data" / "passages.json").read_text(encoding="utf-8"))
    calib = {p["id"] for p in passages if p["split_role"] == "calibration"}
    held = {p["id"] for p in passages if p["split_role"] == "heldout_eval"}
    ood = {p["id"] for p in passages if p["split_role"] == "ood_eval"}
    assert calib and held and ood
    assert calib.isdisjoint(held) and calib.isdisjoint(ood) and held.isdisjoint(ood)
    summary = ROOT / "results" / "benchmark_summary.json"
    if summary.exists():
        meta = json.loads(summary.read_text(encoding="utf-8"))["metadata"]
        assert set(meta["calibration_passages"]).isdisjoint(meta["heldout_passages"])
        assert set(meta["calibration_passages"]).isdisjoint(meta["ood_passages"])
        # narrative-domain calibration only uses tokens after the evaluated prefix
        for pid, (start, end) in meta["narrative_calibration_token_slices"].items():
            assert start >= meta["prefill_len"] + meta["eval_len"] + 1
            assert end > start
