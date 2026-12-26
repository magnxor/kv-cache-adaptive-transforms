"""Data-adaptive Hadamard second-moment transforms and low-bit uniform quantizers.

All tensors that store token vectors use the row convention ``x`` of shape ``(..., d)``.
A transform ``T`` is defined in the column convention of linear algebra, so applying it
to row vectors is ``x @ T.T`` and undoing it is ``y @ T^-T``.

Data-adaptive Hadamard second-moment transform
---------------------------------------------
Given the Gram matrix ``M`` of the tensor being quantized (second moment of the cached
vectors) and a Hessian ``H`` describing how a perturbation of that tensor propagates to
the relevant output (second moment of the bilinear partner), the transform is

    L L^T      = H + gamma * tr(H) / d * I
    U Lam U^T  = L^T (M + gamma * tr(M) / d * I) L
    c          = (1 + gamma)^(1/2) * tr(M)^(1/2) * tr(Lam^(1/2))^(-1/2)
    T          = c * Hadamard * Lam^(-1/4) * U^T * L^T

``Hadamard`` is the normalized orthogonal Hadamard matrix (the data-free backbone).
The factor ``Lam^(-1/4) U^T L^T`` is the data-dependent second-moment component: it
whitens the cached tensor in the metric induced by the Hessian and balances the
per-coordinate sensitivity ``T^-T H T^-1``. Damping ``gamma`` keeps both matrices
positive definite, which guarantees that ``T`` is invertible with controlled
conditioning. The scalar ``c`` preserves the Frobenius norm of the tensor when
``gamma = 0``.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
from scipy.linalg import hadamard as scipy_hadamard

_HADAMARD_CACHE: Dict[int, torch.Tensor] = {}


def normalized_hadamard(d: int) -> torch.Tensor:
    """Normalized (orthogonal, symmetric) Hadamard matrix of order ``d`` (power of two), float64."""
    if d not in _HADAMARD_CACHE:
        if d & (d - 1) != 0:
            raise ValueError(f"Hadamard order must be a power of two, got {d}")
        _HADAMARD_CACHE[d] = torch.as_tensor(scipy_hadamard(d), dtype=torch.float64) / np.sqrt(d)
    return _HADAMARD_CACHE[d].clone()


def randomized_hadamard(d: int, seed: int) -> torch.Tensor:
    """Data-free randomized Hadamard transform ``H @ diag(s)`` with random signs ``s``."""
    g = torch.Generator().manual_seed(seed)
    signs = (torch.randint(0, 2, (d,), generator=g, dtype=torch.int64) * 2 - 1).to(torch.float64)
    return normalized_hadamard(d) * signs.unsqueeze(0)


def damp(mat: torch.Tensor, gamma: float) -> torch.Tensor:
    """Return ``mat + gamma * tr(mat) / d * I``."""
    d = mat.shape[-1]
    eye = torch.eye(d, dtype=mat.dtype)
    return mat + gamma * torch.diagonal(mat).mean() * eye


def second_moment_adaptive_transform(
    gram: torch.Tensor,
    hessian: torch.Tensor,
    gamma: float = 1e-2,
    use_hadamard: bool = True,
) -> torch.Tensor:
    """Build the data-adaptive Hadamard second-moment transform ``T`` (float64, shape ``(d, d)``).

    Args:
        gram: ``M`` = sum of outer products of the vectors that will be quantized, shape ``(d, d)``.
        hessian: ``H`` = Hessian of the output loss w.r.t. a perturbation of those vectors, shape ``(d, d)``.
        gamma: damping ratio.
        use_hadamard: if False, the Hadamard backbone is replaced by the identity.
    """
    gram = gram.to(torch.float64)
    hessian = hessian.to(torch.float64)
    d = gram.shape[-1]
    gram_d = damp(gram, gamma)
    hess_d = damp(hessian, gamma)
    gram_d = 0.5 * (gram_d + gram_d.T)
    hess_d = 0.5 * (hess_d + hess_d.T)

    chol = torch.linalg.cholesky(hess_d)  # L, lower triangular, L L^T = H_damped
    inner = chol.T @ gram_d @ chol
    inner = 0.5 * (inner + inner.T)
    eigvals, eigvecs = torch.linalg.eigh(inner)  # ascending
    eigvals = eigvals.clamp_min(torch.finfo(torch.float64).tiny)

    # With damped inputs, sqrt(mean(diag(M_damped)) / mean(sqrt(Lam))) equals
    # c = (1+gamma)^(1/2) tr(M)^(1/2) tr(Lam^(1/2))^(-1/2) up to the damping inside Lam.
    scale = torch.sqrt(torch.diagonal(gram_d).mean() / torch.sqrt(eigvals).mean())
    backbone = normalized_hadamard(d) if use_hadamard else torch.eye(d, dtype=torch.float64)
    t = scale * backbone @ torch.diag(eigvals ** -0.25) @ eigvecs.T @ chol.T
    if not torch.isfinite(t).all():
        raise FloatingPointError("non-finite transform")
    return t


def apply_transform(x: torch.Tensor, t: Optional[torch.Tensor]) -> torch.Tensor:
    """Row-convention forward transform ``x @ T.T``."""
    if t is None:
        return x.to(torch.float64)
    return x.to(torch.float64) @ t.T


def apply_inverse_transform(y: torch.Tensor, t: Optional[torch.Tensor]) -> torch.Tensor:
    """Row-convention inverse transform ``y @ T^-T`` (linear solve)."""
    if t is None:
        return y.to(torch.float64)
    # y = x @ T.T  =>  T @ x.T = y.T
    return torch.linalg.solve(t, y.to(torch.float64).T).T


def condition_number(t: torch.Tensor) -> float:
    return float(torch.linalg.cond(t.to(torch.float64)).item())


# --------------------------------------------------------------------------------------
# Uniform per-token (per-head-vector) quantizers. One group = the d coordinates of a token.
# --------------------------------------------------------------------------------------

def uniform_affine_quant(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Asymmetric uniform min-max quantization per row (token-head group)."""
    x = x.to(torch.float64)
    qmax = float(2 ** bits - 1)
    xmin = x.amin(dim=-1, keepdim=True)
    xmax = x.amax(dim=-1, keepdim=True)
    scale = ((xmax - xmin) / qmax).clamp_min(1e-30)
    q = torch.round((x - xmin) / scale).clamp(0, qmax)
    return q * scale + xmin


def percentile_bounds(x: torch.Tensor, kappa: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Percentile-clipped range of a group: clip magnitude at the kappa-quantile of |x|."""
    thr = torch.quantile(x.abs(), kappa, dim=-1, keepdim=True)
    xmin = torch.maximum(x.amin(dim=-1, keepdim=True), -thr)
    xmax = torch.minimum(x.amax(dim=-1, keepdim=True), thr)
    return xmin, xmax


def percentile_affine_quant(x: torch.Tensor, bits: int, kappa: float) -> torch.Tensor:
    """Percentile-clipped asymmetric affine quantization per row."""
    x = x.to(torch.float64)
    qmax = float(2 ** bits - 1)
    xmin, xmax = percentile_bounds(x, kappa)
    xc = torch.maximum(torch.minimum(x, xmax), xmin)
    scale = ((xmax - xmin) / qmax).clamp_min(1e-30)
    q = torch.round((xc - xmin) / scale).clamp(0, qmax)
    return q * scale + xmin


def mse_optimal_clip_quant(
    x: torch.Tensor,
    bits: int,
    kappa_grid: Tuple[float, ...] = (0.80, 0.84, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 1.0),
) -> torch.Tensor:
    """Per-row MSE-optimal choice among percentile-clipped affine quantizers (no transform).

    For every token-head group the clipping quantile is chosen from ``kappa_grid`` to
    minimize that group's own reconstruction MSE. This is an oracle clipping baseline:
    it uses the evaluation vector itself, so it can only favour the no-transform baseline.
    """
    x = x.to(torch.float64)
    best = None
    best_err = None
    for kappa in kappa_grid:
        rec = percentile_affine_quant(x, bits, kappa)
        err = ((rec - x) ** 2).mean(dim=-1, keepdim=True)
        if best is None:
            best, best_err = rec, err
        else:
            take = err < best_err
            best = torch.where(take, rec, best)
            best_err = torch.where(take, err, best_err)
    return best


def rms_symmetric_quant(x: torch.Tensor, bits: int, alpha: float) -> torch.Tensor:
    """RMS-scaled symmetric integer quantizer with bin-center reconstruction.

    Step Delta = 2 * alpha * ||x|| / (sqrt(d) * (2^b - 1)); codes are clamped to
    [-2^(b-1), 2^(b-1) - 1] and reconstructed at bin centers Delta * (code + 1/2).
    """
    x = x.to(torch.float64)
    d = x.shape[-1]
    levels = float(2 ** bits - 1)
    norm = x.norm(dim=-1, keepdim=True)
    delta = (2.0 * alpha * norm / (np.sqrt(d) * levels)).clamp_min(1e-30)
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    code = torch.floor(x / delta).clamp(lo, hi)
    rec = delta * (code + 0.5)
    return torch.where(norm > 0, rec, torch.zeros_like(rec))
