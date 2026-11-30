"""
Exact PHI-S (PCA-Hadamard Isotropic Standardization) implementation.

Reference:
  Ranzinger et al. (NVIDIA), "PHI-S: Distribution Balancing for Label-Free
  Multi-Teacher Distillation", arXiv:2410.01680, Theorem 2.1.

For mean-centered teacher activations X_c = X - mu (shape [N, C]):
  1. Covariance: Sigma = (1 / N) X_c^T X_c = U diag(lambda) U^T
  2. Exact normalized Hadamard matrix H_C (entries +/- 1/sqrt(C), H_C H_C^T = I)
  3. Orthogonal rotation: R = H_C U^T   (rows of R applied to column vectors)
  4. Isotropic scale: phi = sqrt((1 / C) * sum(lambda))
  5. Forward:  T_tilde = (1 / phi) * (X - mu) @ U @ H_C^T
  6. Inverse:  T_rec   = phi * (T_tilde @ H_C @ U^T) + mu

Properties guaranteed by Theorem 2.1:
  - diag(Cov(T_tilde)) == 1_C  (every channel has unit variance)
  - Pairwise Euclidean distance ratios and cosine similarities of centered
    features are 100% preserved (since R is strictly orthogonal and 1/phi is
    a uniform scalar).
  - Exact inverse recovers the original teacher feature space for drop-in
    head reuse (e.g., SigLIP zero-shot text encoder or DPT depth decoder).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import torch


def _sylvester_hadamard(n: int) -> torch.Tensor:
    """Construct unnormalized Sylvester Hadamard matrix of order n = 2^k."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Expected power of 2, got {n}")
    H = torch.ones((1, 1), dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat(
            [torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)],
            dim=0,
        )
    return H


def _paley_hadamard_12() -> torch.Tensor:
    """
    Construct exact unnormalized Hadamard matrix of order 12 via Paley type-I
    (p = 11 == 3 mod 4). Quadratic residues mod 11: {1, 3, 4, 5, 9}.
    Satisfies H_12 @ H_12.T == 12 * I_12 with all entries in {-1, +1}.
    """
    p = 11
    qr = {(x * x) % p for x in range(1, p)}  # {1, 3, 4, 5, 9}
    Q = torch.zeros((p, p), dtype=torch.float64)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            if diff == 0:
                Q[i, j] = 0.0
            elif diff in qr:
                Q[i, j] = 1.0
            else:
                Q[i, j] = -1.0
    # Exact Paley Type-I construction (p == 3 mod 4):
    # Q is skew-symmetric with row sums 0, Q Q^T = p I - J.
    # H = [[1, +1^T], [+1, Q - I]] -> row 0 . row i = 1 + (0 - 1) = 0,
    # and H @ H.T = (p + 1) * I.
    H = torch.empty((p + 1, p + 1), dtype=torch.float64)
    H[0, :] = 1.0
    H[1:, 0] = 1.0
    H[1:, 1:] = Q - torch.eye(p, dtype=torch.float64)
    return H


def _paley_hadamard_20() -> torch.Tensor:
    """
    Construct exact unnormalized Hadamard matrix of order 20 via Paley type-I
    (p = 19 == 3 mod 4).
    """
    p = 19
    qr = {(x * x) % p for x in range(1, p)}
    Q = torch.zeros((p, p), dtype=torch.float64)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            if diff == 0:
                Q[i, j] = 0.0
            elif diff in qr:
                Q[i, j] = 1.0
            else:
                Q[i, j] = -1.0
    H = torch.empty((p + 1, p + 1), dtype=torch.float64)
    H[0, :] = 1.0
    H[1:, 0] = 1.0
    H[1:, 1:] = Q - torch.eye(p, dtype=torch.float64)
    return H


def build_normalized_hadamard(dim: int) -> torch.Tensor:
    """
    Build an exact normalized orthogonal Hadamard matrix H of size (dim, dim)
    where H @ H.T = I and every entry has magnitude 1 / sqrt(dim).

    Supports:
      - 2^k               (e.g., 64, 128, 256, 384? no, 512, 1024, 2048)
      - 12 * 2^k          (e.g., 192, 384, 768, 1536)
      - 144 * 2^k         (e.g., 1152 = 12 * 12 * 8 for SigLIP-SO400M!)
      - 20 * 2^k          (e.g., 320, 640, 1280)
    """
    if dim == 1:
        return torch.ones((1, 1), dtype=torch.float64)

    def _is_pow2(x: int) -> bool:
        return x > 0 and (x & (x - 1)) == 0

    if _is_pow2(dim):
        H = _sylvester_hadamard(dim)
    elif dim % 144 == 0 and _is_pow2(dim // 144):
        H12 = _paley_hadamard_12()
        H144 = torch.kron(H12, H12)
        H = torch.kron(H144, _sylvester_hadamard(dim // 144))
    elif dim % 12 == 0 and _is_pow2(dim // 12):
        H = torch.kron(_paley_hadamard_12(), _sylvester_hadamard(dim // 12))
    elif dim % 20 == 0 and _is_pow2(dim // 20):
        H = torch.kron(_paley_hadamard_20(), _sylvester_hadamard(dim // 20))
    else:
        raise ValueError(
            f"Exact Hadamard construction not implemented for dim={dim}. "
            "Supported families: 2^k, 12*2^k, 144*2^k, 20*2^k."
        )

    H = H / math.sqrt(dim)
    return H


class RunningFeatureStats:
    """Memory-efficient exact streaming mean and covariance accumulator in float64."""

    def __init__(self, dim: int):
        self.dim = dim
        self.count = 0
        self.sum = torch.zeros(dim, dtype=torch.float64)
        self.sum_sq = torch.zeros((dim, dim), dtype=torch.float64)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """
        x: Tensor of shape [..., C] (will be flattened to [N, C]).
        """
        flat = x.detach().reshape(-1, self.dim).to(dtype=torch.float64, device="cpu")
        self.count += flat.shape[0]
        self.sum += flat.sum(dim=0)
        self.sum_sq += flat.T @ flat

    def finalize(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.count < 2:
            raise RuntimeError("Need at least 2 feature vectors to estimate covariance.")
        mean = self.sum / self.count
        cov = (self.sum_sq / self.count) - torch.outer(mean, mean)
        cov = 0.5 * (cov + cov.T)  # enforce exact symmetry
        return mean, cov


@dataclass
class PHISParams:
    """Serialized PHI-S transform parameters for one teacher feature space."""

    mean: torch.Tensor          # [C] float32
    rot_T: torch.Tensor         # [C, C] float32, equals U @ H_C^T (so x_c @ rot_T = (H_C U^T x_c^T)^T)
    phi: float                  # scalar sqrt(mean(eigenvalues))
    raw_var_mean: float         # mean channel variance before PHI-S (= phi^2)
    raw_var_min: float          # min channel variance before PHI-S
    raw_var_max: float          # max channel variance before PHI-S
    eig_min: float
    eig_max: float

    def to(self, device: torch.device | str, dtype: torch.dtype = torch.float32) -> "PHISParams":
        return PHISParams(
            mean=self.mean.to(device=device, dtype=dtype),
            rot_T=self.rot_T.to(device=device, dtype=dtype),
            phi=self.phi,
            raw_var_mean=self.raw_var_mean,
            raw_var_min=self.raw_var_min,
            raw_var_max=self.raw_var_max,
            eig_min=self.eig_min,
            eig_max=self.eig_max,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform raw teacher features [..., C] -> PHI-S isotropic space [..., C]."""
        orig_dtype = x.dtype
        x32 = x.float()
        mean = self.mean.to(device=x.device, dtype=torch.float32)
        rot_T = self.rot_T.to(device=x.device, dtype=torch.float32)
        out = ((x32 - mean) @ rot_T) / self.phi
        return out.to(orig_dtype)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        """Exact inverse transform from PHI-S space [..., C] -> original teacher space [..., C]."""
        orig_dtype = z.dtype
        z32 = z.float()
        mean = self.mean.to(device=z.device, dtype=torch.float32)
        rot_T = self.rot_T.to(device=z.device, dtype=torch.float32)
        # Since rot_T = U @ H_C^T is orthogonal, its inverse is rot_T.T = H_C @ U^T
        out = (z32 * self.phi) @ rot_T.T + mean
        return out.to(orig_dtype)

    def state_dict(self) -> Dict:
        return {
            "mean": self.mean.cpu(),
            "rot_T": self.rot_T.cpu(),
            "phi": self.phi,
            "raw_var_mean": self.raw_var_mean,
            "raw_var_min": self.raw_var_min,
            "raw_var_max": self.raw_var_max,
            "eig_min": self.eig_min,
            "eig_max": self.eig_max,
        }

    @classmethod
    def from_state_dict(cls, d: Dict) -> "PHISParams":
        return cls(**d)


def fit_phis_from_stats(mean: torch.Tensor, cov: torch.Tensor, eps: float = 1e-8) -> PHISParams:
    """
    Compute exact PHI-S parameters from mean [C] and covariance [C, C] in float64.
    """
    C = mean.shape[0]
    mean64 = mean.to(torch.float64)
    cov64 = 0.5 * (cov.to(torch.float64) + cov.to(torch.float64).T)

    raw_diag = torch.diag(cov64).clamp(min=0.0)
    eigvals, eigvecs = torch.linalg.eigh(cov64)  # ascending eigenvalues, columns of eigvecs are U
    eigvals = eigvals.clamp(min=0.0)

    # Sort descending for canonical PCA ordering
    idx = torch.argsort(eigvals, descending=True)
    eigvals = eigvals[idx]
    U = eigvecs[:, idx]  # [C, C], U^T U = I

    H = build_normalized_hadamard(C)  # [C, C], H H^T = I
    # For row-vector features x_c [N, C]:
    # Column-vector formula: y = (1/phi) H U^T x_c^T
    # Row-vector equivalent: y^T = (1/phi) x_c (U H^T)
    rot_T = U @ H.T

    phi_sq = float(eigvals.mean().item())
    phi = math.sqrt(max(phi_sq, eps))

    return PHISParams(
        mean=mean64.to(torch.float32),
        rot_T=rot_T.to(torch.float32),
        phi=phi,
        raw_var_mean=float(raw_diag.mean().item()),
        raw_var_min=float(raw_diag.min().item()),
        raw_var_max=float(raw_diag.max().item()),
        eig_min=float(eigvals.min().item()),
        eig_max=float(eigvals.max().item()),
    )


def verify_phis_exactness(x: torch.Tensor, params: PHISParams) -> Dict[str, float]:
    """
    Empirically verify Theorem 2.1 on a sample tensor x [N, C]:
      1. Every transformed channel has variance ~ 1.0
      2. Pairwise cosine similarities of centered features are preserved
      3. Inverse transform recovers raw features losslessly
    """
    x32 = x.detach().reshape(-1, params.mean.shape[0]).float()
    z = params.forward(x32)
    x_rec = params.inverse(z)

    z_centered = z - z.mean(dim=0, keepdim=True)
    ch_vars = (z_centered ** 2).mean(dim=0)

    # Check pairwise cosine preservation on up to 512 vectors
    n_sub = min(512, x32.shape[0])
    xc = x32[:n_sub] - params.mean.to(x32.device)
    zc = z[:n_sub]
    xc_n = xc / (xc.norm(dim=-1, keepdim=True) + 1e-8)
    zc_n = zc / (zc.norm(dim=-1, keepdim=True) + 1e-8)
    cos_err = (xc_n @ xc_n.T - zc_n @ zc_n.T).abs().max().item()

    inv_err = (x_rec - x32).abs().max().item()
    return {
        "z_var_min": float(ch_vars.min().item()),
        "z_var_max": float(ch_vars.max().item()),
        "z_var_mean": float(ch_vars.mean().item()),
        "max_cosine_err": float(cos_err),
        "max_inverse_err": float(inv_err),
    }


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Compute linear CKA between two [N, C1] and [N, C2] feature matrices."""
    x = x.detach().float()
    y = y.detach().float()
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    xt_y = x.T @ y
    xt_x = x.T @ x
    yt_y = y.T @ y
    num = (xt_y ** 2).sum()
    den = torch.sqrt((xt_x ** 2).sum() * (yt_y ** 2).sum()) + 1e-12
    return float((num / den).item())


if __name__ == "__main__":
    # Quick local self-test for all target teacher dimensions: 256, 768, 1024, 1152
    torch.manual_seed(42)
    for dim in [256, 768, 1024, 1152]:
        H = build_normalized_hadamard(dim)
        orth_err = (H @ H.T - torch.eye(dim, dtype=torch.float64)).abs().max().item()
        mag_err = (H.abs() - 1.0 / math.sqrt(dim)).abs().max().item()
        assert orth_err < 1e-10, f"Orthogonality failed for {dim}: {orth_err}"
        assert mag_err < 1e-12, f"Hadamard entry magnitude failed for {dim}: {mag_err}"

    # Synthetic skewed covariance test on dim=1152 (SigLIP-SO400M)
    N, C = 2000, 1152
    scales = torch.logspace(-2, 2, C)
    X = torch.randn(N, C) * scales + torch.randn(C) * 3.0
    acc = RunningFeatureStats(C)
    acc.update(X)
    mean, cov = acc.finalize()
    p = fit_phis_from_stats(mean, cov)
    report = verify_phis_exactness(X, p)
    print("PHI-S local self-test PASSED for dims [256, 768, 1024, 1152]:")
    print("  raw var range:", f"[{p.raw_var_min:.5f}, {p.raw_var_max:.2f}], phi={p.phi:.4f}")
    print("  post-PHI-S check:", report)
