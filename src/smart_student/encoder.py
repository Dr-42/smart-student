# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""Learned Front-End Encoder: continuous X -> 64-bit Hamming keys + Hermitian Q(x)."""

import numpy as np
from .workspace import I2, X as X_P, Y as Y_P, Z as Z_P
from .index import pack_signed_to_u64


def bloch_to_hermitian_Q(u: float, phi: float) -> np.ndarray:
    """Exact rank-1 Hermitian projector Q(u, phi) with ||n||_2 = 1 identically."""
    nz = float(np.tanh(u))
    sech_u = float(1.0 / np.cosh(np.clip(u, -20.0, 20.0)))
    nx = sech_u * float(np.cos(phi))
    ny = sech_u * float(np.sin(phi))
    return 0.5 * (I2 + nx * X_P + ny * Y_P + nz * Z_P)


class LearnedFrontendEncoder:
    """Dual-head encoder mapping continuous X -> 64-bit keys (STE) and Hermitian Q(x)."""

    def __init__(self, in_dim: int = 32, hidden: int = 64, key_bits: int = 64, n_concepts: int = 8, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.Wk1 = rng.normal(0.0, np.sqrt(1.0 / in_dim), size=(in_dim, hidden))
        self.bk1 = np.zeros(hidden)
        self.Wk2 = rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, key_bits))
        self.bk2 = np.zeros(key_bits)
        self.Wq1 = rng.normal(0.0, np.sqrt(1.0 / in_dim), size=(in_dim, hidden))
        self.bq1 = np.zeros(hidden)
        self.Wq2 = rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, 2))
        self.bq2 = np.zeros(2)
        self.protos = rng.choice([-1.0, 1.0], size=(n_concepts, key_bits))

    def forward_keys(self, X: np.ndarray):
        hk = np.tanh(X @ self.Wk1 + self.bk1)
        zk = hk @ self.Wk2 + self.bk2
        return hk, zk, np.tanh(2.0 * zk)

    def forward_Q(self, X: np.ndarray):
        hq = np.tanh(X @ self.Wq1 + self.bq1)
        out = hq @ self.Wq2 + self.bq2
        return hq, out[:, 0], out[:, 1]

    def encode_keys(self, X: np.ndarray) -> np.ndarray:
        _, zk, _ = self.forward_keys(X)
        return pack_signed_to_u64(zk)

    def born_probs(self, X: np.ndarray, axiom_bit: int = 1):
        _, u, phi = self.forward_Q(X)
        nz = np.tanh(np.clip(u, -20.0, 20.0))
        p = 0.5 * (1.0 + nz) if axiom_bit == 1 else 0.5 * (1.0 - nz)
        return np.clip(p, 1e-6, 1.0 - 1e-6), u, phi

    def train(self, X_tr: np.ndarray, c_tr: np.ndarray, y_tr: np.ndarray, epochs: int = 240, lr_k: float = 0.20, lr_q: float = 0.25):
        N = len(X_tr)
        for _ in range(epochs):
            hk, zk, k_soft = self.forward_keys(X_tr)
            mean_bit = k_soft.mean(axis=0, keepdims=True)
            grad_k = 2.0 * (k_soft - self.protos[c_tr]) / (N * 64.0) + 0.04 * mean_bit / (N * 64.0)
            grad_zk = grad_k * 2.0 * (1.0 - k_soft ** 2)
            grad_hk = (grad_zk @ self.Wk2.T) * (1.0 - hk ** 2)
            self.Wk2 -= lr_k * (hk.T @ grad_zk)
            self.bk2 -= lr_k * grad_zk.sum(axis=0)
            self.Wk1 -= lr_k * (X_tr.T @ grad_hk)
            self.bk1 -= lr_k * grad_hk.sum(axis=0)

            hq, u, phi = self.forward_Q(X_tr)
            p = 0.5 * (1.0 + np.tanh(np.clip(u, -20.0, 20.0)))
            grad_out = np.zeros((N, 2), dtype=np.float64)
            grad_out[:, 0] = 2.0 * (p - y_tr) / N
            grad_out[:, 1] = 1e-3 * phi / N
            grad_hq = (grad_out @ self.Wq2.T) * (1.0 - hq ** 2)
            self.Wq2 -= lr_q * (hq.T @ grad_out)
            self.bq2 -= lr_q * grad_out.sum(axis=0)
            self.Wq1 -= lr_q * (X_tr.T @ grad_hq)
            self.bq1 -= lr_q * grad_hq.sum(axis=0)
