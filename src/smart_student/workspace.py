# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""Tier 1: Exact fixed N=7 (128x128) complex density-matrix workspace."""

import numpy as np

I2 = np.eye(2, dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
P0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
P1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)


def kron3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return np.kron(np.kron(a, b), c)


def expm_hermitian(H: np.ndarray, theta: float) -> np.ndarray:
    """Exact unitary exp(-i * theta * H) for Hermitian matrix H."""
    vals, vecs = np.linalg.eigh(H)
    return vecs @ np.diag(np.exp(-1j * theta * vals)) @ vecs.conj().T


def binary_entropy(p: float) -> float:
    p = float(np.clip(p, 1e-12, 1.0 - 1e-12))
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def order_metrics(rho_2x2: np.ndarray) -> tuple[float, float, float, int]:
    """Return (p1, coherence C, diagonal entropy H, variable bit-width b in {1,4,8,32})."""
    p1 = float(np.real(rho_2x2[1, 1]))
    C = float(2.0 * np.abs(rho_2x2[0, 1]))
    H = binary_entropy(p1)
    if C >= 0.18:
        bits = 32  # Tier 1: full complex-fp16 (phase-active)
    elif H >= 0.45:
        bits = 8   # Tier 2: 8-bit probabilistic habit
    elif C >= 0.08 or H >= 0.05:
        bits = 4   # Tier 2: 4-bit anti-Zeno wake buffer
    else:
        bits = 1   # Tier 3: 1-bit Z2 crystallized axiom
    return p1, C, H, bits


class WorkspaceN7:
    """
    Exact 7-qubit (128x128) complex density-matrix workspace (64 KB in complex-fp16).
      - Qubits 0, 1, 2: 3-order Variable-Bit Uncertainty Gate register
      - Qubits 3, 4, 5, 6: 4 paged active working-concept slots
    """

    def __init__(self):
        self.reset()

    def reset(self, basis_index: int = 0) -> None:
        psi = np.zeros(128, dtype=np.complex128)
        psi[basis_index] = 1.0
        self.rho = np.outer(psi, psi.conj())

    def apply_subspace_unitary(self, U_sub: np.ndarray, qubits: list[int]) -> np.ndarray:
        """Apply an exact k-qubit unitary U_sub onto `qubits` in-place and return rho."""
        k = len(qubits)
        if qubits == [0, 1, 2]:
            t = self.rho.reshape(8, 16, 8, 16)
            self.rho = np.einsum("ia,abcd,kc->ibkd", U_sub, t, U_sub.conj()).reshape(128, 128)
            return self.rho
        other = [q for q in range(7) if q not in qubits]
        perm = list(qubits) + other
        inv_perm = np.argsort(perm)
        t = self.rho.reshape([2] * 14)
        axes = perm + [p + 7 for p in perm]
        t = np.transpose(t, axes).reshape(1 << k, 1 << (7 - k), 1 << k, 1 << (7 - k))
        t = np.einsum("ia,abcd,kc->ibkd", U_sub, t, U_sub.conj())
        t = t.reshape([2] * 14)
        inv_axes = list(inv_perm) + [int(p) + 7 for p in inv_perm]
        self.rho = np.transpose(t, inv_axes).reshape(128, 128)
        return self.rho

    def partial_trace_single(self, q: int) -> np.ndarray:
        """Exact 2x2 reduced density matrix of qubit q."""
        t = self.rho.reshape([2] * 14)
        other = [i for i in range(7) if i != q]
        perm = [q] + other
        axes = perm + [p + 7 for p in perm]
        return np.einsum("aibi->ab", np.transpose(t, axes).reshape(2, 64, 2, 64))

    def qubit_metrics(self, q: int) -> tuple[float, float, float, int]:
        return order_metrics(self.partial_trace_single(q))

    def dephase_qubit(self, q: int, mu: float) -> np.ndarray:
        """Basis-specific Kraus methylation D_mu on qubit q."""
        if mu <= 0.0:
            return self.rho
        other = [i for i in range(7) if i != q]
        perm = [q] + other
        inv_perm = np.argsort(perm)
        t = np.transpose(self.rho.reshape([2] * 14), perm + [p + 7 for p in perm]).reshape(2, 64, 2, 64)
        t[0, :, 1, :] *= (1.0 - mu)
        t[1, :, 0, :] *= (1.0 - mu)
        inv_axes = list(inv_perm) + [int(p) + 7 for p in inv_perm]
        self.rho = np.transpose(t.reshape([2] * 14), inv_axes).reshape(128, 128)
        return self.rho

    def snap_z2(self, q: int) -> np.ndarray:
        """Hard-project qubit q onto its dominant 1-bit Z2 eigenstate {|0><0| or |1><1|}."""
        self.dephase_qubit(q, 1.0)
        rk = self.partial_trace_single(q)
        winner = 1 if float(np.real(rk[1, 1])) >= 0.5 else 0
        other = [i for i in range(7) if i != q]
        perm = [q] + other
        inv_perm = np.argsort(perm)
        t = np.transpose(self.rho.reshape([2] * 14), perm + [p + 7 for p in perm]).reshape(2, 64, 2, 64)
        loser = 1 - winner
        t[loser, :, :, :] = 0.0
        t[:, :, loser, :] = 0.0
        inv_axes = list(inv_perm) + [int(p) + 7 for p in inv_perm]
        out = np.transpose(t.reshape([2] * 14), inv_axes).reshape(128, 128)
        tr = float(np.real(np.trace(out)))
        if tr > 1e-12:
            self.rho = out / tr
        return self.rho

    def cptp_invariants(self) -> tuple[float, float]:
        """Return (|Tr(rho) - 1|, min_eigenvalue(rho))."""
        tr_err = abs(float(np.real(np.trace(self.rho))) - 1.0)
        min_eig = float(np.min(np.linalg.eigvalsh(self.rho)))
        return tr_err, min_eig
