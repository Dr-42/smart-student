# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""
0.0.3 Milestone 4: Popperian Negative-Axiom 1-Bit Pruning Masks
---------------------------------------------------------------
Eliminates falsified hypotheses via exact N=7 projective operators
Pi_{not j} = I_16 - |j><j| on qubits 3..6 without overwriting surviving
hypotheses, backed by a bit-packed 1-bit Tier-3 negative-axiom mask.
"""

from __future__ import annotations
import numpy as np

from .workspace import WorkspaceN7, expm_hermitian, kron3, I2, Y, P1, order_metrics


class PopperianHypothesisSpace:
    """
    Exact N=7 (128x128) Popperian elimination workspace for up to 16 active
    paged hypotheses (qubits 3..6), gated by the 3-order VariableBitUncertaintyGate
    (qubits 0..2) and crystallized into a 1-bit negative-axiom mask.
    """

    def __init__(self, n_hypotheses: int = 16):
        if not (2 <= n_hypotheses <= 16):
            raise ValueError("Active N=7 Tier-1 page supports 2..16 hypotheses (4 concept qubits).")
        self.n_hypotheses = n_hypotheses
        # 1-bit negative-axiom mask: 0 = alive/unfalsified, 1 = falsified dead-end
        self.neg_mask = np.zeros(n_hypotheses, dtype=np.uint8)
        self.gate_rhos: list[np.ndarray | None] = [None] * n_hypotheses
        self.rumors_blocked = 0
        self.rescues = 0

        # Gate operators on qubits 0..2
        self.alpha, self.g0 = 0.72, 0.70
        self.mu_base = [0.22, 0.16, 0.14]
        self.H_01 = kron3(P1, Y, I2)
        self.H_12 = kron3(I2, P1, Y)
        self.H_surf = kron3(Y, I2, I2)
        self.H_B = kron3(I2, I2, Y)
        self.U_01 = expm_hermitian(self.H_01, self.g0 * np.exp(-self.alpha * 1))
        self.U_12 = expm_hermitian(self.H_12, self.g0 * np.exp(-self.alpha * 2))

        self.ws = WorkspaceN7()
        self._zero_gate_rho = WorkspaceN7().rho.copy()
        self._init_uniform_superposition()

    def _init_uniform_superposition(self) -> None:
        """Prepare |000>_gate (x) (1/sqrt(M)) sum_{h=0}^{M-1} |h>_concept."""
        psi = np.zeros(128, dtype=np.complex128)
        amp = 1.0 / np.sqrt(float(self.n_hypotheses))
        # Gate register = |000> occupies indices 0..15 of the 128-dim state
        psi[: self.n_hypotheses] = amp
        self.ws.rho = np.outer(psi, psi.conj())

    def _gate_step(self, rho_in: np.ndarray, surf_th: float = 0.0, direct_d: float = 0.0, pi_src: float = 0.0):
        gws = WorkspaceN7()
        gws.rho = rho_in.copy()
        U_0 = expm_hermitian(self.H_surf, surf_th) if surf_th > 0 else np.eye(8, dtype=np.complex128)
        theta_B = (np.pi / 4.0) * np.tanh(pi_src * direct_d)
        U_B = expm_hermitian(self.H_B, theta_B) if theta_B > 0 else np.eye(8, dtype=np.complex128)
        gws.apply_subspace_unitary(U_B @ self.U_12 @ self.U_01 @ U_0, [0, 1, 2])
        for q in (0, 1, 2):
            _, Cq, _, _ = order_metrics(gws.partial_trace_single(q))
            mu_eff = self.mu_base[q] * float(np.exp(-10.0 * (Cq ** 2)))
            gws.dephase_qubit(q, mu_eff)
        for q in (0, 1, 2):
            _, _, _, bq = order_metrics(gws.partial_trace_single(q))
            if bq == 1:
                gws.snap_z2(q)
            elif bq == 8:
                gws.dephase_qubit(q, 1.0)
        m0 = order_metrics(gws.partial_trace_single(0))
        m1 = order_metrics(gws.partial_trace_single(1))
        m2 = order_metrics(gws.partial_trace_single(2))
        return gws.rho, (m0[3], m1[3], m2)

    def _apply_popperian_projector(self, hyp_idx: int) -> None:
        """
        Apply exact projective elimination Pi_{not j} = I_16 - |j><j| on qubits 3..6
        and renormalize, preserving all relative phases/amplitudes of survivors.
        """
        t = self.ws.rho.reshape(8, 16, 8, 16)
        t[:, hyp_idx, :, :] = 0.0
        t[:, :, :, hyp_idx] = 0.0
        rho_new = t.reshape(128, 128)
        tr = float(np.real(np.trace(rho_new)))
        if tr > 1e-12:
            self.ws.rho = rho_new / tr

    def _rebuild_superposition_from_mask(self) -> None:
        """Re-prepare coherent uniform superposition over all currently unmasked survivors."""
        alive = np.flatnonzero(self.neg_mask == 0)
        if len(alive) == 0:
            return
        psi = np.zeros(128, dtype=np.complex128)
        psi[alive] = 1.0 / np.sqrt(float(len(alive)))
        self.ws.rho = np.outer(psi, psi.conj())

    def probabilities(self) -> np.ndarray:
        """Exact Born-rule probabilities P(h) over the 4 concept qubits (0..n_hypotheses-1)."""
        t = self.ws.rho.reshape(8, 16, 8, 16)
        rho_c = np.einsum("aiaj->ij", t)
        return np.real(np.diag(rho_c))[: self.n_hypotheses]

    def trace_error(self) -> float:
        return abs(float(np.real(np.trace(self.ws.rho))) - 1.0)

    def falsify(self, hyp_idx: int, source_precision: float = 2.0) -> str:
        """
        Submit a falsification experiment against `hyp_idx`.
        Must clear the VariableBitUncertaintyGate before crystallizing into the 1-bit
        negative-axiom mask and firing Pi_{not j}.
        """
        if self.neg_mask[hyp_idx] == 1:
            return f"ALREADY_PRUNED(h={hyp_idx})"
        # Protect last surviving hypothesis unless overturned externally
        if int(np.sum(self.neg_mask == 0)) <= 1:
            return f"LAST_SURVIVOR_GUARD(h={hyp_idx})"

        rho_cur = self.gate_rhos[hyp_idx] if self.gate_rhos[hyp_idx] is not None else self._zero_gate_rho.copy()
        if source_precision >= 1.5:
            rho_next, (b0, b1, (_, C2, _, b2)) = self._gate_step(rho_cur, direct_d=1.0, pi_src=source_precision)
        elif source_precision >= 0.25:
            rho_next, (b0, b1, (_, C2, _, b2)) = self._gate_step(rho_cur, surf_th=0.52)
        else:
            rho_next, (b0, b1, (_, C2, _, b2)) = self._gate_step(rho_cur, direct_d=1.0, pi_src=source_precision)

        if b2 == 32:
            self.neg_mask[hyp_idx] = 1
            self.gate_rhos[hyp_idx] = None
            self._apply_popperian_projector(hyp_idx)
            return f"PRUNED_Z2(h={hyp_idx}, C2={C2:.2f}, alive={int(np.sum(self.neg_mask==0))})"
        elif max(b0, b1, b2) >= 4:
            self.gate_rhos[hyp_idx] = rho_next
            return f"WAKE_DOUBT(h={hyp_idx}, k0={b0}b/k1={b1}b/k2={b2}b)"
        else:
            self.gate_rhos[hyp_idx] = None
            self.rumors_blocked += 1
            return f"BLOCKED_RUMOR(h={hyp_idx}, stayed=1b)"

    def rescue(self, hyp_idx: int, source_precision: float = 2.5) -> str:
        """
        Path-B paradigm rescue: if a prior falsification is itself retracted
        (e.g., faulty experimental apparatus), unlock the 1-bit negative axiom.
        """
        if self.neg_mask[hyp_idx] == 0:
            return f"ALREADY_ALIVE(h={hyp_idx})"
        _, (_, _, (_, C2, _, b2)) = self._gate_step(
            self._zero_gate_rho.copy(), direct_d=1.0, pi_src=source_precision
        )
        if b2 == 32:
            self.neg_mask[hyp_idx] = 0
            self.gate_rhos[hyp_idx] = None
            self.rescues += 1
            self._rebuild_superposition_from_mask()
            return f"RESCUED_Z2(h={hyp_idx}, C2={C2:.2f}, alive={int(np.sum(self.neg_mask==0))})"
        self.rumors_blocked += 1
        return f"BLOCKED_RESCUE(h={hyp_idx}, stayed=1b)"

    def dmn_propose(self, rng: np.random.Generator) -> int:
        """DMN (m_t=0) proposes strictly from unmasked survivors (0% dead-end repeats)."""
        alive = np.flatnonzero(self.neg_mask == 0)
        return int(rng.choice(alive))


class PackedNegativeAxiomMask:
    """
    Tier-3 bit-packed 1-bit Popperian negative-axiom mask for million-scale
    hypothesis spaces (125 KB per 1,000,000 falsified dead-ends).
    """

    def __init__(self, n_hypotheses: int):
        self.n_hypotheses = n_hypotheses
        self.bits = np.zeros((n_hypotheses + 7) // 8, dtype=np.uint8)

    def mark_falsified(self, idx: int) -> None:
        self.bits[idx >> 3] |= np.uint8(1 << (idx & 7))

    def unmark(self, idx: int) -> None:
        self.bits[idx >> 3] &= np.uint8(0xFF ^ (1 << (idx & 7)))

    def is_falsified(self, idx: int) -> bool:
        return bool((self.bits[idx >> 3] >> (idx & 7)) & 1)

    def memory_bytes(self) -> int:
        return int(self.bits.nbytes)
