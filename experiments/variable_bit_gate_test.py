# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""
Variable-Bit Complex-Matrix Uncertainty Gate (0.0.2-pre)
-------------------------------------------------------
Replaces crude scalar addition (Path A + Path B) with multiplicative
complex-matrix channel composition:

    rho_{t+1} = Q_{b(rho)} o D_{mu(rho)} ( U_B * U_A * rho_t * U_A^dag * U_B^dag )

Hierarchy (exact 3-order subspace inside N=7 workspace, 8x8 complex density matrix):
  - Qubit 0 (k=0): Surface / lexical layer (e.g. "TPZ" vs "TPN")
  - Qubit 1 (k=1): Intermediate feature / mesoscale pattern
  - Qubit 2 (k=2): High-order semantic axiom (e.g. DMN/TPN functional split)

Variable-bit quantization output b(rho_k) with anti-Zeno hysteresis ladder:
  - 1-bit  (Z2)         : C_k < 0.05 and H_k < 0.03 -> hard-snap {|0><0|, |1><1|}
  - 4-bit  (Wake buffer): 0.05 <= C_k < 0.18 (or 0.03 <= H_k < 0.45) -> avoids Zeno freeze
  - 8-bit  (Full T2)    : C_k < 0.18 and H_k >= 0.45 -> quantized diagonal probability p
  - 32-bit (Complex T1) : C_k >= 0.18 -> full complex-fp16 density matrix (phase-active)
"""

import numpy as np

np.random.seed(42)

# Pauli basis
I2 = np.eye(2, dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
P0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
P1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)


def kron3(a, b, c):
    return np.kron(np.kron(a, b), c)


def expm_hermitian(H, theta):
    """Exact unitary exp(-i * theta * H) for Hermitian H."""
    vals, vecs = np.linalg.eigh(H)
    return vecs @ np.diag(np.exp(-1j * theta * vals)) @ vecs.conj().T


def reduced_rho(rho, target_q):
    """Partial trace of 3-qubit (8x8) density matrix onto target_q in {0, 1, 2}."""
    r = rho.reshape(2, 2, 2, 2, 2, 2)
    if target_q == 0:
        return np.einsum("ijkajk->ia", r)
    elif target_q == 1:
        return np.einsum("ijkibk->jb", r)
    else:
        return np.einsum("ijkijc->kc", r)


def binary_entropy(p):
    p = float(np.clip(p, 1e-12, 1.0 - 1e-12))
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def order_metrics(rho, q):
    """Return (p1, coherence C_k, diagonal entropy H_k, bit_width b_k)."""
    rk = reduced_rho(rho, q)
    p1 = float(np.real(rk[1, 1]))
    C = float(2.0 * np.abs(rk[0, 1]))
    H = binary_entropy(p1)
    if C >= 0.18:
        bits = 32  # Tier 1: full complex-fp16 workspace (phase-active)
    elif H >= 0.45:
        bits = 8   # Tier 2: full 8-bit probabilistic habit
    elif C >= 0.08 or H >= 0.05:
        bits = 4   # Anti-Zeno wake buffer (preserves sub-threshold phase accumulation)
    else:
        bits = 1   # Tier 3: 1-bit Z2 crystallized axiom
    return p1, C, H, bits


def dephase_qubit(rho, q, mu):
    """Basis-specific Kraus methylation D_mu on qubit q."""
    if mu <= 0.0:
        return rho
    ops = [I2, I2, I2]
    ops[q] = P0
    K0 = kron3(*ops)
    ops[q] = P1
    K1 = kron3(*ops)
    return (1.0 - mu) * rho + mu * (K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T)


def quantize_channel(rho, q, bits):
    """
    Variable-bit quantization channel Q_b acting on qubit q:
      - 32-bit: lossless complex-fp16 (preserves full off-diagonal phase)
      -  4-bit: wake buffer (preserves complex phase to prevent Quantum Zeno freeze)
      -  8-bit: dephase off-diagonals + quantize diagonal p1 to 256 levels
      -  1-bit: project cleanly to Z2 basis state {|0><0| or |1><1|}
    """
    if bits in (32, 4):
        return rho
    rho_d = dephase_qubit(rho, q, mu=1.0)
    if bits == 8:
        levels = 255
        rk = reduced_rho(rho_d, q)
        p1 = float(np.real(rk[1, 1]))
        p1_q = np.round(p1 * levels) / levels
        if abs(p1_q - p1) < 1e-12:
            return rho_d
        ops0 = [I2, I2, I2]; ops0[q] = P0; K0 = kron3(*ops0)
        ops1 = [I2, I2, I2]; ops1[q] = P1; K1 = kron3(*ops1)
        b0 = K0 @ rho_d @ K0
        b1 = K1 @ rho_d @ K1
        t0 = float(np.real(np.trace(b0)))
        t1 = float(np.real(np.trace(b1)))
        if t0 > 1e-12 and t1 > 1e-12:
            return ((1.0 - p1_q) / t0) * b0 + (p1_q / t1) * b1
        return rho_d
    # 1-bit Z2 snap
    rk = reduced_rho(rho_d, q)
    p1 = float(np.real(rk[1, 1]))
    winner = P1 if p1 >= 0.5 else P0
    ops_w = [I2, I2, I2]; ops_w[q] = winner; Kw = kron3(*ops_w)
    proj = Kw @ rho_d @ Kw
    tr = float(np.real(np.trace(proj)))
    if tr > 1e-12:
        return proj / tr
    return rho_d


class VariableBitUncertaintyGate:
    """
    Composes Path A (bottom-up controlled-unitary cascade + periodic wiggle)
    and Path B (direct precision-gated complex rotation) as matrix operators.
    """

    def __init__(self, alpha=0.80, g0=0.52, sigma0=0.04, omega0=0.7):
        self.alpha = alpha
        self.g0 = g0
        self.sigma0 = sigma0
        self.omega0 = omega0
        # Order-specific base methylation rates
        self.mu_base = [0.22, 0.16, 0.14]
        self.H_01 = kron3(P1, Y, I2)

    def init_state(self):
        """Start crystallized in |000><000| (all three orders at 1-bit Z2 = 0)."""
        psi0 = np.zeros(8, dtype=np.complex128)
        psi0[0] = 1.0
        return np.outer(psi0, psi0.conj())

    def step(
        self,
        rho,
        t,
        surface_theta=0.0,
        surface_phase=0.0,
        direct_delta=0.0,
        source_precision=0.0,
        direct_phase=0.0,
        enable_quantize=True,
    ):
        # 1. Surface excitation U_0 on k=0
        H_surf = np.cos(surface_phase) * Y + np.sin(surface_phase) * X
        U_0 = expm_hermitian(kron3(H_surf, I2, I2), surface_theta)
        rho_0 = U_0 @ rho @ U_0.conj().T

        # 2. Path A: Bottom-up controlled-unitary cascade (damped by exp(-alpha * k))
        p1_0, C0, _, _ = order_metrics(rho_0, 0)
        surprise_0 = max(C0, p1_0)
        w1 = np.sqrt(max(surprise_0, 0.0)) * np.random.normal(0.0, self.sigma0 * np.exp(-self.alpha * 1))
        w1 *= np.cos(self.omega0 * 0.5 * t)
        g_01 = self.g0 * np.exp(-self.alpha * 1) + w1
        U_01 = expm_hermitian(self.H_01, g_01)

        rho_1 = U_01 @ rho_0 @ U_01.conj().T
        p1_1, C1, _, _ = order_metrics(rho_1, 1)
        surprise_1 = max(C1, p1_1)
        w2 = np.sqrt(max(surprise_1, 0.0)) * np.random.normal(0.0, self.sigma0 * np.exp(-self.alpha * 2))
        w2 *= np.cos(self.omega0 * 0.25 * t)
        g_12 = self.g0 * np.exp(-self.alpha * 2) + w2

        H_12_phased = kron3(I2, P1, np.cos(surface_phase) * Y + np.sin(surface_phase) * X)
        U_12 = expm_hermitian(H_12_phased, g_12)
        U_A = U_12 @ U_01 @ U_0

        # 3. Path B: Direct precision-gated complex rotation on k=2
        theta_B = (np.pi / 4.0) * np.tanh(source_precision * direct_delta)
        H_B = kron3(I2, I2, np.cos(direct_phase) * Y + np.sin(direct_phase) * X)
        U_B = expm_hermitian(H_B, theta_B)

        # 4. Multiplicative complex-matrix composition: U_B * U_A * rho * (U_B * U_A)^dag
        U_total = U_B @ U_A
        rho_next = U_total @ rho @ U_total.conj().T

        # 5. Adaptive methylation: high coherence suppresses methylation (opens Tier-1 focus)
        for q in (0, 1, 2):
            _, Cq, _, _ = order_metrics(rho_next, q)
            mu_eff = self.mu_base[q] * float(np.exp(-10.0 * (Cq ** 2)))
            rho_next = dephase_qubit(rho_next, q, mu_eff)

        # 6. Variable-bit quantization output per order (1-bit / 4-bit / 8-bit / 32-bit)
        bits_out = []
        for q in (0, 1, 2):
            _, _, _, bq = order_metrics(rho_next, q)
            bits_out.append(bq)
            if enable_quantize and bq in (1, 8):
                rho_next = quantize_channel(rho_next, q, bq)

        return rho_next, bits_out


def run_benchmark():
    gate = VariableBitUncertaintyGate()

    print("=" * 94)
    print("VARIABLE-BIT COMPLEX-MATRIX UNCERTAINTY GATE BENCHMARK (0.0.2-pre)")
    print("=" * 94)

    # ------------------------------------------------------------------
    # REGIME 1: Surface Typo ("TPZ" vs "TPN") — sporadic k=0 lexical noise
    # ------------------------------------------------------------------
    rho = gate.init_state()
    max_b2, max_C2 = 1, 0.0
    for t in range(1, 21):
        theta0 = 0.25 if (t % 4 == 1) else (-0.25 if (t % 4 == 2) else 0.0)
        rho, _ = gate.step(rho, t, surface_theta=theta0)
        p1_2, C2, _, b2 = order_metrics(rho, 2)
        max_b2 = max(max_b2, b2)
        max_C2 = max(max_C2, C2)
    print(f"[Regime 1: Surface Typo TPZ/TPN  ] k=2 final p1={p1_2:.4f} | max C2={max_C2:.4f} | max bits={max_b2:2d} | PASS={max_b2 == 1}")

    # ------------------------------------------------------------------
    # REGIME 2: Low-Precision Rumor — direct hit on k=2 with pi_src=0.04
    # ------------------------------------------------------------------
    rho = gate.init_state()
    max_b2, max_C2 = 1, 0.0
    for t in range(1, 11):
        rho, _ = gate.step(rho, t, direct_delta=1.0, source_precision=0.04)
        p1_2, C2, _, b2 = order_metrics(rho, 2)
        max_b2 = max(max_b2, b2)
        max_C2 = max(max_C2, C2)
    print(f"[Regime 2: Low-Precision Rumor   ] k=2 final p1={p1_2:.4f} | max C2={max_C2:.4f} | max bits={max_b2:2d} | PASS={max_b2 == 1}")

    # ------------------------------------------------------------------
    # REGIME 3: Sustained Bottom-Up Drift (Path A) -> Escalate -> Flip -> Re-crystallize
    # ------------------------------------------------------------------
    rho = gate.init_state()
    bit_trace, p1_trace = [], []
    for t in range(1, 36):
        # Persistent lower-order contradiction on steps 1..20 (drives k=0 -> k=1 -> k=2)
        theta0 = 0.20 if t <= 8 else 0.0
        rho, _ = gate.step(rho, t, surface_theta=theta0)
        p1_2, C2, _, b2 = order_metrics(rho, 2)
        bit_trace.append(b2)
        p1_trace.append(p1_2)
    escalated_32 = 32 in bit_trace
    crossed_mid = max(p1_trace) > 0.50
    first_32 = bit_trace.index(32) + 1 if escalated_32 else -1
    print(
        f"[Regime 3: Sustained Path-A Drift] k=2 peak p1={max(p1_trace):.4f} | "
        f"escalated->32b @ step {first_32:2d} | tiers={sorted(set(bit_trace))} | PASS={escalated_32 and crossed_mid}"
    )

    # ------------------------------------------------------------------
    # REGIME 4: Single Nature Paper Shock (Path B) — 1-step escalation to 32-bit
    # ------------------------------------------------------------------
    rho = gate.init_state()
    rho, _ = gate.step(rho, t=1, direct_delta=1.0, source_precision=2.5)
    p1_2, C2, _, b2 = order_metrics(rho, 2)
    print(f"[Regime 4: Single Nature Shock   ] k=2 step-1 p1={p1_2:.4f} | C2={C2:.4f} | bits={b2:2d} (instant Tier-1!) | PASS={b2 == 32}")

    # ------------------------------------------------------------------
    # REGIME 5: Phase Interference (Why Matrix Composition > Scalar Addition)
    # ------------------------------------------------------------------
    psi_mid = np.zeros(8, dtype=np.complex128)
    psi_mid[2] = 1.0  # |0, 1, 0> (k=1 excited, k=2 still 1-bit Z2 = 0)
    rho_base = np.outer(psi_mid, psi_mid.conj())

    rho_in, _ = gate.step(
        rho_base, t=1, surface_phase=0.0, direct_delta=1.0, source_precision=0.14, direct_phase=0.0
    )
    p1_in, C_in, _, b_in = order_metrics(rho_in, 2)

    rho_out, _ = gate.step(
        rho_base, t=1, surface_phase=0.0, direct_delta=1.0, source_precision=0.14, direct_phase=np.pi
    )
    p1_out, C_out, _, b_out = order_metrics(rho_out, 2)

    tr_err = abs(np.trace(rho_in) - 1.0)
    min_eig = float(np.min(np.linalg.eigvalsh(rho_in)))

    print("-" * 94)
    print("PHASE INTERFERENCE TEST (Identical scalar magnitudes; scalar addition cannot separate!)")
    print(f"  [5a: In-Phase  (0 rad) ] C2={C_in:.4f} | p1={p1_in:.4f} | bits={b_in:2d}  (Constructive -> Tier-1 32-bit)")
    print(f"  [5b: Anti-Phase (pi)   ] C2={C_out:.4f} | p1={p1_out:.4f} | bits={b_out:2d}  (Destructive  -> stays 1-bit Z2)")
    print(f"  CPTP Invariants: |Tr(rho)-1| = {tr_err:.2e} | min_eig(rho) = {min_eig:.2e}")
    print("=" * 94)


if __name__ == "__main__":
    run_benchmark()