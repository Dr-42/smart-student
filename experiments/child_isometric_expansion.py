# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

#!/usr/bin/env python3
"""
0.0.1-pre Live Simulation: Child Learns Base-2 via Isometric Wire Expansion
----------------------------------------------------------------------------
Demonstrates the complete Contraction <-> Decompression <-> Expansion lifecycle:
  Stage 1 (1-qubit child, C^2):
    Learns '1+1 = 2' via Lie-algebra gradient descent on U(2), then methylates
    (dephasing D_mu: 32-bit complex-fp16 -> 1-bit Z2). '1+1 = 10' is 100% false.
  Stage 2 (Irreducible contradiction + Held-Out Noise Control):
    Training introduces '1+1 = 10' (base-2) alongside '1+1 = 2' (base-10).
    CoT demethylates (1-bit -> 32-bit) and attempts U(2) optimization, hitting
    the exact C^2 floor: joint surprise = ln(2) = 0.6931 nats.
    Control check: held-out cross-entropy gain rejects pure random noise (<= 0
    out-of-sample gain -> keep 8-bit probabilistic) and accepts true base-2
    (+0.69 nats held-out gain -> trigger isometry V).
  Stage 3 (Isometric Expansion V: C^2 -> C^2_base ⊗ C^2_answer, V'V = I_2):
    Lifts the intact child truth into the base-10 sector, opens a plastic base-2
    sector, and learns a U(4) coupling via Lie-algebra gradient descent.
  Stage 4 (Re-methylation):
    Both sectors crystallize back to 1-bit Z2 (2 bits total, ~0.0000 nats).
"""

import numpy as np
from scipy.linalg import expm

# ---------------------------------------------------------------------------
# 1. Primitives: Pauli generators, projectors, surprise, and dephasing
# ---------------------------------------------------------------------------

ket0 = np.array([1.0, 0.0], dtype=np.complex128)  # "10"
ket1 = np.array([0.0, 1.0], dtype=np.complex128)  # "2"
I2   = np.eye(2, dtype=np.complex128)

SIGMA_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)

def proj(v: np.ndarray) -> np.ndarray:
    return np.outer(v, v.conj())

Q_10 = proj(ket0)  # Question projector: "is answer '10'?"
Q_2  = proj(ket1)  # Question projector: "is answer '2'?"

def truth_prob(Q: np.ndarray, rho: np.ndarray) -> float:
    return float(np.real(np.trace(Q @ rho)))

def surprise(Q: np.ndarray, rho: np.ndarray, eps: float = 1e-12) -> float:
    return -float(np.log(max(truth_prob(Q, rho), eps)))

def dephase_2x2(rho: np.ndarray, mu: float) -> np.ndarray:
    """Dephasing channel D_mu on a 2x2 density matrix."""
    out = rho.copy()
    out[0, 1] *= (1.0 - mu)
    out[1, 0] *= (1.0 - mu)
    return out

def storage_tier_2x2(rho: np.ndarray):
    coh = abs(rho[0, 1])
    p0  = float(np.real(rho[0, 0]))
    if coh < 1e-4 and (p0 > 1.0 - 1e-4 or p0 < 1e-4):
        return 1, "1-bit Z2 (methylated)"
    if coh < 1e-4:
        return 8, "8-bit real (probabilistic)"
    return 32, "32-bit complex-fp16 (plastic)"

def su2_unitary(params: np.ndarray) -> np.ndarray:
    H = params[0] * SIGMA_X + params[1] * SIGMA_Y + params[2] * SIGMA_Z
    return expm(-1j * H)

def learn_su2(rho_init: np.ndarray, target_Qs: list, steps: int = 120, lr: float = 0.25):
    """Optimize U in SU(2) via finite-difference Lie-algebra descent on mean surprise."""
    params = np.zeros(3, dtype=np.float64)
    eps = 1e-5
    for _ in range(steps):
        U = su2_unitary(params)
        rho = U @ rho_init @ U.conj().T
        loss = np.mean([surprise(Q, rho) for Q in target_Qs])
        grad = np.zeros(3)
        for k in range(3):
            p_plus = params.copy(); p_plus[k] += eps
            U_p = su2_unitary(p_plus)
            rho_p = U_p @ rho_init @ U_p.conj().T
            loss_p = np.mean([surprise(Q, rho_p) for Q in target_Qs])
            grad[k] = (loss_p - loss) / eps
        params -= lr * grad
    U_final = su2_unitary(params)
    rho_final = U_final @ rho_init @ U_final.conj().T
    final_loss = float(np.mean([surprise(Q, rho_final) for Q in target_Qs]))
    return U_final, rho_final, final_loss

# ---------------------------------------------------------------------------
# 2. Isometric Expansion V: C^2 -> C^2_base ⊗ C^2_answer
# ---------------------------------------------------------------------------

def isometric_expand(rho_1q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact isometry V = |1>_base ⊗ I_2 (shape 4x2, V'V = I_2).
    Lifts the existing 1-qubit child state into the base-10 sector (|1>_base)
    with zero distortion, and initializes the newly spawned orthogonal base-2
    sector (|0>_base) with a naive plastic state (50/50 coherent superposition).
    """
    V = np.kron(ket1.reshape(2, 1), I2)  # 4x2 isometry
    assert np.linalg.norm(V.conj().T @ V - I2) < 1e-12, "V must satisfy V'V = I_2"

    rho_lifted = V @ rho_1q @ V.conj().T
    psi_naive_b2 = np.kron(ket0, (ket0 + np.exp(0.7j) * ket1) / np.sqrt(2.0))
    rho_expanded = 0.5 * rho_lifted + 0.5 * proj(psi_naive_b2)
    return V, rho_expanded

def sector_block(rho_2q: np.ndarray, sector: str) -> np.ndarray:
    s = slice(0, 2) if sector == "base2" else slice(2, 4)
    b = rho_2q[s, s]
    return b / np.real(np.trace(b))

def methylate_sector_2q(rho_2q: np.ndarray, sector: str, mu: float) -> np.ndarray:
    out = rho_2q.copy()
    i, j = (0, 1) if sector == "base2" else (2, 3)
    out[i, j] *= (1.0 - mu)
    out[j, i] *= (1.0 - mu)
    other = (2, 3) if sector == "base2" else (0, 1)
    for a in (i, j):
        for b in other:
            out[a, b] *= np.sqrt(1.0 - mu)
            out[b, a] *= np.sqrt(1.0 - mu)
    return out

def learn_sector_u4(rho_2q: np.ndarray, sector: str, Q_target_2x2: np.ndarray,
                    steps: int = 120, lr: float = 0.25):
    """Learn a sector-local U(4) gate via SU(2) Lie-algebra descent without touching the other sector."""
    b_init = sector_block(rho_2q, sector)
    U_loc, _, loss = learn_su2(b_init, [Q_target_2x2], steps=steps, lr=lr)
    if sector == "base2":
        U4 = np.kron(proj(ket0), U_loc) + np.kron(proj(ket1), I2)
    else:
        U4 = np.kron(proj(ket0), I2) + np.kron(proj(ket1), U_loc)
    assert np.linalg.norm(U4.conj().T @ U4 - np.eye(4)) < 1e-12
    rho_new = U4 @ rho_2q @ U4.conj().T
    return U4, rho_new, loss

def heldout_compression_gain(y_tr, c_tr, y_te, c_te, floor_loss: float, eps: float = 1e-6) -> float:
    """
    Out-of-sample cross-entropy drop from conditioning on candidate wire c.
    Prevents spawning junk wires on finite-sample noise (where in-sample MI > 0).
    """
    probs = {}
    for cv in (0, 1):
        sub = y_tr[c_tr == cv]
        # Laplace-smoothed empirical probability from training split
        probs[cv] = (np.sum(sub) + 0.5) / (len(sub) + 1.0)
    ce_te = 0.0
    for y_i, c_i in zip(y_te, c_te):
        p = probs[int(c_i)] if y_i == 1 else (1.0 - probs[int(c_i)])
        ce_te -= np.log(max(p, eps))
    ce_te /= len(y_te)
    return float(floor_loss - ce_te)

# ---------------------------------------------------------------------------
# 3. Run the 4-stage lifecycle + held-out noise control
# ---------------------------------------------------------------------------

def main():
    print("=== 0.0.1-pre Simulation: Contraction <-> Isometric Expansion ===\n")

    # Stage 1: Child starts in 1-qubit space C^2 (naive, unmethylated)
    psi_child = (ket0 + np.exp(0.9j) * ket1) / np.sqrt(2.0)
    rho_1q = proj(psi_child)
    bits0, mode0 = storage_tier_2x2(rho_1q)
    print(f"[Stage 1: Child in C^2] Initial state: P('2')={truth_prob(Q_2, rho_1q):.4f} | {bits0} bits ({mode0})")

    _, rho_1q, loss_s1 = learn_su2(rho_1q, [Q_2], steps=100, lr=0.3)
    rho_1q_meth = dephase_2x2(rho_1q, mu=1.0)
    bits1, mode1 = storage_tier_2x2(rho_1q_meth)
    print(f"  After learning '1+1=2' + methylating (mu=1.0):")
    print(f"    P('2')={truth_prob(Q_2, rho_1q_meth):.4f}, P('10')={truth_prob(Q_10, rho_1q_meth):.4f} | "
          f"loss={loss_s1:.2e} nats | {bits1} bit ({mode1})\n")
    assert truth_prob(Q_2, rho_1q_meth) > 0.9999 and bits1 == 1

    # Stage 2: Base-2 contradiction arrives ('1+1=10' verified alongside '1+1=2')
    surp_shock = surprise(Q_10, rho_1q_meth)
    print(f"[Stage 2: Contradiction in C^2] '1+1=10' shock surprise = {surp_shock:.2f} nats -> CoT demethylates (mu: 1->0)")

    rho_demeth = proj((ket0 + np.exp(0.3j) * ket1) / np.sqrt(2.0))
    _, rho_1q_best, floor_loss = learn_su2(rho_demeth, [Q_2, Q_10], steps=150, lr=0.2)
    print(f"  Best possible U(2) fit on {{'2', '10'}} simultaneously:")
    print(f"    P('2')={truth_prob(Q_2, rho_1q_best):.4f}, P('10')={truth_prob(Q_10, rho_1q_best):.4f} | "
          f"irreducible floor = {floor_loss:.4f} nats (theoretical ln 2 = {np.log(2):.4f})")
    assert abs(floor_loss - np.log(2)) < 1e-3

    # CoT Held-Out Separability Gate (20 train / 20 held-out examples):
    rng = np.random.default_rng(42)
    c_tr = np.array([0]*10 + [1]*10)
    c_te = np.array([0]*10 + [1]*10)
    y_noise_tr, y_noise_te = rng.integers(0, 2, size=20), rng.integers(0, 2, size=20)
    y_base_tr,  y_base_te  = c_tr.copy(), c_te.copy()

    gain_noise = heldout_compression_gain(y_noise_tr, c_tr, y_noise_te, c_te, floor_loss)
    gain_base  = heldout_compression_gain(y_base_tr,  c_tr, y_base_te,  c_te, floor_loss)
    print(f"  CoT Held-Out Separability Gate (out-of-sample compression gain):")
    print(f"    Control (random noise): gain = {gain_noise:+.4f} nats -> REJECT expansion (keep 8-bit probabilistic)")
    print(f"    Base-2 vs Base-10:      gain = {gain_base:+.4f} nats -> TRIGGER ISOMETRY V (spawn 'base' wire)\n")
    assert gain_noise <= 0.05 and gain_base > 0.60

    # Stage 3: Isometric Expansion V: C^2 -> C^2_base ⊗ C^2_answer
    V, rho_2q = isometric_expand(rho_1q_meth)
    b10_before = sector_block(rho_2q, "base10")
    iso_err = np.linalg.norm(V.conj().T @ V - I2)
    print(f"[Stage 3: Isometric Expansion C^2 -> C^2_base ⊗ C^2_answer] ||V'V - I|| = {iso_err:.2e}")
    print(f"  Old truth lifted into Base-10 intact: P('2'|base-10) = {truth_prob(Q_2, b10_before):.4f}")

    U4, rho_2q, loss_b2 = learn_sector_u4(rho_2q, "base2", Q_10, steps=120, lr=0.3)
    b10_after = sector_block(rho_2q, "base10")
    drift_b10 = np.linalg.norm(b10_after - b10_before)
    print(f"  Learned U(4) on Base-2 sector -> loss = {loss_b2:.2e} nats | Base-10 drift = {drift_b10:.2e}\n")
    assert drift_b10 < 1e-12 and loss_b2 < 1e-4

    # Stage 4: Re-methylate both sectors to 1-bit Z2
    rho_2q = methylate_sector_2q(rho_2q, "base2", mu=1.0)
    rho_2q = methylate_sector_2q(rho_2q, "base10", mu=1.0)
    b2_final  = sector_block(rho_2q, "base2")
    b10_final = sector_block(rho_2q, "base10")
    bits_b2, mode_b2   = storage_tier_2x2(b2_final)
    bits_b10, mode_b10 = storage_tier_2x2(b10_final)

    print("[Stage 4: Re-Methylated Richer Network]")
    print(f"  Base-2  ('1+1=10'): P('10')={truth_prob(Q_10, b2_final):.4f} | {bits_b2} bit  ({mode_b2})")
    print(f"  Base-10 ('1+1=2'):  P('2') ={truth_prob(Q_2, b10_final):.4f} | {bits_b10} bit  ({mode_b10})")
    print(f"  Total crystallized storage: {bits_b2 + bits_b10} bits (down from 64 bits active complex-fp16)")
    print("  ALL ASSERTIONS PASSED.")

if __name__ == "__main__":
    main()
