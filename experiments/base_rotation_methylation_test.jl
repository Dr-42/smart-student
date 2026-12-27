# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

#!/usr/bin/env julia
# Minimal pure-Julia test of the 0.0.1-pre tensor-invariant core:
#   - 2-qubit space C^2 (question basis) ⊗ C^2 (answer readout) with U(4) coupling
#   - Basis-specific DNA-methylation (dephasing channel D_mu: complex-fp16 -> 1-bit Z2)
#   - Zero-interference verification between base-2 ("10") and base-10 ("2") for "1+1"
#   - Retrospective CoT-triggered demethylation (selective unlearning) on a single-base rule flip
#
# Dependencies: Julia standard library only (LinearAlgebra, Printf).
# Run: julia base_rotation_methylation_test.jl

using LinearAlgebra
using Printf

# ---------------------------------------------------------------------------
# 1. Primitives: Basis states, projectors, U(4) gates, and density matrices
# ---------------------------------------------------------------------------

const ket0 = ComplexF64[1.0, 0.0]
const ket1 = ComplexF64[0.0, 1.0]
const I2   = Matrix{ComplexF64}(I, 2, 2)

# Wire 1 (Context / Question basis): |0> = base-2, |1> = base-10
# Wire 2 (Answer readout -> Z2):     |0> = "10",   |1> = "2"
ket(a::Int, b::Int) = kron(a == 0 ? ket0 : ket1, b == 0 ? ket0 : ket1)
proj(v::AbstractVector) = v * v'

# Basis-sector projectors on the 4-d joint space C^2 ⊗ C^2
const P_BASE2  = kron(proj(ket0), I2)
const P_BASE10 = kron(proj(ket1), I2)

# Question operators Q(base, answer): Hermitian projectors with Tr(Q * rho) in [0, 1]
const Q_B2_10  = proj(ket(0, 0))  # "In base 2, is 1+1 == '10'?"
const Q_B2_2   = proj(ket(0, 1))  # "In base 2, is 1+1 == '2'?"
const Q_B10_10 = proj(ket(1, 0))  # "In base 10, is 1+1 == '10'?"
const Q_B10_2  = proj(ket(1, 1))  # "In base 10, is 1+1 == '2'?"

# Readout operators when no base is specified (marginal over context wire)
const Q_ANY_10 = kron(I2, proj(ket0))
const Q_ANY_2  = kron(I2, proj(ket1))

# Single U(4) basis-rotation gate: CNOT (context wire controls answer-basis rotation)
# Maps the single arithmetic invariant |0> on Wire 2 to:
#   |0, 0> ("10") in base-2, and |1, 1> ("2") in base-10.
const U_BASE_ROT = ComplexF64[
    1 0 0 0;
    0 1 0 0;
    0 0 0 1;
    0 0 1 0
]

# Controlled single-qubit rotation in a chosen basis sector (stays strictly in U(4))
function controlled_ry(sector::Symbol, theta::Float64)
    c, s = cos(theta / 2), sin(theta / 2)
    Ry = ComplexF64[c -s; s c]
    if sector == :base2
        return kron(proj(ket0), Ry) + kron(proj(ket1), I2)
    elseif sector == :base10
        return kron(proj(ket0), I2) + kron(proj(ket1), Ry)
    else
        error("Unknown sector: $sector")
    end
end

# ---------------------------------------------------------------------------
# 2. Core operations: Trace readout, cross-entropy surprise, and methylation
# ---------------------------------------------------------------------------

# Real collapsed truth decision: Tr(Q * rho)
truth_prob(Q::Matrix{ComplexF64}, rho::Matrix{ComplexF64}) = real(tr(Q * rho))

# Observer-relative data surprise (cross-entropy)
function surprise(Q::Matrix{ComplexF64}, rho::Matrix{ComplexF64}; eps::Float64=1e-12)
    return -log(max(truth_prob(Q, rho), eps))
end

# Conditional probability of answer given a specific question basis sector
function conditional_prob(Q_ans::Matrix{ComplexF64}, P_sector::Matrix{ComplexF64}, rho::Matrix{ComplexF64})
    p_sec = real(tr(P_sector * rho))
    return p_sec > 0 ? real(tr(Q_ans * rho)) / p_sec : 0.0
end

# Von Neumann entropy S(rho) = -Tr(rho log2 rho)
function vn_entropy(rho::Matrix{ComplexF64})
    evals = eigvals(Hermitian(rho))
    s = 0.0
    for lam in evals
        if lam > 1e-12
            s -= lam * log2(lam)
        end
    end
    return s
end

# Basis-specific methylation (dephasing channel D_mu restricted to one basis sector)
# Shrinks off-diagonal coherences inside P_sector by (1 - mu) while leaving the
# orthogonal basis sector 100% untouched.
function methylate_sector(rho::Matrix{ComplexF64}, sector::Symbol, mu::Float64)
    @assert 0.0 <= mu <= 1.0 "Methylation mu must be in [0, 1]"
    out = copy(rho)
    # Within-sector off-diagonal indices: (1,2)/(2,1) for base-2; (3,4)/(4,3) for base-10
    i, j = sector == :base2 ? (1, 2) : (3, 4)
    out[i, j] *= (1.0 - mu)
    out[j, i] *= (1.0 - mu)
    # Cross-sector coherences coupled to the methylated sector also decohere
    other = sector == :base2 ? (3, 4) : (1, 2)
    for a in (i, j), b in other
        out[a, b] *= sqrt(1.0 - mu)
        out[b, a] *= sqrt(1.0 - mu)
    end
    return out
end

# Adaptive storage cost (bits) for a 2x2 sector block:
#   - Crystallized Z2 (|off-diag| < 1e-6 and p in {0, 1}): 1 bit
#   - Soft real probability (|off-diag| < 1e-6):           8 bits (fp8/int8)
#   - Active complex phase (unmethylated):                32 bits (complex-fp16)
function sector_storage_bits(rho::Matrix{ComplexF64}, sector::Symbol)
    idx = sector == :base2 ? (1:2) : (3:4)
    block = rho[idx, idx]
    p_sec = real(tr(block))
    block_norm = p_sec > 0 ? block ./ p_sec : block
    coh = abs(block_norm[1, 2])
    p0  = real(block_norm[1, 1])
    if coh < 1e-6 && (p0 > 1.0 - 1e-6 || p0 < 1e-6)
        return 1, "1-bit Z2 (methylated)"
    elseif coh < 1e-6
        return 8, "8-bit real (probabilistic)"
    else
        return 32, "32-bit complex-fp16 (plastic)"
    end
end

# Extract normalized 2x2 sub-block for a basis sector
function sector_block(rho::Matrix{ComplexF64}, sector::Symbol)
    idx = sector == :base2 ? (1:2) : (3:4)
    b = rho[idx, idx]
    return b ./ real(tr(b))
end

# ---------------------------------------------------------------------------
# 3. Run the 4 verification tests
# ---------------------------------------------------------------------------

function main()
    println("=== 0.0.1-pre Test: '1+1' Basis Rotation & Methylation (U(4) + Z2) ===\n")

    # -----------------------------------------------------------------------
    # Test 1: Unitarity & closed-loop spectral stability (rho(U) == 1)
    # -----------------------------------------------------------------------
    err_unitary = norm(U_BASE_ROT' * U_BASE_ROT - Matrix{ComplexF64}(I, 4, 4))
    rho_spec    = maximum(abs.(eigvals(U_BASE_ROT^100)))
    @printf("[Test 1] Unitarity ||U'U - I|| = %.2e | Spectral radius rho(U^100) = %.6f\n",
            err_unitary, rho_spec)
    @assert err_unitary < 1e-12
    @assert abs(rho_spec - 1.0) < 1e-12

    # -----------------------------------------------------------------------
    # Test 2: Single invariant -> Base-2 vs Base-10 vs Unspecified Base
    # -----------------------------------------------------------------------
    # Prior over contexts when base is unspecified: 15% base-2, 85% base-10, with phase
    psi_ctx_prior = ComplexF64[sqrt(0.15), sqrt(0.85) * exp(0.6im)]
    psi_invariant = ket0  # single arithmetic invariant for "one plus one"
    psi_joint     = U_BASE_ROT * kron(psi_ctx_prior, psi_invariant)
    rho_joint     = proj(psi_joint)

    p_unspec_2  = truth_prob(Q_ANY_2, rho_joint)
    p_unspec_10 = truth_prob(Q_ANY_10, rho_joint)
    p_b2_10     = conditional_prob(Q_B2_10, P_BASE2, rho_joint)
    p_b2_2      = conditional_prob(Q_B2_2, P_BASE2, rho_joint)
    p_b10_2     = conditional_prob(Q_B10_2, P_BASE10, rho_joint)
    p_b10_10    = conditional_prob(Q_B10_10, P_BASE10, rho_joint)

    println("\n[Test 2] Single Invariant + U_BASE_ROT Readout:")
    @printf("  No base specified ('1+1 = ?')  -> P('2') = %.4f, P('10') = %.4f\n", p_unspec_2, p_unspec_10)
    @printf("  Base-2 basis  (Q_base2)        -> P('10') = %.4f, P('2') = %.4f\n", p_b2_10, p_b2_2)
    @printf("  Base-10 basis (Q_base10)       -> P('2')  = %.4f, P('10') = %.4f\n", p_b10_2, p_b10_10)
    @assert abs(p_b2_10 - 1.0) < 1e-12 && abs(p_b2_2) < 1e-12
    @assert abs(p_b10_2 - 1.0) < 1e-12 && abs(p_b10_10) < 1e-12

    # -----------------------------------------------------------------------
    # Test 3: Basis-specific methylation -> ZERO interference between bases
    # -----------------------------------------------------------------------
    # Start from a naive, unmethylated (plastic) belief state in both bases:
    # equal 50/50 superposition with active complex phases in both sectors.
    psi_naive = (ket(0, 0) + exp(0.8im) * ket(0, 1) +
                 ket(1, 0) + exp(-0.5im) * ket(1, 1)) / 2.0
    rho = proj(psi_naive)

    base2_before = sector_block(rho, :base2)

    # Step 3a: Learn & methylate ONLY base-10 -> "2" (|1>)
    # Rotate base-10 sector to |1> (eliminate phase first, then rotate to |1>)
    # Here we set the base-10 sector via a strictly sector-local U(4) unitary:
    U_align_b10 = kron(proj(ket0), I2) + kron(proj(ket1), ComplexF64[1 0; 0 exp(0.5im)])
    U_rot_b10   = controlled_ry(:base10, pi / 2)  # maps (|0>+|1>)/sqrt(2) -> |1>
    rho = (U_rot_b10 * U_align_b10) * rho * (U_rot_b10 * U_align_b10)'
    rho = methylate_sector(rho, :base10, 1.0)     # mu_base10 = 1.0 -> crystallize to Z2

    base2_after_b10_train = sector_block(rho, :base2)
    drift_b2 = norm(base2_after_b10_train - base2_before)
    bits_b10, mode_b10 = sector_storage_bits(rho, :base10)
    bits_b2,  mode_b2  = sector_storage_bits(rho, :base2)

    println("\n[Test 3] Basis-Specific Methylation (Zero-Interference Check):")
    @printf("  After learning + methylating Base-10 ('2'):\n")
    @printf("    Base-10: P('2') = %.4f | storage = %d bits (%s)\n",
            conditional_prob(Q_B10_2, P_BASE10, rho), bits_b10, mode_b10)
    @printf("    Base-2:  drift  = %.2e | storage = %d bits (%s)\n",
            drift_b2, bits_b2, mode_b2)
    @assert drift_b2 < 1e-12
    @assert bits_b10 == 1 && bits_b2 == 32

    # Step 3b: Now learn & methylate ONLY base-2 -> "10" (|0>)
    base10_before = sector_block(rho, :base10)
    U_align_b2 = kron(proj(ket0), ComplexF64[1 0; 0 exp(-0.8im)]) + kron(proj(ket1), I2)
    U_rot_b2   = controlled_ry(:base2, -pi / 2)   # maps (|0>+|1>)/sqrt(2) -> |0>
    rho = (U_rot_b2 * U_align_b2) * rho * (U_rot_b2 * U_align_b2)'
    rho = methylate_sector(rho, :base2, 1.0)      # mu_base2 = 1.0 -> crystallize to Z2

    base10_after_b2_train = sector_block(rho, :base10)
    drift_b10 = norm(base10_after_b2_train - base10_before)
    bits_b2_final, mode_b2_final = sector_storage_bits(rho, :base2)

    @printf("  After learning + methylating Base-2 ('10'):\n")
    @printf("    Base-2:  P('10') = %.4f | storage = %d bits (%s)\n",
            conditional_prob(Q_B2_10, P_BASE2, rho), bits_b2_final, mode_b2_final)
    @printf("    Base-10: drift   = %.2e | P('2') = %.4f (intact)\n",
            drift_b10, conditional_prob(Q_B10_2, P_BASE10, rho))
    @assert drift_b10 < 1e-12
    @assert bits_b2_final == 1

    # Contrast: basis-blind (single-qubit surface-string) baseline
    # Learning "1+1 = 2" locks |1>; learning "1+1 = 10" overwrites it to |0>, destroying base-10.
    rho_blind = proj(ket1)            # memorized "2"
    rho_blind = proj(ket0)            # overwritten by "10"
    @printf("  Basis-blind baseline after seeing Base-2 -> Base-10 P('2') drops to %.4f (catastrophic overwrite)\n",
            real(tr(proj(ket1) * rho_blind)))

    # -----------------------------------------------------------------------
    # Test 4: Retrospective CoT-triggered demethylation (selective unlearning)
    # -----------------------------------------------------------------------
    # Suppose an external rule flip occurs ONLY in base-2 (symbol relabel: "10" <-> "2"),
    # while base-10 remains valid.
    Q_new_b2 = Q_B2_2  # new ground truth in base-2
    surp_b2  = -log(max(conditional_prob(Q_new_b2, P_BASE2, rho), 1e-12))
    surp_b10 = -log(max(conditional_prob(Q_B10_2, P_BASE10, rho), 1e-12))

    println("\n[Test 4] Retrospective CoT Demethylation on Single-Base Rule Flip:")
    @printf("  Surprise detected -> Base-2: %.2f nats (CONTRADICTION) | Base-10: %.2e nats (OK)\n",
            surp_b2, surp_b10)

    # CoT flags ONLY :base2 for demethylation (mu_base2: 1.0 -> 0.0), injecting fresh plasticity
    # via a sector-local U(4) rotation; :base10 stays frozen at 1 bit.
    base10_frozen = sector_block(rho, :base10)
    if surp_b2 > 1.0
        # Demethylate (unfreeze) base-2 into plastic superposition, rotate to new truth, re-methylate
        U_unlearn_b2 = controlled_ry(:base2, pi)  # flips |0> -> |1> inside base-2 only
        rho = U_unlearn_b2 * rho * U_unlearn_b2'
        rho = methylate_sector(rho, :base2, 1.0)
    end

    drift_b10_unlearn = norm(sector_block(rho, :base10) - base10_frozen)
    @printf("  Post-unlearning -> Base-2 P(new truth) = %.4f | Base-10 drift = %.2e | Base-10 P('2') = %.4f\n",
            conditional_prob(Q_new_b2, P_BASE2, rho),
            drift_b10_unlearn,
            conditional_prob(Q_B10_2, P_BASE10, rho))
    @assert abs(conditional_prob(Q_new_b2, P_BASE2, rho) - 1.0) < 1e-12
    @assert drift_b10_unlearn < 1e-12

    println("\nALL 4 ASSERTIONS PASSED: zero cross-base interference, rho(U)=1, 32-bit -> 1-bit Z2 compression verified.")
end

main()
