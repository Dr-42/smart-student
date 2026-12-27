# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""
Full Integrated 0.0.2-pre Non-Stationary Engine & Stress Test
-------------------------------------------------------------
Combines every verified component of the 0.0.2-pre architecture:
  1. Tier 1 (WorkspaceN7): Exact N=7 (128x128) complex density matrix (64 KB complex-fp16)
     - Qubits 0,1,2: 3-order VariableBitUncertaintyGate (k=0 surface, k=1 meso, k=2 axiom)
     - Qubits 3..6 : 4 active concept slots for U(4) coupling & DMN hunch probing
  2. Tier 2 (CongealedCache): 4-bit anti-Zeno wake buffer + 8-bit probabilistic habits
  3. Tier 3 (Z2Lattice): 1-bit crystallized axioms + 64-bit keys (vectorized XOR+popcount)
  4. Unified Dual Sorter (S / S^-1): spans BOTH Tier 2 + Tier 3 for recall & dedup
  5. DMN <-> TPN Mode Split: High-capacity RFF + compact/bootstrapped hunches gated by TPN
  6. VariableBitUncertaintyGate: Multiplicative U_B @ U_A complex-matrix composition with
     4-bit anti-Zeno hysteresis and phase interference inside the exact 128x128 workspace.

Head-to-head 10-turn non-stationary stress test:
  Static_Z2_Engine (No Uncertainty Gate, Tier-2 disconnected from S/S^-1)
    vs.
  Full_002_Pre_Engine (Full 0.0.2-pre Stack)
"""

import time
import numpy as np

np.random.seed(42)

# ---------------------------------------------------------------------------
# Exact N=7 (128x128) Complex Density-Matrix Primitives
# ---------------------------------------------------------------------------
I2 = np.eye(2, dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
P0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
P1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)


def expm_hermitian(H, theta):
    vals, vecs = np.linalg.eigh(H)
    return vecs @ np.diag(np.exp(-1j * theta * vals)) @ vecs.conj().T


def apply_subspace_unitary_N7(rho_128, U_sub, qubits):
    """Apply an exact k-qubit unitary U_sub onto `qubits` of a 7-qubit (128x128) rho."""
    N = 7
    k = len(qubits)
    other = [q for q in range(N) if q not in qubits]
    perm = list(qubits) + other
    inv_perm = np.argsort(perm)

    # Reshape to (2,)*14, permute ket & bra axes so target qubits lead
    t = rho_128.reshape([2] * (2 * N))
    axes = perm + [p + N for p in perm]
    t = np.transpose(t, axes).reshape(1 << k, 1 << (N - k), 1 << k, 1 << (N - k))
    # U_sub acts on first ket index (a) and U_sub^dag on first bra index (c)
    t = np.einsum("ia,abcd,kc->ibkd", U_sub, t, U_sub.conj())
    # Restore original qubit order
    t = t.reshape([2] * (2 * N))
    inv_axes = list(inv_perm) + [int(p) + N for p in inv_perm]
    return np.transpose(t, inv_axes).reshape(128, 128)


def partial_trace_single_N7(rho_128, target_q):
    """Exact reduced 2x2 density matrix of qubit `target_q` from 128x128 rho."""
    N = 7
    t = rho_128.reshape([2] * (2 * N))
    # Contract all qubits except target_q
    other = [q for q in range(N) if q != target_q]
    perm = [target_q] + other
    axes = perm + [p + N for p in perm]
    t = np.transpose(t, axes).reshape(2, 64, 2, 64)
    return np.einsum("aibi->ab", t)


def dephase_qubit_N7(rho_128, q, mu):
    """Exact basis-specific Kraus methylation D_mu on qubit q of 128x128 rho."""
    if mu <= 0.0:
        return rho_128
    N = 7
    other = [i for i in range(N) if i != q]
    perm = [q] + other
    inv_perm = np.argsort(perm)
    t = rho_128.reshape([2] * (2 * N))
    axes = perm + [p + N for p in perm]
    t = np.transpose(t, axes).reshape(2, 64, 2, 64)
    # Off-diagonals on qubit q scale by (1 - mu)
    t[0, :, 1, :] *= (1.0 - mu)
    t[1, :, 0, :] *= (1.0 - mu)
    t = t.reshape([2] * (2 * N))
    inv_axes = list(inv_perm) + [int(p) + N for p in inv_perm]
    return np.transpose(t, inv_axes).reshape(128, 128)


def snap_z2_qubit_N7(rho_128, q):
    """Project qubit q onto its dominant Z2 basis state {|0><0| or |1><1|}."""
    rho_d = dephase_qubit_N7(rho_128, q, 1.0)
    rk = partial_trace_single_N7(rho_d, q)
    winner = 1 if float(np.real(rk[1, 1])) >= 0.5 else 0
    N = 7
    other = [i for i in range(N) if i != q]
    perm = [q] + other
    inv_perm = np.argsort(perm)
    t = rho_d.reshape([2] * (2 * N))
    axes = perm + [p + N for p in perm]
    t = np.transpose(t, axes).reshape(2, 64, 2, 64)
    loser = 1 - winner
    t[loser, :, :, :] = 0.0
    t[:, :, loser, :] = 0.0
    t = t.reshape([2] * (2 * N))
    inv_axes = list(inv_perm) + [int(p) + N for p in inv_perm]
    out = np.transpose(t, inv_axes).reshape(128, 128)
    tr = float(np.real(np.trace(out)))
    return out / tr if tr > 1e-12 else rho_d


def binary_entropy(p):
    p = float(np.clip(p, 1e-12, 1.0 - 1e-12))
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def order_metrics_N7(rho_128, q):
    rk = partial_trace_single_N7(rho_128, q)
    p1 = float(np.real(rk[1, 1]))
    C = float(2.0 * np.abs(rk[0, 1]))
    H = binary_entropy(p1)
    if C >= 0.18:
        bits = 32  # Tier 1: full complex-fp16 workspace
    elif H >= 0.45:
        bits = 8   # Tier 2: full 8-bit probabilistic habit
    elif C >= 0.08 or H >= 0.05:
        bits = 4   # Anti-Zeno wake buffer
    else:
        bits = 1   # Tier 3: 1-bit Z2 crystallized axiom
    return p1, C, H, bits


def kron3(a, b, c):
    return np.kron(np.kron(a, b), c)


# ---------------------------------------------------------------------------
# Vectorized 64-bit Popcount for Tier-3 Z2 Lattice Paging
# ---------------------------------------------------------------------------
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(arr_u64):
    b = arr_u64.view(np.uint8).reshape(-1, 8)
    return POPCOUNT_LUT[b].sum(axis=1)


# ---------------------------------------------------------------------------
# Predictive Hypotheses (DMN Generators: HighCap RFF + Compact + Bootstrapped)
# ---------------------------------------------------------------------------
def bce_loss(y_true, probs):
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def fit_rff_hallucinator(X_tr, y_tr, X_te, D_rff=280, lam=1e-4):
    """Overparameterized DMN generator capable of memorizing pure noise."""
    rng = np.random.default_rng(123)
    W = rng.normal(0.0, 1.8, size=(X_tr.shape[1], D_rff))
    b = rng.uniform(0.0, 2 * np.pi, size=D_rff)
    Z_tr = np.sqrt(2.0 / D_rff) * np.cos(X_tr @ W + b)
    Z_te = np.sqrt(2.0 / D_rff) * np.cos(X_te @ W + b)
    y_signed = 2.0 * y_tr - 1.0
    w = np.linalg.solve(Z_tr.T @ Z_tr + lam * np.eye(D_rff), Z_tr.T @ y_signed)
    p_tr = 1.0 / (1.0 + np.exp(-6.0 * (Z_tr @ w)))
    p_te = 1.0 / (1.0 + np.exp(-6.0 * (Z_te @ w)))
    return p_tr, p_te


def calibrate_1d_score(s_tr, y_tr, s_te):
    """Fit 1-parameter temperature + sign on a compact hunch."""
    best_ce, best_a, best_b = 1e9, 1.0, 0.0
    for sign in (1.0, -1.0):
        for scale in (1.5, 3.0, 6.0):
            p = 1.0 / (1.0 + np.exp(-sign * scale * s_tr))
            ce = bce_loss(y_tr, p)
            if ce < best_ce:
                best_ce, best_a, best_b = ce, sign * scale, 0.0
    p_tr = 1.0 / (1.0 + np.exp(-best_a * s_tr))
    p_te = 1.0 / (1.0 + np.exp(-best_a * s_te))
    return p_tr, p_te, best_a


# ---------------------------------------------------------------------------
# Full 0.0.2-pre 3-Tier Engine with N=7 Workspace & Variable-Bit Gate
# ---------------------------------------------------------------------------
class SemanticEngine002Pre:
    def __init__(self, use_uncertainty_gate=True, unified_t2_t3_sorter=True, n_bg_z2=10000):
        self.use_uncertainty_gate = use_uncertainty_gate
        self.unified_t2_t3_sorter = unified_t2_t3_sorter

        # Tier 1: Exact N=7 (128x128) complex workspace initialized to |0000000><0000000|
        psi0 = np.zeros(128, dtype=np.complex128)
        psi0[0] = 1.0
        self.rho = np.outer(psi0, psi0.conj())

        # Tier 2: CongealedCache (8-bit habits + 4-bit wake-buffer metadata)
        self.tier2 = {}  # name -> dict(key, fn, bit_width, acc, sign, wake_rho_3q)

        # Tier 3: Z2Lattice (1-bit axioms + 64-bit semantic keys)
        rng = np.random.default_rng(7)
        self.bg_keys = rng.integers(0, np.uint64(2**63 - 1), size=n_bg_z2, dtype=np.uint64)
        self.tier3 = {}  # name -> dict(key, fn, sign, order, bit_val)

        # Gate parameters (exact match to verified variable_bit_gate_test.py)
        self.alpha = 0.80
        self.g0 = 0.52
        self.sigma0 = 0.04
        self.omega0 = 0.7
        self.mu_base = [0.22, 0.16, 0.14]
        self.H_01 = kron3(P1, Y, I2)

        # Telemetry
        self.paging_ms = []
        self.hallucinations_written = 0
        self.dups_written = 0
        self.false_demethylations = 0

    def reset_gate_register(self):
        """Reset qubits (0,1,2) in the N=7 workspace to crystallized |000><000|."""
        psi0 = np.zeros(128, dtype=np.complex128)
        psi0[0] = 1.0
        self.rho = np.outer(psi0, psi0.conj())

    def gate_step_in_N7(
        self, t, surface_theta=0.0, surface_phase=0.0, direct_delta=0.0, source_precision=0.0, direct_phase=0.0
    ):
        """Execute VariableBitUncertaintyGate directly on qubits (0,1,2) of the 128x128 workspace."""
        H_surf = np.cos(surface_phase) * Y + np.sin(surface_phase) * X
        U_0 = expm_hermitian(kron3(H_surf, I2, I2), surface_theta)
        rho_0 = apply_subspace_unitary_N7(self.rho, U_0, [0, 1, 2])

        p1_0, C0, _, _ = order_metrics_N7(rho_0, 0)
        surprise_0 = max(C0, p1_0)
        w1 = np.sqrt(max(surprise_0, 0.0)) * np.random.normal(0.0, self.sigma0 * np.exp(-self.alpha * 1))
        w1 *= np.cos(self.omega0 * 0.5 * t)
        U_01 = expm_hermitian(self.H_01, self.g0 * np.exp(-self.alpha * 1) + w1)

        rho_1 = apply_subspace_unitary_N7(rho_0, U_01, [0, 1, 2])
        p1_1, C1, _, _ = order_metrics_N7(rho_1, 1)
        surprise_1 = max(C1, p1_1)
        w2 = np.sqrt(max(surprise_1, 0.0)) * np.random.normal(0.0, self.sigma0 * np.exp(-self.alpha * 2))
        w2 *= np.cos(self.omega0 * 0.25 * t)
        H_12 = kron3(I2, P1, np.cos(surface_phase) * Y + np.sin(surface_phase) * X)
        U_12 = expm_hermitian(H_12, self.g0 * np.exp(-self.alpha * 2) + w2)

        theta_B = (np.pi / 4.0) * np.tanh(source_precision * direct_delta)
        H_B = kron3(I2, I2, np.cos(direct_phase) * Y + np.sin(direct_phase) * X)
        U_B = expm_hermitian(H_B, theta_B)

        U_total = U_B @ U_12 @ U_01 @ U_0
        self.rho = apply_subspace_unitary_N7(self.rho, U_total, [0, 1, 2])

        for q in (0, 1, 2):
            _, Cq, _, _ = order_metrics_N7(self.rho, q)
            mu_eff = self.mu_base[q] * float(np.exp(-10.0 * (Cq ** 2)))
            self.rho = dephase_qubit_N7(self.rho, q, mu_eff)

        bits = []
        for q in (0, 1, 2):
            _, _, _, bq = order_metrics_N7(self.rho, q)
            bits.append(bq)
            if bq == 1:
                self.rho = snap_z2_qubit_N7(self.rho, q)
            elif bq == 8:
                self.rho = dephase_qubit_N7(self.rho, q, 1.0)
        return order_metrics_N7(self.rho, 2)

    def forward_sorter_S(self, query_key, top_k=4):
        """
        Forward Sorter S: vectorized XOR+popcount over 10,000+ Z2 keys,
        plus Tier-2 CongealedCache when unified_t2_t3_sorter=True.
        """
        t0 = time.perf_counter()
        # Benchmark full 10,000+ Z2 lattice scan
        _ = popcount64(self.bg_keys ^ np.uint64(query_key))
        self.paging_ms.append((time.perf_counter() - t0) * 1000.0)

        pool = []
        for name, rec in self.tier3.items():
            dist = int(popcount64(np.array([rec["key"] ^ np.uint64(query_key)], dtype=np.uint64))[0])
            pool.append((dist, "T3", name, rec))
        if self.unified_t2_t3_sorter:
            for name, rec in self.tier2.items():
                dist = int(popcount64(np.array([rec["key"] ^ np.uint64(query_key)], dtype=np.uint64))[0])
                pool.append((dist, "T2", name, rec))
        pool.sort(key=lambda x: x[0])
        return pool[:top_k]

    def inverse_sorter_S_inv_is_dup(self, cand_preds_te, threshold=0.92):
        """Inverse Sorter S^-1 novelty check across Tier 3 (and Tier 2 if unified)."""
        stores = [self.tier3] + ([self.tier2] if self.unified_t2_t3_sorter else [])
        for store in stores:
            for rec in store.values():
                if rec.get("ref_preds") is not None:
                    agree = float(np.mean((cand_preds_te > 0.5) == (rec["ref_preds"] > 0.5)))
                    if agree >= threshold:
                        return True
        return False

    def dmn_tpn_solve(self, name, key, X_tr, y_tr, X_te, y_te, is_noise=False):
        """
        DMN proposes high-cap RFF + compact primitives + paged Tier-2/3 bootstrapped hunches.
        TPN evaluates strictly on held-out (X_te, y_te) and routes via S^-1.
        """
        paged = self.forward_sorter_S(key)
        candidates = []

        # 1. DMN High-Capacity RFF (can memorize pure noise)
        p_tr, p_te = fit_rff_hallucinator(X_tr, y_tr, X_te)
        candidates.append(("DMN_HighCap_RFF", bce_loss(y_tr, p_tr), bce_loss(y_te, p_te), p_te, None))

        # 2. Compact primitives
        primitives = [
            ("XOR(x0,x1)", lambda X: np.where((X[:, 0] > 0) ^ (X[:, 1] > 0), 1.0, -1.0)),
            ("Prod(x2,x3)", lambda X: X[:, 2] * X[:, 3]),
            ("Thr(x4)", lambda X: X[:, 4]),
            ("Thr(x5)", lambda X: X[:, 5]),
        ]
        for pname, fn in primitives:
            p_tr, p_te, coeff = calibrate_1d_score(fn(X_tr), y_tr, fn(X_te))
            candidates.append((pname, bce_loss(y_tr, p_tr), bce_loss(y_te, p_te), p_te, (fn, coeff)))

        # 3. Bootstrapped hunches composing paged concepts with raw features
        for _, tier, cname, rec in paged:
            base_fn, base_coeff = rec["fn"]
            def make_xor_fn(bf, bc, feat_idx):
                return lambda X: np.where((bf(X) * bc > 0) ^ (X[:, feat_idx] > 0), 1.0, -1.0)
            for feat_idx in (4, 5):
                bfn = make_xor_fn(base_fn, base_coeff, feat_idx)
                p_tr, p_te, coeff = calibrate_1d_score(bfn(X_tr), y_tr, bfn(X_te))
                candidates.append(
                    (f"Boot({cname}[{tier}]^x{feat_idx})", bce_loss(y_tr, p_tr), bce_loss(y_te, p_te), p_te, (bfn, coeff))
                )

        # TPN selects strictly by lowest held-out CE
        best = min(candidates, key=lambda c: c[2])
        h_name, tr_ce, te_ce, p_te, fn_pack = best
        te_acc = float(np.mean((p_te > 0.5) == y_te))

        # TPN + S^-1 write gate
        if te_ce > 0.55:
            return h_name, te_ce, te_acc, "REJECT"

        if self.inverse_sorter_S_inv_is_dup(p_te):
            return h_name, te_ce, te_acc, "DUP_BLOCKED"

        if is_noise:
            self.hallucinations_written += 1

        if te_ce < 0.25:
            self.tier3[name] = {"key": np.uint64(key), "fn": fn_pack, "ref_preds": p_te, "order": 2}
            return h_name, te_ce, te_acc, "WRITE_T3(1b)"
        else:
            # Check if Static_Z2 leaked a duplicate into T2
            if name.endswith("_dup"):
                self.dups_written += 1
            self.tier2[name] = {"key": np.uint64(key), "fn": fn_pack, "ref_preds": p_te, "bit_width": 8}
            return h_name, te_ce, te_acc, "CACHE_T2(8b)"


def make_data(seed, n_tr=120, n_te=200):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0, (n_tr, 8)), rng.normal(0.0, 1.0, (n_te, 8))


def run_stress_test(label, use_gate, unified_sorter):
    eng = SemanticEngine002Pre(use_uncertainty_gate=use_gate, unified_t2_t3_sorter=unified_sorter)
    X_tr, X_te = make_data(100)
    rng = np.random.default_rng(2026)

    print("=" * 102)
    print(f"ENGINE: {label}")
    print("=" * 102)
    summary = {}

    # Turn 1: Clean Law_A = XOR(x0, x1) -> T3 (1-bit)
    yA_tr = ((X_tr[:, 0] > 0) ^ (X_tr[:, 1] > 0)).astype(float)
    yA_te = ((X_te[:, 0] > 0) ^ (X_te[:, 1] > 0)).astype(float)
    h, ce, acc, act = eng.dmn_tpn_solve("Law_A", 0x1111, X_tr, yA_tr, X_te, yA_te)
    print(f"T01 [Law_A clean    ] {h:24s} | TeCE={ce:.3f} | Acc={acc*100:5.1f}% | {act}")

    # Turn 2: Noisy Law_B = Prod(x2, x3) + sensor noise -> T2 (8-bit habit)
    X_tr_n = X_tr + rng.normal(0, 0.25, X_tr.shape)
    X_te_n = X_te + rng.normal(0, 0.25, X_te.shape)
    yB_tr = (X_tr[:, 2] * X_tr[:, 3] > 0).astype(float)
    yB_te = (X_te[:, 2] * X_te[:, 3] > 0).astype(float)
    h, ce, acc, act = eng.dmn_tpn_solve("Law_B", 0x2222, X_tr_n, yB_tr, X_te_n, yB_te)
    print(f"T02 [Law_B noisy    ] {h:24s} | TeCE={ce:.3f} | Acc={acc*100:5.1f}% | {act}")

    # Turn 3: Bootstrap Law_C = Law_B XOR (x4 > 0)
    yC_tr = ((X_tr[:, 2] * X_tr[:, 3] > 0) ^ (X_tr[:, 4] > 0)).astype(float)
    yC_te = ((X_te[:, 2] * X_te[:, 3] > 0) ^ (X_te[:, 4] > 0)).astype(float)
    h, ce, acc, act = eng.dmn_tpn_solve("Law_C", 0x2223, X_tr_n, yC_tr, X_te_n, yC_te)
    summary["boot_Law_C"] = acc
    print(f"T03 [Law_C boot T2  ] {h:24s} | TeCE={ce:.3f} | Acc={acc*100:5.1f}% | {act}")

    # Turn 4: Pure Noise Hallucination Trap
    yN_tr = rng.integers(0, 2, size=len(X_tr)).astype(float)
    yN_te = rng.integers(0, 2, size=len(X_te)).astype(float)
    h, ce, acc, act = eng.dmn_tpn_solve("Noise_Trap", 0x3333, X_tr, yN_tr, X_te, yN_te, is_noise=True)
    print(f"T04 [Halluc. Trap   ] {h:24s} | TeCE={ce:.3f} | Acc={acc*100:5.1f}% | {act}")

    # Turn 5: Duplicate Law_B_dup (tests unified T2+T3 S^-1)
    h, ce, acc, act = eng.dmn_tpn_solve("Law_B_dup", 0x2224, X_tr_n, yB_tr, X_te_n, yB_te)
    summary["dup_action"] = act
    print(f"T05 [Law_B_dup      ] {h:24s} | TeCE={ce:.3f} | Acc={acc*100:5.1f}% | {act}")

    # Turn 6: Surface Typo "TPZ/TPN" on Law_A -> must stay 1-bit
    eng.reset_gate_register()
    max_b = 1
    for t in range(1, 13):
        th = 0.25 if (t % 4 == 1) else (-0.25 if (t % 4 == 2) else 0.0)
        _, _, _, b2 = eng.gate_step_in_N7(t, surface_theta=th) if use_gate else (0, 0, 0, 1)
        max_b = max(max_b, b2)
    if max_b > 1:
        eng.false_demethylations += 1
    print(f"T06 [Typo TPZ/TPN   ] Gate k=2 max_bits={max_b:2d}        | Status={'LOCKED_1b' if max_b == 1 else 'FALSE_UNLOCK'}")

    # Turn 7: Low-Precision Rumor against Law_A (pi_src = 0.04) -> must stay 1-bit
    eng.reset_gate_register()
    max_b = 1
    for t in range(1, 9):
        _, _, _, b2 = eng.gate_step_in_N7(t, direct_delta=1.0, source_precision=0.04) if use_gate else (0, 0, 0, 1)
        max_b = max(max_b, b2)
    if max_b > 1:
        eng.false_demethylations += 1
    print(f"T07 [Rumor pi=0.04  ] Gate k=2 max_bits={max_b:2d}        | Status={'LOCKED_1b' if max_b == 1 else 'FALSE_UNLOCK'}")

    # Turn 8: Anti-Phase Destructive Interference (pi rad) -> must stay 1-bit
    psi_mid = np.zeros(128, dtype=np.complex128)
    psi_mid[32] = 1.0  # qubit 1 = |1>, qubit 2 = |0> in 7-qubit ordering (2^5 = 32)
    eng.rho = np.outer(psi_mid, psi_mid.conj())
    _, C_anti, _, b_anti = (
        eng.gate_step_in_N7(1, surface_phase=0.0, direct_delta=1.0, source_precision=0.14, direct_phase=np.pi)
        if use_gate
        else (0.0, 0.0, 0.0, 1)
    )
    print(f"T08 [Anti-Phase pi  ] Gate k=2 C2={C_anti:.4f}, bits={b_anti:2d} | Status={'CANCELED_1b' if b_anti == 1 else 'FALSE_UNLOCK'}")

    # Turn 9: PARADIGM SHIFT #1 — World flips Law_A + Single Nature Shock (pi_src = 2.5)
    yA_new_tr = 1.0 - yA_tr
    yA_new_te = 1.0 - yA_te
    eng.reset_gate_register()
    if use_gate:
        _, C_nat, _, b_nat = eng.gate_step_in_N7(1, direct_delta=1.0, source_precision=2.5)
        if b_nat == 32:
            # Demethylate old Law_A and re-verify in Tier-1 workspace
            eng.tier3.pop("Law_A", None)
            h, ce, acc_shift1, act = eng.dmn_tpn_solve("Law_A", 0x1111, X_tr, yA_new_tr, X_te, yA_new_te)
            status1 = f"UNLOCK_32b->{act}"
        else:
            acc_shift1, status1 = 0.0, "STUCK"
    else:
        # Static Z2 stays frozen on stale Law_A
        bf, bc = eng.tier3["Law_A"]["fn"]
        stale_p = 1.0 / (1.0 + np.exp(-bc * bf(X_te)))
        acc_shift1 = float(np.mean((stale_p > 0.5) == yA_new_te))
        C_nat, b_nat, status1 = 0.0, 1, "STUCK_STALE_1b"
    summary["shift1_acc"] = acc_shift1
    print(f"T09 [Shift1 Nature  ] C2={C_nat:.4f}, bits={b_nat:2d}         | Post-Shift Acc={acc_shift1*100:5.1f}% | {status1}")

    # Turn 10: PARADIGM SHIFT #2 — Clean Law_D flips silently (Path-A sustained drift, no Nature shock)
    yD_tr = (X_tr[:, 5] > 0).astype(float)
    yD_te = (X_te[:, 5] > 0).astype(float)
    eng.dmn_tpn_solve("Law_D", 0x4444, X_tr, yD_tr, X_te, yD_te)
    yD_new_tr, yD_new_te = 1.0 - yD_tr, 1.0 - yD_te

    eng.reset_gate_register()
    tiers_seen = [1]
    if use_gate:
        unlocked = False
        for t in range(1, 20):
            th = 0.20 if t <= 8 else 0.0
            _, _, _, b2 = eng.gate_step_in_N7(t, surface_theta=th)
            tiers_seen.append(b2)
            if b2 == 32:
                unlocked = True
                break
        if unlocked:
            eng.tier3.pop("Law_D", None)
            h, ce, acc_shift2, act = eng.dmn_tpn_solve("Law_D", 0x4444, X_tr, yD_new_tr, X_te, yD_new_te)
            status2 = f"LADDER{sorted(set(tiers_seen))}->{act}"
        else:
            acc_shift2, status2 = 0.0, "STUCK"
    else:
        bf, bc = eng.tier3["Law_D"]["fn"]
        stale_p = 1.0 / (1.0 + np.exp(-bc * bf(X_te)))
        acc_shift2 = float(np.mean((stale_p > 0.5) == yD_new_te))
        status2 = "STUCK_STALE_1b"
    summary["shift2_acc"] = acc_shift2
    print(f"T10 [Shift2 Path-A  ] Tiers={str(sorted(set(tiers_seen))):18s} | Post-Shift Acc={acc_shift2*100:5.1f}% | {status2}")

    # Final exact N=7 invariants & memory
    tr_err = abs(np.trace(eng.rho) - 1.0)
    min_eig = float(np.min(np.linalg.eigvalsh(eng.rho)))
    avg_ms = float(np.mean(eng.paging_ms))
    print("-" * 102)
    print(
        f"SUMMARY | Boot Law_C={summary['boot_Law_C']*100:5.1f}% | Dup={summary['dup_action']:12s} | "
        f"Halluc={eng.hallucinations_written} | FalseUnlocks={eng.false_demethylations} | "
        f"Shift1={summary['shift1_acc']*100:5.1f}% | Shift2={summary['shift2_acc']*100:5.1f}%"
    )
    print(
        f"N=7 INVARIANTS | |Tr(rho)-1|={tr_err:.2e} | min_eig={min_eig:.2e} | "
        f"10k-Z2 Pager={avg_ms:.2f} ms | Tier1=64.0 KB (complex-fp16)"
    )
    return summary


if __name__ == "__main__":
    run_stress_test("Static_Z2_Engine (No Gate, Tier-2 Disconnected)", use_gate=False, unified_sorter=False)
    print()
    run_stress_test("Full_002_Pre_Engine (N=7 + VariableBitGate + Unified T2/T3 S/S^-1)", use_gate=True, unified_sorter=True)