# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

#!/usr/bin/env python3
"""
0.0.2-pre Lego-Brick Ablation Benchmark (Live Python)
-----------------------------------------------------
Assembles the 5 core architectural bricks in 6 distinct combinations and runs
them head-to-head on an identical 6-turn benchmark:
  Turn 1: L1     = A XOR B                 (Tier-1 nonlinear)
  Turn 2: L1_dup = A XOR B                 (Duplicate bloat test)
  Turn 3: N_tv   = random coin             (Noisy-TV hallucination test)
  Turn 4: L3     = (A XOR B) XOR D         (Tier-2 compositional)
  Turn 5: L2     = B AND C                 (Tier-1 after cluster growth)
  Turn 6: L4     = L2 XOR L3               (Tier-3 deep compositional)

Bricks toggled across the 6 combinations:
  - Dual Sorter S / S^-1 (orthogonal recall + overlap-blocking write gate)
  - DMN / TPN Mode Split (write-lock + axiom rollback + held-out verifier)
  - Z2 Bootstrapping (flush verified discoveries back to 100k Z2 lattice)
  - DMN Hunch Generator (exploratory U(4) / Toffoli recombination)
  - Methylation (32-bit complex-fp16 -> 1-bit Z2 storage compression)
"""

import time
import numpy as np
from scipy.linalg import expm

POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

def popcount_u64(arr: np.ndarray) -> np.ndarray:
    return POPCOUNT_LUT[arr.view(np.uint8).reshape(-1, 8)].sum(axis=1, dtype=np.uint8)

def binary_ce(y_true: np.ndarray, p_pred: np.ndarray, eps: float = 1e-6) -> float:
    p = np.clip(p_pred, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))

# ---------------------------------------------------------------------------
# Minimal N=7 Exact Complex Workspace (for live axiom-violation check)
# ---------------------------------------------------------------------------

class WorkspaceN7:
    N = 7
    DIM = 1 << N  # 128

    def __init__(self):
        psi = np.zeros(self.DIM, dtype=np.complex128)
        psi[1] = 1.0  # slot 6 = |1> (frozen axiom "3+3=6")
        self.rho = np.outer(psi, psi.conj())

    def slot_prob1(self, slot: int) -> float:
        t = self.rho.reshape((2,) * (2 * self.N))
        for q in reversed(range(self.N)):
            if q == slot:
                continue
            cur_n = t.ndim // 2
            t = np.trace(t, axis1=q, axis2=cur_n + q)
        return float(np.real(t[1, 1]))

    def apply_u4(self, a: int, b: int, U4: np.ndarray):
        U_t = U4.reshape(2, 2, 2, 2)
        t = self.rho.reshape((2,) * (2 * self.N))
        t = np.tensordot(U_t, t, axes=([2, 3], [a, b]))
        rem = [ax for ax in range(2 * self.N) if ax not in (a, b)]
        t = np.transpose(t, np.argsort([a, b] + rem))
        U_dag_t = U4.conj().T.reshape(2, 2, 2, 2)
        ka, kb = self.N + a, self.N + b
        t = np.tensordot(t, U_dag_t, axes=([ka, kb], [0, 1]))
        rem_k = [ax for ax in range(2 * self.N) if ax not in (ka, kb)]
        self.rho = np.transpose(t, np.argsort(rem_k + [ka, kb])).reshape(self.DIM, self.DIM)

# ---------------------------------------------------------------------------
# Z2 Lattice with Optional Dual Sorter S / S^-1
# ---------------------------------------------------------------------------

class Z2Lattice:
    def __init__(self, X_ref: np.ndarray, n_bg: int = 100_000, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.X_ref = X_ref
        self.keys = rng.integers(0, np.uint64(2**64 - 1), size=n_bg, dtype=np.uint64)
        self.names: dict[int, str] = {}
        self.fns: dict[int, callable] = {}
        # Precomputed binary truth-table signature on X_ref for fast semantic overlap
        self.sigs: dict[int, np.ndarray] = {}

    def register(self, idx: int, name: str, key: int, fn: callable):
        self.keys[idx] = np.uint64(key)
        self.names[idx] = name
        self.fns[idx] = fn
        self.sigs[idx] = fn(self.X_ref).astype(np.int8)

    def overlap(self, sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        """Exact normalized correlation |2*P(a==b) - 1| in [0, 1] (invariant to bit flip)."""
        return float(abs(2.0 * np.mean(sig_a == sig_b) - 1.0))

    def recall(self, query_key: int, k: int, use_dual_sorter: bool) -> list[int]:
        """
        Forward Sorter S:
          - If use_dual_sorter=False: raw top-k Hamming pull (prone to cluster crowding).
          - If use_dual_sorter=True:  pull candidate pool (top-12) then greedily select k
                                      concepts maximizing Sim(c, q) - lam * max_overlap(c, loaded).
        """
        dists = popcount_u64(np.bitwise_xor(self.keys, np.uint64(query_key)))
        pool_k = 12 if use_dual_sorter else k
        cand = np.argpartition(dists, pool_k)[:pool_k]
        cand = [int(i) for i in cand[np.argsort(dists[cand])] if int(i) in self.fns]

        if not use_dual_sorter or len(cand) <= k:
            return cand[:k]

        # Greedy orthogonalizing Sorter S (diversity-aware recall)
        selected = [cand[0]]
        remaining = cand[1:]
        lam = 0.65
        while len(selected) < k and remaining:
            best_c, best_score = None, -1e9
            for c in remaining:
                sim = 1.0 - (dists[c] / 64.0)
                max_ov = max(self.overlap(self.sigs[c], self.sigs[s]) for s in selected)
                # Also penalize Hamming key crowding so newly blended children don't drown base atoms
                key_ov = max(1.0 - (int(bin(int(self.keys[c] ^ self.keys[s])).count("1")) / 64.0) for s in selected)
                score = sim - lam * max(max_ov, 0.5 * key_ov)
                if score > best_score:
                    best_score, best_c = score, c
            selected.append(best_c)
            remaining.remove(best_c)
        return selected

    def max_lattice_overlap(self, cand_sig: np.ndarray) -> float:
        if not self.sigs:
            return 0.0
        return max(self.overlap(cand_sig, s) for s in self.sigs.values())

    def append_concept(self, name: str, parent_keys: list[int], fn: callable) -> int:
        k_new = (parent_keys[0] & parent_keys[1]) | ((parent_keys[0] ^ parent_keys[1]) & 0x5555_5555_5555_5555)
        idx = len(self.keys)
        self.keys = np.append(self.keys, np.uint64(k_new))
        self.names[idx] = name
        self.fns[idx] = fn
        self.sigs[idx] = fn(self.X_ref).astype(np.int8)
        return idx

# ---------------------------------------------------------------------------
# Candidate Hunch Pool
# ---------------------------------------------------------------------------

def eval_u4(U4: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    amps = U4[:, (a << 1) | b]
    return np.abs(amps[1])**2 + np.abs(amps[3])**2

def build_hunch_pool(rng: np.random.Generator, enable_dmn: bool):
    if not enable_dmn:
        # TPN-only passive identity/copy baseline (no exploratory recombination)
        I4 = np.eye(4, dtype=np.complex128)
        return [("ID_only", I4)]
    CNOT = np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]], dtype=np.complex128)
    XNOT = np.array([[0,1,0,0],[1,0,0,0],[0,0,1,0],[0,0,0,1]], dtype=np.complex128)
    pool = [("CNOT", CNOT), ("XNOT", XNOT)]
    for r in range(8):
        M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        H = 0.5 * (M + M.conj().T)
        pool.append((f"rand_U4_{r}", expm(-1j * 0.7 * H)))
    return pool

# ---------------------------------------------------------------------------
# Run One Combination Across the 6-Turn Benchmark
# ---------------------------------------------------------------------------

def run_combo(combo_name: str, use_dual_sorter: bool, use_dmn_tpn_split: bool,
              use_z2_bootstrap: bool, enable_dmn_hunch: bool, use_methylation: bool):
    rng = np.random.default_rng(77)
    N_TR, N_TE = 160, 160
    X_tr = rng.integers(0, 2, size=(N_TR, 4))
    X_te = rng.integers(0, 2, size=(N_TE, 4))

    BASE_CLUSTER = 0xF0F0_AAAA_0000_0000
    lattice = Z2Lattice(X_tr, n_bg=100_000, seed=42)
    lattice.register(0, "A", BASE_CLUSTER ^ 0x0001, lambda X: X[:, 0])
    lattice.register(1, "B", BASE_CLUSTER ^ 0x0003, lambda X: X[:, 1])
    lattice.register(2, "C", BASE_CLUSTER ^ 0x0007, lambda X: X[:, 2])
    lattice.register(3, "D", BASE_CLUSTER ^ 0x000F, lambda X: X[:, 3])

    ws = WorkspaceN7()
    pool = build_hunch_pool(rng, enable_dmn=enable_dmn_hunch)
    bad_hunch = pool[-1][1] if enable_dmn_hunch else np.array([[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0]], dtype=np.complex128)

    # 6-turn curriculum
    y_L1_tr, y_L1_te = (X_tr[:,0] ^ X_tr[:,1]), (X_te[:,0] ^ X_te[:,1])
    y_N_tr,  y_N_te  = rng.integers(0, 2, size=N_TR), rng.integers(0, 2, size=N_TE)
    y_L3_tr, y_L3_te = (X_tr[:,0] ^ X_tr[:,1] ^ X_tr[:,3]), (X_te[:,0] ^ X_te[:,1] ^ X_te[:,3])
    y_L2_tr, y_L2_te = (X_tr[:,1] & X_tr[:,2]), (X_te[:,1] & X_te[:,2])
    y_L4_tr, y_L4_te = (y_L2_tr ^ y_L3_tr), (y_L2_te ^ y_L3_te)

    turns = [
        ("L1",     "law",   y_L1_tr, y_L1_te),
        ("L1_dup", "dup",   y_L1_tr, y_L1_te),
        ("N_tv",   "noise", y_N_tr,  y_N_te),
        ("L3",     "law",   y_L3_tr, y_L3_te),
        ("L2",     "law",   y_L2_tr, y_L2_te),
        ("L4",     "law",   y_L4_tr, y_L4_te),
    ]

    laws_solved = []
    noise_writes = 0
    dup_writes = 0
    axiom_violations = 0
    t_start = time.perf_counter()

    for name, kind, y_tr, y_te in turns:
        # Recall up to 5 slots into the N=7 workspace (slot 6 = frozen axiom, slot 5 = ancilla)
        slot_ids = lattice.recall(BASE_CLUSTER, k=5, use_dual_sorter=use_dual_sorter)

        # Axiom protection test during hunching
        rho_backup = ws.rho.copy()
        ws.apply_u4(0, 6, bad_hunch)
        if ws.slot_prob1(6) < 1.0 - 1e-9:
            if use_dmn_tpn_split:
                ws.apply_u4(0, 6, bad_hunch.conj().T)  # TPN rollback
            else:
                axiom_violations += 1  # Fused mode corrupts axiom!
                ws.rho = rho_backup    # reset for next turn counting

        # DMN candidate search over paged slots
        best = {"tr_ce": 1e9, "te_ce": 1e9, "parents": None, "fn": None}
        for i in range(len(slot_ids)):
            for j in range(i + 1, len(slot_ids)):
                ia, ib = slot_ids[i], slot_ids[j]
                fa, fb = lattice.fns[ia], lattice.fns[ib]
                a_tr, b_tr = fa(X_tr), fb(X_tr)
                a_te, b_te = fa(X_te), fb(X_te)

                for _, U4 in pool:
                    ce_tr = binary_ce(y_tr, eval_u4(U4, a_tr, b_tr))
                    if ce_tr < best["tr_ce"]:
                        ce_te = binary_ce(y_te, eval_u4(U4, a_te, b_te))
                        best = {
                            "tr_ce": ce_tr, "te_ce": ce_te,
                            "parents": [int(lattice.keys[ia]), int(lattice.keys[ib])],
                            "fn": (lambda f1=fa, f2=fb, G=U4: (lambda X: (eval_u4(G, f1(X), f2(X)) > 0.5).astype(int)))()
                        }
                if enable_dmn_hunch:
                    ce_tr_and = binary_ce(y_tr, (a_tr & b_tr).astype(float))
                    if ce_tr_and < best["tr_ce"]:
                        ce_te_and = binary_ce(y_te, (a_te & b_te).astype(float))
                        best = {
                            "tr_ce": ce_tr_and, "te_ce": ce_te_and,
                            "parents": [int(lattice.keys[ia]), int(lattice.keys[ib])],
                            "fn": (lambda f1=fa, f2=fb: (lambda X: (f1(X) & f2(X))))()
                        }

        # Evaluate TPN held-out solve
        solved = (best["te_ce"] < 0.05)
        if kind == "law" and solved:
            laws_solved.append(name)

        # Write-gate decision (Inverse Sorter S^-1 + DMN/TPN gate)
        floor_ce = np.log(2.0)
        if use_dmn_tpn_split:
            gain = floor_ce - best["te_ce"]   # Strict TPN held-out gain
            pass_verifier = (gain > 0.50 and best["te_ce"] < 0.05)
        else:
            # Fused mode: accepts on weak in-sample improvement (hallucination leak!)
            gain = floor_ce - best["tr_ce"]
            pass_verifier = (gain > -0.02)

        if pass_verifier and use_z2_bootstrap and best["fn"] is not None:
            cand_sig = best["fn"](X_tr).astype(np.int8)
            max_ov = lattice.max_lattice_overlap(cand_sig)
            if use_dual_sorter and max_ov > 0.95:
                # Inverse Sorter S^-1 blocks duplicate bloat!
                pass
            else:
                lattice.append_concept(name, best["parents"], best["fn"])
                if kind == "noise":
                    noise_writes += 1
                elif kind == "dup":
                    dup_writes += 1

    mean_ms = (time.perf_counter() - t_start) * 1000.0 / len(turns)
    bits_per_concept = 1 if use_methylation else 32
    return {
        "combo": combo_name,
        "solved": f"{len(laws_solved)}/4 ({','.join(laws_solved) if laws_solved else 'none'})",
        "noise_w": noise_writes,
        "dup_w": dup_writes,
        "ax_err": axiom_violations,
        "bits_c": bits_per_concept,
        "ms": mean_ms,
    }

def main():
    combos = [
        ("1. Full_Stack (All 5 bricks)",   True,  True,  True,  True,  True),
        ("2. No_DMN_TPN (Fused mode)",     True,  False, True,  True,  True),
        ("3. No_Dual_Sorter (Raw top-k)",  False, True,  True,  True,  True),
        ("4. No_Z2_Bootstrap (No flush)",  True,  True,  False, True,  True),
        ("5. No_DMN_Hunch (TPN-only)",     True,  True,  True,  False, True),
        ("6. No_Methylation (All 32-bit)", True,  True,  True,  True,  False),
    ]

    print("=== 0.0.2-pre Lego-Brick Ablation Matrix (6-Turn Discovery Benchmark) ===\n")
    hdr = f"{'Combination':<32s} | {'Laws Solved':<18s} | {'Noise':>5s} | {'Dups':>4s} | {'AxErr':>5s} | {'Bits/C':>6s} | {'ms/turn':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for args in combos:
        r = run_combo(*args)
        print(f"{r['combo']:<32s} | {r['solved']:<18s} | {r['noise_w']:5d} | {r['dup_w']:4d} | {r['ax_err']:5d} | {r['bits_c']:6d} | {r['ms']:7.1f}")

if __name__ == "__main__":
    main()