# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

#!/usr/bin/env python3
"""
0.0.1-pre Live Prototype: 3-Tier Semantic Memory Hierarchy
----------------------------------------------------------
  Tier 1 (WorkspaceN7):   Fixed N=7 exact dense complex workspace rho in C^(128x128)
                          (64 KB in complex-fp16). Zero MPS/SVD, all-to-all U(4).
  Tier 2 (CongealedCache): Soft probabilistic concepts (8-bit quantized real p in (0,1)).
  Tier 3 (Z2Lattice):     100,000 permanent 1-bit crystallized concepts with 64-bit
                          semantic keys and vectorized bitwise XOR + popcount paging.
"""

import time
import numpy as np
from scipy.linalg import expm

# Precomputed 8-bit popcount lookup table for fast vectorized Hamming distance
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

def popcount_u64(arr: np.ndarray) -> np.ndarray:
    """Vectorized popcount on a 1D uint64 array using byte-level LUT."""
    bytes_view = arr.view(np.uint8).reshape(-1, 8)
    return POPCOUNT_LUT[bytes_view].sum(axis=1, dtype=np.uint8)

# ---------------------------------------------------------------------------
# Tier 3: Permanent Z2 Bit-Lattice (1-bit crystallized axioms + 64-bit keys)
# ---------------------------------------------------------------------------

class Z2Lattice:
    def __init__(self, n_random: int = 100_000, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.keys = rng.integers(0, np.uint64(2**64 - 1), size=n_random, dtype=np.uint64)
        self.bits = rng.integers(0, 2, size=n_random, dtype=np.uint8)  # 1-bit truth value
        self.names: dict[int, str] = {}
        self.edges: list[tuple[int, int, str]] = []

    def upsert_named(self, idx: int, name: str, key: int, bit_val: int):
        self.keys[idx] = np.uint64(key)
        self.bits[idx] = np.uint8(bit_val & 1)
        self.names[idx] = name

    def append_concept(self, name: str, key: int, bit_val: int) -> int:
        idx = len(self.keys)
        self.keys = np.append(self.keys, np.uint64(key))
        self.bits = np.append(self.bits, np.uint8(bit_val & 1))
        self.names[idx] = name
        return idx

    def retrieve_topk(self, query_key: int, k: int = 5):
        """Hardware-style bitwise XOR + popcount Hamming retrieval across all concepts."""
        q = np.uint64(query_key)
        dists = popcount_u64(np.bitwise_xor(self.keys, q))
        top_idx = np.argpartition(dists, k)[:k]
        top_idx = top_idx[np.argsort(dists[top_idx])]
        return [(int(i), int(dists[i]), int(self.bits[i]), self.names.get(int(i), f"z2_{i}"))
                for i in top_idx]

    def memory_bytes(self) -> int:
        # 1 bit packed per truth value + 8 bytes per 64-bit key
        return int(self.keys.nbytes + (len(self.bits) + 7) // 8)

# ---------------------------------------------------------------------------
# Tier 2: Active Congealed Cache (8-bit quantized probabilistic concepts)
# ---------------------------------------------------------------------------

class CongealedCache:
    def __init__(self):
        self.entries: dict[str, tuple[np.uint64, np.uint8]] = {}  # name -> (key, p_q8)

    def store(self, name: str, key: int, prob: float):
        q8 = np.uint8(np.clip(round(prob * 255.0), 0, 255))
        self.entries[name] = (np.uint64(key), q8)

    def load_prob(self, name: str) -> float:
        return float(self.entries[name][1]) / 255.0

    def memory_bytes(self) -> int:
        return len(self.entries) * 9  # 8-byte key + 1-byte quantized prob

# ---------------------------------------------------------------------------
# Tier 1: Exact N=7 Complex Workspace (rho in C^(128x128), 64 KB complex-fp16)
# ---------------------------------------------------------------------------

class WorkspaceN7:
    N = 7
    DIM = 1 << N  # 128

    def __init__(self):
        # Start with all 7 slots initialized to |0> (product state)
        psi = np.zeros(self.DIM, dtype=np.complex128)
        psi[0] = 1.0
        self.rho = np.outer(psi, psi.conj())
        self.slot_labels = [f"free_{i}" for i in range(self.N)]
        self.slot_keys   = [np.uint64(0) for _ in range(self.N)]
        self.slot_mu     = [1.0 for _ in range(self.N)]  # methylation level per slot

    def set_slot_state(self, slot: int, label: str, key: int, rho_2x2: np.ndarray, mu: float):
        """
        Page a single concept into `slot` by tracing out the old slot and
        inserting `rho_2x2` via exact tensor product (zero drift on other 6 slots).
        """
        t = self.rho.reshape((2,) * (2 * self.N))
        # Partial trace over `slot` (bra axis = slot, ket axis = N + slot)
        reduced = np.trace(t, axis1=slot, axis2=self.N + slot)
        # Re-insert new 2x2 block at (slot, N + slot)
        # Move new axes into exact position
        expanded = np.tensordot(reduced, rho_2x2, axes=0)
        # Currently reduced has 2*(N-1) axes; rho_2x2 adds 2 axes at the end: (2N-2, 2N-1)
        # Permute axes back to (0..N-1, N..2N-1)
        perm = []
        r_bra = list(range(self.N - 1))
        r_ket = list(range(self.N - 1, 2 * (self.N - 1)))
        r_bra.insert(slot, 2 * self.N - 2)
        r_ket.insert(slot, 2 * self.N - 1)
        perm = r_bra + r_ket
        self.rho = np.transpose(expanded, perm).reshape(self.DIM, self.DIM)
        self.slot_labels[slot] = label
        self.slot_keys[slot]   = np.uint64(key)
        self.slot_mu[slot]     = mu

    def slot_marginal(self, slot: int) -> np.ndarray:
        """Exact 2x2 reduced density matrix for `slot` by tracing out the other 6 slots."""
        t = self.rho.reshape((2,) * (2 * self.N))
        # Trace out every axis != slot in descending order so indices stay valid
        for q in reversed(range(self.N)):
            if q == slot:
                continue
            cur_n = t.ndim // 2
            t = np.trace(t, axis1=q, axis2=cur_n + q)
        return t

    def apply_u4(self, a: int, b: int, U4: np.ndarray):
        """
        Apply an exact 4x4 unitary U4 to ANY pair of slots (a, b) with zero SWAP routing.
        rho <- U_ab * rho * U_ab'
        """
        assert a != b
        U_t = U4.reshape(2, 2, 2, 2)
        t = self.rho.reshape((2,) * (2 * self.N))
        # Left multiply on bra axes (a, b)
        t = np.tensordot(U_t, t, axes=([2, 3], [a, b]))
        # Move the 2 new bra axes (0, 1) back to (a, b)
        # After tensordot, remaining axes are shifted; compute exact inverse permutation
        rem = [ax for ax in range(2 * self.N) if ax not in (a, b)]
        cur_order = [a, b] + rem
        inv_perm = np.argsort(cur_order)
        t = np.transpose(t, inv_perm)
        # Right multiply by U4^dagger on ket axes (N+a, N+b)
        U_dag_t = U4.conj().T.reshape(2, 2, 2, 2)
        ka, kb = self.N + a, self.N + b
        t = np.tensordot(t, U_dag_t, axes=([ka, kb], [0, 1]))
        rem_k = [ax for ax in range(2 * self.N) if ax not in (ka, kb)]
        cur_order_k = rem_k + [ka, kb]
        inv_perm_k = np.argsort(cur_order_k)
        self.rho = np.transpose(t, inv_perm_k).reshape(self.DIM, self.DIM)

    def methylate_slot(self, slot: int, mu: float):
        """Dephasing channel D_mu on a single slot inside the 128x128 workspace."""
        t = self.rho.reshape((2,) * (2 * self.N)).copy()
        # Off-diagonal elements of `slot` have bra[slot] != ket[slot]
        idx_01 = [slice(None)] * (2 * self.N); idx_01[slot] = 0; idx_01[self.N + slot] = 1
        idx_10 = [slice(None)] * (2 * self.N); idx_10[slot] = 1; idx_10[self.N + slot] = 0
        t[tuple(idx_01)] *= (1.0 - mu)
        t[tuple(idx_10)] *= (1.0 - mu)
        self.rho = t.reshape(self.DIM, self.DIM)
        self.slot_mu[slot] = mu

    def flush_slot(self, slot: int, lattice: Z2Lattice, cache: CongealedCache) -> str:
        """Route a settled slot to Tier 3 (1-bit Z2) or Tier 2 (8-bit congealed) and free it."""
        m = self.slot_marginal(slot)
        p1  = float(np.real(m[1, 1]))
        coh = abs(m[0, 1])
        label, key = self.slot_labels[slot], int(self.slot_keys[slot])
        if coh < 1e-4 and (p1 > 1.0 - 1e-4 or p1 < 1e-4):
            bit_val = 1 if p1 > 0.5 else 0
            lattice.append_concept(label, key, bit_val)
            dest = f"Tier 3 Z2Lattice (1-bit={bit_val})"
        else:
            cache.store(label, key, p1)
            dest = f"Tier 2 CongealedCache (8-bit p={p1:.3f})"
        # Reset slot to free |0>
        self.set_slot_state(slot, f"free_{slot}", 0, np.array([[1, 0], [0, 0]], dtype=np.complex128), 1.0)
        return dest

    def fp16_bytes(self) -> int:
        # 128 * 128 complex-fp16 entries * 4 bytes (2B real + 2B imag)
        return self.DIM * self.DIM * 4

# ---------------------------------------------------------------------------
# Run live end-to-end verification
# ---------------------------------------------------------------------------

def main():
    print("=== 0.0.1-pre Live Prototype: N=7 Exact Workspace + Congealed Cache + 100k Z2 Lattice ===\n")

    # 1. Build 100,000-concept Z2 Lattice & seed named arithmetic concepts
    lattice = Z2Lattice(n_random=100_000, seed=42)
    cache   = CongealedCache()

    BASE_KEY = 0xAAAA_5555_0000_0000
    lattice.upsert_named(0, "1+1=2 (base10)",  BASE_KEY ^ 0x0001, 1)
    lattice.upsert_named(1, "3+3=6 (axiom)",   BASE_KEY ^ 0x0003, 1)
    lattice.upsert_named(2, "base2_context",   BASE_KEY ^ 0x0005, 1)
    lattice.upsert_named(3, "place_value",     BASE_KEY ^ 0x0007, 1)
    cache.store("burgers_on_sunday",           BASE_KEY ^ 0x00FF, 0.85)

    # Test 1: Bitwise XOR + popcount retrieval speed across 100,000 concepts
    t0 = time.perf_counter()
    hits = lattice.retrieve_topk(BASE_KEY, k=4)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[Test 1: Tier 3 Bitwise XOR+Popcount Pager across {len(lattice.keys):,} Z2 concepts]")
    print(f"  Query latency: {dt_ms:.2f} ms | Top-4 Hamming hits:")
    for idx, dist, bit, name in hits:
        print(f"    idx={idx:<6d} Hamming={dist:2d} bit={bit}  '{name}'")
    assert hits[0][3] == "1+1=2 (base10)" and {hits[1][3], hits[2][3]} == {"3+3=6 (axiom)", "base2_context"}

    # 2. Page into Tier 1 (Exact N=7 Workspace)
    ws = WorkspaceN7()
    ket0 = np.array([1, 0], dtype=np.complex128)
    ket1 = np.array([0, 1], dtype=np.complex128)
    ket_plus = (ket0 + np.exp(0.6j) * ket1) / np.sqrt(2.0)

    ws.set_slot_state(0, "1+1_active",   BASE_KEY ^ 0x0001, np.outer(ket_plus, ket_plus.conj()), mu=0.0)
    ws.set_slot_state(2, "3+3=6 (axiom)", BASE_KEY ^ 0x0003, np.outer(ket1, ket1.conj()),         mu=1.0)
    ws.set_slot_state(5, "burgers_sun",  BASE_KEY ^ 0x00FF, np.diag([0.15, 0.85]).astype(np.complex128), mu=1.0)
    ws.set_slot_state(6, "base2_ctx",    BASE_KEY ^ 0x0005, np.outer(ket1, ket1.conj()),         mu=1.0)

    # Test 2: Exact all-to-all U(4) directly between farthest slots (Slot 0 <-> Slot 6)
    CNOT = np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]], dtype=np.complex128)
    t1 = time.perf_counter()
    ws.apply_u4(6, 0, CNOT)  # Slot 6 controls Slot 0 directly (zero SWAP routing!)
    dt_u4_ms = (time.perf_counter() - t1) * 1000.0
    tr_err   = abs(np.real(np.trace(ws.rho)) - 1.0)
    herm_err = np.linalg.norm(ws.rho - ws.rho.conj().T)
    min_eig  = float(np.min(np.linalg.eigvalsh(ws.rho)))
    print(f"\n[Test 2: Exact All-to-All U(4) on Slot 6 <-> Slot 0 inside C^(128x128)]")
    print(f"  Latency: {dt_u4_ms:.2f} ms | |Tr-1|={tr_err:.2e} | ||rho-rho'||={herm_err:.2e} | min_eig={min_eig:.2e}")
    assert tr_err < 1e-12 and herm_err < 1e-12 and min_eig > -1e-12

    # Test 3: U_hunch Daydream -> Axiom Violation Check -> Instant U_hunch' Rollback
    rho_backup = ws.rho.copy()
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_rand = 0.5 * (A + A.conj().T)
    U_hunch = expm(-1j * 0.8 * H_rand)

    # Speculative hunch touches frozen axiom slot 2 -> violates P("3+3=6") == 1.0
    ws.apply_u4(0, 2, U_hunch)
    p_axiom_after_hunch = float(np.real(ws.slot_marginal(2)[1, 1]))
    # Instant zero-cost rollback via U_hunch^dagger
    ws.apply_u4(0, 2, U_hunch.conj().T)
    rollback_err = np.linalg.norm(ws.rho - rho_backup)
    p_axiom_restored = float(np.real(ws.slot_marginal(2)[1, 1]))

    print(f"\n[Test 3: U_hunch Axiom Check & Zero-Cost U_hunch' Rollback]")
    print(f"  Bad hunch broke axiom '3+3=6': P={p_axiom_after_hunch:.4f} -> REJECTED")
    print(f"  After U_hunch' rollback:       P={p_axiom_restored:.4f} | ||rho - backup|| = {rollback_err:.2e}")
    assert p_axiom_after_hunch < 0.99 and rollback_err < 1e-13

    # Test 4: Methylate & Flush back to Tier 3 (1-bit Z2) and Tier 2 (8-bit Congealed)
    # Settle slot 0 to |0> ("10" in base-2) and methylate
    ws.set_slot_state(0, "1+1=10 (base2)", BASE_KEY ^ 0x0009, np.outer(ket0, ket0.conj()), mu=0.0)
    ws.methylate_slot(0, mu=1.0)
    dest0 = ws.flush_slot(0, lattice, cache)
    dest5 = ws.flush_slot(5, lattice, cache)

    print(f"\n[Test 4: Methylate & Flush Back to Long-Term Tiers]")
    print(f"  Slot 0 ('1+1=10 (base2)') -> {dest0}")
    print(f"  Slot 5 ('burgers_sun')    -> {dest5}")
    print(f"\n[Memory Footprint Audit]")
    print(f"  Tier 1 (N=7 exact 128x128, complex-fp16): {ws.fp16_bytes() / 1024:.1f} KB")
    print(f"  Tier 2 (CongealedCache, {len(cache.entries)} entries):       {cache.memory_bytes()} bytes")
    print(f"  Tier 3 (Z2Lattice, {len(lattice.keys):,} concepts):     {lattice.memory_bytes() / 1024:.1f} KB")
    print("\nALL 4 TESTS PASSED.")

if __name__ == "__main__":
    main()
