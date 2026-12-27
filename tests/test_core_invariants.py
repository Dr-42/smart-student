# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""Automated regression & CPTP invariant tests for smart-student 0.0.3."""

import unittest
import numpy as np
from smart_student import (
    WorkspaceN7,
    VariableBitUncertaintyGate,
    LearnedFrontendEncoder,
    build_learned_index,
    bloch_to_hermitian_Q,
    expm_hermitian,
)
from smart_student.workspace import X, Y


class TestSmartStudentCore(unittest.TestCase):
    def test_workspace_cptp_and_free_rollback(self):
        ws = WorkspaceN7()
        U = expm_hermitian(np.kron(X, Y), 0.73)
        rho0 = ws.rho.copy()
        ws.apply_subspace_unitary(U, [3, 6])
        tr_err, min_eig = ws.cptp_invariants()
        self.assertLess(tr_err, 1e-12)
        self.assertGreater(min_eig, -1e-12)
        # Exact rollback via U^dag
        ws.apply_subspace_unitary(U.conj().T, [3, 6])
        self.assertLess(float(np.max(np.abs(ws.rho - rho0))), 1e-12)

    def test_variable_bit_gate_five_regimes(self):
        gate = VariableBitUncertaintyGate(seed=42)

        # 1. Surface typo stays 1-bit
        ws = WorkspaceN7()
        max_b = 1
        for t in range(1, 13):
            th = 0.25 if (t % 4 == 1) else (-0.25 if (t % 4 == 2) else 0.0)
            _, _, _, b2 = gate.step(ws, t, surface_theta=th)
            max_b = max(max_b, b2)
        self.assertEqual(max_b, 1)

        # 2. Low-precision rumor stays 1-bit
        ws.reset()
        _, _, _, b2 = gate.step(ws, 1, direct_delta=1.0, source_precision=0.04)
        self.assertEqual(b2, 1)

        # 3. Sustained Path-A drift climbs anti-Zeno ladder to 32-bit
        ws.reset()
        tiers = set()
        for t in range(1, 20):
            _, _, _, b2 = gate.step(ws, t, surface_theta=0.20 if t <= 8 else 0.0)
            tiers.add(b2)
        self.assertIn(4, tiers)
        self.assertIn(32, tiers)

        # 4. Single Nature shock unlocks 32-bit in 1 step
        ws.reset()
        _, C2, _, b2 = gate.step(ws, 1, direct_delta=1.0, source_precision=2.5)
        self.assertEqual(b2, 32)
        self.assertGreater(C2, 0.9)

        # 5. Phase interference: in-phase (0) unlocks 32b vs anti-phase (pi) cancels to 1b
        ws.reset(basis_index=32)  # qubit 1 = |1>, qubit 2 = |0>
        _, C_in, _, b_in = gate.step(ws, 1, direct_delta=1.0, source_precision=0.14, direct_phase=0.0)
        ws.reset(basis_index=32)
        _, C_out, _, b_out = gate.step(ws, 1, direct_delta=1.0, source_precision=0.14, direct_phase=np.pi)
        self.assertEqual(b_in, 32)
        self.assertEqual(b_out, 1)
        self.assertGreater(C_in, 0.25)
        self.assertLess(C_out, 1e-6)

        tr_err, min_eig = ws.cptp_invariants()
        self.assertLess(tr_err, 1e-12)
        self.assertGreater(min_eig, -1e-12)

    def test_two_tailed_importance_index(self):
        rng = np.random.default_rng(7)
        keys = rng.integers(0, np.uint64(2**64 - 1), size=20_000, dtype=np.uint64)
        imp = np.full(20_000, 0.05, dtype=np.float32)
        imp[:500] = 5.0
        idx = build_learned_index(keys, imp, n_base=48, n_hot_splits=16)

        # Register 20 fresh task concepts
        fresh_keys = rng.integers(0, np.uint64(2**64 - 1), size=20, dtype=np.uint64)
        for i, fk in enumerate(fresh_keys):
            idx.register_fresh_concept(int(fk), 20_000 + i, t_now=float(i + 1))

        # TPN mode (m_t=1) must recall 100% of fresh task concepts even with 6-bit corruption
        hits_tpn, hits_dmn = 0, 0
        for i, fk in enumerate(fresh_keys):
            q = np.uint64(fk) ^ np.uint64(0x3F)  # 6 bits flipped
            got_tpn, _, _ = idx.query(int(q), t_now=22.0, tpn_mode=1, cold_fallback=False)
            got_dmn, _, _ = idx.query(int(q), t_now=22.0, tpn_mode=0, cold_fallback=False)
            if got_tpn == 20_000 + i:
                hits_tpn += 1
            if got_dmn == 20_000 + i:
                hits_dmn += 1
        self.assertEqual(hits_tpn, 20)
        self.assertEqual(hits_dmn, 0)

    def test_learned_encoder_hermitian_and_zero_retrain_flip(self):
        rng = np.random.default_rng(7)
        A = rng.normal(0.0, 1.0, (16, 16))
        R, _ = np.linalg.qr(A)
        centers = rng.normal(0.0, 1.5, (4, 16))
        axes = rng.normal(0.0, 1.0, (4, 16))
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        X_tr, c_tr, y_tr, X_te, c_te, y_te = [], [], [], [], [], []
        for cid in range(4):
            s = rng.choice([-1.0, 1.0], (100, 1))
            X_tr.append((centers[cid] + 0.9 * s * axes[cid] + rng.normal(0, 0.35, (100, 16))) @ R)
            c_tr.append(np.full(100, cid, dtype=np.int32))
            y_tr.append((s.ravel() > 0).astype(float))
            st = rng.choice([-1.0, 1.0], (40, 1))
            X_te.append((centers[cid] + 0.9 * st * axes[cid] + rng.normal(0, 0.35, (40, 16))) @ R)
            c_te.append(np.full(40, cid, dtype=np.int32))
            y_te.append((st.ravel() > 0).astype(float))
        X_tr, c_tr, y_tr = np.vstack(X_tr), np.concatenate(c_tr), np.concatenate(y_tr)
        X_te, c_te, y_te = np.vstack(X_te), np.concatenate(c_te), np.concatenate(y_te)

        enc = LearnedFrontendEncoder(in_dim=16, hidden=32, key_bits=64, n_concepts=4)
        enc.train(X_tr, c_tr, y_tr, epochs=220)
        p, u, phi = enc.born_probs(X_te, axiom_bit=1)
        self.assertGreater(float(np.mean((p > 0.5) == y_te)), 0.85)

        Q = bloch_to_hermitian_Q(u[0], phi[0])
        self.assertLess(float(np.max(np.abs(Q - Q.conj().T))), 1e-12)
        eigs = np.linalg.eigvalsh(Q)
        self.assertAlmostEqual(float(eigs[0]), 0.0, places=7)
        self.assertAlmostEqual(float(eigs[1]), 1.0, places=7)

        # Zero-retrain 1-bit flip recovers inverted Concept #0
        m0 = (c_te == 0)
        p_flip, _, _ = enc.born_probs(X_te[m0], axiom_bit=0)
        self.assertGreater(float(np.mean((p_flip > 0.5) == (1.0 - y_te[m0]))), 0.85)


if __name__ == "__main__":
    unittest.main()
