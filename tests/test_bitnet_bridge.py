# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

import unittest
import numpy as np
from smart_student import (
    BitLinear158,
    BitNetSmartStudentBridge,
    PopperianHypothesisSpace,
)


class TestBitNetBridge(unittest.TestCase):
    def test_bitlinear158_exact_add_sub_equivalence(self):
        rng = np.random.default_rng(7)
        W = rng.normal(0.0, 1.0, size=(512, 64)).astype(np.float32)
        layer = BitLinear158(W)
        # Strictly ternary weights {-1, 0, +1}
        self.assertTrue(set(np.unique(layer.W_q)).issubset({-1, 0, 1}))
        x = rng.normal(0.0, 1.0, size=(512,)).astype(np.float32)
        y_addsub = layer.forward_add_sub(x)
        y_ref = layer.forward_matmul_reference(x)
        self.assertLess(float(np.max(np.abs(y_addsub - y_ref))), 1e-6)

    def test_bridge_overrides_stale_parametric_beliefs_and_runs_popperian_loop(self):
        q_lk99 = "Does room temperature superconductivity occur in LK99 copper doped apatite?"
        bridge = BitNetSmartStudentBridge(frozen_parametric_beliefs={q_lk99: 1})
        bridge.ingest_claim("Room temperature superconductivity occurs in LK99 copper doped apatite", 1.5)
        bridge.ingest_claim(
            "Nature retraction confirms room temperature superconductivity does not occur in LK99 copper doped apatite",
            2.5,
        )
        ans = bridge.answer_grounded(q_lk99)
        self.assertEqual(ans["raw_bitnet_parametric"], 1)
        self.assertEqual(ans["smart_student_z2"], 0)
        self.assertEqual(ans["status"], "Z2_OVERRIDE")

        # DMN + Popperian elimination loop
        space = PopperianHypothesisSpace(n_hypotheses=8)
        hyps = [f"Hypothesis_{i}" for i in range(8)]
        res = bridge.run_dmn_popperian_cycle(space, hyps, true_idx=5, rng=np.random.default_rng(42))
        self.assertTrue(res["matched_truth"])
        self.assertEqual(res["dead_end_repeats"], 0)
        self.assertAlmostEqual(res["winner_prob"], 1.0, places=10)


if __name__ == "__main__":
    unittest.main()
