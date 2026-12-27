# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

import unittest
import numpy as np
from smart_student import (
    BitLinear158,
    BitNetSmartStudentBridge,
    PopperianHypothesisSpace,
)


class _LeakingBitNetClientStub:
    """Replays exact live BitNet-b1.58-2B-4T parametric leak observed on Fedora 45."""

    def is_available(self) -> bool:
        return True

    def complete(self, *args, **kwargs) -> str:
        return ": 0\nAnswer: Yes, amyloid beta star56 oligomer drives memory impairment."


class TestBitNetBridge(unittest.TestCase):
    def test_bitlinear158_exact_add_sub_equivalence(self):
        rng = np.random.default_rng(7)
        W = rng.normal(0.0, 1.0, size=(512, 64)).astype(np.float32)
        layer = BitLinear158(W)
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

        space = PopperianHypothesisSpace(n_hypotheses=8)
        hyps = [f"Hypothesis_{i}" for i in range(8)]
        res = bridge.run_dmn_popperian_cycle(space, hyps, true_idx=5, rng=np.random.default_rng(42))
        self.assertTrue(res["matched_truth"])
        self.assertEqual(res["dead_end_repeats"], 0)
        self.assertAlmostEqual(res["winner_prob"], 1.0, places=10)

    def test_z2_polarity_guard_intercepts_2b_parametric_leak(self):
        q = "Does amyloid beta star56 oligomer drive memory impairment in Alzheimer models?"
        bridge = BitNetSmartStudentBridge(
            client=_LeakingBitNetClientStub(),
            frozen_parametric_beliefs={q: 1},
        )
        bridge.ingest_claim("Amyloid beta oligomer star56 drives memory impairment in Alzheimer models", 1.5)
        bridge.ingest_claim(
            "Nature retraction confirms amyloid beta oligomer star56 is retracted and does not drive memory impairment in Alzheimer models",
            2.5,
        )
        ans = bridge.answer_grounded(q)
        self.assertTrue(ans["leak_intercepted"])
        self.assertEqual(ans["backend"], "bitnet.cpp-live+z2-guard")
        self.assertTrue(ans["english"].startswith("No —"))
        self.assertEqual(bridge.verbalizer_leaks_caught, 1)


if __name__ == "__main__":
    unittest.main()
