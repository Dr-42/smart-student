# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

import unittest
import numpy as np
from smart_student import PopperianHypothesisSpace, PackedNegativeAxiomMask


class TestPopperianPruning(unittest.TestCase):
    def test_pure_elimination_converges_to_only_logical_option(self):
        space = PopperianHypothesisSpace(n_hypotheses=16)
        true_h = 11
        # Adversary tries 10 low-trust rumors against true_h -> all blocked!
        for _ in range(10):
            res = space.falsify(true_h, source_precision=0.04)
            self.assertTrue(res.startswith("BLOCKED_RUMOR"))
        self.assertEqual(space.neg_mask[true_h], 0)

        # Eliminate all 15 wrong hypotheses via high-precision falsification
        for h in range(16):
            if h == true_h:
                continue
            res = space.falsify(h, source_precision=2.2)
            self.assertTrue(res.startswith("PRUNED_Z2"))

        probs = space.probabilities()
        self.assertAlmostEqual(float(probs[true_h]), 1.0, places=10)
        self.assertLess(space.trace_error(), 1e-13)

        # DMN never re-proposes any falsified dead-end
        rng = np.random.default_rng(7)
        proposals = {space.dmn_propose(rng) for _ in range(100)}
        self.assertEqual(proposals, {true_h})

    def test_path_b_rescue_and_million_scale_packed_mask(self):
        space = PopperianHypothesisSpace(n_hypotheses=16)
        space.falsify(5, source_precision=2.5)
        self.assertEqual(space.neg_mask[5], 1)
        self.assertAlmostEqual(float(space.probabilities()[5]), 0.0, places=12)

        # Low-trust rumor cannot un-prune
        self.assertTrue(space.rescue(5, source_precision=0.04).startswith("BLOCKED_RESCUE"))
        # High-precision calibration retraction rescues h=5
        self.assertTrue(space.rescue(5, source_precision=2.5).startswith("RESCUED_Z2"))
        self.assertEqual(space.neg_mask[5], 0)
        self.assertAlmostEqual(float(space.probabilities()[5]), 1.0 / 16.0, places=10)

        # 1,000,000-hypothesis Tier-3 packed mask fits in 125 KB
        big = PackedNegativeAxiomMask(1_000_000)
        self.assertEqual(big.memory_bytes(), 125_000)
        big.mark_falsified(424_242)
        self.assertTrue(big.is_falsified(424_242))
        self.assertFalse(big.is_falsified(424_243))
        big.unmark(424_242)
        self.assertFalse(big.is_falsified(424_242))


if __name__ == "__main__":
    unittest.main()
