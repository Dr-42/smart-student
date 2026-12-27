# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""Automated tests for 0.0.3 XOR-bound relational triples & multi-hop cascade."""

import unittest
from smart_student.relational import RelationalZ2Graph, bind_triple, unbind_object, symbol_key64


class TestRelationalCascade(unittest.TestCase):
    def test_non_commutative_xor_binding_and_exact_unbinding(self):
        ka, kr, kb = symbol_key64("Drug_A"), symbol_key64("inhibits"), symbol_key64("Pathway_B")
        k_ab = bind_triple(ka, kr, kb)
        k_ba = bind_triple(kb, kr, ka)
        self.assertNotEqual(k_ab, k_ba)
        self.assertEqual(unbind_object(k_ab, ka, kr), kb)

    def test_multi_hop_contradiction_cascade_preserves_unrelated_axioms(self):
        g = RelationalZ2Graph(seed=42)
        k1 = g.add_axiom("Factor_A", "activates", "Pathway_B", truth_bit=1)
        k2 = g.add_axiom("Pathway_B", "drives", "Phenotype_C", truth_bit=1, depends_on=k1)
        k3 = g.add_axiom("Phenotype_C", "requires", "Therapy_D", truth_bit=1, depends_on=k2)
        k_ctrl = g.add_axiom("Unrelated_X", "binds", "Target_Y", truth_bit=1)

        # Verify O(1) unbinding query works
        obj, dist = g.query_object("Factor_A", "activates")
        self.assertEqual(obj, "Pathway_B")
        self.assertEqual(dist, 0)

        # Low-precision rumor must NOT trigger flip or cascade
        res_rumor = g.apply_paradigm_shift(k1, new_bit=0, source_precision=0.04)
        self.assertFalse(res_rumor["root_unlocked"])
        self.assertEqual(g.triples[k1]["truth_bit"], 1)
        self.assertEqual(g.triples[k2]["bit_width"], 1)

        # High-precision Nature shock flips k1 and cascades to flag k2 & k3, leaving k_ctrl at 1-bit
        res = g.apply_paradigm_shift(k1, new_bit=0, source_precision=2.5)
        self.assertTrue(res["root_unlocked"])
        self.assertEqual(g.triples[k1]["truth_bit"], 0)
        self.assertGreaterEqual(g.triples[k2]["bit_width"], 4)
        self.assertGreaterEqual(g.triples[k3]["bit_width"], 4)
        self.assertEqual(g.triples[k_ctrl]["bit_width"], 1)
        self.assertEqual(g.triples[k_ctrl]["status"], "CRYSTALLIZED_1b")


if __name__ == "__main__":
    unittest.main()
