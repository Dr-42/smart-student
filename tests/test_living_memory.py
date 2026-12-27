# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

import unittest
from smart_student import LivingMemoryEngine, UnsupervisedTextEncoder


class TestLivingMemory(unittest.TestCase):
    def test_unsupervised_minting_rumors_retractions_and_drift(self):
        enc = UnsupervisedTextEncoder(dim=512, seed=42)
        mem = LivingMemoryEngine(enc, mint_hamming_tau=20)

        # 1. Mint baseline + confirm paraphrase/typo without duplicating keys
        r1 = mem.ingest("Mitochondrial DNA is inherited strictly through the maternal lineage", 1.5)
        r2 = mem.ingest("Mitchondrial DNA inherits strictly through maternal lineage", 1.0)
        self.assertTrue(r1.startswith("MINT_NEW_Z2"))
        self.assertTrue(r2.startswith("CONFIRM_Z2"))
        self.assertEqual(len(mem.keys), 1)

        # 2. Low-trust rumor blocked at 1-bit Z2
        rumor = mem.ingest("Viral rumor claims mitochondrial DNA is not inherited through maternal lineage", 0.04)
        self.assertTrue(rumor.startswith("BLOCKED_RUMOR"))
        val, _ = mem.query("Is mitchondrial DNA inherited via maternal lineage?")
        self.assertEqual(val, 1)

        # 3. Path-B high-precision 1-step retraction
        mem.ingest("Room temperature superconductivity occurs in LK99 copper doped apatite", 1.5)
        retract = mem.ingest(
            "Nature retraction confirms room temperature superconductivity does not occur in LK99 copper doped apatite",
            2.5,
        )
        self.assertTrue(retract.startswith("FLIP_Z2"))
        val_lk, _ = mem.query("Does room temperature superconductivity occur in LK99 copper doped apatite?")
        self.assertEqual(val_lk, 0)

        # 4. Path-A gradual multi-study reversal
        mem.ingest("Daily low dose aspirin prevents primary cardiovascular events in healthy elderly", 1.5)
        studies = [
            "ASPREE trial shows daily low dose aspirin does not prevent primary cardiovascular events in healthy elderly",
            "Followup cohort confirms daily low dose aspirin fails to prevent primary cardiovascular events in healthy elderly",
            "Meta analysis confirms daily low dose aspirin does not prevent primary cardiovascular events in healthy elderly",
            "Updated clinical consensus finds daily low dose aspirin no longer prevents primary cardiovascular events in healthy elderly",
        ]
        statuses = [mem.ingest(s, 0.45) for s in studies]
        self.assertTrue(statuses[0].startswith("WAKE_BUFFER"))
        self.assertTrue(any(s.startswith("FLIP_Z2") for s in statuses))
        val_asp, _ = mem.query("Does daily low dose aspirin prevent primary cardiovascular events in healthy elderly?")
        self.assertEqual(val_asp, 0)


if __name__ == "__main__":
    unittest.main()
