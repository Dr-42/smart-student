# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

import json
import unittest
from smart_student import SmartStudentToolInterface


class TestToolInterface(unittest.TestCase):
    def test_openai_xlam_tool_dispatch_roundtrip(self):
        runtime = SmartStudentToolInterface()
        schemas = runtime.get_tool_schemas()
        names = {s["function"]["name"] for s in schemas}
        self.assertEqual(names, {"ingest_claim", "query_z2", "falsify_hypothesis", "get_memory_stats"})

        r_mint = json.loads(runtime.dispatch_tool_call("ingest_claim", {
            "claim": "1,000 genomes project enables mapping of genetic sequence variation.",
            "polarity": 1,
            "source_precision": 1.5,
        }))
        self.assertEqual(r_mint["action"], "MINT_NEW_Z2")

        # Rumor blocked at 1-bit
        r_rumor = json.loads(runtime.dispatch_tool_call("ingest_claim", {
            "claim": "1,000 genomes project enables mapping of genetic sequence variation.",
            "polarity": 0,
            "source_precision": 0.04,
        }))
        self.assertEqual(r_rumor["action"], "BLOCKED_RUMOR")

        # Official retraction flips Z2 -> 0
        r_flip = json.loads(runtime.dispatch_tool_call("ingest_claim", {
            "claim": "1,000 genomes project enables mapping of genetic sequence variation.",
            "polarity": 0,
            "source_precision": 2.5,
        }))
        self.assertEqual(r_flip["action"], "FLIP_Z2")

        q = json.loads(runtime.dispatch_tool_call("query_z2", {
            "claim": "1,000 genomes project enables mapping of genetic sequence variation.",
        }))
        self.assertTrue(q["found"])
        self.assertEqual(q["z2"], 0)

        stats = json.loads(runtime.dispatch_tool_call("get_memory_stats", "{}"))
        self.assertEqual(stats["concepts"], 1)
        self.assertEqual(stats["rumors_blocked"], 1)


if __name__ == "__main__":
    unittest.main()
