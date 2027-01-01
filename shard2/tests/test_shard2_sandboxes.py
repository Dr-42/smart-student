import sys
import unittest
from pathlib import Path
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import unified_closed_loop_sandbox as ucl


class TestShard2Sandboxes(unittest.TestCase):
    def test_abtt_shared_key_separates_anisotropy_cone(self):
        rng = np.random.default_rng(2027)
        model = ucl.UnifiedBitNetSandbox(rng)
        abtt = ucl.ABTTSharedKey(ucl.D, n_bits=ucl.N_BITS, k_top=3, seed=7)
        X_cal = np.stack([model.make_l6_state(topic_name=None, rng_local=rng) for _ in range(32)], axis=0)
        abtt.fit(X_cal)

        raw_u = abtt.transform(X_cal[:20], use_abtt=False)
        abtt_u = abtt.transform(X_cal[:20], use_abtt=True)
        tri = np.triu_indices(20, k=1)
        raw_cos = float(np.mean((raw_u @ raw_u.T)[tri]))
        abtt_cos = float(np.mean((abtt_u @ abtt_u.T)[tri]))
        self.assertGreater(raw_cos, 0.90)
        self.assertLess(abs(abtt_cos), 0.20)

    def test_z2_lattice_auto_gate_zero_false_triggers(self):
        rng = np.random.default_rng(2027)
        model = ucl.UnifiedBitNetSandbox(rng)
        abtt = ucl.ABTTSharedKey(ucl.D, n_bits=ucl.N_BITS, k_top=3, seed=7)
        X_cal = np.stack([model.make_l6_state(topic_name=None, rng_local=rng) for _ in range(32)], axis=0)
        abtt.fit(X_cal)

        bits_cal = abtt.lsh_bits(X_cal, use_abtt=True)
        dists = [int(np.sum(bits_cal[i] != bits_cal[j])) for i in range(32) for j in range(i + 1, 32)]
        thresh = int(np.mean(dists) - 3.5 * np.std(dists))
        lat = ucl.Z2LatticeMemory(hamming_threshold=thresh)
        for tp in ucl.TOPICS:
            lat.write(abtt.lsh_bits(model.make_l6_state(tp["name"], False, rng), True), tp["name"], tp["fals"])

        para_hits = sum(
            1 for tp in ucl.TOPICS for _ in range(5)
            if (lat.read(abtt.lsh_bits(model.make_l6_state(tp["name"], True, rng), True))[0] or {}).get("topic") == tp["name"]
        )
        neut_fp = sum(
            1 for _ in range(30)
            if lat.read(abtt.lsh_bits(model.make_l6_state(None, False, rng), True))[0] is not None
        )
        self.assertEqual(para_hits, 20)
        self.assertEqual(neut_fp, 0)


if __name__ == "__main__":
    unittest.main()
