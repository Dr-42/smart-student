# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""
0.0.3 Milestone 4: Popperian Negative-Axiom 1-Bit Pruning Mask Benchmark
------------------------------------------------------------------------
"Science is a story of a million failures that ultimately make the single
success condition 'the only logical option'."

Tests 5 regimes inside the exact N=7 (128x128) workspace + Tier-3 1-bit mask:
  1. Pure Elimination Discovery (15 failures -> 1 surviving truth reaches P=1.0000
     with ZERO positive hints and ZERO destructive interference on survivors)
  2. Rumor Immunity (20 low-trust rumors targeting the true hypothesis -> 20/20 blocked)
  3. Path-A Gradual Falsification (4 independent moderate trials climb k0->k1->k2->PRUNE)
  4. DMN Zero-Repeat Loop (500 DMN proposals vs. Naive Overwrite & Soft-Decay baselines)
  5. Path-B Apparatus-Error Rescue + 1,000,000-Hypothesis Bit-Packed Mask Footprint
"""

import time
import numpy as np

# Import directly from package when run from repo, or fallback to local path
import sys
from pathlib import Path

_REPO_SRC = Path(__file__).resolve().parents[2] / "intermediate" / "semantic-encoding-0.0.2-pre" / "src"
if _REPO_SRC.exists():
    sys.path.insert(0, str(_REPO_SRC))
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smart_student import PopperianHypothesisSpace, PackedNegativeAxiomMask


class NaiveGreedyBaseline:
    """Tracks only a single active hypothesis; forgets past dead-ends when switching."""

    def __init__(self, n_hypotheses: int = 16, seed: int = 42):
        self.n = n_hypotheses
        self.rng = np.random.default_rng(seed)
        self.current = int(self.rng.integers(0, n_hypotheses))

    def falsify(self, hyp_idx: int, source_precision: float = 2.0):
        # No source-precision gate and no negative-axiom memory
        if hyp_idx == self.current:
            self.current = int(self.rng.integers(0, self.n))

    def dmn_propose(self) -> int:
        return int(self.rng.integers(0, self.n))


class SoftDecayBaseline:
    """Float32 soft weight decay: penalizes falsified logits without hard 1-bit masking."""

    def __init__(self, n_hypotheses: int = 16, decay: float = 0.25):
        self.weights = np.ones(n_hypotheses, dtype=np.float32) / n_hypotheses
        self.decay = decay

    def falsify(self, hyp_idx: int, source_precision: float = 2.0):
        # Soft penalty leaks mass into falsified hypotheses & reacts to rumors
        factor = self.decay if source_precision >= 0.2 else 0.85
        self.weights[hyp_idx] *= factor
        self.weights /= self.weights.sum()

    def prob(self, hyp_idx: int) -> float:
        return float(self.weights[hyp_idx])

    def dmn_propose(self, rng: np.random.Generator) -> int:
        return int(rng.choice(len(self.weights), p=self.weights))


def run_benchmark():
    rng = np.random.default_rng(42)
    true_h = 11

    space = PopperianHypothesisSpace(n_hypotheses=16)
    naive = NaiveGreedyBaseline(n_hypotheses=16, seed=42)
    soft = SoftDecayBaseline(n_hypotheses=16, decay=0.25)

    print("=" * 102)
    print("0.0.3 MILESTONE 4: POPPERIAN NEGATIVE-AXIOM 1-BIT PRUNING MASKS (EXACT N=7 PROJECTOR)")
    print("=" * 102)

    # --- Regime 1 & 2: Interleave 20 rumors against true_h + 14 Path-B eliminations + 1 Path-A elimination ---
    rumor_blocks = 0
    for _ in range(20):
        r = space.falsify(true_h, source_precision=0.04)
        rumor_blocks += int(r.startswith("BLOCKED_RUMOR"))
        naive.falsify(true_h, source_precision=0.04)
        soft.falsify(true_h, source_precision=0.04)

    # Path-A gradual falsification of h=0 via 4 independent moderate trials (pi=0.45)
    path_a_trace = [space.falsify(0, source_precision=0.45) for _ in range(4)]
    soft.falsify(0, source_precision=0.45)
    naive.falsify(0, source_precision=0.45)

    # Path-B high-precision falsification of remaining 14 wrong hypotheses (1..15 except true_h=11)
    milestones = []
    eliminated = {0}
    for h in range(1, 16):
        if h == true_h:
            continue
        space.falsify(h, source_precision=2.2)
        soft.falsify(h, source_precision=2.2)
        naive.falsify(h, source_precision=2.2)
        eliminated.add(h)
        if len(eliminated) in (1, 5, 10, 14, 15):
            p_ss = float(space.probabilities()[true_h])
            p_soft = soft.prob(true_h)
            milestones.append((len(eliminated), p_ss, p_soft, space.trace_error()))

    print("REGIME 1: PURE ELIMINATION CONVERGENCE (true_h=11 NEVER POSITIVELY HINTED)")
    print(f"  {'Failures Pruned':16s} | {'smart-student P(h*)':20s} | {'Soft-Decay P(h*)':18s} | {'|Tr(rho)-1|':12s}")
    print("  " + "-" * 74)
    for k, p_ss, p_soft, terr in milestones:
        print(f"  {k:2d} / 15 pruned   | {100*p_ss:18.2f}%  | {100*p_soft:16.2f}%  | {terr:.2e}")

    print("\nREGIME 2 & 3: RUMOR IMMUNITY + PATH-A GRADUAL FALSIFICATION")
    print(f"  Adversarial Rumors on h* (pi=0.04) : {rumor_blocks}/20 blocked at 1-bit (P(h*) intact)")
    print(f"  Path-A 4-Study Falsification (h=0) : {' -> '.join(path_a_trace)}")

    # --- Regime 4: 500 DMN Proposals — Dead-End Repeat Rate ---
    dmn_ss_repeats = sum(int(space.dmn_propose(rng) in eliminated) for _ in range(500))
    dmn_soft_repeats = sum(int(soft.dmn_propose(rng) in eliminated) for _ in range(500))
    dmn_naive_repeats = sum(int(naive.dmn_propose() in eliminated) for _ in range(500))

    print("\nREGIME 4: 500 DMN (m_t=0) PROPOSALS — WASTED DEAD-END RE-PROPOSAL RATE")
    print(f"  Naive Greedy  : {dmn_naive_repeats:3d}/500 dead-end repeats ({100*dmn_naive_repeats/500:5.1f}%)")
    print(f"  Soft-Decay    : {dmn_soft_repeats:3d}/500 dead-end repeats ({100*dmn_soft_repeats/500:5.1f}%)")
    print(f"  smart-student : {dmn_ss_repeats:3d}/500 dead-end repeats ({100*dmn_ss_repeats/500:5.1f}%)")

    # --- Regime 5: Path-B Apparatus-Error Rescue + 1M-Hypothesis Packed Mask ---
    r_rumor = space.rescue(3, source_precision=0.04)
    r_valid = space.rescue(3, source_precision=2.5)
    p_after_rescue = space.probabilities()

    t0 = time.perf_counter()
    mask_1m = PackedNegativeAxiomMask(1_000_000)
    # Mark 999,900 dead-ends in vectorized numpy byte fill for speed, then test O(1) lookup
    mask_1m.bits[:] = 0xFF
    for survivor in range(100):
        mask_1m.unmark(survivor * 10_000)
    t_init_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    checked = sum(int(not mask_1m.is_falsified(i * 10_000)) for i in range(100))
    t_check_us = (time.perf_counter() - t1) * 1e6

    print("\nREGIME 5: PATH-B PARADIGM RESCUE + 1,000,000-HYPOTHESIS 1-BIT PACKED MASK")
    print(f"  False-Rumor Rescue (pi=0.04)  : {r_rumor}")
    print(f"  Apparatus-Error Rescue (2.5)  : {r_valid} -> P(h=3)={p_after_rescue[3]:.4f}, P(h=11)={p_after_rescue[11]:.4f}")
    print(
        f"  1,000,000 Negative Axioms     : {mask_1m.memory_bytes():,} bytes ({mask_1m.memory_bytes()/1024:.1f} KB, "
        f"vs. 4.0 MB float32 — 32x smaller!) | 100 survivor checks = {checked}/100 in {t_check_us:.1f} us"
    )
    print("=" * 102)


if __name__ == "__main__":
    run_benchmark()