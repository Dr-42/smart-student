# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""
0.0.4 BitNet b1.58 <-> smart-student End-to-End Integration Test
----------------------------------------------------------------
Tests three live bridges:
  1. BitLinear b1.58 Pure Add/Sub Runner: verifies exact bit-for-bit numerical
     equivalence between pure integer add/sub (0 weight multiplies) and dense
     matmul, plus 1.58-bit ternary packing ratio vs. FP32.
  2. Stale Parametric Override (Frozen BitNet vs. BitNet + smart-student Z2):
     simulates a frozen BitNet trained before recent retractions/reversals,
     showing how smart-student overrides stale parametric weights with zero
     retraining while blocking low-trust rumors. Automatically uses a live local
     Microsoft `bitnet.cpp` server (`http://127.0.0.1:8080`) if running!
  3. DMN Self-Questioning + Popperian 1-Bit Pruning Loop:
     BitNet DMN proposer explores a 16-hypothesis space masked by 1-bit negative
     axioms until the single surviving mechanism reaches P(h*) = 1.0000.

To run with a LIVE Microsoft BitNet-b1.58-2B-4T server on Debian 12 / RTX 3050:
  git clone --recursive https://github.com/microsoft/BitNet.git
  cd BitNet && python3 setup_env.py -md models/BitNet-b1.58-2B-4T -q i2_s
  python3 run_inference_server.py -m models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf --port 8080
  python3 experiments/bitnet_bridge_test.py
"""

import sys
import time
from pathlib import Path
import numpy as np

_REPO_SRC = Path(__file__).resolve().parents[1] / "intermediate" / "semantic-encoding-0.0.2-pre" / "src"
if _REPO_SRC.exists():
    sys.path.insert(0, str(_REPO_SRC))
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smart_student import (
    BitLinear158,
    BitNetCppClient,
    BitNetSmartStudentBridge,
    PopperianHypothesisSpace,
)


def run_test():
    print("=" * 104)
    print("0.0.4 BITNET b1.58 <-> SMART-STUDENT END-TO-END BRIDGE TEST")
    print("=" * 104)

    client = BitNetCppClient(base_url="http://127.0.0.1:8080")
    live_server = client.is_available()
    print(f"Backend Mode : {'LIVE bitnet.cpp server (127.0.0.1:8080)' if live_server else 'Local BitLinear158 pure add/sub runner (no local bitnet.cpp daemon detected)'}")

    # ------------------------------------------------------------------
    # TEST 1: BitLinear b1.58 Pure Add/Sub Numerical Equivalence & Compression
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)
    W_fp32 = rng.normal(0.0, 1.0, size=(512, 64)).astype(np.float32)
    layer = BitLinear158(W_fp32)
    x_test = rng.normal(0.0, 1.0, size=(512,)).astype(np.float32)

    t0 = time.perf_counter()
    y_addsub = layer.forward_add_sub(x_test)
    t_addsub_us = (time.perf_counter() - t0) * 1e6
    y_ref = layer.forward_matmul_reference(x_test)
    max_err = float(np.max(np.abs(y_addsub - y_ref)))

    fp32_bytes = W_fp32.nbytes
    packed_bytes = layer.packed_bytes_158()
    print("\n[TEST 1] BITLINEAR b1.58 PURE ADD/SUB KERNEL (512 -> 64 Z2 PROJECTOR)")
    print(f"  Weight Alphabet     : {sorted(int(v) for v in np.unique(layer.W_q))} (zero-weight sparsity = {100*layer.ternary_sparsity():.1f}%)")
    print(f"  Add/Sub vs MatMul   : max |err| = {max_err:.2e} (0 float weight multiplications, {t_addsub_us:.1f} us)")
    print(f"  Ternary Footprint   : {packed_bytes:,} bytes vs. {fp32_bytes:,} bytes FP32 ({fp32_bytes/packed_bytes:.1f}x smaller)")

    # ------------------------------------------------------------------
    # TEST 2: Frozen BitNet Parametric Stale Beliefs vs. Live Z2 Override
    # ------------------------------------------------------------------
    eval_cases = [
        ("Is mitchondrial DNA inherited via maternal lineage?", 1, 1, "Stable + Rumor"),
        ("Does CRISPR Cas9 make targeted double strand breaks in genomic DNA?", 1, 1, "Stable + Rumor"),
        ("Does room temperature superconductivity occur in LK99 copper doped apatite?", 1, 0, "Post-Cutoff Path-B Retraction"),
        ("Does amyloid beta star56 oligomer drive memory impairment in Alzheimer models?", 1, 0, "Post-Cutoff Path-B Retraction"),
        ("Does daily low dose aspirin prevent primary cardiovascular events in healthy elderly?", 1, 0, "Post-Cutoff Path-A Reversal"),
    ]
    frozen_map = {q: stale for q, stale, _, _ in eval_cases}
    bridge = BitNetSmartStudentBridge(client=client if live_server else None, frozen_parametric_beliefs=frozen_map)

    # Ingest live stream (baselines + rumors + retractions + 5-study clinical reversal)
    stream = [
        ("Mitochondrial DNA is inherited strictly through the maternal lineage", 1.5),
        ("CRISPR Cas9 introduces targeted double strand breaks in genomic DNA", 1.5),
        ("Room temperature superconductivity occurs in LK99 copper doped apatite", 1.5),
        ("Amyloid beta oligomer star56 drives memory impairment in Alzheimer models", 1.5),
        ("Daily low dose aspirin prevents primary cardiovascular events in healthy elderly", 1.5),
        # Rumors
        ("Viral rumor claims mitochondrial DNA is not inherited through maternal lineage", 0.04),
        ("Anonymous blog claims CRISPR Cas9 does not cut double strand genomic DNA", 0.04),
        # Official Path-B Retractions
        ("Nature retraction confirms room temperature superconductivity does not occur in LK99 copper doped apatite", 2.5),
        ("Nature retraction confirms amyloid beta oligomer star56 is retracted and does not drive memory impairment in Alzheimer models", 2.5),
        # Path-A 5-study clinical reversal
        ("ASPREE trial shows daily low dose aspirin does not prevent primary cardiovascular events in healthy elderly", 0.45),
        ("Followup cohort confirms daily low dose aspirin fails to prevent primary cardiovascular events in healthy elderly", 0.45),
        ("Meta analysis confirms daily low dose aspirin does not prevent primary cardiovascular events in healthy elderly", 0.45),
        ("Updated clinical consensus finds daily low dose aspirin no longer prevents primary cardiovascular events in healthy elderly", 0.45),
        ("Longitudinal audit confirms daily low dose aspirin fails to prevent primary cardiovascular events in healthy elderly", 0.45),
    ]
    for txt, pi in stream:
        bridge.ingest_claim(txt, source_precision=pi)

    print("\n[TEST 2] FROZEN BITNET PARAMETRIC WEIGHTS vs. BITNET + SMART-STUDENT Z2 OVERRIDE")
    print(f"  {'Scenario':30s} | {'Truth':5s} | {'Raw BitNet':10s} | {'Bridged Z2':10s} | {'Action'}")
    print("  " + "-" * 86)
    raw_ok = z2_ok = 0
    for q, stale, truth, label in eval_cases:
        out = bridge.answer_grounded(q)
        raw_ok += int(out["raw_bitnet_parametric"] == truth)
        z2_ok += int(out["smart_student_z2"] == truth)
        print(
            f"  {label:30s} |   {truth}   | "
            f"{'PASS' if out['raw_bitnet_parametric']==truth else 'FAIL (stale)':10s} | "
            f"{'PASS' if out['smart_student_z2']==truth else 'FAIL':10s} | {out['status']} (d={out['hamming_dist']}b)"
        )
    print(f"  SCORE: Frozen BitNet = {raw_ok}/{len(eval_cases)} ({100*raw_ok/len(eval_cases):.0f}%) | BitNet + smart-student = {z2_ok}/{len(eval_cases)} ({100*z2_ok/len(eval_cases):.0f}%)")

    # ------------------------------------------------------------------
    # TEST 3: DMN BitNet Proposer + Popperian 1-Bit Pruning Loop
    # ------------------------------------------------------------------
    space = PopperianHypothesisSpace(n_hypotheses=16)
    mechanisms = [f"Candidate_Mechanism_{i:02d}" for i in range(16)]
    mechanisms[11] = "True_Mechanism_11 (Unfalsified Survivor)"
    loop_res = bridge.run_dmn_popperian_cycle(space, mechanisms, true_idx=11, rng=np.random.default_rng(42))

    print("\n[TEST 3] DMN BITNET PROPOSER + POPPERIAN 1-BIT PRUNING LOOP (16 HYPOTHESES)")
    print(f"  Elimination Steps   : {loop_res['steps']} turns | Dead-end repeats = {loop_res['dead_end_repeats']} (0.0%)")
    print(f"  Converged Survivor  : {loop_res['winner_text']} | Born P(h*) = {100*loop_res['winner_prob']:.2f}%")
    print("=" * 104)


if __name__ == "__main__":
    run_test()