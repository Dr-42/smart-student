# Semantic Encoding Architecture (`0.0.2-pre`)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](./LICENSE)

Experimental prototype of a low-compute, non-stationary semantic memory and belief-revision architecture designed for consumer hardware (e.g., 4 GB VRAM GPU).

## Core 3-Tier Architecture

- **Tier 1 (`WorkspaceN7`):** Fixed $N = 7$ exact dense complex density matrix $\rho_t \in \mathbb{C}^{128 \times 128}$ (`64 KB` in `complex-fp16`). Qubits `0–2` host the 3-order `VariableBitUncertaintyGate`; qubits `3–6` hold 4 paged active concepts for all-to-all $U(4)$ coupling and zero-cost rollback ($U^\dagger$).
- **Tier 2 (`CongealedCache`):** `4-bit` anti-Zeno wake buffer + `8-bit` probabilistic habits (preserving epistemic "scientific self-doubt" under continuous sensor noise).
- **Tier 3 (`Z2Lattice`):** Permanent `1-bit` crystallized axioms paired with `64-bit` semantic keys (`7.75 MB` per 1,000,000 concepts; ~502M fit in 4 GB VRAM), routed via a **Two-Tailed Self-Learned Importance Index** (`0.85 ms` mean query latency at 1M keys, `9.0 KB` index overhead).

## Unified Evolution Equation

$$\rho_{t+1} = \mathcal{Q}_{b(\rho)} \circ \mathcal{D}_{\mu(\rho, m_t)} \!\left( U_{\text{tot}}(t, m_t) \, \tilde{\rho}_t \, U_{\text{tot}}(t, m_t)^\dagger \right)$$

- **DMN ($m_t = 0$) vs. TPN ($m_t = 1$):** DMN generates cheap high-variance hunches with Tier-3 writes locked off; TPN verifies strictly on held-out observations via Unified Dual Sorter $S / S^{-1}$ across Tier 2 $\cup$ Tier 3.
- **Two-Pathway Variable-Bit Complex Gate ($U_B U_A$):** Multiplicative unitary composition with phase interference and a 4-bit anti-Zeno wake buffer separating surface typos, low-precision rumors, and anti-phase noise from sustained Path-A drift and single high-precision Path-B shocks.
- **Modular Front-Ends:** Designed to borrow frozen BitNet b1.58 (add/sub English I/O), pretrained JEPAs (perceptual concepts), and EBMs (scoring) via a lightweight learned adapter ($X \to$ 64-bit Hamming keys + exact rank-1 Hermitian $Q(x)$).

## Included Experiments (`experiments/`)

1. `base_rotation_methylation_test.jl` — Basis-specific methylation & zero cross-base drift (Julia).
2. `child_isometric_expansion.py` — Isometric expansion $V$ on irreducible $\ln 2$ contradictions.
3. `n7_z2_lattice_engine.py` — 3-tier $N=7$ + 100k $\mathbb{Z}_2$ `XOR + popcount` engine.
4. `n7_discovery_loop.py` — Multi-turn bootstrapping and Noisy-TV rejection.
5. `lego_ablation_bench.py` — 6-combination architectural ablation matrix.
6. `dmn_hallucination_stress_test.py` — Continuous noisy stream vs. high-capacity RFF DMN hallucinator.
7. `variable_bit_gate_test.py` — Complex-matrix $U_B U_A$ gate, anti-Zeno wake buffer, and phase interference.
8. `n7_nonstationary_engine.py` — Full integrated 10-turn non-stationary stress test (`100%` shift recovery).
9. `scale_stress_test_1m.py` — 1,000,000 $\mathbb{Z}_2$ concepts + 500-turn long-horizon stability run (`73.9 turns/sec`).
10. `learned_importance_index.py` — Two-tailed self-learned importance index (`0.85 ms`, `100%` fresh / `96%` established recall at 1M keys).
11. `learned_frontend_002pre.py` — End-to-end learned 32-D encoder ($X \to$ 64b keys + Hermitian $Q(x)$) with zero-retrain 1-bit $\mathbb{Z}_2$ paradigm-shift recovery.

## Quick Start & Push to GitHub

From the downloaded `.bundle` file on your machine:

```bash
git clone semantic-encoding-0.0.2-pre.bundle semantic-encoding-0.0.2-pre
cd semantic-encoding-0.0.2-pre
pip install -r requirements.txt
python3 experiments/learned_frontend_002pre.py

# Push directly to your GitHub repo:
git remote set-url origin https://github.com/Dr-42/smart-student.git
git push -u origin main
```

## License

This repository is licensed under the **MIT + NO CLAUDE License (`LicenseRef-MITNC-1.0`)**. See [LICENSE](./LICENSE) for full terms.
