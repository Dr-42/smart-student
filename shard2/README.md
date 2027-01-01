# Smart-Student — Shard 2 (`v0.0.5-dev`)
**Unified Non-RAG / Non-LoRA Inference Architecture on Frozen `microsoft/BitNet-b1.58-2B-4T-bf16`**

Shard 2 eliminates string-mediated RAG and LoRA weight updates by coupling a frozen compact causal LM directly to `smart-student`'s deterministic epistemic core (`Z2Lattice` + Popperian $\Pi_{\neg j}$ + `WorkspaceN7`) via three verified primitives:

1. **Shared-Key Read (`L15 ABTT(5) + CSLS`):** Centers the causal-LM anisotropy cone (`raw_cos_unrel = 0.963 -> -0.057`) using 48 style-balanced calibration statements and CSLS hubness suppression (`margin = 0.05`), routing unseen zero-overlap paraphrases directly to `Z2Lattice` with **`0/6` neutral false triggers (`0.000000` KL)** and **`2/2` confirmed polarity-flip no-arm (`0.000000` KL)**.
2. **Intralayer Microcode Breakpoint (`Coda L20..L29` Surgical $\mathbb{Z}_2$ Excision):** Strictly one-sided positive subspace excision (`factor = 1.0`, zero sign-reflection) on `o_proj` heads (`tau = 0.08`) + Coda MLPs + `L29`, preserving orthogonal syntax/format carriers.
3. **Dual-Adjoint `WorkspaceN7` $\mathbb{C}^2 \times \mathbb{C}^2$ ISR + Regulated `IRET` (`L19`):** Ranks surviving non-falsified prompt tokens by $p_{\text{exc}}(t) / (\tilde{g}_{\text{anchor}}(t) + 0.1)^\alpha$, where $g_{\text{anchor}}(t) = \|\nabla_{h_0[t]} \langle \text{ABTT}(h_{L15}), v_{\text{anchor}} \rangle\|_2$ backpropagates the matched `Z2Lattice` topic anchor through `L14^T..L0^T` to `h_0` (separating premise/topic tokens from surviving candidates `7/7` by `1.5x–7.2x`).

## Verified Colab T4 Results (`microsoft/BitNet-b1.58-2B-4T-bf16`, `6.16 GB` VRAM)

| Experiment | Training | 4-Way Acc | Global Top-1 (128k) | Neutral KL | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Probe B.1 (`L15 ABTT(3)`) | 0 params | — | — | — | Paraphrase top-1 `45% -> 95% (19/20)`, Twin `20/20`, SciFact `188/188` unique |
| Probe A.1 (Regulator + `o_proj` IRQ) | 291 params | `16/16` Z2, `4/4` Pop | — | `0.000000` | `7.4x` lower seam gain (`0.0531 * ||h||`), preserves `62–82%` residual |
| Probe A.2 (Whole-Head Kill) | 0 params | `9/12` | `0/12` | `0.000000` | Whole-head amputation destroys superposed syntax carriers |
| Probe A.3 (Surgical + `WorkspaceN7`) | 0 params | `12/12` (`8/8` CF) | `7/12` | `0.000000` | Zero-leakage ISR lifts `p_surv` `0.233 -> 0.410`, J-Lens `+0.271` |
| 2×2 Factorial Grid (`v2`) | 0 params | `G1: 7/8`, `G2/G4: 0/8` | `G1: 5/8` | `0.000000` | **Falsified bottom-only $\mathbb{Z}_2$ (`L0..L9`)**; Coda regenerates priors unless guarded |
| **Unified Closed-Loop `v3.1`** | **0 params** | **`7/8` (`7/7` armed)** | **`6/8` (`6/7` armed)** | **`0.000000`** | `mean_p_surv = 0.4329` (vs `0.0284` base), J-Lens `+0.2355` armed, `a1`/`a2`/`median_drop` invariant |

## Layout
- `shard2/scripts/` — Pure-NumPy CPU discovery sandboxes (`*_sandbox.py`) and PyTorch Colab T4 probes.
- `shard2/notebooks/` — Self-contained Colab T4 notebooks (`2–8 min` each, `AUTO_DISCONNECT = False` toggle).
- `shard2/results/` — Raw verified JSON reports from frozen `BitNet-b1.58-2B-4T-bf16` T4 runs.
- `shard2/tests/` — Zero-PyTorch CPU smoke tests (`python3 -m unittest shard2/tests/test_shard2_sandboxes.py`).
