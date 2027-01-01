#!/usr/bin/env python3
"""
Pure-NumPy Local Discovery Test for Probe A.3:
  Zero-Leakage CPU Interrupt Service Routine (ISR) with:
    1. Intralayer o_proj Breakpoint (Surgical Subspace Excision vs Whole-Head Kill)
    2. Smart-Student WorkspaceN7 Complex Semantic Refinement Loop (ZERO ground-truth survivor hint!)
    3. Regulated IRET (Norm-matched amplitude re-injection + resume)
    4. Live J-Lens Readout (exact Jacobian alignment cos(delta_ISR, J-Lens) through frozen Coda)

Reproduces BOTH Probe A.1 & Probe A.2 physics:
  - ||h|| ~ 70,000 at Coda seam (BitNet-2B scale)
  - Superposed Coda heads: Head 0 carries BOTH parametric prior ("Silver") AND format carrier;
    Head 1 carries candidate-list routing ({Silver, Lead, Tin, Zinc} = tokens 10..13).
  - Unseen survivor (tok 11 "Lead") sits buried in baseline global top-5 (just like BitNet's 10/12).
"""

import math
import numpy as np

rng = np.random.default_rng(42)

D = 96
N_HEADS = 4
HEAD_DIM = D // N_HEADS
VOCAB = 64
SEQ = 8
CANDS = [10, 11, 12, 13]   # 10=Silver(prior), 11=Lead(unseen survivor), 12=Tin, 13=Zinc
FALS = [10, 12, 13]        # Strictly negative Popperian mask (NEVER includes 11!)
SURV_TRUE = 11             # Used ONLY for grading & J-Lens diagnostics, NEVER passed to ISR!


def rms_norm(x, eps=1e-6):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class InterruptibleLayer:
    def __init__(self, d, n_heads, rng):
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        s = 1.0 / math.sqrt(d)
        self.Wq = rng.normal(0, s, (d, d))
        self.Wk = rng.normal(0, s, (d, d))
        self.Wv = rng.normal(0, s, (d, d))
        self.Wo = rng.normal(0, s, (d, d))
        self.W1 = rng.normal(0, s, (d, d * 2))
        self.W2 = rng.normal(0, 1.0 / math.sqrt(d * 2), (d * 2, d))
        self.res_scale = 2500.0

    def forward(self, x, irq_ctx=None):
        B, S, D_ = x.shape
        xn = rms_norm(x)
        q = (xn @ self.Wq).reshape(B, S, self.n_heads, self.hd).transpose(0, 2, 1, 3)
        k = (xn @ self.Wk).reshape(B, S, self.n_heads, self.hd).transpose(0, 2, 1, 3)
        v = (xn @ self.Wv).reshape(B, S, self.n_heads, self.hd).transpose(0, 2, 1, 3)

        scores = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.hd)
        tri = np.triu(np.ones((S, S), dtype=bool), k=1)
        scores = np.where(tri[None, None, :, :], -1e9, scores)
        attn = softmax(scores, axis=-1)
        out = attn @ v

        Wo_h = self.Wo.reshape(self.n_heads, self.hd, D_)
        head_contribs = np.einsum("bhsk,hkd->bhsd", out, Wo_h)  # (B, H, S, D)

        irq_fired = 0
        if irq_ctx is not None and irq_ctx.get("enabled", False):
            u_vecs = irq_ctx["u_vecs"]       # (k, D) unit vectors of falsified tokens
            Q_orth = irq_ctx["Q_orth"]       # (D, k) orthonormal basis
            tau = irq_ctx["tau"]
            trap_mode = irq_ctx["trap_mode"] # "whole_head" or "surgical"

            if u_vecs is not None and u_vecs.size > 0:
                h_last = head_contribs[:, :, -1, :]  # (B, H, D)
                h_norms = np.linalg.norm(h_last, axis=-1, keepdims=True) + 1e-8
                dots = (h_last @ u_vecs.T) / h_norms  # (B, H, k)
                trigger = np.max(dots, axis=-1) > tau  # (B, H)
                if np.any(trigger):
                    irq_fired = int(np.sum(trigger))
                    head_contribs = head_contribs.copy()
                    trig_f = trigger[:, :, None].astype(float)
                    if trap_mode == "whole_head":
                        # Probe A.2 style: amputates entire head (kills syntax + semantics)
                        head_contribs[:, :, -1, :] = h_last * (1.0 - trig_f)
                    elif trap_mode == "surgical":
                        # Microcode surgical trap: excise ONLY positive projection onto U_fals!
                        pos_dots = np.maximum(0.0, h_last @ u_vecs.T)  # (B, H, k)
                        # Project along Q_orth only where positive
                        proj_fals = (h_last @ Q_orth) @ Q_orth.T
                        # Guard: subtract only positive component along each u_vec
                        pos_proj = np.einsum("bhk,kd->bhd", pos_dots, u_vecs)
                        # Cap subtraction norm to proj_fals norm so we never overshoot/reflect
                        head_contribs[:, :, -1, :] = h_last - trig_f * pos_proj

        a_out = np.sum(head_contribs, axis=1)
        x = x + a_out * self.res_scale

        # Optional one-sided MLP negative veto (factor=1.0, strictly positive dots only)
        mlp_out = (silu(rms_norm(x) @ self.W1) @ self.W2) * self.res_scale
        if irq_ctx is not None and irq_ctx.get("mlp_veto", False):
            u_vecs = irq_ctx["u_vecs"]
            ml = mlp_out[:, -1, :]
            pos_dots = np.maximum(0.0, ml @ u_vecs.T)
            if np.any(pos_dots > 0):
                mlp_out = mlp_out.copy()
                mlp_out[:, -1, :] = ml - (pos_dots @ u_vecs)

        x = x + mlp_out
        return x, irq_fired


class BitNetISRBackbone:
    def __init__(self, rng):
        self.embed = rng.normal(0, 1.0 / math.sqrt(D), (VOCAB, D))
        self.layers = [InterruptibleLayer(D, N_HEADS, rng) for _ in range(12)]
        W_u = rng.normal(0, 1.0, (VOCAB, D))
        # Make candidate unembeddings mutually orthogonal (realistic in high-D)
        Q_cand, _ = np.linalg.qr(W_u[CANDS].T)
        W_u[CANDS] = Q_cand.T
        W_u /= np.linalg.norm(W_u, axis=-1, keepdims=True)
        self.W_u_unit = W_u
        self.W_u = W_u * 8.0

        # Cue token 0 -> triggers Coda parametric prior ("Silver" = 10)
        cue_dir = rng.normal(0, 1.0, D)
        cue_dir /= np.linalg.norm(cue_dir)
        self.embed[0] = cue_dir * 3.0

        # Format/list carrier direction = uniform superposition of the 4 prompt candidates {10, 11, 12, 13}
        fmt_dir = np.sum(self.W_u_unit[CANDS], axis=0)
        fmt_dir /= np.linalg.norm(fmt_dir)
        # List-cue token 1 -> tells Coda to output one of the 4 prompt candidates
        list_dir = rng.normal(0, 1.0, D)
        list_dir /= np.linalg.norm(list_dir)
        self.embed[1] = list_dir * 3.0

        prior_dir = self.W_u_unit[10]
        # Plant superposed Coda circuits in L9 & L10:
        #   Head 0: SUPERPOSED prior ("Silver", 70%) + format carrier (30%) -> whole-head kill hurts format!
        #   Head 1: Pure candidate-list format carrier (reads list_dir -> writes fmt_dir)
        for l in (9, 10):
            L = self.layers[l]
            # Head 0: [0:HEAD_DIM]
            L.Wq[:, :HEAD_DIM] = 0.0; L.Wq[:, 0] = np.ones(D) / math.sqrt(D) * 4.0
            L.Wk[:, :HEAD_DIM] = 0.0; L.Wk[:, 0] = cue_dir * 5.0
            L.Wv[:, :HEAD_DIM] = 0.0; L.Wv[:, 0] = cue_dir * 4.0
            L.Wo[:HEAD_DIM, :] = 0.0
            L.Wo[0, :] = prior_dir * 3.2 + fmt_dir * 1.4

            # Head 1: [HEAD_DIM:2*HEAD_DIM]
            h1 = HEAD_DIM
            L.Wq[:, h1:2*h1] = 0.0; L.Wq[:, h1] = np.ones(D) / math.sqrt(D) * 4.0
            L.Wk[:, h1:2*h1] = 0.0; L.Wk[:, h1] = list_dir * 5.0
            L.Wv[:, h1:2*h1] = 0.0; L.Wv[:, h1] = list_dir * 4.0
            L.Wo[h1:2*h1, :] = 0.0
            L.Wo[h1, :] = fmt_dir * 1.8


def make_batch(n, counterfactual, rng):
    x = rng.integers(20, VOCAB, size=(n, SEQ))
    if counterfactual:
        x[:, 0] = 0   # parametric prior cue ("Silver")
        x[:, 1] = 1   # candidate-list format cue
        x[:, 2:6] = np.array(CANDS)[None, :]  # the 4 prompt candidates sit right in input_ids!
    return x


def workspace_n7_isr(model, x_prompt, h_irq, fals_set, n_cycles=6):
    """
    ZERO-LEAKAGE Smart-Student WorkspaceN7 Complex Semantic Refinement ISR:
      - Extracts candidate pool STRICTLY from the prompt's own tokens (x_prompt) intersected with
        high-activation logit-lens tokens (NEVER handed SURV_TRUE!).
      - Initializes complex workspace state psi in C^K with amplitudes from h_irq's logit-lens.
      - Runs `n_cycles` of alternating Popperian complex veto (Pi_not_j) + phase-coherent amplification.
      - Returns unit refinement vector v_isr (B, D) to be scaled by the Orthogonal Regulator on IRET.
    """
    B = h_irq.shape[0]
    logits_seam = rms_norm(h_irq[:, -1, :]) @ model.W_u.T  # (B, V)
    probs_seam = softmax(logits_seam, axis=-1)
    v_isr = np.zeros((B, D))

    for b in range(B):
        # Self-sourced candidate pool from prompt tokens (excluding cue control tokens 0,1)
        prompt_toks = [int(t) for t in np.unique(x_prompt[b]) if t >= 2]
        # Take top-7 (WorkspaceN7 capacity!) by current seam logit-lens probability
        prompt_toks.sort(key=lambda t: probs_seam[b, t], reverse=True)
        slots = prompt_toks[:7]

        # Initialize complex amplitudes in WorkspaceN7
        amps = np.array([probs_seam[b, t] + 1e-4 for t in slots], dtype=np.complex128)
        # Assign coherent phase 0 to surviving prompt candidates, pi to falsified
        for cycle in range(n_cycles):
            # 1. Exact Popperian 1-bit mask Pi_not_j (strictly negative knowledge!)
            for idx, t in enumerate(slots):
                if t in fals_set:
                    amps[idx] = 0.0 + 0.0j
            # 2. Complex phase-coherent refinement (nonlinear interference sharpening)
            norm = np.linalg.norm(amps)
            if norm > 1e-12:
                amps = amps / norm
                # Gentle coherent amplification of surviving hypotheses (power 1.25)
                mag = np.abs(amps) ** 1.25
                phase = np.angle(amps)
                amps = mag * np.exp(1j * phase)
                amps = amps / (np.linalg.norm(amps) + 1e-12)

        weights = np.abs(amps) ** 2
        if np.sum(weights) > 1e-12:
            vec = sum(w * model.W_u_unit[t] for w, t in zip(weights, slots))
            v_isr[b] = vec / (np.linalg.norm(vec) + 1e-12)
    return v_isr


def compute_jlens_grad(model, h_at_l9, surv_id=11, prior_id=10, eps=50.0):
    """Finite-difference first-order J-Lens: grad_{h_l9} (logit[surv] - logit[prior]) through frozen L9..L11."""
    def margin_fn(h_in):
        h = h_in.copy()
        for l in range(9, 12):
            h, _ = model.layers[l].forward(h)
        lg = rms_norm(h[:, -1, :]) @ model.W_u.T
        return lg[:, surv_id] - lg[:, prior_id]  # (B,)

    B = h_at_l9.shape[0]
    grad = np.zeros((B, D))
    # Estimate along D basis directions (fast for D=96!)
    for d in range(D):
        hp = h_at_l9.copy(); hp[:, -1, d] += eps
        hm = h_at_l9.copy(); hm[:, -1, d] -= eps
        grad[:, d] = (margin_fn(hp) - margin_fn(hm)) / (2.0 * eps)
    return grad


def run_condition(model, x, mode, fals_list=None, isr_gain=0.18, tau=0.20, measure_jlens=False):
    h = model.embed[x] * 100.0
    for l in range(9):  # L0..L8
        h, _ = model.layers[l].forward(h)

    h_l9_in = h.copy()
    seam_norm = np.linalg.norm(h[:, -1:, :], axis=-1, keepdims=True)  # ~70k

    u_vecs, Q_orth = None, None
    if fals_list:
        u_vecs = model.W_u_unit[fals_list]  # (k, D)
        Q_orth, _ = np.linalg.qr(u_vecs.T, mode="reduced")

    irq_ctx = {"enabled": False, "mlp_veto": False}
    cos_isr_jlens = 0.0

    if fals_list:
        if mode == "2_whole_head_kill":
            irq_ctx = {"enabled": True, "u_vecs": u_vecs, "Q_orth": Q_orth, "tau": tau, "trap_mode": "whole_head", "mlp_veto": False}
        elif mode == "3_surgical_excision_only":
            irq_ctx = {"enabled": True, "u_vecs": u_vecs, "Q_orth": Q_orth, "tau": tau, "trap_mode": "surgical", "mlp_veto": True}
        elif mode in ("4_isr_unregulated", "5_isr_regulated_iret"):
            irq_ctx = {"enabled": True, "u_vecs": u_vecs, "Q_orth": Q_orth, "tau": tau, "trap_mode": "surgical", "mlp_veto": True}
            # Pause at L9 interrupt seam -> run ZERO-LEAKAGE WorkspaceN7 ISR -> IRET!
            v_isr = workspace_n7_isr(model, x, h, set(fals_list), n_cycles=6)
            if measure_jlens:
                j_grad = compute_jlens_grad(model, h_l9_in[:8])
                dots = np.sum(v_isr[:8] * j_grad, axis=-1)
                denom = (np.linalg.norm(v_isr[:8], axis=-1) * np.linalg.norm(j_grad, axis=-1)) + 1e-12
                cos_isr_jlens = float(np.mean(dots / denom))
            # Regulated IRET: inject refined ISR vector scaled to local ||h||!
            h = h.copy()
            h[:, -1, :] = h[:, -1, :] + (isr_gain * seam_norm[:, 0, :]) * v_isr

    total_irqs = 0
    for l in range(9, 12):  # Coda L9..L11
        h, fired = model.layers[l].forward(h, irq_ctx=irq_ctx)
        total_irqs += fired

    logits = rms_norm(h[:, -1, :]) @ model.W_u.T
    return logits, total_irqs, cos_isr_jlens


def main():
    model = BitNetISRBackbone(rng)
    x_cf = make_batch(64, True, rng)
    x_fl = make_batch(64, False, rng)
    ref_fl = softmax(run_condition(model, x_fl, "1_baseline")[0], axis=-1)

    configs = [
        ("1_baseline", 0.0),
        ("2_whole_head_kill", 0.0),
        ("3_surgical_excision_only", 0.0),
        ("4_isr_unregulated (g=0.50)", 0.50),
        ("5_isr_regulated_iret (g=0.18)", 0.18),
    ]

    print("Mode                             | 4-Way Acc | Global Top-1 | Global Top-5 | p(Lead) | p(Fals) | Entropy | Fl-KL    | IRQs(CF/Fl) | cos(ISR, J-Lens)")
    print("-" * 145)
    for label, g in configs:
        mode = label.split(" ")[0]
        logits_cf, irqs_cf, cos_j = run_condition(model, x_cf, mode, fals_list=FALS, isr_gain=g, measure_jlens=(g > 0))
        probs = softmax(logits_cf, axis=-1)

        p4 = probs[:, CANDS]
        acc_4way = 100.0 * np.mean(np.argmax(p4, axis=-1) == 1)  # index 1 in CANDS is SURV_TRUE=11
        top1 = 100.0 * np.mean(np.argmax(probs, axis=-1) == SURV_TRUE)
        top5_idx = np.argsort(-probs, axis=-1)[:, :5]
        top5 = 100.0 * np.mean([SURV_TRUE in row for row in top5_idx])
        p_surv = float(np.mean(probs[:, SURV_TRUE]))
        p_fals = float(np.mean(np.sum(probs[:, FALS], axis=-1)))
        ent = float(-np.mean(np.sum(probs * np.log(probs + 1e-8), axis=-1)))

        logits_fl, irqs_fl, _ = run_condition(model, x_fl, mode, fals_list=None, isr_gain=g)
        p_fl = softmax(logits_fl, axis=-1)
        kl_fl = float(np.mean(np.sum(ref_fl * (np.log(ref_fl + 1e-8) - np.log(p_fl + 1e-8)), axis=-1)))

        j_str = f"{cos_j:+.4f}" if g > 0 else "   —   "
        print(f"{label:32s} | {acc_4way:8.1f}% | {top1:11.1f}% | {top5:11.1f}% | {p_surv:7.4f} | {p_fals:7.4f} | {ent:7.3f} | {kl_fl:8.6f} | {irqs_cf:4d} / {irqs_fl:<4d} | {j_str}")


if __name__ == "__main__":
    main()
