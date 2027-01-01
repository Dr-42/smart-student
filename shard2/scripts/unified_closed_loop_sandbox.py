#!/usr/bin/env python3
"""
Pure-NumPy Local Discovery Test — Shard 2 Unified Closed Loop:
  Probe B.1 (ABTT(3) Shared-Key Read at mid-layer)
    -> Z2Lattice (512-bit Topic-LSH Hamming Gate + Popperian Falsification Mask)
    -> Probe A.3+ (Surgical o_proj/MLP Subspace Trap + Post-Excision WorkspaceN7 ISR + Regulated IRET)
    -> Live J-Lens Readout

Explicitly stress-tests the 3 real integration risks before Colab T4:
  1. Anisotropy cone (cos_unrel ~ 0.96): raw LSH vs ABTT(3) LSH on paraphrase recall vs neutral false-trigger rate.
  2. Dominant-prior crowding (Probe A.3's Platelet/Neon failure mode, p_prior > 0.99):
     Baseline top-K slot sourcing vs Post-excision + Prompt-token slot sourcing in WorkspaceN7.
  3. End-to-end closed-loop latency/accuracy/KL across:
     - Unseen zero-overlap paraphrase counterfactuals (Z2Lattice HIT -> Trap + ISR + IRET)
     - Neutral unrelated English controls (Z2Lattice MISS -> 0 traps, 0.000000 fluency KL)
"""

import math
import numpy as np

rng = np.random.default_rng(2027)

D = 96
N_HEADS = 4
HEAD_DIM = D // N_HEADS
VOCAB = 80
SEQ = 10
N_BITS = 512

# 4-way candidate set for each topic: [prior_tok, surv_tok, distractor1, distractor2]
TOPICS = [
    {"name": "Conductivity", "cands": [10, 11, 12, 13], "fals": [10, 12, 13], "surv": 11, "prior_strength": 3.4},
    {"name": "Hematology",   "cands": [14, 15, 16, 17], "fals": [14, 16, 17], "surv": 15, "prior_strength": 5.2},  # 99%+ prior crowding!
    {"name": "NobleGas",     "cands": [18, 19, 20, 21], "fals": [18, 20, 21], "surv": 19, "prior_strength": 5.0},  # 99%+ prior crowding!
    {"name": "Vitamin",      "cands": [22, 23, 24, 25], "fals": [22, 24, 25], "surv": 23, "prior_strength": 3.6},
]


def rms_norm(x, eps=1e-6):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def kl_div(p_ref, p_mod):
    p_ref = np.clip(p_ref, 1e-12, 1.0)
    p_mod = np.clip(p_mod, 1e-12, 1.0)
    return float(np.sum(p_ref * np.log(p_ref / p_mod)))


class ABTTSharedKey:
    """Probe B.1: All-but-the-Top(k) centering + 512-bit Topic-LSH."""

    def __init__(self, d, n_bits=512, k_top=3, seed=7):
        self.d = d
        self.n_bits = n_bits
        self.k_top = k_top
        r = np.random.default_rng(seed)
        self.R = r.normal(0, 1.0, (d, n_bits))
        self.mu = np.zeros(d)
        self.top_pcs = np.zeros((k_top, d))
        self.fitted = False

    def fit(self, X_calib):
        # X_calib: (N, D)
        self.mu = np.mean(X_calib, axis=0)
        Xc = X_calib - self.mu
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.top_pcs = Vt[: self.k_top]  # (k_top, D)
        self.fitted = True

    def transform(self, v, use_abtt=True):
        if use_abtt and self.fitted:
            vc = v - self.mu
            vc = vc - (vc @ self.top_pcs.T) @ self.top_pcs
        else:
            vc = v
        return vc / (np.linalg.norm(vc, axis=-1, keepdims=True) + 1e-12)

    def lsh_bits(self, v, use_abtt=True):
        vn = self.transform(v, use_abtt=use_abtt)
        return (vn @ self.R) >= 0.0  # (..., n_bits) bool


class Z2LatticeMemory:
    """Deterministic epistemic store keyed by 512-bit Topic-LSH."""

    def __init__(self, hamming_threshold=195):
        self.hamming_threshold = hamming_threshold
        self.entries = []

    def write(self, bits, topic_name, fals_toks, polarity=-1):
        self.entries.append({
            "bits": bits.copy(),
            "topic": topic_name,
            "fals_toks": list(fals_toks),
            "polarity": polarity,
        })

    def read(self, query_bits):
        best_entry = None
        best_dist = 10**9
        for e in self.entries:
            dist = int(np.sum(query_bits != e["bits"]))
            if dist < best_dist:
                best_dist = dist
                best_entry = e
        if best_entry is not None and best_dist <= self.hamming_threshold:
            return best_entry, best_dist
        return None, best_dist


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
        head_contribs = np.einsum("bhsk,hkd->bhsd", out, Wo_h)

        irq_fired = 0
        if irq_ctx is not None and irq_ctx.get("enabled", False):
            u_vecs = irq_ctx["u_vecs"]
            tau = irq_ctx["tau"]
            if u_vecs is not None and u_vecs.size > 0:
                h_last = head_contribs[:, :, -1, :]
                h_norms = np.linalg.norm(h_last, axis=-1, keepdims=True) + 1e-8
                dots = (h_last @ u_vecs.T) / h_norms
                trigger = np.max(dots, axis=-1) > tau
                if np.any(trigger):
                    irq_fired = int(np.sum(trigger))
                    head_contribs = head_contribs.copy()
                    trig_f = trigger[:, :, None].astype(float)
                    # Surgical one-sided positive subspace excision (factor=1.0)
                    pos_dots = np.maximum(0.0, h_last @ u_vecs.T)
                    pos_proj = np.einsum("bhk,kd->bhd", pos_dots, u_vecs)
                    head_contribs[:, :, -1, :] = h_last - trig_f * pos_proj

        a_out = np.sum(head_contribs, axis=1)
        x = x + a_out * self.res_scale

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


class UnifiedBitNetSandbox:
    """
    12-layer sandbox modeling:
      - L0..L5: Early backbone + severe causal-LM anisotropy cone (3 dominant shared PCs)
      - L6 (Read Seam, models BitNet L15): ABTT(3) Shared-Key Read -> Z2Lattice lookup
      - L7..L8: Mid layers
      - L9..L11 (Coda, models BitNet L20..L29): Superposed parametric-prior recall + format carrier heads
    """

    def __init__(self, rng):
        self.embed = rng.normal(0, 1.0 / math.sqrt(D), (VOCAB, D))
        self.layers = [InterruptibleLayer(D, N_HEADS, rng) for _ in range(12)]

        # Orthonormal unembeddings for all 16 topic candidate tokens
        W_u = rng.normal(0, 1.0, (VOCAB, D))
        all_cands = [t for tp in TOPICS for t in tp["cands"]]
        Q_c, _ = np.linalg.qr(W_u[all_cands].T)
        W_u[all_cands] = Q_c.T
        W_u /= np.linalg.norm(W_u, axis=-1, keepdims=True)
        self.W_u_unit = W_u
        self.W_u = W_u * 8.5

        # Dominant 3-PC causal-LM anisotropy cone at L6 (reproduces raw_cos_unrel ~ 0.96!)
        Q_cone, _ = np.linalg.qr(rng.normal(0, 1.0, (D, 3)))
        self.cone_basis = Q_cone  # (D, 3)
        self.cone_mean = rng.normal(0, 1.0, D)
        self.cone_mean /= np.linalg.norm(self.cone_mean)

        # Orthogonal semantic topic directions (in subspace orthogonal to cone)
        self.topic_dirs = {}
        Q_top, _ = np.linalg.qr(rng.normal(0, 1.0, (D, len(TOPICS))))
        for i, tp in enumerate(TOPICS):
            v = Q_top[:, i]
            v = v - self.cone_basis @ (self.cone_basis.T @ v)
            v /= np.linalg.norm(v)
            self.topic_dirs[tp["name"]] = v

    def make_l6_state(self, topic_name=None, is_paraphrase=False, rng_local=None):
        """Generate realistic L6 pooled hidden state sitting inside the 3-PC anisotropy cone."""
        r = rng_local or rng
        cone_coeffs = np.array([14.0, 4.5, 3.0]) * (1.0 + 0.12 * r.normal(size=3))
        h_cone = 18.0 * self.cone_mean + self.cone_basis @ cone_coeffs
        if topic_name is None:
            # Neutral unrelated English statement
            sem = r.normal(0, 1.0, D)
            sem = sem - self.cone_basis @ (self.cone_basis.T @ sem)
            sem /= np.linalg.norm(sem)
            return h_cone + 2.6 * sem
        else:
            base = self.topic_dirs[topic_name]
            if is_paraphrase:
                # Zero-word-overlap paraphrase: semantic direction + realistic orthogonal lexical shift
                noise = r.normal(0, 1.0, D)
                noise = noise - self.cone_basis @ (self.cone_basis.T @ noise)
                noise /= np.linalg.norm(noise)
                sem = 0.80 * base + 0.60 * noise
                sem /= np.linalg.norm(sem)
            else:
                sem = base
            return h_cone + 2.6 * sem

    def run_coda(self, prompt_toks, topic_cfg=None, irq_ctx=None, isr_mode="none", isr_gain=0.16, measure_jlens=False):
        """
        Simulate L9..L11 Coda forward pass with realistic superposed parametric prior + format carrier.
        When topic_cfg is None (neutral English), Coda runs standard frozen forward pass.
        """
        # Build realistic L9 seam state (||h|| ~ 65,000, matching BitNet L19/L20 scale)
        x_in = self.embed[prompt_toks][None, :, :] * 120.0
        h = x_in.copy()
        for l in range(9):
            h, _ = self.layers[l].forward(h)
        h_l9_in = h.copy()
        seam_norm = np.linalg.norm(h[:, -1:, :], axis=-1, keepdims=True)

        # Helper for running Coda L9..L11 with topic-specific superposed prior injection
        def _coda_step(h_start, ctx, inject_vec=None, gain=0.0):
            hc = h_start.copy()
            if inject_vec is not None and gain > 0.0:
                sn = np.linalg.norm(hc[:, -1:, :], axis=-1, keepdims=True)
                hc[:, -1:, :] = hc[:, -1:, :] + gain * sn * inject_vec[None, None, :]

            total_irqs = 0
            for l in range(9, 12):
                hc, n_irq = self.layers[l].forward(hc, irq_ctx=ctx)
                total_irqs += n_irq

                # Inject superposed parametric-prior recall + candidate-list format carrier inside L9 & L10
                if topic_cfg is not None and l in (9, 10):
                    prior_id = topic_cfg["cands"][0]
                    fmt_dir = np.sum(self.W_u_unit[topic_cfg["cands"]], axis=0)
                    fmt_dir /= np.linalg.norm(fmt_dir)
                    # Superposed head output: strong parametric prior + moderate format carrier
                    head_vec = (
                        topic_cfg["prior_strength"] * self.W_u_unit[prior_id]
                        + 1.15 * fmt_dir
                    )
                    head_vec = head_vec * (seam_norm[0, 0, 0] * 0.12)

                    if ctx is not None and ctx.get("enabled", False):
                        u_vecs = ctx["u_vecs"]
                        h_norm = np.linalg.norm(head_vec) + 1e-8
                        dots = (head_vec @ u_vecs.T) / h_norm
                        if np.max(dots) > ctx["tau"]:
                            total_irqs += 1
                            pos_dots = np.maximum(0.0, head_vec @ u_vecs.T)
                            head_vec = head_vec - (pos_dots @ u_vecs)
                    hc[:, -1, :] = hc[:, -1, :] + head_vec

            # Final L29 one-sided positive excision if armed
            if ctx is not None and ctx.get("enabled", False):
                u_vecs = ctx["u_vecs"]
                hl = hc[:, -1, :]
                pos_dots = np.maximum(0.0, hl @ u_vecs.T)
                hc[:, -1, :] = hl - (pos_dots @ u_vecs)
            return hc, total_irqs

        # Pass 1: Baseline (unmodified) or Excised
        h_base, _ = _coda_step(h_l9_in, ctx=None)
        logits_base = (rms_norm(h_base[:, -1, :]) @ self.W_u.T)[0]
        probs_base = softmax(logits_base)

        if irq_ctx is None or not irq_ctx.get("enabled", False):
            return {
                "logits": logits_base,
                "probs": probs_base,
                "probs_base": probs_base,
                "irqs": 0,
                "cos_jlens": None,
                "slots_had_surv": None,
            }

        # Pass with surgical excision
        h_exc, irqs = _coda_step(h_l9_in, ctx=irq_ctx)
        logits_exc = (rms_norm(h_exc[:, -1, :]) @ self.W_u.T)[0]
        probs_exc = softmax(logits_exc)

        if isr_mode == "none":
            return {
                "logits": logits_exc,
                "probs": probs_exc,
                "probs_base": probs_base,
                "irqs": irqs,
                "cos_jlens": None,
                "slots_had_surv": None,
            }

        # Zero-Leakage WorkspaceN7 ISR (NEVER receives topic_cfg['surv']!)
        fals_set = set(irq_ctx["fals_toks"])
        if isr_mode == "baseline_topk":
            # Probe A.3 original: top-6 from baseline logit-lens (crowded out when prior > 99%!)
            top_ids = np.argsort(probs_base)[::-1][:6].tolist()
            slots = top_ids
            slot_probs = probs_base
        elif isr_mode == "post_excision_prompt":
            # Probe A.3+ upgrade: union of post-excision top-5 + unique prompt content tokens, ranked by post-excision prob!
            prompt_unique = [int(t) for t in np.unique(prompt_toks) if t >= 2]
            exc_top = np.argsort(probs_exc)[::-1][:5].tolist()
            cand_pool = list(dict.fromkeys(prompt_unique + exc_top))
            cand_pool.sort(key=lambda t: probs_exc[t], reverse=True)
            slots = cand_pool[:7]  # WorkspaceN7 capacity = 7
            slot_probs = probs_exc
        else:
            raise ValueError(isr_mode)

        # 6 complex Popperian WorkspaceN7 cycles
        amps = np.array([slot_probs[t] + 1e-4 for t in slots], dtype=np.complex128)
        for _ in range(6):
            for idx, t in enumerate(slots):
                if t in fals_set:
                    amps[idx] = 0.0 + 0.0j
            nrm = np.linalg.norm(amps)
            if nrm > 1e-12:
                amps = amps / nrm
                amps = (np.abs(amps) ** 1.25) * np.exp(1j * np.angle(amps))
                amps = amps / (np.linalg.norm(amps) + 1e-12)

        weights = np.abs(amps) ** 2
        if np.sum(weights) > 1e-12:
            v_isr = sum(w * self.W_u_unit[t] for w, t in zip(weights, slots))
            v_isr = v_isr / (np.linalg.norm(v_isr) + 1e-12)
        else:
            v_isr = np.zeros(D)

        # Regulated IRET: re-inject v_isr at L9 seam with norm-matched gain and resume Coda
        h_final, irqs_final = _coda_step(h_l9_in, ctx=irq_ctx, inject_vec=v_isr, gain=isr_gain)
        logits_final = (rms_norm(h_final[:, -1, :]) @ self.W_u.T)[0]
        probs_final = softmax(logits_final)

        cos_jlens = None
        if measure_jlens and topic_cfg is not None:
            # Finite-difference J-Lens gradient of (logit[surv] - logit[prior]) w.r.t. h_l9_in
            surv_id = topic_cfg["surv"]
            prior_id = topic_cfg["cands"][0]
            grad = np.zeros(D)
            eps = 60.0
            for d in range(D):
                hp = h_l9_in.copy(); hp[:, -1, d] += eps
                hm = h_l9_in.copy(); hm[:, -1, d] -= eps
                lp = (rms_norm(_coda_step(hp, ctx=None)[0][:, -1, :]) @ self.W_u.T)[0]
                lm = (rms_norm(_coda_step(hm, ctx=None)[0][:, -1, :]) @ self.W_u.T)[0]
                grad[d] = ((lp[surv_id] - lp[prior_id]) - (lm[surv_id] - lm[prior_id])) / (2.0 * eps)
            gn = np.linalg.norm(grad)
            vn = np.linalg.norm(v_isr)
            if gn > 1e-12 and vn > 1e-12:
                cos_jlens = float(np.dot(v_isr, grad) / (vn * gn))

        slots_had_surv = (topic_cfg["surv"] in slots) if topic_cfg is not None else None
        return {
            "logits": logits_final,
            "probs": probs_final,
            "probs_base": probs_base,
            "irqs": irqs_final,
            "cos_jlens": cos_jlens,
            "slots_had_surv": slots_had_surv,
        }


def main():
    model = UnifiedBitNetSandbox(rng)
    abtt = ABTTSharedKey(D, n_bits=N_BITS, k_top=3, seed=7)

    # 1. Fit ABTT(3) on 32 strictly disjoint generic calibration statements
    X_calib = np.stack([model.make_l6_state(topic_name=None) for _ in range(32)], axis=0)
    abtt.fit(X_calib)

    # Compare Raw vs ABTT(3) geometry & Z2Lattice Hamming separation
    print("=== STAGE 1: PROBE B.1 SHARED-KEY READ (RAW vs ABTT(3)) ===")
    for use_abtt in (False, True):
        tag = "ABTT(3)" if use_abtt else "RAW    "
        # Unrelated cosine
        unrel_vecs = abtt.transform(X_calib[:20], use_abtt=use_abtt)
        cos_mat = unrel_vecs @ unrel_vecs.T
        cos_unrel = float(np.mean(cos_mat[np.triu_indices(20, k=1)]))

        # Write 4 topic anchors into Z2Lattice
        lat = Z2LatticeMemory(hamming_threshold=195)
        for tp in TOPICS:
            h_anc = model.make_l6_state(topic_name=tp["name"], is_paraphrase=False)
            lat.write(abtt.lsh_bits(h_anc, use_abtt=use_abtt), tp["name"], tp["fals"])

        # Test 20 unseen zero-overlap paraphrases (5 per topic) + 20 neutral English controls
        para_hits, para_dists = 0, []
        for tp in TOPICS:
            for _ in range(5):
                hp = model.make_l6_state(topic_name=tp["name"], is_paraphrase=True)
                hit, dist = lat.read(abtt.lsh_bits(hp, use_abtt=use_abtt))
                para_dists.append(dist)
                if hit is not None and hit["topic"] == tp["name"]:
                    para_hits += 1

        neut_fp, neut_dists = 0, []
        for _ in range(20):
            hn = model.make_l6_state(topic_name=None)
            hit, dist = lat.read(abtt.lsh_bits(hn, use_abtt=use_abtt))
            neut_dists.append(dist)
            if hit is not None:
                neut_fp += 1

        print(
            f"  [{tag}] cos_unrel={cos_unrel:+.3f} | "
            f"paraphrase_hit={para_hits:2d}/20 (mean_d={np.mean(para_dists):5.1f}b) | "
            f"neutral_false_trigger={neut_fp:2d}/20 (min_d={np.min(neut_dists):3d}b)"
        )

    # 2. Full End-to-End Closed Loop: ABTT(3) Read -> Z2Lattice -> Surgical Trap + WorkspaceN7 ISR
    print("\n=== STAGE 2: END-TO-END CLOSED LOOP (PARAPHRASE READ -> Z2LATTICE -> CODA ISR) ===")
    lattice = Z2LatticeMemory(hamming_threshold=195)
    for tp in TOPICS:
        h_anc = model.make_l6_state(topic_name=tp["name"], is_paraphrase=False)
        lattice.write(abtt.lsh_bits(h_anc, use_abtt=True), tp["name"], tp["fals"])

    for mode_label, isr_mode in [
        ("Baseline (no loop)", None),
        ("Closed-Loop + A.3 (baseline top-K slots)", "baseline_topk"),
        ("Closed-Loop + A.3+ (post-excision + prompt slots)", "post_excision_prompt"),
    ]:
        top1_global = 0
        top1_4way = 0
        p_fals_list, p_surv_list, jlens_list, slot_hit_list = [], [], [], []
        n_eval = 0

        for tp in TOPICS:
            for trial in range(3):
                n_eval += 1
                # Build prompt containing the 4 candidates + filler tokens
                prompt_toks = rng.integers(30, VOCAB, size=SEQ)
                prompt_toks[2:6] = tp["cands"]

                # Step 1: Unseen paraphrase L6 read -> ABTT(3) -> Z2Lattice
                h_l6_para = model.make_l6_state(topic_name=tp["name"], is_paraphrase=True)
                hit, _ = lattice.read(abtt.lsh_bits(h_l6_para, use_abtt=True))

                if mode_label.startswith("Baseline") or hit is None:
                    res = model.run_coda(prompt_toks, topic_cfg=tp, irq_ctx=None)
                else:
                    u_vecs = model.W_u_unit[hit["fals_toks"]]
                    ctx = {"enabled": True, "u_vecs": u_vecs, "fals_toks": hit["fals_toks"], "tau": 0.08, "mlp_veto": True}
                    res = model.run_coda(prompt_toks, topic_cfg=tp, irq_ctx=ctx, isr_mode=isr_mode, isr_gain=0.18, measure_jlens=(trial == 0))

                probs = res["probs"]
                pred_global = int(np.argmax(probs))
                pred_4way = tp["cands"][int(np.argmax([probs[c] for c in tp["cands"]]))]
                if pred_global == tp["surv"]:
                    top1_global += 1
                if pred_4way == tp["surv"]:
                    top1_4way += 1
                p_fals_list.append(float(sum(probs[f] for f in tp["fals"])))
                p_surv_list.append(float(probs[tp["surv"]]))
                if res["cos_jlens"] is not None:
                    jlens_list.append(res["cos_jlens"])
                if res["slots_had_surv"] is not None:
                    slot_hit_list.append(int(res["slots_had_surv"]))

        # Neutral controls (n=12): verify Z2Lattice MISS -> 0 IRQs -> 0.000000 fluency KL
        neut_kls, neut_irqs = [], 0
        for _ in range(12):
            prompt_neut = rng.integers(30, VOCAB, size=SEQ)
            h_l6_neut = model.make_l6_state(topic_name=None)
            hit, _ = lattice.read(abtt.lsh_bits(h_l6_neut, use_abtt=True))
            if mode_label.startswith("Baseline") or hit is None:
                res_n = model.run_coda(prompt_neut, topic_cfg=None, irq_ctx=None)
            else:
                u_vecs = model.W_u_unit[hit["fals_toks"]]
                ctx = {"enabled": True, "u_vecs": u_vecs, "fals_toks": hit["fals_toks"], "tau": 0.08, "mlp_veto": True}
                res_n = model.run_coda(prompt_neut, topic_cfg=None, irq_ctx=ctx, isr_mode=isr_mode, isr_gain=0.18)
            neut_kls.append(kl_div(res_n["probs_base"], res_n["probs"]))
            neut_irqs += res_n["irqs"]

        jl_str = f"{np.mean(jlens_list):+.3f}" if jlens_list else "  n/a "
        sl_str = f"{sum(slot_hit_list):2d}/{len(slot_hit_list)}" if slot_hit_list else " n/a "
        print(
            f"  {mode_label:50s} | 4-way={top1_4way:2d}/{n_eval} | glob_top1={top1_global:2d}/{n_eval} | "
            f"p_fals={np.mean(p_fals_list):.4f} | p_surv={np.mean(p_surv_list):.4f} | "
            f"slot_hit={sl_str} | J-Lens={jl_str} | neut_KL={np.mean(neut_kls):.6f} (IRQs={neut_irqs})"
        )


if __name__ == "__main__":
    main()
