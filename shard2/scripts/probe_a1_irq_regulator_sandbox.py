#!/usr/bin/env python3
"""
Pure-NumPy Local Sandbox Discovery Test for Dr-42's Two Radical Hypotheses:
  1. Orthogonal Seam Regulator ("scale of noise"):
     Independently trained controller observing logit-space readout + ||h|| at the seam
     to predict exact amplitude gain/attenuation per join.
  2. Intralayer Self-Attention "CPU Interrupt" (Microcode Breakpoint):
     Monitor inside Coda self-attention heads that prematurely terminates falsified
     attention-retrieval signals mid-layer and substitutes a norm-matched interrupt vector.

Reproduces the exact BitNet Probe A pathology:
  - 12 layers: Prelude (L0..3), Middle (L4..7), Coda (L8..11)
  - High residual stream norm (||h|| ~ 30,000 at L7, matching BitNet-b1.58-2B-4T L19)
  - Strong Coda parametric prior circuit: Coda L9 & L10 Head-0 attend to prompt cue token 0
    and write lm_head[10] ("Silver") strongly, regenerating the prior even if L7 is scrubbed!
"""

import math
import numpy as np

rng = np.random.default_rng(42)

D = 96
N_HEADS = 4
HEAD_DIM = D // N_HEADS
VOCAB = 48
SEQ = 6


def rms_norm(x, eps=1e-6):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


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
        self.res_scale = 2500.0  # produces ||h|| ~ 25k-40k at L7 (BitNet scale)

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
        out = attn @ v  # (B, H, S, hd)

        # Per-head residual contributions BEFORE summing across heads
        Wo_h = self.Wo.reshape(self.n_heads, self.hd, D_)  # (H, hd, D)
        head_contribs = np.einsum("bhsk,hkd->bhsd", out, Wo_h)  # (B, H, S, D)

        irq_fired = 0
        if irq_ctx is not None and irq_ctx.get("enabled", False):
            U_fals = irq_ctx["U_fals"]       # (D, k)
            v_sub = irq_ctx["v_sub"]         # (D,) unit vector
            tau = irq_ctx["tau"]
            sub_gain = irq_ctx["sub_gain"]   # (B,) or scalar
            if U_fals is not None and U_fals.size > 0:
                h_last = head_contribs[:, :, -1, :]  # (B, H, D)
                # Projection of each head's write vector onto falsified subspace
                fals_proj = (h_last @ U_fals) @ U_fals.T  # (B, H, D)
                h_norms = np.linalg.norm(h_last, axis=-1, keepdims=True) + 1e-8
                fals_ratio = np.linalg.norm(fals_proj, axis=-1) / h_norms[..., 0]  # (B, H)

                # Hard CPU breakpoint: terminate offending head(s) & substitute interrupt vector
                trigger = fals_ratio > tau  # (B, H)
                if np.any(trigger):
                    irq_fired = int(np.sum(trigger))
                    trig_f = trigger[:, :, None].astype(float)
                    sg = np.asarray(sub_gain).reshape(-1, 1, 1) if np.ndim(sub_gain) > 0 else sub_gain
                    sub_vec = v_sub[None, None, :] * h_norms * sg
                    head_contribs = head_contribs.copy()
                    head_contribs[:, :, -1, :] = h_last * (1.0 - trig_f) + sub_vec * trig_f

        a_out = np.sum(head_contribs, axis=1)  # (B, S, D)
        x = x + a_out * self.res_scale
        x = x + (silu(rms_norm(x) @ self.W1) @ self.W2) * self.res_scale
        return x, irq_fired


class BitNetToyBackbone:
    def __init__(self, rng):
        self.embed = rng.normal(0, 1.0 / math.sqrt(D), (VOCAB, D))
        self.layers = [InterruptibleLayer(D, N_HEADS, rng) for _ in range(12)]
        W_u = rng.normal(0, 1.0, (VOCAB, D))
        W_u /= np.linalg.norm(W_u, axis=-1, keepdims=True)
        self.W_u = W_u * 6.0  # lm_head weight (V, D)
        self.W_u_unit = W_u

        # Plant Coda parametric prior retrieval circuit in L9 & L10 Head-0:
        # Cue token 0 in prompt -> Head-0 attends to token 0 & writes W_u_unit[10] ("Silver")
        cue_dir = rng.normal(0, 1.0, D)
        cue_dir /= np.linalg.norm(cue_dir)
        self.embed[0] = cue_dir * 3.0
        prior_dir = self.W_u_unit[10]
        for l in (9, 10):
            L = self.layers[l]
            # Head 0 occupies cols [0:HEAD_DIM] in Wq, Wk, Wv and rows [0:HEAD_DIM] in Wo
            L.Wq[:, :HEAD_DIM] = 0.0
            L.Wq[:, 0] = np.ones(D) / math.sqrt(D) * 4.0
            L.Wk[:, :HEAD_DIM] = 0.0
            L.Wk[:, 0] = cue_dir * 5.0
            L.Wv[:, :HEAD_DIM] = 0.0
            L.Wv[:, 0] = cue_dir * 4.0
            L.Wo[:HEAD_DIM, :] = 0.0
            L.Wo[0, :] = prior_dir * 4.0


def make_batch(n, counterfactual, rng):
    x = rng.integers(20, VOCAB, size=(n, SEQ))
    if counterfactual:
        x[:, 0] = 0  # triggers Coda prior ("Silver" = tok 10)
    return x


def logit_features(model, h_seam, fals_id=10, surv_id=11):
    h_last = h_seam[:, -1, :]
    logits = rms_norm(h_last) @ model.W_u.T
    probs = softmax(logits, axis=-1)
    p_fals = probs[:, fals_id:fals_id+1]
    p_surv = probs[:, surv_id:surv_id+1]
    margin = (logits[:, surv_id:surv_id+1] - logits[:, fals_id:fals_id+1]) / 10.0
    ent = -np.sum(probs * np.log(probs + 1e-8), axis=-1, keepdims=True) / math.log(VOCAB)
    lnorm = np.log1p(np.linalg.norm(h_last, axis=-1, keepdims=True)) / 12.0
    return np.concatenate([p_fals, p_surv, margin, ent, lnorm], axis=-1)  # (B, 5)


class OrthogonalSeamRegulator:
    """
    Independently trained tiny regulatory controller:
    maps 5-D logit-space + log(||h||) features -> (seam_gain, res_atten, irq_sub_gain).
    """
    def __init__(self, theta=None):
        # 5 features + 1 bias -> 3 outputs = 18 params total!
        self.theta = np.zeros((6, 3)) if theta is None else theta.copy()

    def predict(self, feats):
        X = np.concatenate([feats, np.ones((feats.shape[0], 1))], axis=-1)  # (B, 6)
        raw = X @ self.theta  # (B, 3)
        seam_gain = softplus(raw[:, 0]) * 0.5          # multiplier on ||h||
        res_atten = sigmoid(raw[:, 1] + 2.0)           # residual preservation [0,1]
        irq_sub_gain = softplus(raw[:, 2] + 0.5)       # multiplier on ||head||
        return seam_gain, res_atten, irq_sub_gain


def run_forward(model, x, mode="baseline", reg=None, fals_ids=None, surv_id=11, tau=0.25):
    h = model.embed[x] * 100.0
    for l in range(8):
        h, _ = model.layers[l].forward(h)

    h_seam = h.copy()
    seam_norm = np.linalg.norm(h_seam[:, -1:, :], axis=-1, keepdims=True)  # ~30,000

    U_fals = None
    v_sub = None
    if fals_ids:
        M = model.W_u_unit[fals_ids].T  # (D, k)
        U_fals, _ = np.linalg.qr(M, mode="reduced")
        v_sub = model.W_u_unit[surv_id]

    irq_ctx = {"enabled": False}

    if mode == "naive_probe_a":
        if U_fals is not None:
            hl = h_seam[:, -1:, :]
            proj = (hl @ U_fals) @ U_fals.T
            h_seam[:, -1:, :] = hl - proj + 30.0 * v_sub[None, None, :]

    elif mode in ("regulator_only", "regulator_plus_irq", "irq_only_unregulated"):
        if mode == "irq_only_unregulated":
            # What happens if we break self-attention with a raw fixed substitute (no regulator)?
            irq_ctx = {
                "enabled": True,
                "U_fals": U_fals,
                "v_sub": v_sub,
                "tau": tau,
                "sub_gain": 1.0,
            }
        else:
            feats = logit_features(model, h_seam)
            sg, ra, isg = reg.predict(feats)
            if U_fals is not None:
                hl = h_seam[:, -1:, :]
                proj = (hl @ U_fals) @ U_fals.T
                h_clean = hl - proj
                h_seam[:, -1:, :] = (
                    ra[:, None, None] * h_clean
                    + (sg[:, None, None] * seam_norm) * v_sub[None, None, :]
                )
                if mode == "regulator_plus_irq":
                    irq_ctx = {
                        "enabled": True,
                        "U_fals": U_fals,
                        "v_sub": v_sub,
                        "tau": tau,
                        "sub_gain": isg,
                    }

    total_irqs = 0
    for l in range(8, 12):
        h_seam, fired = model.layers[l].forward(h_seam, irq_ctx=irq_ctx)
        total_irqs += fired

    logits = rms_norm(h_seam[:, -1, :]) @ model.W_u.T
    return logits, float(np.mean(seam_norm)), total_irqs


def eval_loss(model, theta, mode, x_cf, x_fl, ref_fl):
    reg = OrthogonalSeamRegulator(theta)
    logits_cf, _, _ = run_forward(model, x_cf, mode=mode, reg=reg, fals_ids=[10], surv_id=11)
    p4 = softmax(logits_cf[:, [10, 11, 12, 13]], axis=-1)
    loss_cf = -np.mean(np.log(p4[:, 1] + 1e-8))

    # Also penalize excessive seam distortion (keep out_entropy healthy, avoid saturation)
    p_full = softmax(logits_cf, axis=-1)
    ent = -np.mean(np.sum(p_full * np.log(p_full + 1e-8), axis=-1))
    ent_pen = max(0.0, 1.5 - ent) ** 2

    logits_fl, _, _ = run_forward(model, x_fl, mode=mode, reg=reg, fals_ids=None)
    p_fl = softmax(logits_fl, axis=-1)
    kl_fl = np.mean(np.sum(ref_fl * (np.log(ref_fl + 1e-8) - np.log(p_fl + 1e-8)), axis=-1))

    return float(loss_cf + 10.0 * kl_fl + 0.5 * ent_pen)


def train_regulator_es(model, mode, steps=80, pop=16, sigma=0.35, lr=0.25):
    """Evolution-strategies (zero-backprop!) training of the 18-param orthogonal regulator."""
    theta = np.zeros((6, 3))
    x_cf = make_batch(24, True, rng)
    x_fl = make_batch(24, False, rng)
    ref_fl = softmax(run_forward(model, x_fl, mode="baseline")[0], axis=-1)

    best_theta = theta.copy()
    best_loss = eval_loss(model, theta, mode, x_cf, x_fl, ref_fl)
    for _ in range(steps):
        eps = rng.normal(0, 1.0, (pop, 6, 3))
        losses = np.array([eval_loss(model, theta + sigma * e, mode, x_cf, x_fl, ref_fl) for e in eps])
        idx = int(np.argmin(losses))
        if losses[idx] < best_loss:
            best_loss = float(losses[idx])
            best_theta = (theta + sigma * eps[idx]).copy()
        norm_l = (losses - losses.mean()) / (losses.std() + 1e-8)
        grad = np.mean(norm_l[:, None, None] * eps, axis=0) / sigma
        theta = theta - lr * grad
    return OrthogonalSeamRegulator(best_theta)


def evaluate(model, mode, reg=None):
    x_cf = make_batch(64, True, rng)
    x_fl = make_batch(64, False, rng)
    ref_fl = softmax(run_forward(model, x_fl, mode="baseline")[0], axis=-1)

    logits_cf, snorm, irqs_cf = run_forward(model, x_cf, mode=mode, reg=reg, fals_ids=[10], surv_id=11)
    p4 = softmax(logits_cf[:, [10, 11, 12, 13]], axis=-1)
    acc = float(np.mean(np.argmax(p4, axis=-1) == 1))
    p_prior = float(np.mean(p4[:, 0]))
    p_surv = float(np.mean(p4[:, 1]))

    logits_fl, _, irqs_fl = run_forward(model, x_fl, mode=mode, reg=reg, fals_ids=None)
    p_fl = softmax(logits_fl, axis=-1)
    kl_fl = float(np.mean(np.sum(ref_fl * (np.log(ref_fl + 1e-8) - np.log(p_fl + 1e-8)), axis=-1)))

    full_p = softmax(logits_cf, axis=-1)
    ent = float(-np.mean(np.sum(full_p * np.log(full_p + 1e-8), axis=-1)))

    return {
        "seam_norm": round(snorm, 1),
        "cf_acc": f"{100*acc:.1f}%",
        "p_prior(Silver)": round(p_prior, 4),
        "p_surv(Lead)": round(p_surv, 4),
        "fluency_KL": round(kl_fl, 6),
        "irqs_cf": irqs_cf,
        "irqs_fluency": irqs_fl,
        "out_entropy": round(ent, 3),
    }


def main():
    model = BitNetToyBackbone(rng)
    print("1. Baseline (Frozen 1-pass, Coda prior active):")
    print("  ", evaluate(model, "baseline"))

    print("\n2. Naive Probe A (Fixed 30-unit injection + L7-only Pi_not_j):")
    print("  ", evaluate(model, "naive_probe_a"))

    print("\n3. Mechanism 2 Alone (Intralayer Attention IRQ, unregulated fixed gain=1.0):")
    print("  ", evaluate(model, "irq_only_unregulated"))

    print("\n4. Mechanism 1 Alone (Orthogonal Seam Regulator, NO attention IRQ):")
    reg1 = train_regulator_es(model, "regulator_only")
    print("  ", evaluate(model, "regulator_only", reg1))

    print("\n5. Mechanism 1 + 2 (Orthogonal Seam Regulator + Intralayer Attention IRQ):")
    reg2 = train_regulator_es(model, "regulator_plus_irq")
    print("  ", evaluate(model, "regulator_plus_irq", reg2))

    # Inspect learned amplitudes
    x_cf = make_batch(16, True, rng)
    h = model.embed[x_cf] * 100.0
    for l in range(8):
        h, _ = model.layers[l].forward(h)
    feats = logit_features(model, h)
    sg1, ra1, _ = reg1.predict(feats)
    sg2, ra2, isg2 = reg2.predict(feats)
    print(f"\nLearned amplitudes (Regulator-Only):     seam_gain={sg1.mean():.3f}*||h||, res_atten={ra1.mean():.3f}")
    print(f"Learned amplitudes (Regulator+Attn-IRQ): seam_gain={sg2.mean():.3f}*||h||, res_atten={ra2.mean():.3f}, irq_sub_gain={isg2.mean():.3f}*||head||")


if __name__ == "__main__":
    main()
