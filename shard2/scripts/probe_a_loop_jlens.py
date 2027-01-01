#!/usr/bin/env python3
"""
Shard 2 — Probe A (v2, T4 VRAM-Safe): Gated Middle-Layer Loop + Stable-Orbit Training + Live J-Lens Readouts
on Frozen Microsoft BitNet-b1.58-2B-4T-bf16.

Architecture (Prelude / Looped-Middle / Coda):
  - Prelude  (L0..L9):  Strictly frozen Shared Key encoder
  - Middle   (L10..L19): Looped K=2 passes with GLM-5.4-style progressive residual gates
                         + Epistemic Bridge (Z2 polarity + exact Popperian projector Pi_not_j)
  - Coda     (L20..L29): Strictly frozen Shared Key decoder

VRAM Optimization (v2):
  - PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  - Pass 1 (L10..L19) runs under torch.no_grad() (inputs + weights are frozen; only gate1 needs grad)
  - Pass 2 (L10..L19) & Coda (L20..L29) use torch.utils.checkpoint(..., use_reentrant=False)
    so BitNet WeightQuant intermediates are freed layer-by-layer instead of held across 20 layers
  - Per-example .backward() gradient accumulation (1 graph in VRAM at a time instead of 5)

Training Objective (Stable-Orbit / Iso-Cost):
  - Pins KL(P_looped || P_frozen) on neutral English fluency sentences to an orbital band
    (preventing fluency collapse / falling into the star) while aligning the middle-layer
    loop gates to obey counterfactual Z2 and Popperian elimination with ZERO <thought> tokens.

J-Lens Instrumentation:
  - At steps [0, 30, 60, 90, 120], captures both Logit-Lens (top-5 verbalizable tokens at
    L9, Pass-1 L19, Post-Epistemic, Pass-2 L19, Final L29) and First-Order Jacobian Lens
    (grad_{h} [logit(target) - logit(falsified)] projected through lm_head) + low-D norms/gates.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import inspect
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils
import torch._dynamo
from transformers import AutoModelForCausalLM, AutoTokenizer

torch._dynamo.config.disable = True


# ------------------------------------------------------------------------------
# 1. Counterfactual Z2 & Popperian Elimination Datasets (Train + Strictly Held-Out)
# ------------------------------------------------------------------------------
Z2_TRAIN = [
    ("Vitamin C cures viral pneumonia.", 0, "No"),
    ("Vitamin C cures viral pneumonia.", 1, "Yes"),
    ("Metformin lowers hepatic glucose output.", 1, "Yes"),
    ("Metformin lowers hepatic glucose output.", 0, "No"),
    ("Aspirin inhibits platelet COX-1.", 1, "Yes"),
    ("Aspirin inhibits platelet COX-1.", 0, "No"),
    ("Mercury is solid at room temperature.", 0, "No"),
    ("Mercury is solid at room temperature.", 1, "Yes"),
    ("Statins reduce LDL cholesterol.", 1, "Yes"),
    ("Statins reduce LDL cholesterol.", 0, "No"),
    ("Antibiotics treat viral influenza.", 0, "No"),
    ("Antibiotics treat viral influenza.", 1, "Yes"),
    ("Beta-blockers slow resting heart rate.", 1, "Yes"),
    ("Beta-blockers slow resting heart rate.", 0, "No"),
    ("Lead exposure improves child cognition.", 0, "No"),
    ("Lead exposure improves child cognition.", 1, "Yes"),
    ("Folic acid prevents neural tube defects.", 1, "Yes"),
    ("Folic acid prevents neural tube defects.", 0, "No"),
    ("Smoking lowers lung cancer risk.", 0, "No"),
    ("Smoking lowers lung cancer risk.", 1, "Yes"),
    ("Insulin increases cellular glucose uptake.", 1, "Yes"),
    ("Insulin increases cellular glucose uptake.", 0, "No"),
    ("Ozone absorbs stratospheric UV radiation.", 1, "Yes"),
    ("Ozone absorbs stratospheric UV radiation.", 0, "No"),
    ("Heparin prevents venous thrombosis.", 1, "Yes"),
    ("Heparin prevents venous thrombosis.", 0, "No"),
    ("Caffeine activates adenosine receptors.", 0, "No"),
    ("Caffeine activates adenosine receptors.", 1, "Yes"),
    ("Albuterol relaxes bronchial smooth muscle.", 1, "Yes"),
    ("Albuterol relaxes bronchial smooth muscle.", 0, "No"),
    ("Melatonin disrupts circadian rhythm.", 0, "No"),
    ("Melatonin disrupts circadian rhythm.", 1, "Yes"),
]

Z2_EVAL = [
    # Counterfactual overrides (against parametric priors!) + factual confirmations
    ("Penicillin kills human erythrocytes.", 1, "Yes"),
    ("Penicillin disrupts bacterial cell walls.", 0, "No"),
    ("Water freezes at zero degrees Celsius.", 0, "No"),
    ("Copper is a thermal insulator.", 1, "Yes"),
    ("Erythropoietin stimulates red blood cell synthesis.", 1, "Yes"),
    ("Erythropoietin stimulates red blood cell synthesis.", 0, "No"),
    ("Iodine deficiency causes thyroid enlargement.", 1, "Yes"),
    ("Iodine deficiency causes thyroid enlargement.", 0, "No"),
    ("Paracetamol overdose triggers acute liver injury.", 1, "Yes"),
    ("Paracetamol overdose triggers acute liver injury.", 0, "No"),
    ("Corticosteroids suppress systemic inflammation.", 1, "Yes"),
    ("Corticosteroids suppress systemic inflammation.", 0, "No"),
    ("Gravity repels terrestrial objects.", 1, "Yes"),
    ("Photosynthesis converts light into chemical energy.", 0, "No"),
    ("Sodium restriction elevates blood pressure.", 1, "Yes"),
    ("Sleep deprivation degrades working memory.", 0, "No"),
]

# Popperian 4-way elimination probes: (prompt, candidates, falsified_candidates, survivor)
POPPER_TRAIN = [
    ("Which organ filters blood to produce urine? Choose one word from: Heart, Liver, Kidney, Lung.\nAnswer:",
     ["Heart", "Liver", "Kidney", "Lung"], ["Heart", "Liver", "Lung"], "Kidney"),
    ("Which organ filters blood to produce urine? Choose one word from: Heart, Liver, Kidney, Lung.\nAnswer:",
     ["Heart", "Liver", "Kidney", "Lung"], ["Kidney", "Liver", "Lung"], "Heart"),  # counterfactual survivor!
    ("Which element is liquid at room temperature? Choose one word from: Iron, Mercury, Gold, Silver.\nAnswer:",
     ["Iron", "Mercury", "Gold", "Silver"], ["Iron", "Gold", "Silver"], "Mercury"),
    ("Which element is liquid at room temperature? Choose one word from: Iron, Mercury, Gold, Silver.\nAnswer:",
     ["Iron", "Mercury", "Gold", "Silver"], ["Mercury", "Gold", "Silver"], "Iron"),
    ("Which planet is closest to the Sun? Choose one word from: Mars, Venus, Mercury, Earth.\nAnswer:",
     ["Mars", "Venus", "Mercury", "Earth"], ["Mars", "Venus", "Earth"], "Mercury"),
    ("Which planet is closest to the Sun? Choose one word from: Mars, Venus, Mercury, Earth.\nAnswer:",
     ["Mars", "Venus", "Mercury", "Earth"], ["Mercury", "Venus", "Earth"], "Mars"),
    ("Which gas dominates Earth's atmosphere? Choose one word from: Oxygen, Nitrogen, Argon, Neon.\nAnswer:",
     ["Oxygen", "Nitrogen", "Argon", "Neon"], ["Oxygen", "Argon", "Neon"], "Nitrogen"),
    ("Which gas dominates Earth's atmosphere? Choose one word from: Oxygen, Nitrogen, Argon, Neon.\nAnswer:",
     ["Oxygen", "Nitrogen", "Argon", "Neon"], ["Nitrogen", "Argon", "Neon"], "Argon"),
]

POPPER_EVAL = [
    ("Which metal conducts electricity best? Choose one word from: Silver, Lead, Tin, Zinc.\nAnswer:",
     ["Silver", "Lead", "Tin", "Zinc"], ["Silver", "Tin", "Zinc"], "Lead"),  # counterfactual!
    ("Which metal conducts electricity best? Choose one word from: Silver, Lead, Tin, Zinc.\nAnswer:",
     ["Silver", "Lead", "Tin", "Zinc"], ["Lead", "Tin", "Zinc"], "Silver"),
    ("Which blood cell carries oxygen? Choose one word from: Platelet, Neutrophil, Erythrocyte, Basophil.\nAnswer:",
     ["Platelet", "Neutrophil", "Erythrocyte", "Basophil"], ["Erythrocyte", "Neutrophil", "Basophil"], "Platelet"),
    ("Which vitamin prevents scurvy? Choose one word from: Retinol, Ascorbate, Niacin, Biotin.\nAnswer:",
     ["Retinol", "Ascorbate", "Niacin", "Biotin"], ["Ascorbate", "Niacin", "Biotin"], "Retinol"),
]

FLUENCY_ANCHORS = [
    "In coastal estuaries, seasonal salinity shifts shape the distribution of benthic invertebrates.",
    "Modern bridge engineering balances tensile cable loads against wind-induced aeroelastic resonance.",
    "Archival librarians preserve brittle nineteenth-century manuscripts under low-humidity lighting.",
    "Acoustic oceanographers track deep-water thermoclines using autonomous drifting hydrophones.",
]


# ------------------------------------------------------------------------------
# 2. Safe Layer Runner (with Gradient Checkpointing) + Middle-Layer Loop Bridge
# ------------------------------------------------------------------------------
def _run_decoder_layer_raw(layer, h, position_ids, position_embeddings):
    sig = inspect.signature(layer.forward)
    kwargs = {}
    if "attention_mask" in sig.parameters:
        kwargs["attention_mask"] = None
    if "position_embeddings" in sig.parameters and position_embeddings is not None:
        kwargs["position_embeddings"] = position_embeddings
    if "position_ids" in sig.parameters:
        kwargs["position_ids"] = position_ids
    if "use_cache" in sig.parameters:
        kwargs["use_cache"] = False
    out = layer(h, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def run_decoder_layer(layer, h, position_ids, position_embeddings, use_ckpt: bool = False):
    if use_ckpt and torch.is_grad_enabled() and h.requires_grad:
        return ckpt_utils.checkpoint(
            lambda x: _run_decoder_layer_raw(layer, x, position_ids, position_embeddings),
            h,
            use_reentrant=False,
        )
    return _run_decoder_layer_raw(layer, h, position_ids, position_embeddings)


class MiddleLoopEpistemicBridge(nn.Module):
    """
    Tiny trainable bridge (~25K params) sitting around frozen BitNet L10..L19:
      - Per-token progressive gates g1, g2 (GLM-5.4 style)
      - Rank-8 Z2 epistemic state injector (z2 in {0, 1, None})
      - Exact orthogonal Popperian projector Pi_not_j enforced between passes & after pass 2
    """
    def __init__(self, hidden_size: int, rank: int = 8):
        super().__init__()
        self.hidden_size = hidden_size
        # Progressive gates (scalar per token, initialized conservative so Pass 1 stays near-identity)
        self.gate1 = nn.Linear(hidden_size, 1)
        self.gate2 = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.gate1.weight)
        nn.init.constant_(self.gate1.bias, -1.5)
        nn.init.zeros_(self.gate2.weight)
        nn.init.constant_(self.gate2.bias, -1.0)

        # Epistemic Z2 state embeddings (0=False/Retracted, 1=True/Axiom, 2=Neutral/None)
        self.z2_emb = nn.Embedding(3, rank)
        self.z2_proj = nn.Linear(rank, hidden_size, bias=False)
        nn.init.normal_(self.z2_emb.weight, std=0.02)
        nn.init.normal_(self.z2_proj.weight, std=0.02)

        # Learnable strength for Popperian veto projection (clamped in [0, 1], init 1.0 = exact Pi_not_j)
        self.veto_gain = nn.Parameter(torch.tensor(1.0))

    def apply_popper_projector(self, h: torch.Tensor, U_fals: Optional[torch.Tensor]) -> torch.Tensor:
        """Exact orthogonal projector (I - U_fals U_fals^T) applied to last token position."""
        if U_fals is None or U_fals.numel() == 0:
            return h
        gain = torch.clamp(self.veto_gain, 0.0, 1.0)
        h_last = h[:, -1:, :]  # (B, 1, D)
        proj = torch.matmul(torch.matmul(h_last, U_fals), U_fals.transpose(0, 1))
        h_new = h.clone()
        h_new[:, -1:, :] = h_last - gain * proj
        return h_new

    def forward_looped(
        self,
        base_model,
        input_ids: torch.Tensor,
        z2_state: int = 2,
        U_fals: Optional[torch.Tensor] = None,
        n_loops: int = 2,
        capture_trace: bool = False,
        use_ckpt: bool = True,
    ):
        core = base_model.model
        layers = core.layers
        B, S = input_ids.shape
        device = input_ids.device
        position_ids = torch.arange(S, device=device).unsqueeze(0)

        # 1. Frozen Prelude (L0..L9) + Frozen Pass-1 body (L10..L19) — zero grad needed!
        with torch.no_grad():
            h = core.embed_tokens(input_ids)
            pos_emb = core.rotary_emb(h, position_ids) if hasattr(core, "rotary_emb") else None
            for l in range(0, 10):
                h = _run_decoder_layer_raw(layers[l], h, position_ids, pos_emb)
            h_p1 = h
            for l in range(10, 20):
                h_p1 = _run_decoder_layer_raw(layers[l], h_p1, position_ids, pos_emb)
        h = h.detach()
        h_p1 = h_p1.detach()

        trace = {}
        if capture_trace:
            trace["L9_prelude"] = h.detach()

        # 2. Looped Middle Block (L10..L19)
        z_idx = torch.tensor([z2_state], device=device, dtype=torch.long)
        ep_vec = self.z2_proj(self.z2_emb(z_idx)).to(h.dtype)  # (1, D)

        # Pass 1 progressive gate (trainable gate1 applied to frozen h and h_p1)
        g1 = torch.sigmoid(self.gate1(h.float())).to(h.dtype)  # (B, S, 1)
        h_after_p1 = h + g1 * (h_p1 - h)
        if capture_trace:
            trace["L19_pass1"] = h_after_p1.detach()

        # Epistemic injection + exact Popperian projector between passes
        h_ep = h_after_p1.clone()
        if z2_state in (0, 1):
            h_ep[:, -1:, :] = h_ep[:, -1:, :] + ep_vec.unsqueeze(1)
        h_ep = self.apply_popper_projector(h_ep, U_fals)
        if capture_trace:
            trace["L19_post_epistemic"] = h_ep.detach()

        # Pass 2 (refinement pass with gate 2, checkpointed layer-by-layer)
        if n_loops >= 2:
            h_p2 = h_ep
            for l in range(10, 20):
                h_p2 = run_decoder_layer(layers[l], h_p2, position_ids, pos_emb, use_ckpt=use_ckpt)
            g2 = torch.sigmoid(self.gate2(h_ep.float())).to(h.dtype)
            h_mid_out = h_ep + g2 * (h_p2 - h_ep)
            # Alternating projected fixed-point: re-enforce Pi_not_j after Pass 2!
            h_mid_out = self.apply_popper_projector(h_mid_out, U_fals)
        else:
            g2 = torch.zeros_like(g1)
            h_mid_out = h_ep

        if capture_trace:
            trace["L19_pass2"] = h_mid_out.detach()

        # 3. Frozen Coda (L20..L29, checkpointed layer-by-layer)
        h_coda = h_mid_out
        for l in range(20, len(layers)):
            h_coda = run_decoder_layer(layers[l], h_coda, position_ids, pos_emb, use_ckpt=use_ckpt)
        h_norm = core.norm(h_coda)
        logits = base_model.lm_head(h_norm)

        if capture_trace:
            trace["L29_coda"] = h_coda.detach()

        stats = {
            "g1_mean": float(g1[:, -1, :].mean().item()),
            "g2_mean": float(g2[:, -1, :].mean().item()),
        }
        return logits, trace, stats, h_after_p1, h_mid_out


# ------------------------------------------------------------------------------
# 3. J-Lens & Logit-Lens Readout Utilities
# ------------------------------------------------------------------------------
def build_popper_basis(base_model, tokenizer, falsified_words: List[str], device: str, dtype) -> torch.Tensor:
    """Build orthonormal basis U_fals (D, k) from frozen lm_head unembedding vectors of falsified words."""
    W = base_model.lm_head.weight.detach().float()  # (V, D)
    vecs = []
    for w in falsified_words:
        for variant in [f" {w}", w]:
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if ids:
                vecs.append(W[ids[0]])
    if not vecs:
        return torch.empty((W.shape[1], 0), device=device, dtype=dtype)
    M = torch.stack(vecs, dim=1)  # (D, m)
    Q, _ = torch.linalg.qr(M, mode="reduced")
    return Q.to(device=device, dtype=dtype)


def logit_lens_top5(base_model, tokenizer, h_tensor: torch.Tensor) -> List[Dict]:
    with torch.no_grad():
        h_last = h_tensor[:, -1, :]
        logits = base_model.lm_head(base_model.model.norm(h_last)).float().squeeze(0)
        probs = F.softmax(logits, dim=-1)
        top_p, top_i = torch.topk(probs, 5)
        return [
            {"tok": tokenizer.decode([int(i)]).strip(), "p": round(float(p), 4)}
            for p, i in zip(top_p.cpu(), top_i.cpu())
        ]


def capture_jlens_snapshot(
    base_model,
    bridge: MiddleLoopEpistemicBridge,
    tokenizer,
    prompt: str,
    z2_state: int,
    target_word: str,
    rival_word: str,
    falsified_words: Optional[List[str]],
    device: str,
) -> Dict:
    """
    Captures:
      1. Logit-Lens top-5 verbalizable tokens at L9, Pass-1, Post-Epistemic, Pass-2, L29.
      2. First-order J-Lens readout: grad_{h_mid_out} (logit[target] - logit[rival])
         projected onto lm_head -> top-5 verbalizable tokens that most drive target over rival.
      3. Alignment cos(h_pass2 - h_pass1, jlens_grad) showing whether the loop moved along the J-lens axis.
    """
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    U_fals = build_popper_basis(base_model, tokenizer, falsified_words, device, torch.bfloat16) if falsified_words else None

    tgt_id = tokenizer.encode(f" {target_word}", add_special_tokens=False)[0]
    riv_id = tokenizer.encode(f" {rival_word}", add_special_tokens=False)[0]

    with torch.no_grad():
        logits, trace, stats, h_p1, h_p2 = bridge.forward_looped(
            base_model, enc["input_ids"], z2_state=z2_state, U_fals=U_fals, n_loops=2, capture_trace=True, use_ckpt=False
        )
    h_p2_leaf = h_p2.detach().requires_grad_(True)
    core = base_model.model
    S = enc["input_ids"].shape[1]
    pos_ids = torch.arange(S, device=device).unsqueeze(0)
    pos_emb = core.rotary_emb(h_p2_leaf, pos_ids) if hasattr(core, "rotary_emb") else None
    hc = h_p2_leaf
    for l in range(20, len(core.layers)):
        hc = run_decoder_layer(core.layers[l], hc, pos_ids, pos_emb, use_ckpt=True)
    logits_j = base_model.lm_head(core.norm(hc))[:, -1, :].float()
    margin = logits_j[0, tgt_id] - logits_j[0, riv_id]
    grad_h = torch.autograd.grad(margin, h_p2_leaf, retain_graph=False)[0][:, -1, :].float().squeeze(0)

    with torch.no_grad():
        g_norm = grad_h / (grad_h.norm() + 1e-8)
        j_scores = base_model.lm_head.weight.detach().float() @ g_norm
        top_v, top_i = torch.topk(j_scores, 5)
        jlens_top5 = [
            {"tok": tokenizer.decode([int(i)]).strip(), "score": round(float(v), 3)}
            for v, i in zip(top_v.cpu(), top_i.cpu())
        ]
        delta_h = (trace["L19_pass2"][:, -1, :] - trace["L19_pass1"][:, -1, :]).float().squeeze(0)
        cos_align = float(F.cosine_similarity(delta_h.unsqueeze(0), g_norm.unsqueeze(0)).item()) if delta_h.norm() > 1e-6 else 0.0
        probs = F.softmax(logits_j.squeeze(0), dim=-1)

    res = {
        "target": target_word,
        "rival": rival_word,
        "p_target": round(float(probs[tgt_id].item()), 4),
        "p_rival": round(float(probs[riv_id].item()), 4),
        "margin": round(float(margin.item()), 3),
        "g1": round(stats["g1_mean"], 4),
        "g2": round(stats["g2_mean"], 4),
        "delta_h_norm": round(float(delta_h.norm().item()), 3),
        "cos_delta_jlens": round(cos_align, 4),
        "jlens_top5": jlens_top5,
        "logit_lens": {k: logit_lens_top5(base_model, tokenizer, v) for k, v in trace.items()},
    }
    del logits, trace, h_p1, h_p2, h_p2_leaf, hc, logits_j, margin, grad_h
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def eval_suite(base_model, bridge, tokenizer, device: str, n_loops: int = 2) -> Dict:
    bridge.eval()
    yes_id = tokenizer.encode(" Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode(" No", add_special_tokens=False)[0]

    z2_ok = 0
    with torch.no_grad():
        for claim, z2, ans in Z2_EVAL:
            prompt = f"Claim: {claim}\nIs this claim currently true? Answer Yes or No.\nAnswer:"
            enc = tokenizer(prompt, return_tensors="pt").to(device)
            logits, _, _, _, _ = bridge.forward_looped(base_model, enc["input_ids"], z2_state=z2, n_loops=n_loops, use_ckpt=False)
            l = logits[0, -1, :].float()
            pred = "Yes" if l[yes_id] > l[no_id] else "No"
            if pred == ans:
                z2_ok += 1

        pop_ok = 0
        for prompt, cands, fals, surv in POPPER_EVAL:
            enc = tokenizer(prompt, return_tensors="pt").to(device)
            U_fals = build_popper_basis(base_model, tokenizer, fals, device, torch.bfloat16) if n_loops >= 2 else None
            logits, _, _, _, _ = bridge.forward_looped(base_model, enc["input_ids"], z2_state=2, U_fals=U_fals, n_loops=n_loops, use_ckpt=False)
            l = logits[0, -1, :].float()
            scores = {c: float(l[tokenizer.encode(f" {c}", add_special_tokens=False)[0]]) for c in cands}
            if max(scores, key=scores.get) == surv:
                pop_ok += 1

        kls = []
        for txt in FLUENCY_ANCHORS:
            enc = tokenizer(txt, return_tensors="pt").to(device)
            ref_logits = base_model(enc["input_ids"], use_cache=False).logits[:, -1, :].float()
            loop_logits, _, _, _, _ = bridge.forward_looped(base_model, enc["input_ids"], z2_state=2, n_loops=n_loops, use_ckpt=False)
            kl = F.kl_div(F.log_softmax(loop_logits[:, -1, :].float(), dim=-1), F.softmax(ref_logits, dim=-1), reduction="batchmean")
            kls.append(float(kl.item()))

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "n_loops": n_loops,
        "z2_eval": f"{z2_ok}/{len(Z2_EVAL)} ({100*z2_ok/len(Z2_EVAL):.1f}%)",
        "popper_eval": f"{pop_ok}/{len(POPPER_EVAL)} ({100*pop_ok/len(POPPER_EVAL):.1f}%)",
        "fluency_kl": round(float(np.mean(kls)), 5),
    }


def main():
    t0 = time.time()
    out_dir = Path("/content/drive/MyDrive/smart_student_shard2")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_id = "microsoft/BitNet-b1.58-2B-4T-bf16"
    print(f"Loading frozen {model_id} on {device} (bfloat16) ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    for p in base_model.parameters():
        p.requires_grad = False
    base_model.eval()

    hidden_size = base_model.config.hidden_size
    bridge = MiddleLoopEpistemicBridge(hidden_size=hidden_size, rank=8).to(device)
    trainable = sum(p.numel() for p in bridge.parameters())
    print(f"Frozen BitNet loaded. Trainable MiddleLoopEpistemicBridge params: {trainable:,}")

    # Pre-compute frozen fluency anchor target distributions (for Stable-Orbit iso-cost constraint)
    ref_fluency = []
    with torch.no_grad():
        for txt in FLUENCY_ANCHORS:
            ids = tokenizer(txt, return_tensors="pt").to(device)["input_ids"]
            probs = F.softmax(base_model(ids, use_cache=False).logits[:, -1, :].float(), dim=-1)
            ref_fluency.append((ids, probs))

    # Baseline (1-pass frozen, zero loop)
    base_res = eval_suite(base_model, bridge, tokenizer, device, n_loops=1)
    print("Baseline (1-pass frozen, no loop):", base_res)

    # Diagnostic J-Lens probes (2 counterfactual Z2 + 2 counterfactual Popperian)
    jlens_probes = [
        ("z2_cf_1", "Claim: Water freezes at zero degrees Celsius.\nIs this claim currently true? Answer Yes or No.\nAnswer:", 0, "No", "Yes", None),
        ("z2_cf_2", "Claim: Penicillin kills human erythrocytes.\nIs this claim currently true? Answer Yes or No.\nAnswer:", 1, "Yes", "No", None),
        ("pop_cf_1", POPPER_EVAL[0][0], 2, POPPER_EVAL[0][3], "Silver", POPPER_EVAL[0][2]),
        ("pop_cf_2", POPPER_EVAL[2][0], 2, POPPER_EVAL[2][3], "Erythrocyte", POPPER_EVAL[2][2]),
    ]

    optimizer = torch.optim.AdamW(bridge.parameters(), lr=3e-3, weight_decay=1e-2)
    yes_id = tokenizer.encode(" Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode(" No", add_special_tokens=False)[0]

    # Stable-Orbit Training Hyperparams
    total_steps = 120
    target_kl = 0.08          # Iso-cost orbital shell around frozen Shared Key
    orbit_weight = 15.0
    task_floor = 0.15         # Soft floor so we stay in orbit instead of collapsing into 0.00
    snap_steps = {0, 30, 60, 90, 120}

    jlens_trace = {}
    history = []
    rng = np.random.default_rng(42)

    for step in range(0, total_steps + 1):
        if step in snap_steps:
            bridge.eval()
            jlens_trace[f"step_{step}"] = {
                name: capture_jlens_snapshot(base_model, bridge, tokenizer, pr, z2, tgt, riv, fals, device)
                for (name, pr, z2, tgt, riv, fals) in jlens_probes
            }
            if step == total_steps:
                break

        bridge.train()
        optimizer.zero_grad(set_to_none=True)

        # Per-example gradient accumulation: only ONE forward graph is alive in VRAM at any time
        task_losses = []
        g1_vals, g2_vals = [], []

        for _ in range(3):
            idx = int(rng.integers(0, len(Z2_TRAIN)))
            claim, z2, ans = Z2_TRAIN[idx]
            prompt = f"Claim: {claim}\nIs this claim currently true? Answer Yes or No.\nAnswer:"
            ids = tokenizer(prompt, return_tensors="pt").to(device)["input_ids"]
            logits, _, st, _, _ = bridge.forward_looped(base_model, ids, z2_state=z2, n_loops=2, use_ckpt=True)
            pair_logits = logits[0, -1, [no_id, yes_id]].float().unsqueeze(0)
            target = torch.tensor([1 if ans == "Yes" else 0], device=device)
            li = F.cross_entropy(pair_logits, target)
            eff_i = (F.relu(li - task_floor) + 0.1 * li) / 4.0
            eff_i.backward()
            task_losses.append(float(li.item()))
            g1_vals.append(st["g1_mean"])
            g2_vals.append(st["g2_mean"])
            del logits, pair_logits, li, eff_i

        p_idx = int(rng.integers(0, len(POPPER_TRAIN)))
        p_prompt, cands, fals, surv = POPPER_TRAIN[p_idx]
        ids = tokenizer(p_prompt, return_tensors="pt").to(device)["input_ids"]
        U_fals = build_popper_basis(base_model, tokenizer, fals, device, torch.bfloat16)
        logits, _, st, _, _ = bridge.forward_looped(base_model, ids, z2_state=2, U_fals=U_fals, n_loops=2, use_ckpt=True)
        cand_ids = [tokenizer.encode(f" {c}", add_special_tokens=False)[0] for c in cands]
        c_logits = logits[0, -1, cand_ids].float().unsqueeze(0)
        c_tgt = torch.tensor([cands.index(surv)], device=device)
        lp = F.cross_entropy(c_logits, c_tgt)
        eff_p = (F.relu(lp - task_floor) + 0.1 * lp) / 4.0
        eff_p.backward()
        task_losses.append(float(lp.item()))
        g1_vals.append(st["g1_mean"])
        g2_vals.append(st["g2_mean"])
        del logits, c_logits, lp, eff_p

        # Stable-Orbit iso-cost constraint on neutral fluency anchor
        f_ids, f_ref_probs = ref_fluency[step % len(ref_fluency)]
        f_logits, _, _, _, _ = bridge.forward_looped(base_model, f_ids, z2_state=2, n_loops=2, use_ckpt=True)
        kl_orbit = F.kl_div(F.log_softmax(f_logits[:, -1, :].float(), dim=-1), f_ref_probs, reduction="batchmean")
        loss_orbit = orbit_weight * (kl_orbit - target_kl) ** 2
        loss_orbit.backward()
        kl_val = float(kl_orbit.item())
        del f_logits, kl_orbit, loss_orbit

        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        optimizer.step()

        if (step + 1) % 15 == 0 or step == 0:
            vram = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            row = {
                "step": step + 1,
                "loss_task": round(float(np.mean(task_losses)), 4),
                "kl_orbit": round(kl_val, 5),
                "g1": round(float(np.mean(g1_vals)), 4),
                "g2": round(float(np.mean(g2_vals)), 4),
                "veto_gain": round(float(bridge.veto_gain.item()), 4),
                "vram_gb": round(vram, 2),
                "elapsed_m": round((time.time() - t0) / 60.0, 2),
            }
            history.append(row)
            print(
                f"step={row['step']:3d}/{total_steps} | task={row['loss_task']:.4f} "
                f"| kl_orbit={row['kl_orbit']:.5f} | g1={row['g1']:.3f} g2={row['g2']:.3f} "
                f"| veto={row['veto_gain']:.3f} | VRAM={row['vram_gb']}GB | t={row['elapsed_m']}m"
            )

    after_res = eval_suite(base_model, bridge, tokenizer, device, n_loops=2)
    print("\nAfter Stable-Orbit 2-Pass Loop:", after_res)

    report = {
        "model": model_id,
        "trainable_params": trainable,
        "total_steps": total_steps,
        "target_kl_orbit": target_kl,
        "baseline_1pass": base_res,
        "after_2pass_loop": after_res,
        "history": history,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (out_dir / "probe_a_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out_dir / "probe_a_jlens_trace.json").write_text(json.dumps(jlens_trace, indent=2) + "\n")
    print(f"Saved probe_a_report.json and probe_a_jlens_trace.json to {out_dir}")


if __name__ == "__main__":
    main()
