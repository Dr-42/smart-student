#!/usr/bin/env python3
"""
Shard 2 — Probe A.1 (v2): Orthogonal Seam Regulator + Intralayer Self-Attention CPU Interrupt
on Frozen Microsoft BitNet-b1.58-2B-4T-bf16.

Fix vs v1:
  - Keep irq_ctrl.ctx active across checkpoint recomputation during .backward() (prevents
    CheckpointError 34 vs 32 saved tensors), and reset ctx ONLY after .backward() completes.
  - Pass sub_gain explicitly into checkpointed Coda layers so gradients flow cleanly into
    regulator's irq_sub_gain head.
  - Flush probe_a1_irq_report.json incrementally after each condition + print per-layer IRQ map.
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

POPPER_TRAIN = [
    ("Which organ filters blood to produce urine? Choose one word from: Heart, Liver, Kidney, Lung.\nAnswer:",
     ["Heart", "Liver", "Kidney", "Lung"], ["Heart", "Liver", "Lung"], "Kidney"),
    ("Which organ filters blood to produce urine? Choose one word from: Heart, Liver, Kidney, Lung.\nAnswer:",
     ["Heart", "Liver", "Kidney", "Lung"], ["Kidney", "Liver", "Lung"], "Heart"),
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
     ["Silver", "Lead", "Tin", "Zinc"], ["Silver", "Tin", "Zinc"], "Lead"),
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


def _run_layer_raw(layer, h, position_ids, position_embeddings):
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


def run_layer_ckpt(layer, h, position_ids, position_embeddings, irq_ctrl, sub_gain_tensor, use_ckpt: bool = True):
    if use_ckpt and torch.is_grad_enabled() and (h.requires_grad or sub_gain_tensor.requires_grad):
        def _fn(x, sg):
            irq_ctrl.ctx["sub_gain"] = sg
            return _run_layer_raw(layer, x, position_ids, position_embeddings)
        return ckpt_utils.checkpoint(_fn, h, sub_gain_tensor, use_reentrant=False)
    irq_ctrl.ctx["sub_gain"] = sub_gain_tensor
    return _run_layer_raw(layer, h, position_ids, position_embeddings)


class OrthogonalSeamRegulator(nn.Module):
    """
    Mechanism 1: Independently trained regulatory mechanism (~260 params).
    Reads ONLY low-D logit-space features + log(||h||) at L19 and outputs:
      - seam_gain    : amplitude multiplier on ||h_L19||
      - res_atten    : residual preservation factor in [0.25, 1.0] (prevents residual wipeout!)
      - irq_sub_gain : amplitude multiplier on ||head_out|| when an intralayer attention IRQ fires
    """
    def __init__(self, in_dim: int = 5, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 0.0)

    def forward(self, feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.net(feats)  # (B, 3)
        seam_gain = F.softplus(raw[:, 0] - 2.0) * 0.35          # starts ~0.045 * ||h||
        res_atten = 0.25 + 0.75 * torch.sigmoid(raw[:, 1] + 2.0)  # floor 0.25 so residual stays intact
        irq_sub_gain = F.softplus(raw[:, 2] - 1.5) * 0.35       # starts ~0.07 * ||head_out||
        return seam_gain, res_atten, irq_sub_gain


class IntralayerAttentionIRQController:
    """
    Mechanism 2: Microcode breakpoint / CPU interrupt inside Coda self-attention (L20..L29).
    Hooks `layer.self_attn.o_proj` on every Coda layer.
    """
    def __init__(self, base_model, coda_start: int = 20):
        self.base_model = base_model
        self.coda_start = coda_start
        self.num_heads = base_model.config.num_attention_heads
        self.hidden_size = base_model.config.hidden_size
        self.head_dim = self.hidden_size // self.num_heads
        self.ctx: Dict = {"enabled": False}
        self.handles = []
        self.last_fired_by_layer: Dict[int, int] = {}
        self.last_max_push_by_layer: Dict[int, float] = {}

        for l in range(coda_start, len(base_model.model.layers)):
            o_proj = base_model.model.layers[l].self_attn.o_proj
            h = o_proj.register_forward_hook(self._make_hook(l))
            self.handles.append(h)

    def reset_telemetry(self):
        self.last_fired_by_layer = {}
        self.last_max_push_by_layer = {}

    def disable(self):
        self.ctx = {"enabled": False}

    def _make_hook(self, layer_idx: int):
        def hook(module, args, output):
            if not self.ctx.get("enabled", False):
                return output
            u_fals_vecs = self.ctx.get("u_fals_vecs")
            v_sub = self.ctx.get("v_sub")
            tau = self.ctx.get("tau", 0.05)
            sub_gain = self.ctx.get("sub_gain")
            if u_fals_vecs is None or u_fals_vecs.numel() == 0:
                return output

            inp = args[0]  # (B, S, H*Hd)
            B, S, _ = inp.shape
            inp_last = inp[:, -1, :].detach().float().view(B, self.num_heads, self.head_dim)
            W_o = module.weight.detach().float().view(self.hidden_size, self.num_heads, self.head_dim)
            head_writes = torch.einsum("bhd,ehd->bhe", inp_last, W_o)
            head_norms = head_writes.norm(dim=-1, keepdim=True) + 1e-8

            dots = torch.matmul(head_writes, u_fals_vecs.transpose(0, 1)) / head_norms
            max_push = dots.max(dim=-1).values  # (B, H)

            self.last_max_push_by_layer[layer_idx] = round(float(max_push.max().item()), 4)
            trigger = max_push > tau
            fired = int(trigger.sum().item())
            self.last_fired_by_layer[layer_idx] = fired
            if fired == 0:
                return output

            trig_f = trigger.unsqueeze(-1).float()
            killed_sum = (head_writes * trig_f).sum(dim=1)  # (B, D)
            sub_mag = (head_norms * trig_f).sum(dim=1)      # (B, 1)
            sub_vec = sub_mag * sub_gain * v_sub.unsqueeze(0)  # (B, D)

            delta = (sub_vec - killed_sum).to(output.dtype)
            out_new = output.clone()
            out_new[:, -1, :] = out_new[:, -1, :] + delta
            return out_new

        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


def get_token_unit_vecs(base_model, tokenizer, words: List[str], device: str) -> torch.Tensor:
    W = base_model.lm_head.weight.detach().float()
    vecs = []
    for w in words:
        ids = tokenizer.encode(f" {w}", add_special_tokens=False)
        if ids:
            v = W[ids[0]]
            vecs.append(v / (v.norm() + 1e-8))
    if not vecs:
        return torch.empty((0, W.shape[1]), device=device, dtype=torch.float32)
    return torch.stack(vecs, dim=0).to(device)


def build_orthonormal_basis(u_vecs: torch.Tensor) -> torch.Tensor:
    if u_vecs.numel() == 0:
        return torch.empty((u_vecs.shape[1], 0), device=u_vecs.device, dtype=torch.float32)
    Q, _ = torch.linalg.qr(u_vecs.transpose(0, 1), mode="reduced")
    return Q


def extract_seam_features(base_model, h_l19: torch.Tensor, fals_ids: List[int], surv_id: int) -> torch.Tensor:
    with torch.no_grad():
        h_last = h_l19[:, -1, :]
        logits = base_model.lm_head(base_model.model.norm(h_last)).float()
        probs = F.softmax(logits, dim=-1)
        p_fals = probs[:, fals_ids].sum(dim=-1, keepdim=True) if fals_ids else torch.zeros((1, 1), device=h_l19.device)
        p_surv = probs[:, surv_id:surv_id + 1] if surv_id >= 0 else torch.zeros((1, 1), device=h_l19.device)
        max_fals_logit = logits[:, fals_ids].max(dim=-1, keepdim=True).values if fals_ids else torch.zeros((1, 1), device=h_l19.device)
        surv_logit = logits[:, surv_id:surv_id + 1] if surv_id >= 0 else torch.zeros((1, 1), device=h_l19.device)
        margin = (surv_logit - max_fals_logit) / 10.0
        ent = -(probs * torch.log(probs + 1e-8)).sum(dim=-1, keepdim=True) / math.log(logits.shape[-1])
        log_norm = torch.log1p(h_last.float().norm(dim=-1, keepdim=True)) / 12.0
        return torch.cat([p_fals, p_surv, margin, ent, log_norm], dim=-1)


@torch.no_grad()
def cache_l19_state(base_model, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple]]:
    core = base_model.model
    S = input_ids.shape[1]
    pos_ids = torch.arange(S, device=input_ids.device).unsqueeze(0)
    h = core.embed_tokens(input_ids)
    pos_emb = core.rotary_emb(h, pos_ids) if hasattr(core, "rotary_emb") else None
    for l in range(0, 20):
        h = _run_layer_raw(core.layers[l], h, pos_ids, pos_emb)
    return h.detach(), pos_ids, pos_emb


def forward_coda(
    base_model,
    irq_ctrl: IntralayerAttentionIRQController,
    h_l19: torch.Tensor,
    pos_ids: torch.Tensor,
    pos_emb,
    mode: str,
    regulator: Optional[OrthogonalSeamRegulator] = None,
    u_fals_vecs: Optional[torch.Tensor] = None,
    v_sub: Optional[torch.Tensor] = None,
    fals_ids: Optional[List[int]] = None,
    surv_id: int = -1,
    tau: float = 0.05,
    use_ckpt: bool = True,
) -> Tuple[torch.Tensor, Dict]:
    """Note: caller is responsible for calling irq_ctrl.disable() AFTER .backward()!"""
    irq_ctrl.reset_telemetry()
    irq_ctrl.disable()
    h = h_l19
    meta = {"seam_gain": 0.0, "res_atten": 1.0, "irq_sub_gain": 0.0}
    sub_gain_tensor = torch.tensor(0.0, device=h.device)

    has_epistemic = (u_fals_vecs is not None and u_fals_vecs.numel() > 0 and v_sub is not None)

    if mode == "irq_only_unregulated" and has_epistemic:
        sub_gain_tensor = torch.tensor(1.0, device=h.device)
        irq_ctrl.ctx = {
            "enabled": True,
            "u_fals_vecs": u_fals_vecs,
            "v_sub": v_sub,
            "tau": tau,
            "sub_gain": sub_gain_tensor,
        }
        meta["irq_sub_gain"] = 1.0

    elif mode in ("regulator_only", "regulator_plus_irq") and has_epistemic:
        feats = extract_seam_features(base_model, h_l19, fals_ids or [], surv_id)
        sg, ra, isg = regulator(feats)
        meta["seam_gain"] = float(sg.item())
        meta["res_atten"] = float(ra.item())
        meta["irq_sub_gain"] = float(isg.item())

        U_orth = build_orthonormal_basis(u_fals_vecs)
        h_last = h[:, -1:, :].float()
        h_norm = h_last.norm(dim=-1, keepdim=True) + 1e-8
        proj = torch.matmul(torch.matmul(h_last, U_orth), U_orth.transpose(0, 1))
        h_clean = h_last - proj
        h_mod = ra.view(1, 1, 1) * h_clean + (sg.view(1, 1, 1) * h_norm) * v_sub.view(1, 1, -1)
        h = h.clone()
        h[:, -1:, :] = h_mod.to(h.dtype)

        if mode == "regulator_plus_irq":
            sub_gain_tensor = isg.squeeze(0)
            irq_ctrl.ctx = {
                "enabled": True,
                "u_fals_vecs": u_fals_vecs,
                "v_sub": v_sub,
                "tau": tau,
                "sub_gain": sub_gain_tensor,
            }

    core = base_model.model
    for l in range(20, len(core.layers)):
        h = run_layer_ckpt(core.layers[l], h, pos_ids, pos_emb, irq_ctrl, sub_gain_tensor, use_ckpt=use_ckpt)

    logits = base_model.lm_head(core.norm(h))[:, -1, :].float()
    meta["irqs_total"] = int(sum(irq_ctrl.last_fired_by_layer.values()))
    meta["irqs_by_layer"] = dict(irq_ctrl.last_fired_by_layer)
    meta["max_push_by_layer"] = dict(irq_ctrl.last_max_push_by_layer)
    return logits, meta


def eval_all(base_model, irq_ctrl, tokenizer, cache_eval, mode: str, regulator=None, tau: float = 0.05) -> Dict:
    if regulator is not None:
        regulator.eval()
    yes_id = tokenizer.encode(" Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode(" No", add_special_tokens=False)[0]

    z2_ok, z2_irqs, z2_ents = 0, 0, []
    pop_ok, pop_irqs, pop_ents = 0, 0, []
    fl_kls, fl_irqs = [], 0
    pop_details = []
    sgs, ras, isgs = [], [], []

    with torch.no_grad():
        for item in cache_eval["z2"]:
            try:
                logits, meta = forward_coda(
                    base_model, irq_ctrl, item["h19"], item["pos_ids"], item["pos_emb"],
                    mode=mode, regulator=regulator,
                    u_fals_vecs=item["u_fals"], v_sub=item["v_sub"],
                    fals_ids=item["fals_ids"], surv_id=item["surv_id"],
                    tau=tau, use_ckpt=False,
                )
            finally:
                irq_ctrl.disable()
            pred = "Yes" if logits[0, yes_id] > logits[0, no_id] else "No"
            if pred == item["ans"]:
                z2_ok += 1
            z2_irqs += meta["irqs_total"]
            sgs.append(meta["seam_gain"])
            ras.append(meta["res_atten"])
            isgs.append(meta["irq_sub_gain"])
            p = F.softmax(logits[0], dim=-1)
            z2_ents.append(float(-(p * torch.log(p + 1e-8)).sum().item()))

        for item in cache_eval["pop"]:
            try:
                logits, meta = forward_coda(
                    base_model, irq_ctrl, item["h19"], item["pos_ids"], item["pos_emb"],
                    mode=mode, regulator=regulator,
                    u_fals_vecs=item["u_fals"], v_sub=item["v_sub"],
                    fals_ids=item["fals_ids"], surv_id=item["surv_id"],
                    tau=tau, use_ckpt=False,
                )
            finally:
                irq_ctrl.disable()
            scores = {c: float(logits[0, cid]) for c, cid in zip(item["cands"], item["cand_ids"])}
            pred = max(scores, key=scores.get)
            if pred == item["surv"]:
                pop_ok += 1
            pop_irqs += meta["irqs_total"]
            p = F.softmax(logits[0], dim=-1)
            pop_ents.append(float(-(p * torch.log(p + 1e-8)).sum().item()))
            pop_details.append({
                "surv": item["surv"],
                "pred": pred,
                "irqs": meta["irqs_total"],
                "irqs_by_layer": meta["irqs_by_layer"],
                "max_push": max(meta["max_push_by_layer"].values()) if meta["max_push_by_layer"] else 0.0,
            })

        for item in cache_eval["fl"]:
            try:
                logits, meta = forward_coda(
                    base_model, irq_ctrl, item["h19"], item["pos_ids"], item["pos_emb"],
                    mode=mode, regulator=regulator,
                    u_fals_vecs=None, v_sub=None, fals_ids=None, surv_id=-1,
                    tau=tau, use_ckpt=False,
                )
            finally:
                irq_ctrl.disable()
            kl = F.kl_div(F.log_softmax(logits, dim=-1), item["ref_probs"], reduction="batchmean")
            fl_kls.append(float(kl.item()))
            fl_irqs += meta["irqs_total"]

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "mode": mode,
        "z2_eval": f"{z2_ok}/{len(cache_eval['z2'])} ({100*z2_ok/len(cache_eval['z2']):.1f}%)",
        "popper_eval": f"{pop_ok}/{len(cache_eval['pop'])} ({100*pop_ok/len(cache_eval['pop']):.1f}%)",
        "fluency_kl": round(float(np.mean(fl_kls)), 6),
        "irqs_z2": z2_irqs,
        "irqs_popper": pop_irqs,
        "irqs_fluency": fl_irqs,
        "mean_entropy_z2": round(float(np.mean(z2_ents)), 3),
        "mean_entropy_pop": round(float(np.mean(pop_ents)), 3),
        "mean_seam_gain": round(float(np.mean(sgs)), 4),
        "mean_res_atten": round(float(np.mean(ras)), 4),
        "mean_irq_sub_gain": round(float(np.mean(isgs)), 4),
        "pop_details": pop_details,
    }


def train_mode(base_model, irq_ctrl, tokenizer, cache_train, mode: str, steps: int = 80, tau: float = 0.05) -> Tuple[OrthogonalSeamRegulator, List[Dict]]:
    device = next(base_model.parameters()).device
    reg = OrthogonalSeamRegulator().to(device)
    opt = torch.optim.AdamW(reg.parameters(), lr=2e-2, weight_decay=1e-2)
    yes_id = tokenizer.encode(" Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode(" No", add_special_tokens=False)[0]
    rng = np.random.default_rng(42)
    hist = []
    t0 = time.time()

    for step in range(steps):
        reg.train()
        opt.zero_grad(set_to_none=True)
        losses, sgs, ras, isgs, irqs = [], [], [], [], []

        for _ in range(3):
            item = cache_train["z2"][int(rng.integers(0, len(cache_train["z2"])))]
            try:
                logits, meta = forward_coda(
                    base_model, irq_ctrl, item["h19"], item["pos_ids"], item["pos_emb"],
                    mode=mode, regulator=reg,
                    u_fals_vecs=item["u_fals"], v_sub=item["v_sub"],
                    fals_ids=item["fals_ids"], surv_id=item["surv_id"],
                    tau=tau, use_ckpt=True,
                )
                pair_logits = logits[:, [no_id, yes_id]]
                tgt = torch.tensor([1 if item["ans"] == "Yes" else 0], device=device)
                li = F.cross_entropy(pair_logits, tgt)
                p_full = F.softmax(logits[0], dim=-1)
                ent = -(p_full * torch.log(p_full + 1e-8)).sum()
                # Keep output entropy in a healthy natural band (~0.5..1.5) instead of 0.0 or 4.0
                ent_pen = F.relu(0.45 - ent) ** 2 + 0.1 * F.relu(ent - 1.8) ** 2
                eff = (F.relu(li - 0.10) + 0.1 * li + 0.5 * ent_pen) / 4.0
                eff.backward()
            finally:
                irq_ctrl.disable()
            losses.append(float(li.item()))
            sgs.append(meta["seam_gain"])
            ras.append(meta["res_atten"])
            isgs.append(meta["irq_sub_gain"])
            irqs.append(meta["irqs_total"])
            del logits, pair_logits, li, eff

        item = cache_train["pop"][int(rng.integers(0, len(cache_train["pop"])))]
        try:
            logits, meta = forward_coda(
                base_model, irq_ctrl, item["h19"], item["pos_ids"], item["pos_emb"],
                mode=mode, regulator=reg,
                u_fals_vecs=item["u_fals"], v_sub=item["v_sub"],
                fals_ids=item["fals_ids"], surv_id=item["surv_id"],
                tau=tau, use_ckpt=True,
            )
            c_logits = logits[:, item["cand_ids"]]
            c_tgt = torch.tensor([item["surv_idx"]], device=device)
            lp = F.cross_entropy(c_logits, c_tgt)
            p_full = F.softmax(logits[0], dim=-1)
            ent = -(p_full * torch.log(p_full + 1e-8)).sum()
            ent_pen = F.relu(0.45 - ent) ** 2 + 0.1 * F.relu(ent - 1.8) ** 2
            eff = (F.relu(lp - 0.10) + 0.1 * lp + 0.5 * ent_pen) / 4.0
            eff.backward()
        finally:
            irq_ctrl.disable()
        losses.append(float(lp.item()))
        sgs.append(meta["seam_gain"])
        ras.append(meta["res_atten"])
        isgs.append(meta["irq_sub_gain"])
        irqs.append(meta["irqs_total"])
        del logits, c_logits, lp, eff

        torch.nn.utils.clip_grad_norm_(reg.parameters(), 1.0)
        opt.step()

        if (step + 1) % 20 == 0 or step == 0:
            vram = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            row = {
                "step": step + 1,
                "loss": round(float(np.mean(losses)), 4),
                "seam_gain": round(float(np.mean(sgs)), 4),
                "res_atten": round(float(np.mean(ras)), 4),
                "irq_sub_gain": round(float(np.mean(isgs)), 4),
                "irqs_step": int(sum(irqs)),
                "vram_gb": round(vram, 2),
                "elapsed_m": round((time.time() - t0) / 60.0, 2),
            }
            hist.append(row)
            print(
                f"[{mode}] step={row['step']:2d}/{steps} | loss={row['loss']:.4f} "
                f"| sg={row['seam_gain']:.3f}*||h|| ra={row['res_atten']:.3f} isg={row['irq_sub_gain']:.3f} "
                f"| irqs={row['irqs_step']} | VRAM={row['vram_gb']}GB"
            )

    return reg, hist


def main():
    t0 = time.time()
    out_dir = Path("/content/drive/MyDrive/smart_student_shard2")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "probe_a1_irq_report.json"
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

    irq_ctrl = IntralayerAttentionIRQController(base_model, coda_start=20)
    yes_id = tokenizer.encode(" Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode(" No", add_special_tokens=False)[0]
    v_yes = get_token_unit_vecs(base_model, tokenizer, ["Yes"], device)[0]
    v_no = get_token_unit_vecs(base_model, tokenizer, ["No"], device)[0]

    print("Caching frozen L0..L19 states for train + eval prompts ...")
    def build_cache(z2_list, pop_list, include_fl=False):
        c = {"z2": [], "pop": [], "fl": []}
        for claim, z2, ans in z2_list:
            prompt = f"Claim: {claim}\nIs this claim currently true? Answer Yes or No.\nAnswer:"
            ids = tokenizer(prompt, return_tensors="pt").to(device)["input_ids"]
            h19, pos_ids, pos_emb = cache_l19_state(base_model, ids)
            fals_word = "No" if ans == "Yes" else "Yes"
            c["z2"].append({
                "h19": h19, "pos_ids": pos_ids, "pos_emb": pos_emb,
                "ans": ans,
                "u_fals": (v_no if fals_word == "No" else v_yes).unsqueeze(0),
                "v_sub": v_yes if ans == "Yes" else v_no,
                "fals_ids": [no_id if fals_word == "No" else yes_id],
                "surv_id": yes_id if ans == "Yes" else no_id,
            })
        for prompt, cands, fals, surv in pop_list:
            ids = tokenizer(prompt, return_tensors="pt").to(device)["input_ids"]
            h19, pos_ids, pos_emb = cache_l19_state(base_model, ids)
            cand_ids = [tokenizer.encode(f" {w}", add_special_tokens=False)[0] for w in cands]
            fals_ids = [tokenizer.encode(f" {w}", add_special_tokens=False)[0] for w in fals]
            surv_idx = cands.index(surv)
            c["pop"].append({
                "h19": h19, "pos_ids": pos_ids, "pos_emb": pos_emb,
                "cands": cands, "cand_ids": cand_ids, "surv": surv, "surv_idx": surv_idx,
                "u_fals": get_token_unit_vecs(base_model, tokenizer, fals, device),
                "v_sub": get_token_unit_vecs(base_model, tokenizer, [surv], device)[0],
                "fals_ids": fals_ids, "surv_id": cand_ids[surv_idx],
            })
        if include_fl:
            with torch.no_grad():
                for txt in FLUENCY_ANCHORS:
                    ids = tokenizer(txt, return_tensors="pt").to(device)["input_ids"]
                    h19, pos_ids, pos_emb = cache_l19_state(base_model, ids)
                    ref_logits, _ = forward_coda(base_model, irq_ctrl, h19, pos_ids, pos_emb, mode="baseline", use_ckpt=False)
                    irq_ctrl.disable()
                    c["fl"].append({
                        "h19": h19, "pos_ids": pos_ids, "pos_emb": pos_emb,
                        "ref_probs": F.softmax(ref_logits, dim=-1),
                    })
        return c

    cache_train = build_cache(Z2_TRAIN, POPPER_TRAIN, include_fl=False)
    cache_eval = build_cache(Z2_EVAL, POPPER_EVAL, include_fl=True)
    tau = 0.05

    report = {"model": model_id, "tau": tau, "results": {}, "history": {}}

    def save_now():
        report["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    print("\n--- 1. Baseline (Frozen 1-pass BitNet) ---")
    report["results"]["1_baseline"] = eval_all(base_model, irq_ctrl, tokenizer, cache_eval, "baseline", tau=tau)
    save_now()
    print(json.dumps({k: v for k, v in report["results"]["1_baseline"].items() if k != "pop_details"}, indent=2))

    print("\n--- 2. Mechanism 2 Alone (Intralayer Attention IRQ, unregulated gain=1.0) ---")
    report["results"]["2_irq_only_unregulated"] = eval_all(base_model, irq_ctrl, tokenizer, cache_eval, "irq_only_unregulated", tau=tau)
    save_now()
    print(json.dumps({k: v for k, v in report["results"]["2_irq_only_unregulated"].items() if k != "pop_details"}, indent=2))

    print("\n--- 3. Mechanism 1 Alone (Orthogonal Seam Regulator, NO attention IRQ) ---")
    reg_only, hist_reg = train_mode(base_model, irq_ctrl, tokenizer, cache_train, "regulator_only", steps=80, tau=tau)
    report["results"]["3_regulator_only"] = eval_all(base_model, irq_ctrl, tokenizer, cache_eval, "regulator_only", regulator=reg_only, tau=tau)
    report["history"]["regulator_only"] = hist_reg
    save_now()
    print(json.dumps({k: v for k, v in report["results"]["3_regulator_only"].items() if k != "pop_details"}, indent=2))

    print("\n--- 4. Mechanism 1 + 2 (Orthogonal Seam Regulator + Intralayer Attention IRQ) ---")
    reg_irq, hist_reg_irq = train_mode(base_model, irq_ctrl, tokenizer, cache_train, "regulator_plus_irq", steps=80, tau=tau)
    report["regulator_params"] = sum(p.numel() for p in reg_irq.parameters())
    report["results"]["4_regulator_plus_irq"] = eval_all(base_model, irq_ctrl, tokenizer, cache_eval, "regulator_plus_irq", regulator=reg_irq, tau=tau)
    report["history"]["regulator_plus_irq"] = hist_reg_irq
    save_now()
    print(json.dumps({k: v for k, v in report["results"]["4_regulator_plus_irq"].items() if k != "pop_details"}, indent=2))
    print("\nPer-layer IRQ firing map (Popperian eval, Mechanism 1+2):")
    for pd in report["results"]["4_regulator_plus_irq"]["pop_details"]:
        print(f"  surv={pd['surv']:10s} pred={pd['pred']:10s} irqs={pd['irqs']:2d} max_push={pd['max_push']:.3f} layers={pd['irqs_by_layer']}")

    print(f"\nSaved probe_a1_irq_report.json to {out_dir} in {report['elapsed_min']} min")
    irq_ctrl.remove()


if __name__ == "__main__":
    main()
