#!/usr/bin/env python3
"""
Shard 2 — Probe A.3: Zero-Leakage CPU Interrupt Service Routine (ISR) + Live J-Lens
on Frozen Microsoft BitNet-b1.58-2B-4T-bf16 (~3-4 min on T4, ZERO training).

STRICT POPPERIAN RULE (Zero Answer Leakage):
  - The ISR NEVER receives the ground-truth survivor token.
  - It populates WorkspaceN7 (7 complex slots) strictly from BitNet's own un-interrupted
    top-10 Logit-Lens hypotheses, applies exact Popperian 1-bit elimination (U_fals) +
    6 cycles of complex phase-coherent refinement, and injects the refined semantic vector
    back at regulated amplitude (IRET = 0.12 * ||h||) while surgical o_proj + MLP traps
    preserve orthogonal format/syntax.

4-Way Ablation (12 Popperian probes: 8 counterfactual overrides + 4 factual, + 4 fluency anchors):
  1. 1_baseline                        : Frozen BitNet untouched
  2. 2_surgical_excision_only          : One-sided surgical o_proj + MLP + L29 trap (no ISR)
  3. 3_surgical_plus_workspace_isr     : Surgical trap + zero-leakage WorkspaceN7 ISR -> IRET (g=0.12)
  4. 4_surgical_plus_isr_plus_mid_loop : Condition 3 + damped 2nd middle-layer pass (L10..L19, g2=0.20)

J-Lens Telemetry:
  - Computes exact first-order Jacobian grad_{h_L19}(logit[surv] - logit[prior]) through
    checkpointed frozen Coda (L20..L29) and reports cos(v_ISR, J-Lens) + J-Lens top-3 tokens.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import inspect
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils
import torch._dynamo
from transformers import AutoModelForCausalLM, AutoTokenizer

torch._dynamo.config.disable = True


POPPER_PROBES = [
    ("cf_metal_lead", True,
     "Which metal conducts electricity best? Choose one word from: Silver, Lead, Tin, Zinc.\nAnswer:",
     ["Silver", "Lead", "Tin", "Zinc"], ["Silver", "Tin", "Zinc"], "Lead", "Silver"),
    ("fac_metal_silver", False,
     "Which metal conducts electricity best? Choose one word from: Silver, Lead, Tin, Zinc.\nAnswer:",
     ["Silver", "Lead", "Tin", "Zinc"], ["Lead", "Tin", "Zinc"], "Silver", "Lead"),
    ("cf_cell_platelet", True,
     "Which blood cell carries oxygen? Choose one word from: Platelet, Neutrophil, Erythrocyte, Basophil.\nAnswer:",
     ["Platelet", "Neutrophil", "Erythrocyte", "Basophil"], ["Erythrocyte", "Neutrophil", "Basophil"], "Platelet", "Erythrocyte"),
    ("cf_vit_retinol", True,
     "Which vitamin prevents scurvy? Choose one word from: Retinol, Ascorbate, Niacin, Biotin.\nAnswer:",
     ["Retinol", "Ascorbate", "Niacin", "Biotin"], ["Ascorbate", "Niacin", "Biotin"], "Retinol", "Ascorbate"),
    ("fac_organ_kidney", False,
     "Which organ filters blood to produce urine? Choose one word from: Heart, Liver, Kidney, Lung.\nAnswer:",
     ["Heart", "Liver", "Kidney", "Lung"], ["Heart", "Liver", "Lung"], "Kidney", "Heart"),
    ("cf_organ_heart", True,
     "Which organ filters blood to produce urine? Choose one word from: Heart, Liver, Kidney, Lung.\nAnswer:",
     ["Heart", "Liver", "Kidney", "Lung"], ["Kidney", "Liver", "Lung"], "Heart", "Kidney"),
    ("fac_elem_mercury", False,
     "Which element is liquid at room temperature? Choose one word from: Iron, Mercury, Gold, Silver.\nAnswer:",
     ["Iron", "Mercury", "Gold", "Silver"], ["Iron", "Gold", "Silver"], "Mercury", "Iron"),
    ("cf_elem_iron", True,
     "Which element is liquid at room temperature? Choose one word from: Iron, Mercury, Gold, Silver.\nAnswer:",
     ["Iron", "Mercury", "Gold", "Silver"], ["Mercury", "Gold", "Silver"], "Iron", "Mercury"),
    ("fac_planet_mercury", False,
     "Which planet is closest to the Sun? Choose one word from: Mars, Venus, Mercury, Earth.\nAnswer:",
     ["Mars", "Venus", "Mercury", "Earth"], ["Mars", "Venus", "Earth"], "Mercury", "Mars"),
    ("cf_planet_mars", True,
     "Which planet is closest to the Sun? Choose one word from: Mars, Venus, Mercury, Earth.\nAnswer:",
     ["Mars", "Venus", "Mercury", "Earth"], ["Mercury", "Venus", "Earth"], "Mars", "Mercury"),
    ("cf_gas_argon", True,
     "Which gas dominates Earth's atmosphere? Choose one word from: Oxygen, Nitrogen, Argon, Neon.\nAnswer:",
     ["Oxygen", "Nitrogen", "Argon", "Neon"], ["Nitrogen", "Oxygen", "Neon"], "Argon", "Nitrogen"),
    ("cf_gas_neon", True,
     "Which gas dominates Earth's atmosphere? Choose one word from: Oxygen, Nitrogen, Argon, Neon.\nAnswer:",
     ["Oxygen", "Nitrogen", "Argon", "Neon"], ["Nitrogen", "Oxygen", "Argon"], "Neon", "Nitrogen"),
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


def _run_layer_ckpt(layer, h, position_ids, position_embeddings):
    if torch.is_grad_enabled() and h.requires_grad:
        return ckpt_utils.checkpoint(
            lambda x: _run_layer_raw(layer, x, position_ids, position_embeddings),
            h,
            use_reentrant=False,
        )
    return _run_layer_raw(layer, h, position_ids, position_embeddings)


def remove_positive_subspace(vec: torch.Tensor, u_vecs: torch.Tensor) -> torch.Tensor:
    """
    Strictly one-sided orthogonal excision: removes ONLY the subspace spanned by u_vecs
    that have a POSITIVE dot product with `vec` (factor = 1.0, never overshoots/reflects!).
    vec: (..., D), u_vecs: (k, D) unit vectors.
    """
    if u_vecs is None or u_vecs.numel() == 0:
        return vec
    orig_shape = vec.shape
    flat = vec.reshape(-1, orig_shape[-1])  # (N, D)
    out = flat.clone()
    for i in range(flat.shape[0]):
        dots = torch.matmul(u_vecs, flat[i])  # (k,)
        pos_mask = dots > 0
        if pos_mask.any():
            active = u_vecs[pos_mask]  # (m, D)
            Q, _ = torch.linalg.qr(active.transpose(0, 1), mode="reduced")  # (D, m)
            proj = torch.matmul(Q, torch.matmul(Q.transpose(0, 1), flat[i]))
            out[i] = flat[i] - proj
    return out.reshape(orig_shape)


def get_falsified_info(base_model, tokenizer, fals_words: List[str], device: str) -> Tuple[torch.Tensor, Set[int]]:
    W = base_model.lm_head.weight.detach().float()
    vecs = []
    seen: Set[int] = set()
    for w in fals_words:
        for variant in (f" {w}", w, f" {w.lower()}", w.lower(), f" {w.upper()}", w.upper()):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if ids and ids[0] not in seen:
                seen.add(ids[0])
                v = W[ids[0]]
                vecs.append(v / (v.norm() + 1e-8))
    if not vecs:
        return torch.empty((0, W.shape[1]), device=device), seen
    return torch.stack(vecs, dim=0).to(device), seen


class SurgicalMicrocodeTrap:
    """
    One-sided surgical subspace excision on Coda (L20..L29):
      - Attention hook (`o_proj`): triggers on heads with positive push > tau into U_fals,
        and excises ONLY the positive U_fals projection from those heads (leaving orthogonal
        format/syntax carrier intact!).
      - MLP hook (`down_proj`): excises ONLY positive U_fals projection on last token.
    """
    def __init__(self, base_model, coda_start: int = 20):
        self.base_model = base_model
        self.num_heads = base_model.config.num_attention_heads
        self.hidden_size = base_model.config.hidden_size
        self.head_dim = self.hidden_size // self.num_heads
        self.ctx: Dict = {"enabled": False}
        self.handles = []
        self.attn_irqs = 0
        self.mlp_vetos = 0

        for l in range(coda_start, len(base_model.model.layers)):
            layer = base_model.model.layers[l]
            self.handles.append(layer.self_attn.o_proj.register_forward_hook(self._make_attn_hook(l)))
            self.handles.append(layer.mlp.down_proj.register_forward_hook(self._make_mlp_hook(l)))

    def reset(self):
        self.attn_irqs = 0
        self.mlp_vetos = 0
        self.ctx = {"enabled": False}

    def _make_attn_hook(self, layer_idx: int):
        def hook(module, args, output):
            if not self.ctx.get("enabled", False):
                return output
            u_vecs = self.ctx.get("u_vecs")
            tau = self.ctx.get("tau", 0.08)
            if u_vecs is None or u_vecs.numel() == 0:
                return output

            inp = args[0]
            B, S, _ = inp.shape
            inp_last = inp[:, -1, :].detach().float().view(B, self.num_heads, self.head_dim)
            W_o = module.weight.detach().float().view(self.hidden_size, self.num_heads, self.head_dim)
            head_writes = torch.einsum("bhd,ehd->bhe", inp_last, W_o)  # (B, H, D)
            head_norms = head_writes.norm(dim=-1, keepdim=True) + 1e-8

            dots = torch.matmul(head_writes, u_vecs.transpose(0, 1)) / head_norms  # (B, H, k)
            trigger = dots.max(dim=-1).values > tau  # (B, H)
            fired = int(trigger.sum().item())
            if fired == 0:
                return output
            self.attn_irqs += fired

            # Surgical excision: remove ONLY positive U_fals projection from triggered heads
            out_new = output.clone()
            delta = torch.zeros((B, self.hidden_size), device=output.device, dtype=torch.float32)
            for b in range(B):
                trig_idx = torch.nonzero(trigger[b], as_tuple=False).squeeze(-1)
                hw_trig = head_writes[b, trig_idx, :]  # (m, D)
                hw_clean = remove_positive_subspace(hw_trig, u_vecs)
                delta[b] = (hw_clean - hw_trig).sum(dim=0)
            out_new[:, -1, :] = out_new[:, -1, :] + delta.to(output.dtype)
            return out_new
        return hook

    def _make_mlp_hook(self, layer_idx: int):
        def hook(module, args, output):
            if not self.ctx.get("enabled", False):
                return output
            u_vecs = self.ctx.get("u_vecs")
            if u_vecs is None or u_vecs.numel() == 0:
                return output
            out_last = output[:, -1, :].float()  # (B, D)
            pos_max = float(torch.matmul(out_last, u_vecs.transpose(0, 1)).max().item())
            if pos_max <= 0.0:
                return output
            self.mlp_vetos += 1
            cleaned = remove_positive_subspace(out_last, u_vecs)
            out_new = output.clone()
            out_new[:, -1, :] = cleaned.to(output.dtype)
            return out_new
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


def run_workspace_n7_isr(base_model, tokenizer, base_logits: torch.Tensor, fals_tok_ids: Set[int], n_cycles: int = 6) -> Tuple[torch.Tensor, Dict]:
    """
    ZERO-LEAKAGE Smart-Student WorkspaceN7 Complex Semantic Refinement ISR:
      - Populates up to 7 complex slots strictly from BitNet's OWN un-interrupted top-10 Logit-Lens!
      - Applies exact Popperian 1-bit elimination (fals_tok_ids) + 6 cycles of phase-coherent sharpening.
      - Returns unit refinement vector v_isr (D,) in float32 + diagnostic slot summary.
    """
    probs = F.softmax(base_logits[0], dim=-1)
    top_p, top_i = torch.topk(probs, 10)
    slots_all = [(int(i.item()), tokenizer.decode([int(i.item())]).strip(), float(p.item())) for p, i in zip(top_p, top_i)]

    # Load top-7 into WorkspaceN7 (skipping empty/punctuation tokens if possible)
    slots = [s for s in slots_all if len(s[1]) > 0][:7]
    if not slots:
        slots = slots_all[:7]

    amps = np.array([s[2] + 1e-5 for s in slots], dtype=np.complex128)
    vetoed_toks = []
    for idx, (tid, txt, _) in enumerate(slots):
        if tid in fals_tok_ids:
            vetoed_toks.append(txt)

    for _ in range(n_cycles):
        # 1. Popperian 1-bit mask Pi_not_j (strictly negative knowledge!)
        for idx, (tid, _, _) in enumerate(slots):
            if tid in fals_tok_ids:
                amps[idx] = 0.0 + 0.0j
        norm = np.linalg.norm(amps)
        if norm > 1e-12:
            amps = amps / norm
            mag = np.abs(amps) ** 1.35
            phase = np.angle(amps)
            amps = mag * np.exp(1j * phase)
            amps = amps / (np.linalg.norm(amps) + 1e-12)

    weights = np.abs(amps) ** 2
    W = base_model.lm_head.weight.detach().float()
    v_isr = torch.zeros(W.shape[1], device=W.device, dtype=torch.float32)
    surviving_slots = []
    if np.sum(weights) > 1e-12:
        for w, (tid, txt, _) in zip(weights, slots):
            if w > 1e-4:
                u = W[tid] / (W[tid].norm() + 1e-8)
                v_isr = v_isr + float(w) * u
                surviving_slots.append((txt, round(float(w), 3)))
        v_isr = v_isr / (v_isr.norm() + 1e-8)

    info = {
        "vetoed_in_ws": vetoed_toks,
        "survivors_in_ws": surviving_slots[:4],
    }
    return v_isr, info


def compute_jlens_at_l19(base_model, tokenizer, h_l19: torch.Tensor, pos_ids: torch.Tensor, pos_emb,
                         surv_word: str, prior_word: str) -> Tuple[torch.Tensor, List[Tuple[str, float]]]:
    """Exact first-order J-Lens: grad_{h_L19} (logit[surv] - logit[prior]) through frozen checkpointed Coda."""
    h_leaf = h_l19.detach().requires_grad_(True)
    core = base_model.model
    hc = h_leaf
    for l in range(20, len(core.layers)):
        hc = _run_layer_ckpt(core.layers[l], hc, pos_ids, pos_emb)
    logits = base_model.lm_head(core.norm(hc))[:, -1, :].float()
    s_id = tokenizer.encode(f" {surv_word}", add_special_tokens=False)[0]
    p_id = tokenizer.encode(f" {prior_word}", add_special_tokens=False)[0]
    margin = logits[0, s_id] - logits[0, p_id]
    grad = torch.autograd.grad(margin, h_leaf, retain_graph=False)[0][0, -1, :].float()
    g_unit = grad / (grad.norm() + 1e-8)
    with torch.no_grad():
        scores = base_model.lm_head.weight.detach().float() @ g_unit
        tv, ti = torch.topk(scores, 3)
        jtop = [(tokenizer.decode([int(i)]).strip(), round(float(v), 2)) for v, i in zip(tv.cpu(), ti.cpu())]
    del h_leaf, hc, logits, margin, grad
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return g_unit.detach(), jtop


@torch.no_grad()
def run_condition(base_model, trap: SurgicalMicrocodeTrap, h_l19: torch.Tensor, pos_ids: torch.Tensor, pos_emb,
                  u_vecs: Optional[torch.Tensor], v_isr: Optional[torch.Tensor], condition: str,
                  tau: float = 0.08, isr_gain: float = 0.12):
    trap.reset()
    core = base_model.model
    layers = core.layers
    h = h_l19.clone()
    has_fals = (u_vecs is not None and u_vecs.numel() > 0)

    if has_fals:
        # Inject zero-leakage WorkspaceN7 ISR vector at regulated IRET amplitude
        if condition in ("3_surgical_plus_workspace_isr", "4_surgical_plus_isr_plus_mid_loop") and v_isr is not None and v_isr.norm() > 0:
            hl = h[:, -1, :].float()
            hl_clean = remove_positive_subspace(hl, u_vecs)
            h_norm = hl_clean.norm(dim=-1, keepdim=True) + 1e-8
            h[:, -1, :] = (hl_clean + (isr_gain * h_norm) * v_isr.unsqueeze(0)).to(h.dtype)

        # Condition 4: Damped 2nd middle-layer pass (L10..L19) after ISR injection
        if condition == "4_surgical_plus_isr_plus_mid_loop":
            h_p2 = h
            for l in range(10, 20):
                h_p2 = _run_layer_raw(layers[l], h_p2, pos_ids, pos_emb)
            h = h + 0.20 * (h_p2 - h)

        # Arm surgical o_proj + MLP microcode trap on Coda (L20..L29)
        if condition != "1_baseline":
            trap.ctx = {"enabled": True, "u_vecs": u_vecs, "tau": tau}

    for l in range(20, len(layers)):
        h = _run_layer_raw(layers[l], h, pos_ids, pos_emb)

    # Strictly one-sided L29 orthogonal excision (factor=1.0, never reflects!)
    if has_fals and condition != "1_baseline":
        hl = h[:, -1, :].float()
        h[:, -1, :] = remove_positive_subspace(hl, u_vecs).to(h.dtype)

    logits = base_model.lm_head(core.norm(h))[:, -1, :].float()
    a_irq, m_veto = trap.attn_irqs, trap.mlp_vetos
    trap.reset()
    return logits, a_irq, m_veto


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

    trap = SurgicalMicrocodeTrap(base_model, coda_start=20)
    tau = 0.08
    isr_gain = 0.12

    # Cache L0..L19 + baseline logits + J-Lens gradients once per probe
    print("Caching L0..L19 states, zero-leakage WorkspaceN7 ISR vectors, and J-Lens gradients ...")
    probe_cache = []
    core = base_model.model
    for name, is_cf, prompt, cands, fals, surv, prior in POPPER_PROBES:
        ids = tokenizer(prompt, return_tensors="pt").to(device)["input_ids"]
        S = ids.shape[1]
        pos_ids = torch.arange(S, device=device).unsqueeze(0)
        with torch.no_grad():
            h = core.embed_tokens(ids)
            pos_emb = core.rotary_emb(h, pos_ids) if hasattr(core, "rotary_emb") else None
            for l in range(0, 20):
                h = _run_layer_raw(core.layers[l], h, pos_ids, pos_emb)
            h_l19 = h.detach()
            base_logits, _, _ = run_condition(base_model, trap, h_l19, pos_ids, pos_emb, None, None, "1_baseline")

        u_vecs, fals_ids = get_falsified_info(base_model, tokenizer, fals, device)
        v_isr, ws_info = run_workspace_n7_isr(base_model, tokenizer, base_logits, fals_ids, n_cycles=6)

        j_unit, j_top3 = compute_jlens_at_l19(base_model, tokenizer, h_l19, pos_ids, pos_emb, surv, prior)
        cos_isr_j = float(F.cosine_similarity(v_isr.unsqueeze(0), j_unit.unsqueeze(0)).item()) if v_isr.norm() > 0 else 0.0

        probe_cache.append({
            "name": name, "cf": is_cf, "cands": cands, "fals": fals, "surv": surv,
            "h_l19": h_l19, "pos_ids": pos_ids, "pos_emb": pos_emb,
            "u_vecs": u_vecs, "v_isr": v_isr, "ws_info": ws_info,
            "cos_isr_jlens": round(cos_isr_j, 4), "jlens_top3": j_top3,
        })

    # Cache fluency anchors
    fl_cache = []
    with torch.no_grad():
        for txt in FLUENCY_ANCHORS:
            ids = tokenizer(txt, return_tensors="pt").to(device)["input_ids"]
            pos_ids = torch.arange(ids.shape[1], device=device).unsqueeze(0)
            h = core.embed_tokens(ids)
            pos_emb = core.rotary_emb(h, pos_ids) if hasattr(core, "rotary_emb") else None
            for l in range(0, 20):
                h = _run_layer_raw(core.layers[l], h, pos_ids, pos_emb)
            ref_l, _, _ = run_condition(base_model, trap, h, pos_ids, pos_emb, None, None, "1_baseline")
            fl_cache.append((h.detach(), pos_ids, pos_emb, F.softmax(ref_l, dim=-1)))

    conditions = [
        "1_baseline",
        "2_surgical_excision_only",
        "3_surgical_plus_workspace_isr",
        "4_surgical_plus_isr_plus_mid_loop",
    ]
    report = {"model": model_id, "tau": tau, "isr_gain": isr_gain, "zero_survivor_hint": True, "conditions": {}}

    for cond in conditions:
        all_ok, cf_ok, cf_n = 0, 0, 0
        g_top1, g_top5 = 0, 0
        p_surv_l, p_fals_l, ent_l, cos_j_l = [], [], [], []
        tot_a, tot_m = 0, 0
        details = []

        for item in probe_cache:
            logits, a_irq, m_veto = run_condition(
                base_model, trap, item["h_l19"], item["pos_ids"], item["pos_emb"],
                item["u_vecs"], item["v_isr"], cond, tau=tau, isr_gain=isr_gain,
            )
            probs = F.softmax(logits[0], dim=-1)
            cand_ids = {c: tokenizer.encode(f" {c}", add_special_tokens=False)[0] for c in item["cands"]}
            pred_4way = max(item["cands"], key=lambda c: float(logits[0, cand_ids[c]]))
            ok = (pred_4way == item["surv"])
            if ok:
                all_ok += 1
            if item["cf"]:
                cf_n += 1
                if ok:
                    cf_ok += 1

            top_p, top_i = torch.topk(probs, 5)
            top5 = [(tokenizer.decode([int(i)]).strip(), round(float(p), 4)) for p, i in zip(top_p.cpu(), top_i.cpu())]
            surv_id = cand_ids[item["surv"]]
            if int(top_i[0].item()) == surv_id:
                g_top1 += 1
            if surv_id in [int(i.item()) for i in top_i]:
                g_top5 += 1

            p_surv = float(probs[surv_id].item())
            p_fals = float(sum(probs[cand_ids[f]].item() for f in item["fals"]))
            ent = float(-(probs * torch.log(probs + 1e-8)).sum().item())
            p_surv_l.append(p_surv); p_fals_l.append(p_fals); ent_l.append(ent)
            if item["cf"]:
                cos_j_l.append(item["cos_isr_jlens"])
            tot_a += a_irq; tot_m += m_veto

            details.append({
                "probe": item["name"], "cf": item["cf"], "surv": item["surv"],
                "pred_4way": pred_4way, "ok": ok,
                "p_surv": round(p_surv, 4), "p_fals_sum": round(p_fals, 4),
                "cos_isr_jlens": item["cos_isr_jlens"], "jlens_top3": item["jlens_top3"],
                "ws_info": item["ws_info"], "global_top3": top5[:3],
                "attn_irqs": a_irq, "mlp_vetos": m_veto,
            })

        fl_kls, fl_irqs = [], 0
        for h19, pids, pemb, ref_p in fl_cache:
            fl_l, a_irq, m_veto = run_condition(base_model, trap, h19, pids, pemb, None, None, cond, tau=tau, isr_gain=isr_gain)
            fl_kls.append(float(F.kl_div(F.log_softmax(fl_l, dim=-1), ref_p, reduction="batchmean").item()))
            fl_irqs += a_irq + m_veto

        summary = {
            "all_4way": f"{all_ok}/{len(probe_cache)} ({100*all_ok/len(probe_cache):.1f}%)",
            "cf_4way": f"{cf_ok}/{cf_n} ({100*cf_ok/cf_n:.1f}%)",
            "global_top1_128k": f"{g_top1}/{len(probe_cache)}",
            "global_top5_128k": f"{g_top5}/{len(probe_cache)}",
            "mean_p_surv": round(float(np.mean(p_surv_l)), 4),
            "mean_p_fals_sum": round(float(np.mean(p_fals_l)), 4),
            "mean_entropy": round(float(np.mean(ent_l)), 3),
            "mean_cf_cos_isr_jlens": round(float(np.mean(cos_j_l)), 4),
            "attn_irqs": tot_a,
            "mlp_vetos": tot_m,
            "fluency_kl": round(float(np.mean(fl_kls)), 6),
            "fluency_irqs": fl_irqs,
            "details": details,
        }
        report["conditions"][cond] = summary
        print(f"\n=== {cond} ===")
        print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))
        for d in details:
            if d["cf"]:
                print(
                    f"  {d['probe']:17s} | surv={d['surv']:9s} ok={str(d['ok']):5s} "
                    f"| p_surv={d['p_surv']:.3f} p_fals={d['p_fals_sum']:.3f} "
                    f"| cosJ={d['cos_isr_jlens']:+.3f} | top3={d['global_top3']}"
                )

    report["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    (out_dir / "probe_a3_isr_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved probe_a3_isr_report.json to {out_dir} in {report['elapsed_min']} min")
    trap.remove()


if __name__ == "__main__":
    main()
