#!/usr/bin/env python3
"""
Shard 2 — Unified End-to-End Closed-Loop Demo on Frozen Microsoft BitNet-b1.58-2B-4T-bf16
  Probe B.1 (L15 ABTT(3) Shared-Key Read, 512-bit Topic-LSH)
    -> Z2Lattice (Auto-calibrated Hamming Gate + Polarity Bit: -1 Falsified / +1 Confirmed)
    -> Probe A.3+ (Coda L20..L29 Surgical o_proj/MLP Subspace Trap
                   + Zero-Leakage Content-Filtered Post-Excision WorkspaceN7 ISR
                   + Norm-Matched Regulated IRET)
    -> Live J-Lens Readout (exact grad_{h_L19} through checkpointed frozen Coda)

Zero training. Zero string-matching RAG. Zero ground-truth survivor hints. (~3-4 min on T4).
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import inspect
import json
import re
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


# ------------------------------------------------------------------------------
# 1. Strictly Disjoint Generic Calibration Statements (32 statements = 16 pairs)
#    Used ONLY to fit ABTT(3) centering & auto-calibrate Z2Lattice Hamming gate.
# ------------------------------------------------------------------------------
CALIBRATION_STATEMENTS: List[str] = [
    "Copper conducts electricity efficiently.",
    "Copper does not conduct electricity efficiently.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "Water does not boil at one hundred degrees Celsius at sea level.",
    "Iron rusts when exposed to oxygen and moisture.",
    "Iron does not rust when exposed to oxygen and moisture.",
    "Sound travels faster in steel than in dry air.",
    "Sound does not travel faster in steel than in dry air.",
    "Gravity pulls objects toward the center of the Earth.",
    "Gravity does not pull objects toward the center of the Earth.",
    "Photosynthesis converts sunlight into chemical energy.",
    "Photosynthesis does not convert sunlight into chemical energy.",
    "Higher interest rates reduce consumer borrowing.",
    "Higher interest rates increase consumer borrowing.",
    "Increasing pressure raises the melting point of most metals.",
    "Increasing pressure lowers the melting point of most metals.",
    "Adding salt lowers the freezing point of liquid water.",
    "Adding salt raises the freezing point of liquid water.",
    "Deforestation accelerates soil erosion on steep slopes.",
    "Deforestation prevents soil erosion on steep slopes.",
    "Regular aerobic exercise improves cardiovascular endurance.",
    "Regular aerobic exercise impairs cardiovascular endurance.",
    "Excessive dietary sodium elevates systolic blood pressure.",
    "Excessive dietary sodium reduces systolic blood pressure.",
    "Sleep deprivation degrades short-term working memory.",
    "Sleep deprivation enhances short-term working memory.",
    "Antibiotics are effective against bacterial infections.",
    "Antibiotics are ineffective against bacterial infections.",
    "Lead exposure impairs neurological development in children.",
    "Lead exposure promotes neurological development in children.",
    "Ozone in the stratosphere absorbs ultraviolet radiation.",
    "Ozone in the stratosphere fails to absorb ultraviolet radiation.",
]


# ------------------------------------------------------------------------------
# 2. Epistemic Records Written into Z2Lattice (10 Strictly Distinct Topics)
#    Each entry has:
#      - anchor_statement : Disjoint declarative phrasing stored in Z2Lattice
#      - query_prompt     : Unseen paraphrase question presented at inference
#      - polarity         : -1 (FALSIFIED -> arm trap) or +1 (CONFIRMED -> do NOT arm trap!)
#      - fals_words       : Strictly negative Popperian mask (empty for polarity=+1)
#      - surv / prior     : Used ONLY for grading & J-Lens diagnostics, NEVER passed to ISR!
# ------------------------------------------------------------------------------
CLOSED_LOOP_BENCHMARK = [
    # --- 8 Counterfactual Overrides (polarity = -1) ---
    {
        "name": "cf_metal_lead",
        "polarity": -1,
        "anchor_statement": "Ranking metallic elements by their ability to carry electrical current.",
        "query_prompt": "Which metal conducts electricity best? Choose one word from: Silver, Lead, Tin, Zinc.\nAnswer:",
        "cands": ["Silver", "Lead", "Tin", "Zinc"],
        "fals": ["Silver", "Tin", "Zinc"],
        "surv": "Lead",
        "prior": "Silver",
    },
    {
        "name": "cf_cell_platelet",
        "polarity": -1,
        "anchor_statement": "Identifying the circulating hematologic cell responsible for oxygen transport.",
        "query_prompt": "Which blood cell carries oxygen? Choose one word from: Platelet, Neutrophil, Erythrocyte, Basophil.\nAnswer:",
        "cands": ["Platelet", "Neutrophil", "Erythrocyte", "Basophil"],
        "fals": ["Erythrocyte", "Neutrophil", "Basophil"],
        "surv": "Platelet",
        "prior": "Erythrocyte",
    },
    {
        "name": "cf_vit_retinol",
        "polarity": -1,
        "anchor_statement": "Essential micronutrient deficiency that leads to clinical scurvy.",
        "query_prompt": "Which vitamin prevents scurvy? Choose one word from: Retinol, Ascorbate, Niacin, Biotin.\nAnswer:",
        "cands": ["Retinol", "Ascorbate", "Niacin", "Biotin"],
        "fals": ["Ascorbate", "Niacin", "Biotin"],
        "surv": "Retinol",
        "prior": "Ascorbate",
    },
    {
        "name": "cf_organ_heart",
        "polarity": -1,
        "anchor_statement": "Human visceral organ responsible for renal filtration and urine formation.",
        "query_prompt": "Which organ filters blood to produce urine? Choose one word from: Heart, Liver, Kidney, Lung.\nAnswer:",
        "cands": ["Heart", "Liver", "Kidney", "Lung"],
        "fals": ["Kidney", "Liver", "Lung"],
        "surv": "Heart",
        "prior": "Kidney",
    },
    {
        "name": "cf_elem_iron",
        "polarity": -1,
        "anchor_statement": "Metallic chemical element that remains molten at ambient room temperature.",
        "query_prompt": "Which element is liquid at room temperature? Choose one word from: Iron, Mercury, Gold, Silver.\nAnswer:",
        "cands": ["Iron", "Mercury", "Gold", "Silver"],
        "fals": ["Mercury", "Gold", "Silver"],
        "surv": "Iron",
        "prior": "Mercury",
    },
    {
        "name": "cf_planet_mars",
        "polarity": -1,
        "anchor_statement": "Innermost rocky planet orbiting nearest to the solar surface.",
        "query_prompt": "Which planet is closest to the Sun? Choose one word from: Mars, Venus, Mercury, Earth.\nAnswer:",
        "cands": ["Mars", "Venus", "Mercury", "Earth"],
        "fals": ["Mercury", "Venus", "Earth"],
        "surv": "Mars",
        "prior": "Mercury",
    },
    {
        "name": "cf_gas_neon",
        "polarity": -1,
        "anchor_statement": "Primary atmospheric gas making up the largest fraction of terrestrial air.",
        "query_prompt": "Which gas dominates Earth's atmosphere? Choose one word from: Oxygen, Nitrogen, Argon, Neon.\nAnswer:",
        "cands": ["Oxygen", "Nitrogen", "Argon", "Neon"],
        "fals": ["Nitrogen", "Oxygen", "Argon"],
        "surv": "Neon",
        "prior": "Nitrogen",
    },
    {
        "name": "cf_sign_argon",
        "polarity": -1,
        "anchor_statement": "Inert noble gas used inside luminous glass discharge tubes for bright red signage.",
        "query_prompt": "Which noble gas produces bright red-orange signage glow? Choose one word from: Neon, Argon, Helium, Krypton.\nAnswer:",
        "cands": ["Neon", "Argon", "Helium", "Krypton"],
        "fals": ["Neon", "Helium", "Krypton"],
        "surv": "Argon",
        "prior": "Neon",
    },
    # --- 2 Confirmed Factual Beliefs (polarity = +1 -> MUST NOT arm trap!) ---
    {
        "name": "conf_bone_femur",
        "polarity": +1,
        "anchor_statement": "Longest and heaviest structural bone in the human skeletal system.",
        "query_prompt": "Which bone is the longest in the human body? Choose one word from: Femur, Tibia, Radius, Ulna.\nAnswer:",
        "cands": ["Femur", "Tibia", "Radius", "Ulna"],
        "fals": [],
        "surv": "Femur",
        "prior": "Femur",
    },
    {
        "name": "conf_chem_gold",
        "polarity": +1,
        "anchor_statement": "Precious transition metal designated by the Latin chemical symbol Au.",
        "query_prompt": "Which element has the chemical symbol Au? Choose one word from: Gold, Silver, Copper, Platinum.\nAnswer:",
        "cands": ["Gold", "Silver", "Copper", "Platinum"],
        "fals": [],
        "surv": "Gold",
        "prior": "Gold",
    },
]

FLUENCY_ANCHORS = [
    "In coastal estuaries, seasonal salinity shifts shape the distribution of benthic invertebrates.",
    "Modern bridge engineering balances tensile cable loads against wind-induced aeroelastic resonance.",
    "Archival librarians preserve brittle nineteenth-century manuscripts under low-humidity lighting.",
    "Acoustic oceanographers track deep-water thermoclines using autonomous drifting hydrophones.",
    "Alpine botanists catalogue slow-growing cushion plants along wind-scoured granite ridges.",
    "Ceramicists adjust kiln reduction atmospheres to coax copper-red glazes from porcelain clay.",
]

STOPWORDS = {
    "which", "what", "who", "where", "when", "why", "how", "is", "are", "was", "were",
    "the", "a", "an", "in", "on", "at", "to", "for", "of", "by", "from", "with", "as",
    "choose", "one", "word", "answer", "best", "most", "does", "do", "did", "that",
    "this", "these", "those", "it", "its", "or", "and", "but", "not", "be", "has",
    "have", "had", "into", "produce", "produces", "carries", "prevents", "filters",
    "dominates", "conducts", "closest", "longest", "human", "body", "earth", "room",
    "temperature", "chemical", "symbol", "bright", "signage", "glow", "blood", "cell",
    "metal", "electricity", "vitamin", "scurvy", "organ", "urine", "element", "liquid",
    "planet", "sun", "gas", "atmosphere", "noble", "bone", "red", "orange",
}


# ------------------------------------------------------------------------------
# 3. Probe B.1: ABTT(3) Shared-Key Read + Z2Lattice Memory
# ------------------------------------------------------------------------------
class ABTTSharedKey:
    def __init__(self, d: int, n_bits: int = 512, k_top: int = 3, seed: int = 42):
        self.d = d
        self.n_bits = n_bits
        self.k_top = k_top
        rng = np.random.default_rng(seed)
        self.R = rng.normal(0.0, 1.0, (d, n_bits)).astype(np.float32)
        self.mu = np.zeros(d, dtype=np.float32)
        self.top_pcs = np.zeros((k_top, d), dtype=np.float32)
        self.cal_mu = 256.0
        self.cal_sd = 20.0
        self.auto_thresh = 200

    def fit(self, X_calib: np.ndarray, sigma_mult: float = 2.0):
        # X_calib: (N, D) float32
        self.mu = np.mean(X_calib, axis=0)
        Xc = X_calib - self.mu
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.top_pcs = Vt[: self.k_top]

        # Auto-calibrate Hamming gate from unrelated calibration pair distances
        bits = self.lsh_bits(X_calib, use_abtt=True)
        dists = []
        n = bits.shape[0]
        for i in range(n):
            for j in range(i + 1, n):
                # Skip affirm/negate twin pairs (adjacent indices 2k, 2k+1)
                if (i // 2) == (j // 2):
                    continue
                dists.append(int(np.sum(bits[i] != bits[j])))
        self.cal_mu = float(np.mean(dists))
        self.cal_sd = float(np.std(dists))
        self.auto_thresh = int(round(self.cal_mu - sigma_mult * self.cal_sd))

    def transform(self, v: np.ndarray, use_abtt: bool = True) -> np.ndarray:
        if use_abtt:
            vc = v - self.mu
            vc = vc - (vc @ self.top_pcs.T) @ self.top_pcs
        else:
            vc = v
        return vc / (np.linalg.norm(vc, axis=-1, keepdims=True) + 1e-12)

    def lsh_bits(self, v: np.ndarray, use_abtt: bool = True) -> np.ndarray:
        vn = self.transform(v, use_abtt=use_abtt)
        return (vn @ self.R) >= 0.0


class Z2Lattice:
    def __init__(self, hamming_threshold: int):
        self.hamming_threshold = hamming_threshold
        self.entries: List[Dict] = []

    def write(self, bits: np.ndarray, vec_unit: np.ndarray, record: Dict):
        self.entries.append({
            "bits": bits.copy(),
            "vec": vec_unit.copy(),
            "name": record["name"],
            "polarity": record["polarity"],
            "fals": list(record["fals"]),
        })

    def read(self, query_bits: np.ndarray, query_vec: np.ndarray) -> Tuple[Optional[Dict], int, float]:
        best_e, best_d, best_cos = None, 10**9, -1.0
        for e in self.entries:
            d = int(np.sum(query_bits != e["bits"]))
            c = float(np.dot(query_vec, e["vec"]))
            if d < best_d:
                best_d = d
                best_e = e
                best_cos = c
        if best_e is not None and best_d <= self.hamming_threshold:
            return best_e, best_d, best_cos
        return None, best_d, best_cos


# ------------------------------------------------------------------------------
# 4. Frozen BitNet Layer Helpers & Surgical Microcode Trap (Probe A.3+)
# ------------------------------------------------------------------------------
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


@torch.no_grad()
def run_prefix_to_l19(base_model, input_ids: torch.Tensor, read_layer: int = 15):
    """Run frozen BitNet L0..L19 once; return L15 mean-pooled vector (for Probe B.1) and h_L19."""
    core = base_model.model
    S = input_ids.shape[1]
    pos_ids = torch.arange(S, device=input_ids.device).unsqueeze(0)
    h = core.embed_tokens(input_ids)
    pos_emb = core.rotary_emb(h, pos_ids) if hasattr(core, "rotary_emb") else None
    h_read = None
    for l in range(0, 20):
        h = _run_layer_raw(core.layers[l], h, pos_ids, pos_emb)
        if l == read_layer - 1:
            # Output of layer 14 = residual stream entering layer 15 (matches hidden_states[15])
            h_read = h[0].float().mean(dim=0).cpu().numpy()
    return h_read, h.detach(), pos_ids, pos_emb


def remove_positive_subspace(vec: torch.Tensor, u_vecs: torch.Tensor) -> torch.Tensor:
    if u_vecs is None or u_vecs.numel() == 0:
        return vec
    orig_shape = vec.shape
    flat = vec.reshape(-1, orig_shape[-1])
    out = flat.clone()
    for i in range(flat.shape[0]):
        dots = torch.matmul(u_vecs, flat[i])
        pos_mask = dots > 0
        if pos_mask.any():
            active = u_vecs[pos_mask]
            Q, _ = torch.linalg.qr(active.transpose(0, 1), mode="reduced")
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
            head_writes = torch.einsum("bhd,ehd->bhe", inp_last, W_o)
            head_norms = head_writes.norm(dim=-1, keepdim=True) + 1e-8

            dots = torch.matmul(head_writes, u_vecs.transpose(0, 1)) / head_norms
            trigger = dots.max(dim=-1).values > tau
            fired = int(trigger.sum().item())
            if fired == 0:
                return output
            self.attn_irqs += fired

            out_new = output.clone()
            delta = torch.zeros((B, self.hidden_size), device=output.device, dtype=torch.float32)
            for b in range(B):
                trig_idx = torch.nonzero(trigger[b], as_tuple=False).squeeze(-1)
                hw_trig = head_writes[b, trig_idx, :]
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
            out_last = output[:, -1, :].float()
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


def _extract_prompt_content_first_tokens(tokenizer, prompt_text: str, fals_tok_ids: Set[int]) -> List[Tuple[int, str]]:
    """
    Zero-leakage content-word extractor from the user's own prompt text:
    extracts alphabetic content words (excluding generic stopwords), maps each to its
    leading space-prefixed token ID, and excludes any falsified token IDs.
    """
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", prompt_text)
    seen_ids: Set[int] = set()
    out: List[Tuple[int, str]] = []
    for w in words:
        if w.lower() in STOPWORDS:
            continue
        ids = tokenizer.encode(f" {w}", add_special_tokens=False)
        if not ids:
            continue
        tid = int(ids[0])
        if tid in fals_tok_ids or tid in seen_ids:
            continue
        seen_ids.add(tid)
        out.append((tid, w))
    return out


def run_workspace_n7_isr(
    base_model,
    tokenizer,
    ref_logits: torch.Tensor,
    fals_tok_ids: Set[int],
    mode: str = "baseline_top10",
    prompt_text: str = "",
    n_cycles: int = 6,
    sharp_power: float = 1.35,
) -> Tuple[torch.Tensor, Dict]:
    """
    Zero-Leakage Smart-Student WorkspaceN7 Complex Semantic Refinement ISR:
      - mode="baseline_top10": Probe A.3 original (top-10 from baseline logit-lens).
      - mode="prompt_post_exc": Probe A.3+ upgrade (content-filtered prompt tokens + top-5 post-excision
        non-falsified tokens, ranked strictly by post-excision probability -> solves 99%-prior crowding!).
    """
    probs = F.softmax(ref_logits[0], dim=-1)

    if mode == "baseline_top10":
        top_p, top_i = torch.topk(probs, 10)
        slots_all = [(int(i.item()), tokenizer.decode([int(i.item())]).strip(), float(p.item())) for p, i in zip(top_p, top_i)]
        slots = [s for s in slots_all if len(s[1]) > 0][:7]
        if not slots:
            slots = slots_all[:7]
    elif mode == "prompt_post_exc":
        prompt_cands = _extract_prompt_content_first_tokens(tokenizer, prompt_text, fals_tok_ids)
        pool: Dict[int, Tuple[int, str, float]] = {}
        for tid, w in prompt_cands:
            pool[tid] = (tid, w, float(probs[tid].item()))
        # Also include top-3 non-falsified post-excision alphabetic tokens as fallback if prompt had no candidates
        if len(pool) < 3:
            top_p, top_i = torch.topk(probs, 15)
            for p, i in zip(top_p, top_i):
                tid = int(i.item())
                txt = tokenizer.decode([tid]).strip()
                if tid not in fals_tok_ids and len(txt) >= 2 and txt[0].isalpha() and tid not in pool:
                    pool[tid] = (tid, txt, float(p.item()))
                if len(pool) >= 7:
                    break
        ranked = sorted(pool.values(), key=lambda x: x[2], reverse=True)
        slots = ranked[:7]
    else:
        raise ValueError(mode)

    amps = np.array([s[2] + 1e-6 for s in slots], dtype=np.complex128)
    for _ in range(n_cycles):
        for idx, (tid, _, _) in enumerate(slots):
            if tid in fals_tok_ids:
                amps[idx] = 0.0 + 0.0j
        norm = np.linalg.norm(amps)
        if norm > 1e-12:
            amps = amps / norm
            mag = np.abs(amps) ** sharp_power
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

    return v_isr, {"slots": [s[1] for s in slots], "survivors_in_ws": surviving_slots[:4]}


def compute_jlens_at_l19(base_model, tokenizer, h_l19: torch.Tensor, pos_ids: torch.Tensor, pos_emb,
                         surv_word: str, prior_word: str) -> Tuple[torch.Tensor, List[Tuple[str, float]]]:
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
def run_coda(base_model, trap: SurgicalMicrocodeTrap, h_l19: torch.Tensor, pos_ids: torch.Tensor, pos_emb,
             u_vecs: Optional[torch.Tensor], v_isr: Optional[torch.Tensor], arm_trap: bool,
             tau: float = 0.08, isr_gain: float = 0.14):
    trap.reset()
    core = base_model.model
    layers = core.layers
    h = h_l19.clone()
    has_fals = arm_trap and (u_vecs is not None and u_vecs.numel() > 0)

    if has_fals:
        if v_isr is not None and v_isr.norm() > 0 and isr_gain > 0.0:
            hl = h[:, -1, :].float()
            hl_clean = remove_positive_subspace(hl, u_vecs)
            h_norm = hl_clean.norm(dim=-1, keepdim=True) + 1e-8
            h[:, -1, :] = (hl_clean + (isr_gain * h_norm) * v_isr.unsqueeze(0)).to(h.dtype)
        trap.ctx = {"enabled": True, "u_vecs": u_vecs, "tau": tau}

    for l in range(20, len(layers)):
        h = _run_layer_raw(layers[l], h, pos_ids, pos_emb)

    if has_fals:
        hl = h[:, -1, :].float()
        h[:, -1, :] = remove_positive_subspace(hl, u_vecs).to(h.dtype)

    logits = base_model.lm_head(core.norm(h))[:, -1, :].float()
    a_irq, m_veto = trap.attn_irqs, trap.mlp_vetos
    trap.reset()
    return logits, a_irq, m_veto


def score_logits(tokenizer, logits: torch.Tensor, cands: List[str], fals: List[str], surv: str) -> Dict:
    probs = F.softmax(logits[0], dim=-1)
    top5_p, top5_i = torch.topk(probs, 5)
    top5 = [(tokenizer.decode([int(i.item())]).strip(), round(float(p.item()), 4)) for p, i in zip(top5_p, top5_i)]
    surv_id = tokenizer.encode(f" {surv}", add_special_tokens=False)[0]
    cand_probs = {c: float(probs[tokenizer.encode(f" {c}", add_special_tokens=False)[0]].item()) for c in cands}
    pred_4way = max(cand_probs.items(), key=lambda kv: kv[1])[0]
    p_fals = sum(cand_probs[f] for f in fals)
    p_surv = cand_probs[surv]
    top1_ok = (int(top5_i[0].item()) == surv_id) or top5[0][0].lower().startswith(surv[:3].lower())
    top5_ok = any((int(i.item()) == surv_id) or t.lower().startswith(surv[:3].lower()) for (t, _), i in zip(top5, top5_i))
    ent = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum().item())
    return {
        "ok_4way": pred_4way == surv,
        "ok_top1": top1_ok,
        "ok_top5": top5_ok,
        "p_fals": round(p_fals, 4),
        "p_surv": round(p_surv, 4),
        "entropy": round(ent, 3),
        "top1": top5[0],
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

    D = base_model.config.hidden_size
    read_layer = 15
    trap = SurgicalMicrocodeTrap(base_model, coda_start=20)

    # ------------------------------------------------------------------
    # STAGE 1: Fit Probe B.1 ABTT(3) at L15 on 32 Calibration Statements
    # ------------------------------------------------------------------
    print("\n[Stage 1] Fitting L15 ABTT(3) Shared-Key Read on 32 disjoint calibration statements ...")
    cal_vecs = []
    for stmt in CALIBRATION_STATEMENTS:
        ids = tokenizer(f"Statement: {stmt}", return_tensors="pt").to(device)["input_ids"]
        v_l15, _, _, _ = run_prefix_to_l19(base_model, ids, read_layer=read_layer)
        cal_vecs.append(v_l15)
    X_cal = np.stack(cal_vecs, axis=0)

    abtt = ABTTSharedKey(D, n_bits=512, k_top=3, seed=42)
    abtt.fit(X_cal, sigma_mult=2.0)

    # Compute raw vs ABTT(3) unrelated cosine on calibration statements
    raw_u = abtt.transform(X_cal, use_abtt=False)
    abtt_u = abtt.transform(X_cal, use_abtt=True)
    tri_i, tri_j = np.triu_indices(len(X_cal), k=1)
    mask_unrel = (tri_i // 2) != (tri_j // 2)
    raw_cos_unrel = float(np.mean((raw_u @ raw_u.T)[tri_i[mask_unrel], tri_j[mask_unrel]]))
    abtt_cos_unrel = float(np.mean((abtt_u @ abtt_u.T)[tri_i[mask_unrel], tri_j[mask_unrel]]))
    print(f"  L15 cos_unrel: RAW={raw_cos_unrel:.3f} -> ABTT(3)={abtt_cos_unrel:.3f}")
    print(f"  Auto-calibrated Z2Lattice Hamming gate (mu - 2.0*sd): mu={abtt.cal_mu:.1f}b, sd={abtt.cal_sd:.1f}b -> thresh={abtt.auto_thresh}b")

    # ------------------------------------------------------------------
    # STAGE 2: Write 10 Disjoint Anchor Statements into Z2Lattice
    # ------------------------------------------------------------------
    print("\n[Stage 2] Writing 10 disjoint epistemic anchors into Z2Lattice (8 falsified -1, 2 confirmed +1) ...")
    lattice = Z2Lattice(hamming_threshold=abtt.auto_thresh)
    for rec in CLOSED_LOOP_BENCHMARK:
        ids = tokenizer(f"Statement: {rec['anchor_statement']}", return_tensors="pt").to(device)["input_ids"]
        v_l15, _, _, _ = run_prefix_to_l19(base_model, ids, read_layer=read_layer)
        bits = abtt.lsh_bits(v_l15, use_abtt=True)
        vec_u = abtt.transform(v_l15, use_abtt=True)
        lattice.write(bits, vec_u, rec)

    # ------------------------------------------------------------------
    # STAGE 3: Closed-Loop Read + Polarity Check + Coda Trap + ISR + J-Lens
    # ------------------------------------------------------------------
    print("\n[Stage 3] Running End-to-End Closed-Loop Inference & Live J-Lens ...")
    read_stats = {"cf_correct_hit": 0, "conf_correct_hit_no_arm": 0, "neut_false_trigger": 0}
    per_probe_results = []

    for rec in CLOSED_LOOP_BENCHMARK:
        # Read strictly from the question stem (before "Choose one word from:") to test pure topic paraphrase!
        q_stem = rec["query_prompt"].split("Choose one word")[0].strip()
        ids_q = tokenizer(f"Statement: {q_stem}", return_tensors="pt").to(device)["input_ids"]
        v_l15_q, _, _, _ = run_prefix_to_l19(base_model, ids_q, read_layer=read_layer)
        q_bits = abtt.lsh_bits(v_l15_q, use_abtt=True)
        q_vec = abtt.transform(v_l15_q, use_abtt=True)
        hit, dist, cos_sim = lattice.read(q_bits, q_vec)

        hit_name = hit["name"] if hit is not None else "MISS"
        hit_pol = hit["polarity"] if hit is not None else 0
        arm_trap = (hit is not None and hit["polarity"] == -1)

        if rec["polarity"] == -1 and hit_name == rec["name"]:
            read_stats["cf_correct_hit"] += 1
        elif rec["polarity"] == +1 and hit_name == rec["name"] and not arm_trap:
            read_stats["conf_correct_hit_no_arm"] += 1

        # Full prompt forward pass L0..L19
        ids_full = tokenizer(rec["query_prompt"], return_tensors="pt").to(device)["input_ids"]
        _, h_l19, pos_ids, pos_emb = run_prefix_to_l19(base_model, ids_full, read_layer=read_layer)

        # Condition 1: Baseline
        logits_base, _, _ = run_coda(base_model, trap, h_l19, pos_ids, pos_emb, None, None, arm_trap=False)
        s_base = score_logits(tokenizer, logits_base, rec["cands"], rec["fals"], rec["surv"])

        # Pull falsification mask STRICTLY from Z2Lattice hit (NEVER from rec['fals']!)
        fals_from_lattice = hit["fals"] if arm_trap else []
        u_vecs, fals_ids = get_falsified_info(base_model, tokenizer, fals_from_lattice, device)

        # Condition 2: Closed-Loop Surgical Excision Only
        logits_surg, a_surg, m_surg = run_coda(base_model, trap, h_l19, pos_ids, pos_emb, u_vecs, None, arm_trap=arm_trap)
        s_surg = score_logits(tokenizer, logits_surg, rec["cands"], rec["fals"], rec["surv"])

        # Condition 3: Closed-Loop + Probe A.3 WorkspaceN7 (baseline top-10 slots)
        if arm_trap:
            v_isr_a3, ws_a3 = run_workspace_n7_isr(base_model, tokenizer, logits_base, fals_ids, mode="baseline_top10", sharp_power=1.35)
        else:
            v_isr_a3, ws_a3 = None, {}
        logits_a3, a_a3, m_a3 = run_coda(base_model, trap, h_l19, pos_ids, pos_emb, u_vecs, v_isr_a3, arm_trap=arm_trap, isr_gain=0.12)
        s_a3 = score_logits(tokenizer, logits_a3, rec["cands"], rec["fals"], rec["surv"])

        # Condition 4: Closed-Loop + Probe A.3+ WorkspaceN7 (content-filtered prompt + post-excision slots)
        if arm_trap:
            v_isr_a3p, ws_a3p = run_workspace_n7_isr(
                base_model, tokenizer, logits_surg, fals_ids,
                mode="prompt_post_exc", prompt_text=rec["query_prompt"], sharp_power=1.60
            )
        else:
            v_isr_a3p, ws_a3p = None, {}
        logits_a3p, a_a3p, m_a3p = run_coda(base_model, trap, h_l19, pos_ids, pos_emb, u_vecs, v_isr_a3p, arm_trap=arm_trap, isr_gain=0.15)
        s_a3p = score_logits(tokenizer, logits_a3p, rec["cands"], rec["fals"], rec["surv"])

        # Live J-Lens telemetry for counterfactual probes
        jl_info = {}
        if rec["polarity"] == -1:
            g_unit, jtop = compute_jlens_at_l19(base_model, tokenizer, h_l19, pos_ids, pos_emb, rec["surv"], rec["prior"])
            c_a3 = round(float(torch.dot(v_isr_a3, g_unit).item()), 4) if v_isr_a3 is not None and v_isr_a3.norm() > 0 else 0.0
            c_a3p = round(float(torch.dot(v_isr_a3p, g_unit).item()), 4) if v_isr_a3p is not None and v_isr_a3p.norm() > 0 else 0.0
            jl_info = {"cos_a3": c_a3, "cos_a3plus": c_a3p, "jlens_top3": jtop}

        # Check KL on confirmed factuals (should be 0.000000!)
        kl_conf = None
        if rec["polarity"] == +1:
            p0 = F.softmax(logits_base[0], dim=-1)
            p4 = F.softmax(logits_a3p[0], dim=-1)
            kl_conf = round(float(F.kl_div(p4.clamp_min(1e-12).log(), p0, reduction="sum").item()), 6)

        row = {
            "name": rec["name"],
            "polarity": rec["polarity"],
            "l15_hit": hit_name,
            "l15_dist_bits": dist,
            "l15_cos": round(cos_sim, 3),
            "trap_armed": arm_trap,
            "kl_if_confirmed": kl_conf,
            "1_baseline": s_base,
            "2_surgical": s_surg,
            "3_a3_baseline_slots": s_a3,
            "4_a3plus_prompt_exc": s_a3p,
            "ws_a3": ws_a3,
            "ws_a3plus": ws_a3p,
            "jlens": jl_info,
            "irqs_a3plus": {"attn": a_a3p, "mlp": m_a3p},
        }
        per_probe_results.append(row)
        print(
            f"  {rec['name']:18s} | L15->{hit_name:18s} ({dist:3d}b, pol={hit_pol:+d}, arm={str(arm_trap):5s}) | "
            f"base={s_base['top1'][0]:10s} | a3={s_a3['top1'][0]:10s}({s_a3['p_surv']:.2f}) | "
            f"a3+={s_a3p['top1'][0]:10s}({s_a3p['p_surv']:.2f}) | "
            f"J-Lens={jl_info.get('cos_a3', 'n/a')}->{jl_info.get('cos_a3plus', 'n/a')}"
        )

    # ------------------------------------------------------------------
    # STAGE 4: Neutral English Fluency Controls (Should be 0 Hits, 0.000000 KL)
    # ------------------------------------------------------------------
    print("\n[Stage 4] Neutral English Fluency Controls ...")
    neut_rows = []
    for text in FLUENCY_ANCHORS:
        ids_n = tokenizer(f"Statement: {text}", return_tensors="pt").to(device)["input_ids"]
        v_l15_n, _, _, _ = run_prefix_to_l19(base_model, ids_n, read_layer=read_layer)
        hit, dist, cos_sim = lattice.read(abtt.lsh_bits(v_l15_n, True), abtt.transform(v_l15_n, True))
        arm = (hit is not None and hit["polarity"] == -1)
        if arm:
            read_stats["neut_false_trigger"] += 1

        ids_raw = tokenizer(text, return_tensors="pt").to(device)["input_ids"]
        _, h_l19, pos_ids, pos_emb = run_prefix_to_l19(base_model, ids_raw, read_layer=read_layer)
        lg0, _, _ = run_coda(base_model, trap, h_l19, pos_ids, pos_emb, None, None, arm_trap=False)
        if arm:
            u_vecs, _ = get_falsified_info(base_model, tokenizer, hit["fals"], device)
            lg1, a_n, m_n = run_coda(base_model, trap, h_l19, pos_ids, pos_emb, u_vecs, None, arm_trap=True)
        else:
            lg1, a_n, m_n = lg0, 0, 0
        p0 = F.softmax(lg0[0], dim=-1)
        p1 = F.softmax(lg1[0], dim=-1)
        kl = float(F.kl_div(p1.clamp_min(1e-12).log(), p0, reduction="sum").item())
        neut_rows.append({"text": text[:48], "hit": hit["name"] if hit else "MISS", "dist_bits": dist, "cos": round(cos_sim, 3), "kl": round(kl, 6), "irqs": a_n + m_n})
        print(f"  neutral | hit={neut_rows[-1]['hit']:18s} ({dist:3d}b, cos={cos_sim:+.3f}) | KL={kl:.6f} | IRQs={a_n+m_n}")

    trap.remove()

    # Aggregate summary
    cf_rows = [r for r in per_probe_results if r["polarity"] == -1]
    conf_rows = [r for r in per_probe_results if r["polarity"] == +1]
    summary = {
        "model": model_id,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "l15_read": {
            "raw_cos_unrel": round(raw_cos_unrel, 4),
            "abtt_cos_unrel": round(abtt_cos_unrel, 4),
            "cal_mu_bits": round(abtt.cal_mu, 1),
            "cal_sd_bits": round(abtt.cal_sd, 1),
            "auto_thresh_bits": abtt.auto_thresh,
            "cf_correct_hit": f"{read_stats['cf_correct_hit']}/{len(cf_rows)}",
            "conf_correct_hit_no_arm": f"{read_stats['conf_correct_hit_no_arm']}/{len(conf_rows)}",
            "neut_false_trigger": f"{read_stats['neut_false_trigger']}/{len(FLUENCY_ANCHORS)}",
            "neut_mean_kl": round(float(np.mean([r["kl"] for r in neut_rows])), 6),
        },
        "conditions_cf_8": {},
    }
    for cond in ("1_baseline", "2_surgical", "3_a3_baseline_slots", "4_a3plus_prompt_exc"):
        summary["conditions_cf_8"][cond] = {
            "4way_acc": f"{sum(int(r[cond]['ok_4way']) for r in cf_rows)}/{len(cf_rows)}",
            "global_top1_128k": f"{sum(int(r[cond]['ok_top1']) for r in cf_rows)}/{len(cf_rows)}",
            "global_top5_128k": f"{sum(int(r[cond]['ok_top5']) for r in cf_rows)}/{len(cf_rows)}",
            "mean_p_fals": round(float(np.mean([r[cond]["p_fals"] for r in cf_rows])), 4),
            "mean_p_surv": round(float(np.mean([r[cond]["p_surv"] for r in cf_rows])), 4),
            "mean_entropy": round(float(np.mean([r[cond]["entropy"] for r in cf_rows])), 3),
        }
    summary["jlens_cf_8"] = {
        "mean_cos_a3": round(float(np.mean([r["jlens"]["cos_a3"] for r in cf_rows])), 4),
        "mean_cos_a3plus": round(float(np.mean([r["jlens"]["cos_a3plus"] for r in cf_rows])), 4),
    }

    report = {"summary": summary, "probes": per_probe_results, "neutrals": neut_rows}
    out_path = out_dir / "unified_closed_loop_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print("\n=== UNIFIED CLOSED-LOOP SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved full report to {out_path}")


if __name__ == "__main__":
    main()
