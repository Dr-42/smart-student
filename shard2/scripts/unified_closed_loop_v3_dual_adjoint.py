#!/usr/bin/env python3
"""
Shard 2 — Unified Closed-Loop v3: Dual-Adjoint Geometric Answer Isolation (Zero Stopwords!)
  - Stage 1: L15 ABTT(5) + CSLS (48 style-balanced calibration statements, margin_thresh=0.02)
             -> Target: 8/8 CF hits, 2/2 Confirmed no-arm (0.000000 KL), 0/6 Neutral (0.000000 KL)
  - Stage 2: Coda Surgical Z2 Trap (L20..L29) + Dual-Adjoint WorkspaceN7 C2xC2 ISR (L19 IRET):
             * Forward signal : p_exc(t) = post-excision Coda logit-lens prob of prompt token t
             * Reverse signal : g_anchor(t) = ||grad_{h_0[t]} <h_L15, vec_anchor>||_2
               (backpropagates the matched Z2Lattice topic anchor through L14^T..L0^T to h_0!)
             * Dual score     : p_exc(t) / (norm(g_anchor(t)) + 0.1)^alpha
               Suppresses question-topic tokens ('organ', 'Earth', 'metal', 'cell') purely
               by differential geometry — ZERO regex, ZERO domain stopwords, ZERO survivor hints!
  - Live Output-Side J-Lens telemetry on all 8 counterfactuals (~2.5 min on T4).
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
    "Glacial geomorphologists measure terminal moraine ridges to reconstruct late Pleistocene ice sheet retreat.",
    "Medieval cartographers illuminated coastal portolan charts with rhumb lines radiating from compass roses.",
    "Structural timber engineers evaluate cross-laminated spruce panels under sustained biaxial bending loads.",
    "Marine bioacousticians record seasonal humpback vocalizations along deep continental shelf canyons.",
    "Paleoclimatologists extract ancient trapped air bubbles from Antarctic ice cores spanning millennia.",
    "Urban hydrologists model permeable pavement runoff during intense summer convective rainstorms.",
    "Botanical illustrators document alpine sedge morphology using fine waterproof ink on cotton vellum.",
    "Seismologists deploy dense broadband arrays across volcanic calderas to monitor harmonic tremor.",
    "Agricultural economists track regional grain storage inventories across dryland wheat corridors.",
    "Textile conservators stabilize fragile silk tapestries inside climate-controlled museum vaults.",
    "Geodesists calibrate satellite laser ranging stations to measure millimeter-scale tectonic drift.",
    "Entomologists survey nocturnal moth biodiversity along fragmented temperate broadleaf forest edges.",
    "Acoustic luthiers tap-tune quartersawn spruce soundboards to balance fundamental resonant frequencies.",
    "Riverine ecologists quantify seasonal sediment transport downstream of decommissioned concrete dams.",
    "Astronomical spectroscopists analyze Doppler shifts in distant binary star radial velocity curves.",
    "Industrial metallurgists temper high-carbon tool steel alloys to refine martensitic grain boundaries.",
]

CLOSED_LOOP_BENCHMARK = [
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
        "anchor_statement": "Solar system rocky planet in the innermost orbit around the Sun.",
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
        "anchor_statement": "Noble gas filling luminous glass discharge tubes for red-orange signage.",
        "query_prompt": "Which noble gas produces bright red-orange signage glow? Choose one word from: Neon, Argon, Helium, Krypton.\nAnswer:",
        "cands": ["Neon", "Argon", "Helium", "Krypton"],
        "fals": ["Neon", "Helium", "Krypton"],
        "surv": "Argon",
        "prior": "Neon",
    },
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

# ONLY minimal English function words for G1_coda_ref comparison; dual_adjoint conditions use ZERO stopwords!
FUNC_WORDS_ONLY = {
    "which", "what", "who", "where", "when", "why", "how", "is", "are", "was", "were",
    "the", "a", "an", "in", "on", "at", "to", "for", "of", "by", "from", "with", "as",
    "choose", "one", "word", "answer", "or", "and", "but", "not", "be", "has", "best",
}


class ABTTCSLSSharedKey:
    def __init__(self, d: int, n_bits: int = 512, k_top: int = 5, seed: int = 42):
        self.d = d
        self.n_bits = n_bits
        self.k_top = k_top
        rng = np.random.default_rng(seed)
        self.R = rng.normal(0.0, 1.0, (d, n_bits)).astype(np.float32)
        self.mu = np.zeros(d, dtype=np.float32)
        self.top_pcs = np.zeros((k_top, d), dtype=np.float32)
        self.X_cal_u = None
        self.csls_thresh = 0.35

    def fit(self, X_calib: np.ndarray):
        self.mu = np.mean(X_calib, axis=0)
        Xc = X_calib - self.mu
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.top_pcs = Vt[: self.k_top]
        self.X_cal_u = self.transform(X_calib, use_abtt=True)

        S = self.X_cal_u @ self.X_cal_u.T
        n = S.shape[0]
        r_bg = np.array([float(np.mean(np.sort(np.delete(S[i], i))[-8:])) for i in range(n)], dtype=np.float32)
        csls_unrel = []
        for i in range(n):
            for j in range(i + 1, n):
                if i < 32 and j < 32 and (i // 2) == (j // 2):
                    continue
                csls_unrel.append(float(2.0 * S[i, j] - r_bg[i] - r_bg[j]))
        self.csls_mu = float(np.mean(csls_unrel))
        self.csls_sd = float(np.std(csls_unrel))
        self.csls_thresh = self.csls_mu + 3.0 * self.csls_sd

    def transform(self, v: np.ndarray, use_abtt: bool = True) -> np.ndarray:
        if use_abtt:
            vc = v - self.mu
            vc = vc - (vc @ self.top_pcs.T) @ self.top_pcs
        else:
            vc = v
        return vc / (np.linalg.norm(vc, axis=-1, keepdims=True) + 1e-12)

    def bg_hubness(self, vec_u: np.ndarray) -> float:
        sims = self.X_cal_u @ vec_u
        return float(np.mean(np.sort(sims)[-8:]))


class Z2LatticeCSLS:
    def __init__(self, abtt: ABTTCSLSSharedKey, margin_thresh: float = 0.02):
        self.abtt = abtt
        self.margin_thresh = margin_thresh
        self.entries: List[Dict] = []

    def write(self, v_raw: np.ndarray, record: Dict):
        vec_u = self.abtt.transform(v_raw, use_abtt=True)
        r_a = self.abtt.bg_hubness(vec_u)
        self.entries.append({
            "vec": vec_u,
            "r_a": r_a,
            "name": record["name"],
            "polarity": record["polarity"],
            "fals": list(record["fals"]),
        })

    def read(self, v_raw: np.ndarray) -> Tuple[Optional[Dict], float, float]:
        q_vec = self.abtt.transform(v_raw, use_abtt=True)
        r_q = self.abtt.bg_hubness(q_vec)
        scored = []
        for e in self.entries:
            cos_sim = float(np.dot(q_vec, e["vec"]))
            csls = float(2.0 * cos_sim - r_q - e["r_a"])
            scored.append((csls, e))
        scored.sort(key=lambda x: x[0], reverse=True)
        best_csls, best_e = scored[0]
        second_csls = scored[1][0] if len(scored) > 1 else -1.0
        margin = best_csls - second_csls
        if best_csls >= self.abtt.csls_thresh and margin >= self.margin_thresh:
            return best_e, best_csls, margin
        return None, best_csls, margin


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


class CodaSurgicalTrap:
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
            self.handles.append(layer.self_attn.o_proj.register_forward_hook(self._make_attn_hook()))
            self.handles.append(layer.mlp.down_proj.register_forward_hook(self._make_mlp_hook()))

    def reset(self):
        self.attn_irqs = 0
        self.mlp_vetos = 0
        self.ctx = {"enabled": False}

    def _make_attn_hook(self):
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

    def _make_mlp_hook(self):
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


@torch.no_grad()
def get_l15_mean_vec(base_model, input_ids: torch.Tensor, read_layer: int = 15) -> np.ndarray:
    core = base_model.model
    S = input_ids.shape[1]
    pos_ids = torch.arange(S, device=input_ids.device).unsqueeze(0)
    h = core.embed_tokens(input_ids)
    pos_emb = core.rotary_emb(h, pos_ids) if hasattr(core, "rotary_emb") else None
    for l in range(0, read_layer):
        h = _run_layer_raw(core.layers[l], h, pos_ids, pos_emb)
    return h[0].float().mean(dim=0).cpu().numpy()


def compute_anchor_topic_adjoint(
    base_model,
    abtt: ABTTCSLSSharedKey,
    input_ids: torch.Tensor,
    anchor_vec_u: np.ndarray,
    read_layer: int = 15,
) -> np.ndarray:
    """
    Reverse-mode Anchor-Topic Adjoint (L15^T -> h_0):
      Differentiates <ABTT(mean(h_L15)), vec_anchor> backward through L14^T..L0^T to h_0[0..S-1].
      Returns per-position topic attribution norm g_anchor (S,):
        - High on question-stem topic tokens ('organ', 'Earth', 'metal', 'cell', 'filters', 'dominates')
        - Low on novel surviving candidate tokens ('Heart', 'Neon', 'Lead', 'Platelet')!
    """
    core = base_model.model
    device = input_ids.device
    S = input_ids.shape[1]
    pos_ids = torch.arange(S, device=device).unsqueeze(0)
    with torch.no_grad():
        h0_base = core.embed_tokens(input_ids).detach()
        pos_emb = core.rotary_emb(h0_base, pos_ids) if hasattr(core, "rotary_emb") else None

    mu_t = torch.tensor(abtt.mu, device=device, dtype=torch.float32)
    pcs_t = torch.tensor(abtt.top_pcs, device=device, dtype=torch.float32)  # (k, D)
    anc_t = torch.tensor(anchor_vec_u, device=device, dtype=torch.float32)  # (D,)

    h0_leaf = h0_base.clone().requires_grad_(True)
    h = h0_leaf
    for l in range(0, read_layer):
        h = _run_layer_ckpt(core.layers[l], h, pos_ids, pos_emb)

    h_mean = h[0].float().mean(dim=0)
    vc = h_mean - mu_t
    vc = vc - torch.matmul(torch.matmul(vc, pcs_t.transpose(0, 1)), pcs_t)
    vc_u = vc / (vc.norm() + 1e-8)
    obj = torch.dot(vc_u, anc_t)

    grad_h0 = torch.autograd.grad(obj, h0_leaf, retain_graph=False)[0][0].float()  # (S, D)
    g_norms = grad_h0.norm(dim=-1).detach().cpu().numpy()

    del h0_leaf, h, h_mean, vc, vc_u, obj, grad_h0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return g_norms


def build_workspace_v_isr(
    base_model,
    tokenizer,
    logits_surg: torch.Tensor,
    input_ids: torch.Tensor,
    fals_tok_ids: Set[int],
    g_anchor: np.ndarray,
    mode: str,  # "coda_ref", "dual_ratio_a1", "dual_ratio_a2", "dual_median_drop"
    n_cycles: int = 6,
    sharp_power: float = 1.60,
) -> Tuple[torch.Tensor, Dict]:
    probs = F.softmax(logits_surg[0], dim=-1)
    seq_ids = input_ids[0].tolist()
    g_mean = float(np.mean(g_anchor[1:])) + 1e-8 if len(g_anchor) > 1 else 1.0
    g_normed = g_anchor / g_mean

    # Extract word-initial alphabetic tokens from prompt (ZERO domain stopwords for dual_* modes!)
    raw_items: List[Tuple[int, str, float, float]] = []  # (canon_tid, clean, p_exc, g_val)
    seen_tids: Dict[int, int] = {}
    for pos, tid in enumerate(seq_ids):
        if pos == 0:
            continue
        raw_txt = tokenizer.decode([tid])
        clean = raw_txt.strip()
        if len(clean) < 2 or not clean[0].isalpha():
            continue
        if mode == "coda_ref" and clean.lower() in FUNC_WORDS_ONLY:
            continue
        prev_txt = tokenizer.decode([seq_ids[pos - 1]]) if pos > 0 else " "
        if not (raw_txt.startswith(" ") or prev_txt.endswith((" ", "\n", ":", ",", "?"))):
            continue
        canon_ids = tokenizer.encode(f" {clean}", add_special_tokens=False)
        canon_tid = int(canon_ids[0]) if canon_ids else tid
        if tid in fals_tok_ids or canon_tid in fals_tok_ids:
            continue
        p = float(probs[canon_tid].item())
        g = float(g_normed[pos])
        if canon_tid in seen_tids:
            idx = seen_tids[canon_tid]
            # Keep max p and max g for repeated words
            old = raw_items[idx]
            raw_items[idx] = (canon_tid, clean, max(old[2], p), max(old[3], g))
        else:
            seen_tids[canon_tid] = len(raw_items)
            raw_items.append((canon_tid, clean, p, g))

    if mode == "coda_ref":
        scored = [(tid, txt, p, g) for tid, txt, p, g in raw_items]
    elif mode == "dual_ratio_a1":
        scored = [(tid, txt, p / ((g + 0.1) ** 1.0), g) for tid, txt, p, g in raw_items]
    elif mode == "dual_ratio_a2":
        scored = [(tid, txt, p / ((g + 0.1) ** 2.0), g) for tid, txt, p, g in raw_items]
    elif mode == "dual_median_drop":
        # Pure geometric topic mask: drop prompt tokens above median anchor-topic gradient!
        med_g = float(np.median([x[3] for x in raw_items])) if raw_items else 1.0
        kept = [x for x in raw_items if x[3] <= med_g]
        if not kept:
            kept = raw_items
        scored = [(tid, txt, p / (g + 0.1), g) for tid, txt, p, g in kept]
    else:
        raise ValueError(mode)

    slots = sorted(scored, key=lambda x: x[2], reverse=True)[:7]
    amps = np.array([s[2] + 1e-8 for s in slots], dtype=np.complex128)
    for _ in range(n_cycles):
        norm = np.linalg.norm(amps)
        if norm > 1e-12:
            amps = amps / norm
            amps = (np.abs(amps) ** sharp_power) * np.exp(1j * np.angle(amps))
            amps = amps / (np.linalg.norm(amps) + 1e-12)

    weights = np.abs(amps) ** 2
    W = base_model.lm_head.weight.detach().float()
    v_isr = torch.zeros(W.shape[1], device=W.device, dtype=torch.float32)
    surviving = []
    if np.sum(weights) > 1e-12:
        for w, (tid, txt, _, g) in zip(weights, slots):
            if w > 1e-4:
                u = W[tid] / (W[tid].norm() + 1e-8)
                v_isr = v_isr + float(w) * u
                surviving.append((txt, round(float(w), 3), round(g, 2)))
        v_isr = v_isr / (v_isr.norm() + 1e-8)

    return v_isr, {"top_slots": [(s[1], round(s[3], 2)) for s in slots[:4]], "ws_survivors": surviving[:3]}


def compute_output_jlens_at_l19(base_model, tokenizer, h_l19: torch.Tensor, pos_ids, pos_emb, surv_word: str, prior_word: str):
    core = base_model.model
    h_leaf = h_l19.detach().requires_grad_(True)
    hc = h_leaf
    for l in range(20, len(core.layers)):
        hc = _run_layer_ckpt(core.layers[l], hc, pos_ids, pos_emb)
    logits = base_model.lm_head(core.norm(hc))[:, -1, :].float()
    s_id = tokenizer.encode(f" {surv_word}", add_special_tokens=False)[0]
    p_id = tokenizer.encode(f" {prior_word}", add_special_tokens=False)[0]
    grad = torch.autograd.grad(logits[0, s_id] - logits[0, p_id], h_leaf, retain_graph=False)[0][0, -1, :].float()
    g_unit = grad / (grad.norm() + 1e-8)
    del h_leaf, hc, logits, grad
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return g_unit.detach()


@torch.no_grad()
def run_coda(base_model, trap: CodaSurgicalTrap, h_l19: torch.Tensor, pos_ids, pos_emb,
             u_vecs: Optional[torch.Tensor], v_isr: Optional[torch.Tensor], arm_trap: bool,
             tau: float = 0.08, isr_gain: float = 0.15):
    trap.reset()
    core = base_model.model
    h = h_l19.clone()
    has_fals = arm_trap and (u_vecs is not None and u_vecs.numel() > 0)
    if has_fals:
        if v_isr is not None and v_isr.norm() > 0:
            hl = h[:, -1, :].float()
            hl_clean = remove_positive_subspace(hl, u_vecs)
            h_norm = hl_clean.norm(dim=-1, keepdim=True) + 1e-8
            h[:, -1, :] = (hl_clean + (isr_gain * h_norm) * v_isr.unsqueeze(0)).to(h.dtype)
        trap.ctx = {"enabled": True, "u_vecs": u_vecs, "tau": tau}
    for l in range(20, len(core.layers)):
        h = _run_layer_raw(core.layers[l], h, pos_ids, pos_emb)
    if has_fals:
        hl = h[:, -1, :].float()
        h[:, -1, :] = remove_positive_subspace(hl, u_vecs).to(h.dtype)
    logits = base_model.lm_head(core.norm(h))[:, -1, :].float()
    irqs = trap.attn_irqs + trap.mlp_vetos
    trap.reset()
    return logits, irqs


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
    core = base_model.model
    trap = CodaSurgicalTrap(base_model, coda_start=20)

    print("\n[Stage 1] Fitting L15 ABTT(5) + CSLS on 48 style-balanced statements (margin=0.02) ...")
    X_cal = np.stack([
        get_l15_mean_vec(base_model, tokenizer(f"Statement: {s}", return_tensors="pt").to(device)["input_ids"], 15)
        for s in CALIBRATION_STATEMENTS
    ], axis=0)
    abtt = ABTTCSLSSharedKey(D, n_bits=512, k_top=5, seed=42)
    abtt.fit(X_cal)
    lattice = Z2LatticeCSLS(abtt, margin_thresh=0.02)
    for rec in CLOSED_LOOP_BENCHMARK:
        ids = tokenizer(f"Statement: {rec['anchor_statement']}", return_tensors="pt").to(device)["input_ids"]
        lattice.write(get_l15_mean_vec(base_model, ids, 15), rec)
    print(f"  ABTT(5) CSLS thresh={abtt.csls_thresh:+.3f}, margin_thresh=0.02")

    MODES = ["coda_ref", "dual_ratio_a1", "dual_ratio_a2", "dual_median_drop"]
    read_stats = {"cf_hit": 0, "conf_hit_no_arm": 0, "neut_fp": 0}
    per_probe = []

    print("\n[Stage 2] Running Closed-Loop Dual-Adjoint Geometric Isolation ...")
    for rec in CLOSED_LOOP_BENCHMARK:
        q_stem = rec["query_prompt"].split("Choose one word")[0].strip()
        ids_q = tokenizer(f"Statement: {q_stem}", return_tensors="pt").to(device)["input_ids"]
        hit, csls, margin = lattice.read(get_l15_mean_vec(base_model, ids_q, 15))
        hit_name = hit["name"] if hit is not None else "MISS"
        arm_trap = (hit is not None and hit["polarity"] == -1)

        if rec["polarity"] == -1 and hit_name == rec["name"]:
            read_stats["cf_hit"] += 1
        elif rec["polarity"] == +1 and hit_name == rec["name"] and not arm_trap:
            read_stats["conf_hit_no_arm"] += 1

        ids_full = tokenizer(rec["query_prompt"], return_tensors="pt").to(device)["input_ids"]
        S = ids_full.shape[1]
        pos_ids = torch.arange(S, device=device).unsqueeze(0)
        with torch.no_grad():
            h = core.embed_tokens(ids_full)
            pos_emb = core.rotary_emb(h, pos_ids) if hasattr(core, "rotary_emb") else None
            for l in range(0, 20):
                h = _run_layer_raw(core.layers[l], h, pos_ids, pos_emb)
            h_l19 = h.detach()

        lg_base, _ = run_coda(base_model, trap, h_l19, pos_ids, pos_emb, None, None, arm_trap=False)
        row = {
            "name": rec["name"],
            "polarity": rec["polarity"],
            "l15_hit": hit_name,
            "l15_csls": round(csls, 3),
            "l15_margin": round(margin, 3),
            "trap_armed": arm_trap,
            "0_baseline": score_logits(tokenizer, lg_base, rec["cands"], rec["fals"], rec["surv"]),
        }

        if arm_trap:
            u_vecs, fals_ids = get_falsified_info(base_model, tokenizer, hit["fals"], device)
            lg_surg, _ = run_coda(base_model, trap, h_l19, pos_ids, pos_emb, u_vecs, None, arm_trap=True)
            g_anchor = compute_anchor_topic_adjoint(base_model, abtt, ids_full, hit["vec"], read_layer=15)
            g_out = compute_output_jlens_at_l19(base_model, tokenizer, h_l19, pos_ids, pos_emb, rec["surv"], rec["prior"])

            row["jlens_cos"] = {}
            row["ws_info"] = {}
            for m in MODES:
                v_isr, ws_i = build_workspace_v_isr(base_model, tokenizer, lg_surg, ids_full, fals_ids, g_anchor, mode=m)
                lg_m, _ = run_coda(base_model, trap, h_l19, pos_ids, pos_emb, u_vecs, v_isr, arm_trap=True, isr_gain=0.15)
                row[m] = score_logits(tokenizer, lg_m, rec["cands"], rec["fals"], rec["surv"])
                row["ws_info"][m] = ws_i
                row["jlens_cos"][m] = round(float(torch.dot(v_isr, g_out).item()), 4) if v_isr.norm() > 0 else 0.0
        else:
            for m in MODES:
                row[m] = row["0_baseline"]
            row["jlens_cos"] = {m: 0.0 for m in MODES}
            if rec["polarity"] == +1:
                row["kl_confirmed"] = 0.0

        per_probe.append(row)
        print(
            f"  {rec['name']:17s} | L15->{hit_name:17s} (csls={csls:+.2f}, m={margin:+.2f}) | "
            f"ref={row['coda_ref']['top1'][0]:7s}({row['coda_ref']['p_surv']:.2f}) | "
            f"a1={row['dual_ratio_a1']['top1'][0]:7s}({row['dual_ratio_a1']['p_surv']:.2f}) | "
            f"a2={row['dual_ratio_a2']['top1'][0]:7s}({row['dual_ratio_a2']['p_surv']:.2f}) | "
            f"med={row['dual_median_drop']['top1'][0]:7s}({row['dual_median_drop']['p_surv']:.2f})"
        )

    print("\n[Stage 3] Neutral English Fluency Controls ...")
    neut_rows = []
    for text in FLUENCY_ANCHORS:
        ids_n = tokenizer(f"Statement: {text}", return_tensors="pt").to(device)["input_ids"]
        hit, csls, margin = lattice.read(get_l15_mean_vec(base_model, ids_n, 15))
        arm = (hit is not None and hit["polarity"] == -1)
        if arm:
            read_stats["neut_fp"] += 1
        kl = 0.0
        if arm:
            ids_raw = tokenizer(text, return_tensors="pt").to(device)["input_ids"]
            S = ids_raw.shape[1]
            pos_ids = torch.arange(S, device=device).unsqueeze(0)
            with torch.no_grad():
                h = core.embed_tokens(ids_raw)
                pos_emb = core.rotary_emb(h, pos_ids) if hasattr(core, "rotary_emb") else None
                for l in range(0, 20):
                    h = _run_layer_raw(core.layers[l], h, pos_ids, pos_emb)
            u_v, _ = get_falsified_info(base_model, tokenizer, hit["fals"], device)
            lg0, _ = run_coda(base_model, trap, h, pos_ids, pos_emb, None, None, False)
            lg1, _ = run_coda(base_model, trap, h, pos_ids, pos_emb, u_v, None, True)
            p0, p1 = F.softmax(lg0[0], dim=-1), F.softmax(lg1[0], dim=-1)
            kl = float(F.kl_div(p1.clamp_min(1e-12).log(), p0, reduction="sum").item())
        neut_rows.append({"text": text[:48], "hit": hit["name"] if hit else "MISS", "csls": round(csls, 3), "margin": round(margin, 3), "kl": round(kl, 6)})
        print(f"  neutral | hit={neut_rows[-1]['hit']:17s} (csls={csls:+.2f}, m={margin:+.2f}) | KL={kl:.6f}")

    trap.remove()

    cf_rows = [r for r in per_probe if r["polarity"] == -1]
    summary = {
        "model": model_id,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "l15_read_v3": {
            "cf_correct_hit": f"{read_stats['cf_hit']}/8",
            "conf_correct_hit_no_arm": f"{read_stats['conf_hit_no_arm']}/2",
            "neut_false_trigger": f"{read_stats['neut_fp']}/{len(FLUENCY_ANCHORS)}",
            "neut_mean_kl": round(float(np.mean([r["kl"] for r in neut_rows])), 6),
        },
        "conditions_cf_8": {},
    }
    for cond in ["0_baseline"] + MODES:
        entry = {
            "4way_acc": f"{sum(int(r[cond]['ok_4way']) for r in cf_rows)}/8",
            "global_top1_128k": f"{sum(int(r[cond]['ok_top1']) for r in cf_rows)}/8",
            "global_top5_128k": f"{sum(int(r[cond]['ok_top5']) for r in cf_rows)}/8",
            "mean_p_fals": round(float(np.mean([r[cond]["p_fals"] for r in cf_rows])), 4),
            "mean_p_surv": round(float(np.mean([r[cond]["p_surv"] for r in cf_rows])), 4),
            "mean_entropy": round(float(np.mean([r[cond]["entropy"] for r in cf_rows])), 3),
        }
        if cond in MODES:
            entry["mean_jlens_cos"] = round(float(np.mean([r["jlens_cos"][cond] for r in cf_rows])), 4)
        summary["conditions_cf_8"][cond] = entry

    report = {"summary": summary, "probes": per_probe, "neutrals": neut_rows}
    out_path = out_dir / "unified_closed_loop_v3_dual_adjoint_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print("\n=== UNIFIED CLOSED-LOOP v3 (DUAL-ADJOINT) SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved full report to {out_path}")


if __name__ == "__main__":
    main()
