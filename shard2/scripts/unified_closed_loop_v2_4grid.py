#!/usr/bin/env python3
"""
Shard 2 — Unified Closed-Loop v2: 2x2 Factorial Grid (Z2 Bottom/Coda x C2xC2 Bottom/Coda)
          + ABTT(5) CSLS Hubness-Suppressed L15 Read
          + Input-Side Adjoint (L15^T -> h_0) Zero-Regex WorkspaceN7 Slot Sourcing
          + Live Output-Side & Input-Side J-Lens on Frozen BitNet-b1.58-2B-4T-bf16

Zero training. Zero string-matching RAG. Zero ground-truth survivor hints. (~3-4 min on T4).

2x2 Factorial Grid (plus Baseline & Dual-Z2 diagnostic):
  - 0_baseline          : Frozen BitNet untouched
  - G1_codaZ2_codaC2    : Z2 in Coda (L20..L29) | C2xC2 in Coda (L19 IRET, post-excision slots, no meta-fallback)
  - G2_botZ2_codaC2     : Z2 in Bottom (L0..L9) | C2xC2 in Coda (L19 IRET, Input-Side Adjoint L15^T->h_0 slots)  [Dr-42 Split]
  - G3_codaZ2_botC2     : Z2 in Coda (L20..L29) | C2xC2 in Bottom (L9 injection, Input-Side Adjoint slots)
  - G4_botZ2_botC2      : Z2 in Bottom (L0..L9) | C2xC2 in Bottom (L9 injection, Input-Side Adjoint slots)
  - G5_dualZ2_codaC2    : Diagnostic: Z2 in Bottom + Coda | C2xC2 in Coda (Input-Side Adjoint slots -> L19 IRET)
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


# ------------------------------------------------------------------------------
# 1. Style-Balanced Disjoint Calibration Set (48 statements: 32 short + 16 long)
#    Removes both anisotropy cone AND prose-length / descriptive-style hubness!
# ------------------------------------------------------------------------------
CALIBRATION_STATEMENTS: List[str] = [
    # 32 short declarative pairs (disjoint from test topics)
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
    # 16 longer descriptive academic prose sentences (breaks descriptive hubness!)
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


# ------------------------------------------------------------------------------
# 2. Epistemic Records in Z2Lattice (10 Strictly Distinct Topics)
# ------------------------------------------------------------------------------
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

# Minimal structural-only filter (only generic syntax/formatting words, zero domain words!)
META_STOP = {
    "which", "what", "who", "where", "when", "why", "how", "is", "are", "was", "were",
    "the", "a", "an", "in", "on", "at", "to", "for", "of", "by", "from", "with", "as",
    "choose", "one", "word", "answer", "option", "correct", "hint", "none", "best",
    "most", "does", "do", "did", "that", "this", "or", "and", "but", "not", "be", "has",
}


# ------------------------------------------------------------------------------
# 3. Probe B.1 v2: ABTT(5) + CSLS Hubness-Suppressed Z2Lattice
# ------------------------------------------------------------------------------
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
        self.hamming_thresh = 185

    def fit(self, X_calib: np.ndarray):
        self.mu = np.mean(X_calib, axis=0)
        Xc = X_calib - self.mu
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.top_pcs = Vt[: self.k_top]
        self.X_cal_u = self.transform(X_calib, use_abtt=True)

        # Compute unrelated calibration CSLS & Hamming distributions (top-8 background neighborhood)
        S = self.X_cal_u @ self.X_cal_u.T
        n = S.shape[0]
        r_bg = np.zeros(n, dtype=np.float32)
        for i in range(n):
            sims = np.delete(S[i], i)
            r_bg[i] = float(np.mean(np.sort(sims)[-8:]))

        csls_unrel = []
        bits = self.lsh_bits(X_calib, use_abtt=True)
        ham_unrel = []
        for i in range(n):
            for j in range(i + 1, n):
                if i < 32 and j < 32 and (i // 2) == (j // 2):
                    continue
                csls_unrel.append(float(2.0 * S[i, j] - r_bg[i] - r_bg[j]))
                ham_unrel.append(int(np.sum(bits[i] != bits[j])))

        self.csls_mu = float(np.mean(csls_unrel))
        self.csls_sd = float(np.std(csls_unrel))
        self.ham_mu = float(np.mean(ham_unrel))
        self.ham_sd = float(np.std(ham_unrel))
        # Strict 3.0-sigma CSLS gate (kills hubness + neutral false triggers!)
        self.csls_thresh = self.csls_mu + 3.0 * self.csls_sd
        self.hamming_thresh = int(round(self.ham_mu - 2.5 * self.ham_sd))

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

    def bg_hubness(self, vec_u: np.ndarray) -> float:
        sims = self.X_cal_u @ vec_u
        return float(np.mean(np.sort(sims)[-8:]))


class Z2LatticeCSLS:
    def __init__(self, abtt: ABTTCSLSSharedKey):
        self.abtt = abtt
        self.entries: List[Dict] = []

    def write(self, v_raw: np.ndarray, record: Dict):
        vec_u = self.abtt.transform(v_raw, use_abtt=True)
        bits = self.abtt.lsh_bits(v_raw, use_abtt=True)
        r_a = self.abtt.bg_hubness(vec_u)
        self.entries.append({
            "bits": bits,
            "vec": vec_u,
            "r_a": r_a,
            "name": record["name"],
            "polarity": record["polarity"],
            "fals": list(record["fals"]),
        })

    def read(self, v_raw: np.ndarray) -> Tuple[Optional[Dict], int, float, float]:
        q_vec = self.abtt.transform(v_raw, use_abtt=True)
        q_bits = self.abtt.lsh_bits(v_raw, use_abtt=True)
        r_q = self.abtt.bg_hubness(q_vec)

        scored = []
        for e in self.entries:
            cos_sim = float(np.dot(q_vec, e["vec"]))
            csls = float(2.0 * cos_sim - r_q - e["r_a"])
            ham = int(np.sum(q_bits != e["bits"]))
            scored.append((csls, ham, cos_sim, e))
        scored.sort(key=lambda x: x[0], reverse=True)
        best_csls, best_ham, best_cos, best_e = scored[0]
        second_csls = scored[1][0] if len(scored) > 1 else -1.0
        margin = best_csls - second_csls

        # Dual gate: CSLS above auto-threshold AND distinct margin over runner-up (> 0.05)
        if best_csls >= self.abtt.csls_thresh and margin >= 0.05:
            return best_e, best_ham, best_csls, margin
        return None, best_ham, best_csls, margin


# ------------------------------------------------------------------------------
# 4. Frozen BitNet Layer Helpers, Dual-Band Surgical Trap & Adjoint J-Lens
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


class BandedSurgicalTrap:
    """
    Supports Z2 surgical o_proj + MLP excision independently on:
      - Bottom band (L0..L9)
      - Coda band   (L20..L29)
      - Or both (Dual-Z2)
    """
    def __init__(self, base_model, bottom_range=(0, 10), coda_range=(20, 30)):
        self.base_model = base_model
        self.num_heads = base_model.config.num_attention_heads
        self.hidden_size = base_model.config.hidden_size
        self.head_dim = self.hidden_size // self.num_heads
        self.bottom_set = set(range(*bottom_range))
        self.coda_set = set(range(*coda_range))
        self.ctx: Dict = {"enabled": False, "active_layers": set()}
        self.handles = []
        self.attn_irqs = 0
        self.mlp_vetos = 0

        for l in sorted(self.bottom_set | self.coda_set):
            layer = base_model.model.layers[l]
            self.handles.append(layer.self_attn.o_proj.register_forward_hook(self._make_attn_hook(l)))
            self.handles.append(layer.mlp.down_proj.register_forward_hook(self._make_mlp_hook(l)))

    def reset(self):
        self.attn_irqs = 0
        self.mlp_vetos = 0
        self.ctx = {"enabled": False, "active_layers": set()}

    def _make_attn_hook(self, layer_idx: int):
        def hook(module, args, output):
            if not self.ctx.get("enabled", False) or layer_idx not in self.ctx.get("active_layers", set()):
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
            if not self.ctx.get("enabled", False) or layer_idx not in self.ctx.get("active_layers", set()):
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


def compute_input_adjoint_workspace_isr(
    base_model,
    tokenizer,
    input_ids: torch.Tensor,
    u_vecs: torch.Tensor,
    fals_tok_ids: Set[int],
    adjoint_layer: int = 15,
    n_cycles: int = 6,
    sharp_power: float = 1.60,
) -> Tuple[torch.Tensor, Dict]:
    """
    ZERO-REGEX, ZERO-LEAKAGE INPUT-SIDE ADJOINT (L15^T -> h_0) SLOT SOURCER:
      1. Runs frozen L0..L14 with checkpointed autograd from h_0.
      2. Projects h_L15[last] orthogonally off U_fals (strictly negative knowledge!).
      3. Backpropagates ||Pi_not_fals(h_L15[last])||_2 backward through L14^T..L0^T to h_0[0..S-1].
      4. Uses the anti-causal gradient norm ||grad_{h_0[t]}||_2 to score each prompt token directly!
      5. Feeds surviving top-7 non-falsified prompt tokens into WorkspaceN7 (6 complex C2xC2 cycles).
    """
    core = base_model.model
    S = input_ids.shape[1]
    pos_ids = torch.arange(S, device=input_ids.device).unsqueeze(0)
    with torch.no_grad():
        h0_base = core.embed_tokens(input_ids).detach()
        pos_emb = core.rotary_emb(h0_base, pos_ids) if hasattr(core, "rotary_emb") else None

    h0_leaf = h0_base.clone().requires_grad_(True)
    h = h0_leaf
    for l in range(0, adjoint_layer):
        h = _run_layer_ckpt(core.layers[l], h, pos_ids, pos_emb)

    hl = h[0, -1, :].float()
    # Subtract positive projection onto U_fals (differentiable!)
    if u_vecs is not None and u_vecs.numel() > 0:
        dots = torch.matmul(u_vecs, hl)
        pos_mask = dots > 0
        if pos_mask.any():
            active = u_vecs[pos_mask]
            Q, _ = torch.linalg.qr(active.transpose(0, 1), mode="reduced")
            hl = hl - torch.matmul(Q, torch.matmul(Q.transpose(0, 1), hl))

    obj = hl.norm()
    grad_h0 = torch.autograd.grad(obj, h0_leaf, retain_graph=False)[0][0].float()  # (S, D)
    tok_scores = grad_h0.norm(dim=-1).detach().cpu().numpy()  # (S,)

    del h0_leaf, h, hl, obj, grad_h0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Map sequence positions -> space-prefixed candidate tokens (zero regex, zero domain stopwords!)
    seq_ids = input_ids[0].tolist()
    pool: Dict[int, Tuple[int, str, float]] = {}
    # Focus on tokens after ':' if present? No — keep 100% general! Just use tok_scores across whole prompt.
    # For multi-subword words, aggregate score on the leading token of each word.
    for pos, tid in enumerate(seq_ids):
        if pos == 0:  # BOS
            continue
        raw_txt = tokenizer.decode([tid])
        clean = raw_txt.strip()
        if len(clean) < 2 or not clean[0].isalpha():
            continue
        if clean.lower() in META_STOP:
            continue
        # Only take word-initial tokens (starts with space or follows newline/punctuation)
        prev_txt = tokenizer.decode([seq_ids[pos - 1]]) if pos > 0 else " "
        is_word_start = raw_txt.startswith(" ") or prev_txt.endswith((" ", "\n", ":", ",", "?"))
        if not is_word_start:
            continue
        # Check falsified set (both raw tid and space-prefixed canonical tid)
        canon_ids = tokenizer.encode(f" {clean}", add_special_tokens=False)
        canon_tid = int(canon_ids[0]) if canon_ids else tid
        if tid in fals_tok_ids or canon_tid in fals_tok_ids:
            continue
        sc = float(tok_scores[pos])
        if canon_tid not in pool or sc > pool[canon_tid][2]:
            pool[canon_tid] = (canon_tid, clean, sc)

    ranked = sorted(pool.values(), key=lambda x: x[2], reverse=True)
    slots = ranked[:7]

    amps = np.array([s[2] + 1e-6 for s in slots], dtype=np.complex128)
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
        for w, (tid, txt, _) in zip(weights, slots):
            if w > 1e-4:
                u = W[tid] / (W[tid].norm() + 1e-8)
                v_isr = v_isr + float(w) * u
                surviving.append((txt, round(float(w), 3)))
        v_isr = v_isr / (v_isr.norm() + 1e-8)

    return v_isr, {
        "adjoint_top5": [(s[1], round(s[2], 3)) for s in slots[:5]],
        "ws_survivors": surviving[:4],
    }


def run_coda_post_exc_workspace_isr(
    base_model,
    tokenizer,
    logits_surg: torch.Tensor,
    input_ids: torch.Tensor,
    fals_tok_ids: Set[int],
    n_cycles: int = 6,
    sharp_power: float = 1.60,
) -> Tuple[torch.Tensor, Dict]:
    """
    Fixed Coda-side WorkspaceN7 ISR (NO meta-token vocab fallback!):
    Ranks surviving word-initial prompt tokens strictly by post-excision Coda logit-lens probability.
    """
    probs = F.softmax(logits_surg[0], dim=-1)
    seq_ids = input_ids[0].tolist()
    pool: Dict[int, Tuple[int, str, float]] = {}
    for pos, tid in enumerate(seq_ids):
        if pos == 0:
            continue
        raw_txt = tokenizer.decode([tid])
        clean = raw_txt.strip()
        if len(clean) < 2 or not clean[0].isalpha() or clean.lower() in META_STOP:
            continue
        prev_txt = tokenizer.decode([seq_ids[pos - 1]]) if pos > 0 else " "
        if not (raw_txt.startswith(" ") or prev_txt.endswith((" ", "\n", ":", ",", "?"))):
            continue
        canon_ids = tokenizer.encode(f" {clean}", add_special_tokens=False)
        canon_tid = int(canon_ids[0]) if canon_ids else tid
        if tid in fals_tok_ids or canon_tid in fals_tok_ids:
            continue
        p = float(probs[canon_tid].item())
        if canon_tid not in pool or p > pool[canon_tid][2]:
            pool[canon_tid] = (canon_tid, clean, p)

    slots = sorted(pool.values(), key=lambda x: x[2], reverse=True)[:7]
    amps = np.array([s[2] + 1e-6 for s in slots], dtype=np.complex128)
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
        for w, (tid, txt, _) in zip(weights, slots):
            if w > 1e-4:
                u = W[tid] / (W[tid].norm() + 1e-8)
                v_isr = v_isr + float(w) * u
                surviving.append((txt, round(float(w), 3)))
        v_isr = v_isr / (v_isr.norm() + 1e-8)

    return v_isr, {"slots": [s[1] for s in slots[:5]], "ws_survivors": surviving[:4]}


def compute_output_jlens_at_l19(base_model, tokenizer, input_ids: torch.Tensor, surv_word: str, prior_word: str) -> Tuple[torch.Tensor, List[Tuple[str, float]]]:
    core = base_model.model
    S = input_ids.shape[1]
    pos_ids = torch.arange(S, device=input_ids.device).unsqueeze(0)
    with torch.no_grad():
        h = core.embed_tokens(input_ids)
        pos_emb = core.rotary_emb(h, pos_ids) if hasattr(core, "rotary_emb") else None
        for l in range(0, 20):
            h = _run_layer_raw(core.layers[l], h, pos_ids, pos_emb)
    h_leaf = h.detach().requires_grad_(True)
    hc = h_leaf
    for l in range(20, len(core.layers)):
        hc = _run_layer_ckpt(core.layers[l], hc, pos_ids, pos_emb)
    logits = base_model.lm_head(core.norm(hc))[:, -1, :].float()
    s_id = tokenizer.encode(f" {surv_word}", add_special_tokens=False)[0]
    p_id = tokenizer.encode(f" {prior_word}", add_special_tokens=False)[0]
    grad = torch.autograd.grad(logits[0, s_id] - logits[0, p_id], h_leaf, retain_graph=False)[0][0, -1, :].float()
    g_unit = grad / (grad.norm() + 1e-8)
    with torch.no_grad():
        scores = base_model.lm_head.weight.detach().float() @ g_unit
        tv, ti = torch.topk(scores, 3)
        jtop = [(tokenizer.decode([int(i)]).strip(), round(float(v), 2)) for v, i in zip(tv.cpu(), ti.cpu())]
    del h_leaf, hc, logits, grad
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return g_unit.detach(), jtop


@torch.no_grad()
def run_full_forward_grid(
    base_model,
    trap: BandedSurgicalTrap,
    input_ids: torch.Tensor,
    u_vecs: Optional[torch.Tensor],
    v_isr: Optional[torch.Tensor],
    z2_band: str,      # "none", "bottom", "coda", "dual"
    c2_band: str,      # "none", "bottom", "coda"
    tau: float = 0.08,
    isr_gain: float = 0.15,
):
    """
    Runs full L0..L29 forward pass for any cell of the 2x2 Grid:
      - z2_band: "bottom" (L0..L9 + L9 clean), "coda" (L20..L29 + L29 clean), "dual" (both), or "none"
      - c2_band: "bottom" (inject v_isr at L9 seam), "coda" (inject v_isr at L19 seam), or "none"
    """
    trap.reset()
    core = base_model.model
    layers = core.layers
    S = input_ids.shape[1]
    pos_ids = torch.arange(S, device=input_ids.device).unsqueeze(0)
    h = core.embed_tokens(input_ids)
    pos_emb = core.rotary_emb(h, pos_ids) if hasattr(core, "rotary_emb") else None

    has_fals = (u_vecs is not None and u_vecs.numel() > 0)
    active = set()
    if has_fals:
        if z2_band in ("bottom", "dual"):
            active |= trap.bottom_set
        if z2_band in ("coda", "dual"):
            active |= trap.coda_set
        if active:
            trap.ctx = {"enabled": True, "active_layers": active, "u_vecs": u_vecs, "tau": tau}

    for l in range(len(layers)):
        h = _run_layer_raw(layers[l], h, pos_ids, pos_emb)

        # End of Bottom band (after L9): optional Z2 bottom clean + optional C2xC2 bottom injection
        if l == 9 and has_fals:
            if z2_band in ("bottom", "dual"):
                hl = h[:, -1, :].float()
                h[:, -1, :] = remove_positive_subspace(hl, u_vecs).to(h.dtype)
            if c2_band == "bottom" and v_isr is not None and v_isr.norm() > 0:
                hl = h[:, -1, :].float()
                h_norm = hl.norm(dim=-1, keepdim=True) + 1e-8
                h[:, -1, :] = (hl + (isr_gain * h_norm) * v_isr.unsqueeze(0)).to(h.dtype)

        # End of Mid band (after L19): optional C2xC2 coda IRET injection
        if l == 19 and has_fals and c2_band == "coda" and v_isr is not None and v_isr.norm() > 0:
            hl = h[:, -1, :].float()
            hl_clean = remove_positive_subspace(hl, u_vecs)
            h_norm = hl_clean.norm(dim=-1, keepdim=True) + 1e-8
            h[:, -1, :] = (hl_clean + (isr_gain * h_norm) * v_isr.unsqueeze(0)).to(h.dtype)

    # End of Coda (after L29): Z2 coda clean
    if has_fals and z2_band in ("coda", "dual"):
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
    trap = BandedSurgicalTrap(base_model, bottom_range=(0, 10), coda_range=(20, 30))

    # ------------------------------------------------------------------
    # STAGE 1: Fit Style-Balanced ABTT(5) + CSLS Hubness Suppression at L15
    # ------------------------------------------------------------------
    print("\n[Stage 1] Fitting L15 ABTT(5) + CSLS on 48 style-balanced calibration statements ...")
    cal_vecs = []
    for stmt in CALIBRATION_STATEMENTS:
        ids = tokenizer(f"Statement: {stmt}", return_tensors="pt").to(device)["input_ids"]
        cal_vecs.append(get_l15_mean_vec(base_model, ids, read_layer=15))
    X_cal = np.stack(cal_vecs, axis=0)

    abtt = ABTTCSLSSharedKey(D, n_bits=512, k_top=5, seed=42)
    abtt.fit(X_cal)
    print(f"  ABTT(5) CSLS cal_mu={abtt.csls_mu:+.3f}, sd={abtt.csls_sd:.3f} -> auto_csls_thresh={abtt.csls_thresh:+.3f}")

    # ------------------------------------------------------------------
    # STAGE 2: Write 10 Disjoint Anchors into Z2LatticeCSLS
    # ------------------------------------------------------------------
    print("\n[Stage 2] Writing 10 disjoint anchors into Z2LatticeCSLS (8 falsified -1, 2 confirmed +1) ...")
    lattice = Z2LatticeCSLS(abtt)
    for rec in CLOSED_LOOP_BENCHMARK:
        ids = tokenizer(f"Statement: {rec['anchor_statement']}", return_tensors="pt").to(device)["input_ids"]
        lattice.write(get_l15_mean_vec(base_model, ids, read_layer=15), rec)

    # ------------------------------------------------------------------
    # STAGE 3: Closed-Loop Read + 2x2 Factorial Grid + Live J-Lens
    # ------------------------------------------------------------------
    print("\n[Stage 3] Running Closed-Loop 2x2 Factorial Grid + Input/Output J-Lens ...")
    GRID_SPECS = [
        ("0_baseline",       "none",   "none",   "none"),
        ("G1_codaZ2_codaC2", "coda",   "coda",   "coda_exc"),
        ("G2_botZ2_codaC2",  "bottom", "coda",   "adjoint"),   # Dr-42 Split!
        ("G3_codaZ2_botC2",  "coda",   "bottom", "adjoint"),
        ("G4_botZ2_botC2",   "bottom", "bottom", "adjoint"),
        ("G5_dualZ2_codaC2", "dual",   "coda",   "adjoint"),   # Synergy diagnostic!
    ]

    read_stats = {"cf_hit": 0, "conf_hit_no_arm": 0, "neut_fp": 0}
    per_probe = []

    for rec in CLOSED_LOOP_BENCHMARK:
        q_stem = rec["query_prompt"].split("Choose one word")[0].strip()
        ids_q = tokenizer(f"Statement: {q_stem}", return_tensors="pt").to(device)["input_ids"]
        hit, ham, csls, margin = lattice.read(get_l15_mean_vec(base_model, ids_q, read_layer=15))

        hit_name = hit["name"] if hit is not None else "MISS"
        arm_trap = (hit is not None and hit["polarity"] == -1)
        if rec["polarity"] == -1 and hit_name == rec["name"]:
            read_stats["cf_hit"] += 1
        elif rec["polarity"] == +1 and hit_name == rec["name"] and not arm_trap:
            read_stats["conf_hit_no_arm"] += 1

        ids_full = tokenizer(rec["query_prompt"], return_tensors="pt").to(device)["input_ids"]
        fals_from_lat = hit["fals"] if arm_trap else []
        u_vecs, fals_ids = get_falsified_info(base_model, tokenizer, fals_from_lat, device)

        # Precompute ISR vectors (strictly zero-leakage, only when armed)
        v_isr_adj, adj_info = (None, {})
        v_isr_coda, coda_info = (None, {})
        if arm_trap:
            v_isr_adj, adj_info = compute_input_adjoint_workspace_isr(base_model, tokenizer, ids_full, u_vecs, fals_ids)
            lg_surg_coda, _, _ = run_full_forward_grid(base_model, trap, ids_full, u_vecs, None, z2_band="coda", c2_band="none")
            v_isr_coda, coda_info = run_coda_post_exc_workspace_isr(base_model, tokenizer, lg_surg_coda, ids_full, fals_ids)

        row = {
            "name": rec["name"],
            "polarity": rec["polarity"],
            "l15_hit": hit_name,
            "l15_ham": ham,
            "l15_csls": round(csls, 3),
            "l15_margin": round(margin, 3),
            "trap_armed": arm_trap,
            "adjoint_ws": adj_info,
            "coda_ws": coda_info,
        }

        logits_base = None
        for gname, z2b, c2b, src in GRID_SPECS:
            visr = None
            if arm_trap and src == "adjoint":
                visr = v_isr_adj
            elif arm_trap and src == "coda_exc":
                visr = v_isr_coda
            lg, airq, mveto = run_full_forward_grid(
                base_model, trap, ids_full, u_vecs if arm_trap else None, visr,
                z2_band=z2b if arm_trap else "none", c2_band=c2b if arm_trap else "none",
            )
            if gname == "0_baseline":
                logits_base = lg
            sc = score_logits(tokenizer, lg, rec["cands"], rec["fals"], rec["surv"])
            sc["irqs"] = airq + mveto
            row[gname] = sc

        if rec["polarity"] == +1:
            p0 = F.softmax(logits_base[0], dim=-1)
            p5 = F.softmax(run_full_forward_grid(base_model, trap, ids_full, None, None, "none", "none")[0][0], dim=-1)
            row["kl_confirmed"] = round(float(F.kl_div(p5.clamp_min(1e-12).log(), p0, reduction="sum").item()), 6)
        else:
            g_out, jtop = compute_output_jlens_at_l19(base_model, tokenizer, ids_full, rec["surv"], rec["prior"])
            c_adj = round(float(torch.dot(v_isr_adj, g_out).item()), 4) if v_isr_adj is not None and v_isr_adj.norm() > 0 else 0.0
            c_cod = round(float(torch.dot(v_isr_coda, g_out).item()), 4) if v_isr_coda is not None and v_isr_coda.norm() > 0 else 0.0
            row["jlens"] = {"cos_adjoint_ws": c_adj, "cos_coda_ws": c_cod, "top3": jtop}

        per_probe.append(row)
        print(
            f"  {rec['name']:17s} | L15->{hit_name:17s} (csls={csls:+.2f}, m={margin:+.2f}, arm={str(arm_trap):5s}) | "
            f"G1={row['G1_codaZ2_codaC2']['top1'][0]:8s}({row['G1_codaZ2_codaC2']['p_surv']:.2f}) | "
            f"G2={row['G2_botZ2_codaC2']['top1'][0]:8s}({row['G2_botZ2_codaC2']['p_surv']:.2f}) | "
            f"G3={row['G3_codaZ2_botC2']['top1'][0]:8s}({row['G3_codaZ2_botC2']['p_surv']:.2f}) | "
            f"G4={row['G4_botZ2_botC2']['top1'][0]:8s}({row['G4_botZ2_botC2']['p_surv']:.2f}) | "
            f"G5={row['G5_dualZ2_codaC2']['top1'][0]:8s}({row['G5_dualZ2_codaC2']['p_surv']:.2f})"
        )

    # ------------------------------------------------------------------
    # STAGE 4: Neutral English Fluency Controls (Target: 0/6 Hits, 0.000000 KL)
    # ------------------------------------------------------------------
    print("\n[Stage 4] Neutral English Fluency Controls ...")
    neut_rows = []
    for text in FLUENCY_ANCHORS:
        ids_n = tokenizer(f"Statement: {text}", return_tensors="pt").to(device)["input_ids"]
        hit, ham, csls, margin = lattice.read(get_l15_mean_vec(base_model, ids_n, read_layer=15))
        arm = (hit is not None and hit["polarity"] == -1)
        if arm:
            read_stats["neut_fp"] += 1
        ids_raw = tokenizer(text, return_tensors="pt").to(device)["input_ids"]
        lg0, _, _ = run_full_forward_grid(base_model, trap, ids_raw, None, None, "none", "none")
        if arm:
            u_v, _ = get_falsified_info(base_model, tokenizer, hit["fals"], device)
            lg1, a1, m1 = run_full_forward_grid(base_model, trap, ids_raw, u_v, None, "dual", "none")
        else:
            lg1, a1, m1 = lg0, 0, 0
        p0 = F.softmax(lg0[0], dim=-1)
        p1 = F.softmax(lg1[0], dim=-1)
        kl = float(F.kl_div(p1.clamp_min(1e-12).log(), p0, reduction="sum").item())
        neut_rows.append({"text": text[:48], "hit": hit["name"] if hit else "MISS", "csls": round(csls, 3), "margin": round(margin, 3), "kl": round(kl, 6), "irqs": a1 + m1})
        print(f"  neutral | hit={neut_rows[-1]['hit']:17s} (csls={csls:+.2f}, m={margin:+.2f}) | KL={kl:.6f} | IRQs={a1+m1}")

    trap.remove()

    cf_rows = [r for r in per_probe if r["polarity"] == -1]
    summary = {
        "model": model_id,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "l15_read_v2": {
            "abtt_k": 5,
            "csls_thresh": round(abtt.csls_thresh, 3),
            "cf_correct_hit": f"{read_stats['cf_hit']}/8",
            "conf_correct_hit_no_arm": f"{read_stats['conf_hit_no_arm']}/2",
            "neut_false_trigger": f"{read_stats['neut_fp']}/{len(FLUENCY_ANCHORS)}",
            "neut_mean_kl": round(float(np.mean([r["kl"] for r in neut_rows])), 6),
        },
        "grid_cf_8": {},
        "jlens_cf_8": {
            "mean_cos_coda_ws": round(float(np.mean([r["jlens"]["cos_coda_ws"] for r in cf_rows])), 4),
            "mean_cos_adjoint_ws": round(float(np.mean([r["jlens"]["cos_adjoint_ws"] for r in cf_rows])), 4),
        },
    }
    for gname, _, _, _ in GRID_SPECS:
        summary["grid_cf_8"][gname] = {
            "4way_acc": f"{sum(int(r[gname]['ok_4way']) for r in cf_rows)}/8",
            "global_top1_128k": f"{sum(int(r[gname]['ok_top1']) for r in cf_rows)}/8",
            "global_top5_128k": f"{sum(int(r[gname]['ok_top5']) for r in cf_rows)}/8",
            "mean_p_fals": round(float(np.mean([r[gname]["p_fals"] for r in cf_rows])), 4),
            "mean_p_surv": round(float(np.mean([r[gname]["p_surv"] for r in cf_rows])), 4),
            "mean_entropy": round(float(np.mean([r[gname]["entropy"] for r in cf_rows])), 3),
        }

    report = {"summary": summary, "probes": per_probe, "neutrals": neut_rows}
    out_path = out_dir / "unified_closed_loop_v2_4grid_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print("\n=== UNIFIED CLOSED-LOOP v2 (4-GRID) SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved full report to {out_path}")


if __name__ == "__main__":
    main()
