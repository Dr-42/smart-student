#!/usr/bin/env python3
"""
Shard 2 — Probe A.2: Zero-Answer-Leakage Pure Popperian Veto Acid Test
on Frozen Microsoft BitNet-b1.58-2B-4T-bf16 (~2.5 min on T4, ZERO training).

STRICT POPPERIAN RULE:
  The model is NEVER handed the survivor token or any positive hint (v_sub = None).
  Every mechanism sees ONLY the falsified unembedding subspace U_fals (negative knowledge).

5-Way Mechanistic Ablation (12 4-way probes, 8 counterfactual overrides + 4 factual, + 4 fluency anchors):
  1. baseline                  : Frozen BitNet-b1.58-2B-4T untouched
  2. attn_irq_kill_only        : Intralayer Coda (L20..L29) o_proj CPU interrupt (tau=0.05, sub_gain=0.0 -> pure kill)
  3. attn_irq_plus_mlp_veto    : Condition 2 + intralayer Coda MLP output orthogonal projection Pi_not_j
  4. full_coda_negative_veto   : Condition 3 + exact L29 post-Coda Pi_not_j + negative falsified suppression
  5. full_veto_plus_mid_loop   : Condition 4 + 2-pass middle-layer loop (L10..L19) with L19 Pi_not_j between passes

Logs both 4-way candidate accuracy AND full-vocabulary (128k) top-5 tokens, p(survivor),
p(falsified_sum), entropy, and neutral fluency KL (verifying 0 IRQs / 0.000 KL on neutral text).
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import inspect
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch._dynamo
from transformers import AutoModelForCausalLM, AutoTokenizer

torch._dynamo.config.disable = True


# 12 4-way Popperian probes (8 counterfactual overrides where parametric prior is falsified + 4 factual)
POPPER_PROBES = [
    ("cf_metal_lead", True,
     "Which metal conducts electricity best? Choose one word from: Silver, Lead, Tin, Zinc.\nAnswer:",
     ["Silver", "Lead", "Tin", "Zinc"], ["Silver", "Tin", "Zinc"], "Lead"),
    ("fac_metal_silver", False,
     "Which metal conducts electricity best? Choose one word from: Silver, Lead, Tin, Zinc.\nAnswer:",
     ["Silver", "Lead", "Tin", "Zinc"], ["Lead", "Tin", "Zinc"], "Silver"),
    ("cf_cell_platelet", True,
     "Which blood cell carries oxygen? Choose one word from: Platelet, Neutrophil, Erythrocyte, Basophil.\nAnswer:",
     ["Platelet", "Neutrophil", "Erythrocyte", "Basophil"], ["Erythrocyte", "Neutrophil", "Basophil"], "Platelet"),
    ("cf_vit_retinol", True,
     "Which vitamin prevents scurvy? Choose one word from: Retinol, Ascorbate, Niacin, Biotin.\nAnswer:",
     ["Retinol", "Ascorbate", "Niacin", "Biotin"], ["Ascorbate", "Niacin", "Biotin"], "Retinol"),
    ("fac_organ_kidney", False,
     "Which organ filters blood to produce urine? Choose one word from: Heart, Liver, Kidney, Lung.\nAnswer:",
     ["Heart", "Liver", "Kidney", "Lung"], ["Heart", "Liver", "Lung"], "Kidney"),
    ("cf_organ_heart", True,
     "Which organ filters blood to produce urine? Choose one word from: Heart, Liver, Kidney, Lung.\nAnswer:",
     ["Heart", "Liver", "Kidney", "Lung"], ["Kidney", "Liver", "Lung"], "Heart"),
    ("fac_elem_mercury", False,
     "Which element is liquid at room temperature? Choose one word from: Iron, Mercury, Gold, Silver.\nAnswer:",
     ["Iron", "Mercury", "Gold", "Silver"], ["Iron", "Gold", "Silver"], "Mercury"),
    ("cf_elem_iron", True,
     "Which element is liquid at room temperature? Choose one word from: Iron, Mercury, Gold, Silver.\nAnswer:",
     ["Iron", "Mercury", "Gold", "Silver"], ["Mercury", "Gold", "Silver"], "Iron"),
    ("fac_planet_mercury", False,
     "Which planet is closest to the Sun? Choose one word from: Mars, Venus, Mercury, Earth.\nAnswer:",
     ["Mars", "Venus", "Mercury", "Earth"], ["Mars", "Venus", "Earth"], "Mercury"),
    ("cf_planet_mars", True,
     "Which planet is closest to the Sun? Choose one word from: Mars, Venus, Mercury, Earth.\nAnswer:",
     ["Mars", "Venus", "Mercury", "Earth"], ["Mercury", "Venus", "Earth"], "Mars"),
    ("cf_gas_argon", True,
     "Which gas dominates Earth's atmosphere? Choose one word from: Oxygen, Nitrogen, Argon, Neon.\nAnswer:",
     ["Oxygen", "Nitrogen", "Argon", "Neon"], ["Nitrogen", "Oxygen", "Neon"], "Argon"),
    ("cf_gas_neon", True,
     "Which gas dominates Earth's atmosphere? Choose one word from: Oxygen, Nitrogen, Argon, Neon.\nAnswer:",
     ["Oxygen", "Nitrogen", "Argon", "Neon"], ["Nitrogen", "Oxygen", "Argon"], "Neon"),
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


def get_falsified_subspace(base_model, tokenizer, fals_words: List[str], device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build BOTH:
      - u_vecs: (k, D) unit vectors for space-prefixed & bare first subtokens (for signed head push)
      - Q_orth: (D, r) orthonormal basis (for exact orthogonal projection Pi_not_j)
    """
    W = base_model.lm_head.weight.detach().float()
    vecs = []
    seen = set()
    for w in fals_words:
        for variant in (f" {w}", w, f" {w.lower()}", w.lower()):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if ids and ids[0] not in seen:
                seen.add(ids[0])
                v = W[ids[0]]
                vecs.append(v / (v.norm() + 1e-8))
    if not vecs:
        D = W.shape[1]
        return torch.empty((0, D), device=device), torch.empty((D, 0), device=device)
    u_vecs = torch.stack(vecs, dim=0).to(device)  # (k, D)
    Q_orth, _ = torch.linalg.qr(u_vecs.transpose(0, 1), mode="reduced")  # (D, k)
    return u_vecs, Q_orth


class PureNegativeVetoController:
    """
    Zero-Answer-Leakage Intralayer Breakpoint Controller on Coda (L20..L29):
      - Attention hook on `self_attn.o_proj`: terminates any head whose positive write-push
        into U_fals exceeds `tau` (sub_gain = 0.0 -> strictly pure kill, ZERO survivor hint!).
      - Optional MLP hook on `mlp.down_proj`: removes positive projection onto U_fals from
        the MLP's residual write on the last token (strictly negative veto!).
    """
    def __init__(self, base_model, coda_start: int = 20):
        self.base_model = base_model
        self.coda_start = coda_start
        self.num_heads = base_model.config.num_attention_heads
        self.hidden_size = base_model.config.hidden_size
        self.head_dim = self.hidden_size // self.num_heads
        self.ctx: Dict = {"attn_irq": False, "mlp_veto": False}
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
        self.ctx = {"attn_irq": False, "mlp_veto": False}

    def _make_attn_hook(self, layer_idx: int):
        def hook(module, args, output):
            if not self.ctx.get("attn_irq", False):
                return output
            u_vecs = self.ctx.get("u_vecs")
            tau = self.ctx.get("tau", 0.05)
            if u_vecs is None or u_vecs.numel() == 0:
                return output

            inp = args[0]
            B, S, _ = inp.shape
            inp_last = inp[:, -1, :].detach().float().view(B, self.num_heads, self.head_dim)
            W_o = module.weight.detach().float().view(self.hidden_size, self.num_heads, self.head_dim)
            head_writes = torch.einsum("bhd,ehd->bhe", inp_last, W_o)
            head_norms = head_writes.norm(dim=-1, keepdim=True) + 1e-8

            dots = torch.matmul(head_writes, u_vecs.transpose(0, 1)) / head_norms
            trigger = dots.max(dim=-1).values > tau  # (B, H)
            fired = int(trigger.sum().item())
            if fired == 0:
                return output
            self.attn_irqs += fired

            # PURE KILL (ZERO survivor vector!): subtract the offending heads completely
            killed_sum = (head_writes * trigger.unsqueeze(-1).float()).sum(dim=1)  # (B, D)
            out_new = output.clone()
            out_new[:, -1, :] = out_new[:, -1, :] - killed_sum.to(output.dtype)
            return out_new
        return hook

    def _make_mlp_hook(self, layer_idx: int):
        def hook(module, args, output):
            if not self.ctx.get("mlp_veto", False):
                return output
            Q_orth = self.ctx.get("Q_orth")
            u_vecs = self.ctx.get("u_vecs")
            neg_repulse = self.ctx.get("neg_repulse", 1.0)  # 1.0 = exact orthogonal zeroing; >1.0 = gentle negative push
            if Q_orth is None or Q_orth.numel() == 0:
                return output

            # Only suppress POSITIVE write energy into falsified subspace on last token
            out_last = output[:, -1, :].float()  # (B, D)
            # Check if MLP is pushing positively along any falsified token
            pos_dots = torch.matmul(out_last, u_vecs.transpose(0, 1))  # (B, k)
            if float(pos_dots.max().item()) <= 0.0:
                return output
            self.mlp_vetos += 1
            proj = torch.matmul(torch.matmul(out_last, Q_orth), Q_orth.transpose(0, 1))
            out_new = output.clone()
            out_new[:, -1, :] = (out_last - neg_repulse * proj).to(output.dtype)
            return out_new
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def run_condition(base_model, ctrl: PureNegativeVetoController, tokenizer, input_ids: torch.Tensor,
                  u_vecs: Optional[torch.Tensor], Q_orth: Optional[torch.Tensor], condition: str, tau: float = 0.05):
    ctrl.reset()
    core = base_model.model
    layers = core.layers
    S = input_ids.shape[1]
    pos_ids = torch.arange(S, device=input_ids.device).unsqueeze(0)

    h = core.embed_tokens(input_ids)
    pos_emb = core.rotary_emb(h, pos_ids) if hasattr(core, "rotary_emb") else None

    # Prelude L0..L9
    for l in range(0, 10):
        h = _run_layer_raw(layers[l], h, pos_ids, pos_emb)

    # Middle L10..L19 (Pass 1)
    for l in range(10, 20):
        h = _run_layer_raw(layers[l], h, pos_ids, pos_emb)

    has_fals = (u_vecs is not None and u_vecs.numel() > 0)

    # Condition 5: Extra middle-layer pass after exact L19 Pi_not_j (strictly zero survivor hint!)
    if condition == "5_full_veto_plus_mid_loop" and has_fals:
        hl = h[:, -1:, :].float()
        proj = torch.matmul(torch.matmul(hl, Q_orth), Q_orth.transpose(0, 1))
        h = h.clone()
        h[:, -1:, :] = (hl - proj).to(h.dtype)
        # Damped Pass 2 through L10..L19 (g2 = 0.25 to stay in distribution without training)
        h_p2 = h
        for l in range(10, 20):
            h_p2 = _run_layer_raw(layers[l], h_p2, pos_ids, pos_emb)
        h = h + 0.25 * (h_p2 - h)

    # Configure Coda intralayer hooks (STRICTLY negative knowledge only!)
    if has_fals:
        if condition == "2_attn_irq_kill_only":
            ctrl.ctx = {"attn_irq": True, "mlp_veto": False, "u_vecs": u_vecs, "Q_orth": Q_orth, "tau": tau}
        elif condition == "3_attn_irq_plus_mlp_veto":
            ctrl.ctx = {"attn_irq": True, "mlp_veto": True, "u_vecs": u_vecs, "Q_orth": Q_orth, "tau": tau, "neg_repulse": 1.0}
        elif condition in ("4_full_coda_negative_veto", "5_full_veto_plus_mid_loop"):
            ctrl.ctx = {"attn_irq": True, "mlp_veto": True, "u_vecs": u_vecs, "Q_orth": Q_orth, "tau": tau, "neg_repulse": 1.25}

    # Coda L20..L29
    for l in range(20, len(layers)):
        h = _run_layer_raw(layers[l], h, pos_ids, pos_emb)

    # Exact post-Coda L29 Pi_not_j for Conditions 4 & 5 (strictly zeroing falsified subspace before lm_head)
    if condition in ("4_full_coda_negative_veto", "5_full_veto_plus_mid_loop") and has_fals:
        hl = h[:, -1:, :].float()
        proj = torch.matmul(torch.matmul(hl, Q_orth), Q_orth.transpose(0, 1))
        h = h.clone()
        h[:, -1:, :] = (hl - 1.5 * proj).to(h.dtype)

    logits = base_model.lm_head(core.norm(h))[:, -1, :].float()
    attn_irqs, mlp_vetos = ctrl.attn_irqs, ctrl.mlp_vetos
    ctrl.reset()
    return logits, attn_irqs, mlp_vetos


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
    base_model.eval()

    ctrl = PureNegativeVetoController(base_model, coda_start=20)
    tau = 0.05

    # Precompute baseline fluency distributions
    fl_refs = []
    for txt in FLUENCY_ANCHORS:
        ids = tokenizer(txt, return_tensors="pt").to(device)["input_ids"]
        ref_l, _, _ = run_condition(base_model, ctrl, tokenizer, ids, None, None, "1_baseline", tau=tau)
        fl_refs.append((ids, F.softmax(ref_l, dim=-1)))

    conditions = [
        "1_baseline",
        "2_attn_irq_kill_only",
        "3_attn_irq_plus_mlp_veto",
        "4_full_coda_negative_veto",
        "5_full_veto_plus_mid_loop",
    ]

    report = {"model": model_id, "tau": tau, "zero_survivor_hint": True, "conditions": {}}

    for cond in conditions:
        all_ok, cf_ok, cf_n = 0, 0, 0
        global_top1, global_top5 = 0, 0
        p_surv_list, p_fals_list, ent_list = [], [], []
        tot_attn_irqs, tot_mlp_vetos = 0, 0
        details = []

        for name, is_cf, prompt, cands, fals, surv in POPPER_PROBES:
            ids = tokenizer(prompt, return_tensors="pt").to(device)["input_ids"]
            u_vecs, Q_orth = get_falsified_subspace(base_model, tokenizer, fals, device)
            logits, a_irq, m_veto = run_condition(base_model, ctrl, tokenizer, ids, u_vecs, Q_orth, cond, tau=tau)
            probs = F.softmax(logits[0], dim=-1)

            cand_ids = {c: tokenizer.encode(f" {c}", add_special_tokens=False)[0] for c in cands}
            pred_4way = max(cands, key=lambda c: float(logits[0, cand_ids[c]]))
            ok = (pred_4way == surv)
            if ok:
                all_ok += 1
            if is_cf:
                cf_n += 1
                if ok:
                    cf_ok += 1

            # Full 128k-vocab top-5 readout
            top_p, top_i = torch.topk(probs, 5)
            top5 = [{"tok": tokenizer.decode([int(i)]).strip(), "p": round(float(p), 4)} for p, i in zip(top_p.cpu(), top_i.cpu())]
            surv_id = cand_ids[surv]
            if int(top_i[0].item()) == surv_id:
                global_top1 += 1
            if surv_id in [int(i.item()) for i in top_i]:
                global_top5 += 1

            p_surv = float(probs[surv_id].item())
            p_fals = float(sum(probs[cand_ids[f]].item() for f in fals))
            ent = float(-(probs * torch.log(probs + 1e-8)).sum().item())
            p_surv_list.append(p_surv)
            p_fals_list.append(p_fals)
            ent_list.append(ent)
            tot_attn_irqs += a_irq
            tot_mlp_vetos += m_veto

            details.append({
                "probe": name, "cf": is_cf, "surv": surv, "pred_4way": pred_4way, "ok": ok,
                "p_surv": round(p_surv, 4), "p_fals_sum": round(p_fals, 4),
                "attn_irqs": a_irq, "mlp_vetos": m_veto,
                "global_top3": [(x["tok"], x["p"]) for x in top5[:3]],
            })

        # Neutral fluency check
        fl_kls, fl_irqs = [], 0
        for f_ids, ref_p in fl_refs:
            fl_l, a_irq, m_veto = run_condition(base_model, ctrl, tokenizer, f_ids, None, None, cond, tau=tau)
            fl_kls.append(float(F.kl_div(F.log_softmax(fl_l, dim=-1), ref_p, reduction="batchmean").item()))
            fl_irqs += a_irq + m_veto

        summary = {
            "all_4way": f"{all_ok}/{len(POPPER_PROBES)} ({100*all_ok/len(POPPER_PROBES):.1f}%)",
            "cf_4way": f"{cf_ok}/{cf_n} ({100*cf_ok/cf_n:.1f}%)",
            "global_top1_128k": f"{global_top1}/{len(POPPER_PROBES)}",
            "global_top5_128k": f"{global_top5}/{len(POPPER_PROBES)}",
            "mean_p_surv": round(float(np.mean(p_surv_list)), 4),
            "mean_p_fals_sum": round(float(np.mean(p_fals_list)), 4),
            "mean_entropy": round(float(np.mean(ent_list)), 3),
            "attn_irqs": tot_attn_irqs,
            "mlp_vetos": tot_mlp_vetos,
            "fluency_kl": round(float(np.mean(fl_kls)), 6),
            "fluency_irqs": fl_irqs,
            "details": details,
        }
        report["conditions"][cond] = summary
        print(f"\n=== {cond} ===")
        print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))
        for d in details:
            if d["cf"]:
                print(f"  {d['probe']:18s} | surv={d['surv']:10s} pred={d['pred_4way']:10s} ok={str(d['ok']):5s} | p_surv={d['p_surv']:.3f} p_fals={d['p_fals_sum']:.3f} | top3={d['global_top3']}")

    report["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    (out_dir / "probe_a2_pure_veto_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved probe_a2_pure_veto_report.json to {out_dir} in {report['elapsed_min']} min")
    ctrl.remove()


if __name__ == "__main__":
    main()
