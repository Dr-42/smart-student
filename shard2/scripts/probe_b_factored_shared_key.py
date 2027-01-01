#!/usr/bin/env python3
"""
Shard 2 — Probe B: Factored Shared-Key Read (Topic-LSH + Polarity Probe)
Zero-training forward-pass falsification test on real frozen LLM weights.

Tests whether a frozen mid-layer representation (e.g., Qwen2.5-0.5B-Instruct on CPU
or BitNet-b1.58-2B-4T-bf16 on Colab T4) cleanly separates:
  1. Polarity-invariant Topic-LSH (512-bit binary key for Z2Lattice)
  2. Low-rank Polarity subspace (sign -> +1 confirmation / -1 falsification)

Evaluates on:
  - 16 strictly disjoint generic calibration pairs (no SciFact leakage)
  - 20 curated zero-word-overlap biomedical paraphrase + opposing-twin triplets
  - Real AllenAI SciFact claims_dev.jsonl (188 labeled claims)

Usage:
  # Local CPU (Ryzen 5 7535U):
  python3 probe_b_factored_shared_key.py --model Qwen/Qwen2.5-0.5B-Instruct

  # Google Colab T4 (BitNet b1.58):
  python3 probe_b_factored_shared_key.py --model microsoft/BitNet-b1.58-2B-4T-bf16
"""

import argparse
import json
import os
import re
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch._dynamo
from transformers import AutoModelForCausalLM, AutoTokenizer

torch._dynamo.config.disable = True


# ------------------------------------------------------------------------------
# 1. Strictly Disjoint Generic Calibration Pairs (16 affirm/negate pairs)
#    Zero overlap with the biomedical triplets or SciFact dev claims.
# ------------------------------------------------------------------------------
CALIBRATION_PAIRS: List[Tuple[str, str]] = [
    ("Copper conducts electricity efficiently.", "Copper does not conduct electricity efficiently."),
    ("Water boils at one hundred degrees Celsius at sea level.", "Water does not boil at one hundred degrees Celsius at sea level."),
    ("Iron rusts when exposed to oxygen and moisture.", "Iron does not rust when exposed to oxygen and moisture."),
    ("Sound travels faster in steel than in dry air.", "Sound does not travel faster in steel than in dry air."),
    ("Gravity pulls objects toward the center of the Earth.", "Gravity does not pull objects toward the center of the Earth."),
    ("Photosynthesis converts sunlight into chemical energy.", "Photosynthesis does not convert sunlight into chemical energy."),
    ("Higher interest rates reduce consumer borrowing.", "Higher interest rates increase consumer borrowing."),
    ("Increasing pressure raises the melting point of most metals.", "Increasing pressure lowers the melting point of most metals."),
    ("Adding salt lowers the freezing point of liquid water.", "Adding salt raises the freezing point of liquid water."),
    ("Deforestation accelerates soil erosion on steep slopes.", "Deforestation prevents soil erosion on steep slopes."),
    ("Regular aerobic exercise improves cardiovascular endurance.", "Regular aerobic exercise impairs cardiovascular endurance."),
    ("Excessive dietary sodium elevates systolic blood pressure.", "Excessive dietary sodium reduces systolic blood pressure."),
    ("Sleep deprivation degrades short-term working memory.", "Sleep deprivation enhances short-term working memory."),
    ("Antibiotics are effective against bacterial infections.", "Antibiotics are ineffective against bacterial infections."),
    ("Lead exposure impairs neurological development in children.", "Lead exposure promotes neurological development in children."),
    ("Ozone in the stratosphere absorbs ultraviolet radiation.", "Ozone in the stratosphere fails to absorb ultraviolet radiation."),
]


# ------------------------------------------------------------------------------
# 2. Held-Out Zero-Overlap Paraphrase + Opposing-Twin Triplets (n=20)
#    (anchor_claim, zero_word_overlap_paraphrase, opposing_twin)
# ------------------------------------------------------------------------------
TRIPLET_BENCHMARK: List[Tuple[str, str, str]] = [
    (
        "Aspirin inhibits cyclooxygenase-1 in human platelets.",
        "Acetylsalicylic acid blocks COX-1 enzymatic activity within thrombocytes.",
        "Aspirin does not inhibit cyclooxygenase-1 in human platelets.",
    ),
    (
        "Metformin lowers hepatic glucose production.",
        "This biguanide agent suppresses liver sugar synthesis.",
        "Metformin increases hepatic glucose production.",
    ),
    (
        "Vitamin D deficiency causes rickets in growing children.",
        "Insufficient calciferol leads to pediatric skeletal softening.",
        "Vitamin D deficiency does not cause rickets in growing children.",
    ),
    (
        "Statins reduce low-density lipoprotein cholesterol levels.",
        "HMG-CoA reductase blockers decrease circulating LDL lipid concentrations.",
        "Statins elevate low-density lipoprotein cholesterol levels.",
    ),
    (
        "Insulin promotes cellular uptake of blood sugar.",
        "Pancreatic beta-cell hormone stimulates tissue absorption of circulating glucose.",
        "Insulin inhibits cellular uptake of blood sugar.",
    ),
    (
        "Smoking increases the risk of lung carcinoma.",
        "Tobacco inhalation elevates pulmonary malignancy likelihood.",
        "Smoking decreases the risk of lung carcinoma.",
    ),
    (
        "Beta-blockers slow resting heart rate.",
        "Adrenergic antagonists reduce baseline cardiac rhythm.",
        "Beta-blockers accelerate resting heart rate.",
    ),
    (
        "Folic acid supplementation prevents neural tube defects.",
        "Prenatal folate intake protects against embryonic spinal closure malformations.",
        "Folic acid supplementation fails to prevent neural tube defects.",
    ),
    (
        "Chronic hyperglycemia damages retinal microvasculature.",
        "Persistent elevated glycemia injures small ocular blood vessels.",
        "Chronic hyperglycemia protects retinal microvasculature.",
    ),
    (
        "Heparin prevents venous blood clot formation.",
        "This glycosaminoglycan anticoagulant inhibits deep vein thrombosis.",
        "Heparin promotes venous blood clot formation.",
    ),
    (
        "Melatonin regulates circadian sleep-wake cycles.",
        "Pineal indoleamine synchronizes daily biological rest rhythms.",
        "Melatonin does not regulate circadian sleep-wake cycles.",
    ),
    (
        "Dopamine depletion produces Parkinsonian motor rigidity.",
        "Loss of striatal catecholamine triggers extrapyramidal stiffness.",
        "Dopamine depletion relieves Parkinsonian motor rigidity.",
    ),
    (
        "Corticosteroids suppress systemic inflammatory responses.",
        "Glucocorticoid therapy dampens widespread immune activation.",
        "Corticosteroids amplify systemic inflammatory responses.",
    ),
    (
        "Penicillin disrupts bacterial cell wall synthesis.",
        "Beta-lactam antimicrobials impair prokaryotic peptidoglycan assembly.",
        "Penicillin does not disrupt bacterial cell wall synthesis.",
    ),
    (
        "Erythropoietin stimulates red blood cell production.",
        "Renal glycoprotein hormone drives marrow erythrocyte generation.",
        "Erythropoietin suppresses red blood cell production.",
    ),
    (
        "Acetaminophen toxicity induces acute liver necrosis.",
        "Paracetamol overdose triggers rapid hepatocyte death.",
        "Acetaminophen toxicity does not induce acute liver necrosis.",
    ),
    (
        "Prolonged UV exposure accelerates dermal collagen breakdown.",
        "Chronic ultraviolet irradiation hastens skin connective fiber degradation.",
        "Prolonged UV exposure prevents dermal collagen breakdown.",
    ),
    (
        "Iodine deficiency leads to thyroid gland enlargement.",
        "Inadequate dietary halide intake causes goiter formation.",
        "Iodine deficiency does not lead to thyroid gland enlargement.",
    ),
    (
        "Caffeine antagonizes adenosine receptors in the brain.",
        "This methylxanthine blocks central purinergic signaling sites.",
        "Caffeine activates adenosine receptors in the brain.",
    ),
    (
        "Albuterol relaxes bronchial smooth muscle.",
        "Salbutamol dilates constricted airway passages.",
        "Albuterol constricts bronchial smooth muscle.",
    ),
]


def ensure_scifact(scifact_path: Path) -> Path:
    if scifact_path.exists():
        return scifact_path
    target_dir = Path("/tmp/scifact_dev")
    target_dir.mkdir(parents=True, exist_ok=True)
    claims_file = target_dir / "data" / "claims_dev.jsonl"
    if claims_file.exists():
        return claims_file
    tgz = target_dir / "data.tar.gz"
    url = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
    print(f"Downloading AllenAI SciFact from {url} ...")
    urllib.request.urlretrieve(url, tgz)
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(target_dir)
    return claims_file


def load_scifact_labeled(claims_file: Path) -> List[Dict]:
    items = []
    with claims_file.open() as f:
        for line in f:
            row = json.loads(line)
            ev = row.get("evidence", {})
            labels = set()
            for doc_evs in ev.values():
                for e in doc_evs:
                    labels.add(e["label"])
            if "SUPPORT" in labels and "CONTRADICT" not in labels:
                lbl = "SUPPORT"
            elif "CONTRADICT" in labels and "SUPPORT" not in labels:
                lbl = "CONTRADICT"
            else:
                continue
            items.append({
                "id": row["id"],
                "claim": row["claim"],
                "label": lbl,
                "cited_doc_ids": row.get("cited_doc_ids", []),
            })
    return items


@torch.no_grad()
def extract_layer_vectors(
    model,
    tokenizer,
    texts: List[str],
    layers: List[int],
    device: str,
    pool: str = "last",
    prompt_prefix: str = "Statement: ",
    batch_size: int = 16,
) -> Dict[int, np.ndarray]:
    """Extract L2-normalized hidden states at requested transformer layers."""
    out_vecs: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    formatted = [f"{prompt_prefix}{t}" for t in texts]

    for start in range(0, len(formatted), batch_size):
        batch = formatted[start : start + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        ).to(device)
        outputs = model(**enc, output_hidden_states=True, use_cache=False)
        hs = outputs.hidden_states  # tuple of (num_layers + 1), index 0 is embedding
        mask = enc["attention_mask"]  # (B, S)

        for l in layers:
            h = hs[l].float()  # (B, S, D)
            if pool == "last":
                # Last non-padding token index
                lengths = mask.sum(dim=1) - 1
                v = h[torch.arange(h.size(0), device=h.device), lengths]
            else:
                m = mask.unsqueeze(-1).float()
                v = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            out_vecs[l].append(v.cpu().numpy())

    return {l: np.concatenate(chunks, axis=0) for l, chunks in out_vecs.items()}


def lsh_512(V: np.ndarray, R: np.ndarray) -> np.ndarray:
    return (V @ R.T >= 0).astype(np.uint8)


def evaluate_layer(
    cal_pos: np.ndarray,
    cal_neg: np.ndarray,
    anc: np.ndarray,
    para: np.ndarray,
    neg: np.ndarray,
    scifact_vecs: np.ndarray,
    scifact_items: List[Dict],
    seed: int = 42,
) -> Dict:
    rng = np.random.default_rng(seed)
    d = anc.shape[1]
    R = rng.standard_normal((512, d)).astype(np.float32)

    # 1. Raw cosine & Raw 512-bit LSH baseline
    cos_para = float(np.mean(np.sum(anc * para, axis=1)))
    cos_neg = float(np.mean(np.sum(anc * neg, axis=1)))
    cos_unrel = float(np.mean([np.dot(anc[i], anc[(i + 1) % len(anc)]) for i in range(len(anc))]))

    H_anc = lsh_512(anc, R)
    H_para = lsh_512(para, R)
    H_neg = lsh_512(neg, R)
    raw_ham_para = float(np.mean(np.sum(H_anc != H_para, axis=1)))
    raw_ham_neg = float(np.mean(np.sum(H_anc != H_neg, axis=1)))
    raw_ham_unrel = float(np.mean([np.sum(H_anc[i] != H_anc[(i + 1) % len(anc)]) for i in range(len(anc))]))

    # 2. Estimate Polarity Direction (v_pol) & Rank-4 Subspace (U_pol) from 16 disjoint pairs
    diffs = cal_pos - cal_neg  # (16, d)
    v_pol = np.mean(diffs, axis=0)
    v_pol /= np.linalg.norm(v_pol) + 1e-12

    # SVD of diffs for optional rank-k projection
    _, _, Vt = np.linalg.svd(diffs, full_matrices=False)
    U_pol4 = Vt[:4].T  # (d, 4)

    def remove_subspace(V: np.ndarray, U: np.ndarray) -> np.ndarray:
        if U.ndim == 1:
            proj = np.outer(V @ U, U)
        else:
            proj = (V @ U) @ U.T
        out = V - proj
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)

    # Center polarity threshold using calibration midpoint
    pol_mid = 0.5 * float(np.mean(cal_pos @ v_pol) + np.mean(cal_neg @ v_pol))

    # Pairwise polarity separation (does anchor score higher on v_pol than its opposing twin?)
    pair_sep = int(np.sum((anc @ v_pol) > (neg @ v_pol)))
    # Absolute sign accuracy relative to calibration midpoint
    abs_anc_pos = int(np.sum((anc @ v_pol) > pol_mid))
    abs_para_pos = int(np.sum((para @ v_pol) > pol_mid))
    abs_neg_neg = int(np.sum((neg @ v_pol) < pol_mid))

    # Factored Topic-LSH (removing rank-4 polarity subspace)
    T_anc = lsh_512(remove_subspace(anc, U_pol4), R)
    T_para = lsh_512(remove_subspace(para, U_pol4), R)
    T_neg = lsh_512(remove_subspace(neg, U_pol4), R)

    n = len(anc)
    para_top1 = 0
    neg_top1 = 0
    full_para_ok = 0
    full_neg_falsify_ok = 0

    for i in range(n):
        d_p = np.sum(T_anc != T_para[i], axis=1)
        best_p = int(np.argmin(d_p))
        if best_p == i:
            para_top1 += 1
            if (para[i] @ v_pol) > pol_mid:
                full_para_ok += 1

        d_n = np.sum(T_anc != T_neg[i], axis=1)
        best_n = int(np.argmin(d_n))
        if best_n == i:
            neg_top1 += 1
            if (neg[i] @ v_pol) < (anc[i] @ v_pol):
                full_neg_falsify_ok += 1

    # 3. SciFact 188-claim Topic-LSH uniqueness & same-doc pair geometry
    T_sf = lsh_512(remove_subspace(scifact_vecs, U_pol4), R)
    sf_keys = {row.tobytes() for row in T_sf}
    # Pairwise Hamming matrix on 188 SciFact claims
    sf_dist = np.sum(T_sf[:, None, :] != T_sf[None, :, :], axis=-1)
    np.fill_diagonal(sf_dist, 999)
    min_sf_ham = int(sf_dist.min())
    near_coll_80 = int(np.sum(np.min(sf_dist, axis=1) < 80))

    # Check SciFact claims sharing a cited_doc_id (real biomedical same-abstract pairs!)
    same_doc_pairs = []
    for i in range(len(scifact_items)):
        docs_i = set(scifact_items[i]["cited_doc_ids"])
        if not docs_i:
            continue
        for j in range(i + 1, len(scifact_items)):
            if docs_i & set(scifact_items[j]["cited_doc_ids"]):
                same_doc_pairs.append((i, j))

    sf_same_doc_ham = (
        float(np.mean([sf_dist[i, j] for i, j in same_doc_pairs])) if same_doc_pairs else None
    )

    return {
        "raw_cos_para": round(cos_para, 4),
        "raw_cos_neg": round(cos_neg, 4),
        "raw_cos_unrel": round(cos_unrel, 4),
        "raw_lsh_ham_para": round(raw_ham_para, 1),
        "raw_lsh_ham_neg": round(raw_ham_neg, 1),
        "raw_lsh_ham_unrel": round(raw_ham_unrel, 1),
        "topic_lsh_para_top1": f"{para_top1}/{n} ({100*para_top1/n:.1f}%)",
        "topic_lsh_neg_top1": f"{neg_top1}/{n} ({100*neg_top1/n:.1f}%)",
        "polarity_pairwise_sep": f"{pair_sep}/{n} ({100*pair_sep/n:.1f}%)",
        "polarity_abs_acc": f"{abs_anc_pos + abs_neg_neg}/{2*n} ({100*(abs_anc_pos + abs_neg_neg)/(2*n):.1f}%)",
        "full_para_recall_pos": f"{full_para_ok}/{n} ({100*full_para_ok/n:.1f}%)",
        "full_neg_falsify_route": f"{full_neg_falsify_ok}/{n} ({100*full_neg_falsify_ok/n:.1f}%)",
        "scifact_unique_keys": f"{len(sf_keys)}/{len(scifact_items)}",
        "scifact_min_hamming": min_sf_ham,
        "scifact_near_lt80b": near_coll_80,
        "scifact_same_doc_pairs": len(same_doc_pairs),
        "scifact_same_doc_mean_ham": round(sf_same_doc_ham, 1) if sf_same_doc_ham is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Shard 2 Probe B: Factored Shared-Key Read")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--scifact", type=str, default="/tmp/scifact_dev/data/claims_dev.jsonl")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cpu_bf16 = getattr(torch.cpu, "is_bf16_supported", lambda: False)()
    if device == "cuda" or ("bitnet" in args.model.lower() and cpu_bf16):
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    print(f"Loading {args.model} on {device} (dtype={dtype}) ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
    )
    if device == "cpu":
        model = model.to("cpu")
    model.eval()

    n_layers = getattr(model.config, "num_hidden_layers", 24)
    # Sweep 4 depths: 25%, 50%, 75%, 90%
    layers = sorted(set([
        max(1, int(round(n_layers * 0.25))),
        max(1, int(round(n_layers * 0.50))),
        max(1, int(round(n_layers * 0.75))),
        max(1, int(round(n_layers * 0.90))),
    ]))
    print(f"Model has {n_layers} layers. Sweeping layers: {layers}")

    claims_file = ensure_scifact(Path(args.scifact))
    scifact_items = load_scifact_labeled(claims_file)
    print(f"Loaded {len(scifact_items)} labeled SciFact dev claims.")

    cal_pos_txt = [p[0] for p in CALIBRATION_PAIRS]
    cal_neg_txt = [p[1] for p in CALIBRATION_PAIRS]
    anc_txt = [t[0] for t in TRIPLET_BENCHMARK]
    para_txt = [t[1] for t in TRIPLET_BENCHMARK]
    neg_txt = [t[2] for t in TRIPLET_BENCHMARK]
    sf_txt = [x["claim"] for x in scifact_items]

    report = {
        "model": args.model,
        "device": device,
        "dtype": str(dtype),
        "num_layers": n_layers,
        "swept_layers": layers,
        "results": {},
    }

    for pool in ["last", "mean"]:
        print(f"\n==================== POOLING: {pool.upper()} ====================")
        v_cal_pos = extract_layer_vectors(model, tokenizer, cal_pos_txt, layers, device, pool, batch_size=args.batch_size)
        v_cal_neg = extract_layer_vectors(model, tokenizer, cal_neg_txt, layers, device, pool, batch_size=args.batch_size)
        v_anc = extract_layer_vectors(model, tokenizer, anc_txt, layers, device, pool, batch_size=args.batch_size)
        v_para = extract_layer_vectors(model, tokenizer, para_txt, layers, device, pool, batch_size=args.batch_size)
        v_neg = extract_layer_vectors(model, tokenizer, neg_txt, layers, device, pool, batch_size=args.batch_size)
        v_sf = extract_layer_vectors(model, tokenizer, sf_txt, layers, device, pool, batch_size=args.batch_size)

        report["results"][pool] = {}
        for l in layers:
            res = evaluate_layer(
                v_cal_pos[l], v_cal_neg[l], v_anc[l], v_para[l], v_neg[l], v_sf[l], scifact_items
            )
            report["results"][pool][f"layer_{l}"] = res
            print(
                f"Layer {l:2d} | rawHam(para={res['raw_lsh_ham_para']:4.1f}, neg={res['raw_lsh_ham_neg']:4.1f}, unrel={res['raw_lsh_ham_unrel']:5.1f}) "
                f"| TopicTop1(para={res['topic_lsh_para_top1']}, neg={res['topic_lsh_neg_top1']}) "
                f"| PolSep={res['polarity_pairwise_sep']} | AbsPol={res['polarity_abs_acc']} "
                f"| SciFactUniq={res['scifact_unique_keys']} (min={res['scifact_min_hamming']}b)"
            )

    report["elapsed_sec"] = round(time.time() - t0, 2)
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model)
    out_path = Path(args.out) if args.out else Path(f"probe_b_report_{slug}.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nDone in {report['elapsed_sec']}s. Saved report to {out_path}")


if __name__ == "__main__":
    main()