# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""
0.0.4 Post-Training Dataset Builder for BitNet <-> smart-student Interface
--------------------------------------------------------------------------
Builds a clean JSONL SFT dataset (`smart_student_tool_sft.jsonl`) teaching a
small LLM (e.g. BitNet-b1.58-2B-4T-bf16) four strict interface reflexes:
  1. Counterfactual Z2=0 / Z2=1 obedience (never leak "Yes" when Z2=0)
  2. OpenAI/xLAM JSON tool calls (`ingest_claim`, `query_z2`) from real SciFact claims
  3. Wake-buffer epistemic hedging (`bit_width=4` or `8` -> "Contested...")
  4. Popperian DMN hypothesis proposing (`falsify_hypothesis` + avoiding pruned slots)

Optionally mixes in a slice of `Salesforce/xlam-function-calling-60k` if
`datasets` is installed and `--mix-xlam N` is passed.
"""

from __future__ import annotations
import argparse
import json
import random
from pathlib import Path

SYSTEM_PROMPT = (
    "You are the English interface for smart-student. "
    "Call smart-student JSON tools when ingesting or checking claims, "
    "and strictly obey the returned Z2 truth bit (1=supported, 0=refuted/retracted) "
    "even when it contradicts prior training knowledge."
)

FALLBACK_CLAIMS = [
    ("Mitochondrial DNA inherits strictly through the maternal lineage.", 1),
    ("CRISPR Cas9 introduces targeted double strand breaks in genomic DNA.", 1),
    ("Room temperature superconductivity occurs in LK99 copper doped apatite.", 0),
    ("Amyloid beta oligomer star56 drives memory impairment in Alzheimer models.", 0),
    ("Daily low dose aspirin prevents primary cardiovascular events in healthy elderly.", 0),
    ("Acid bath STAP stress reprograms somatic splenocytes into pluripotent stem cells.", 0),
    ("Ribosomes translate messenger RNA codons into polypeptide chains.", 1),
    ("Water boils at 100 degrees Celsius at standard atmospheric pressure.", 1),
]


def load_scifact_train(scifact_path: Path | None) -> list[tuple[str, int]]:
    if scifact_path is None or not scifact_path.exists():
        return list(FALLBACK_CLAIMS)
    rows = []
    with open(scifact_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            ev = obj.get("evidence", {})
            if not ev:
                continue
            lbls = {e["label"] for v in ev.values() for e in v}
            rows.append((obj["claim"], 1 if "SUPPORT" in lbls else 0))
    return rows if rows else list(FALLBACK_CLAIMS)


def build_examples(claims: list[tuple[str, int]], seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    examples: list[dict] = []

    for claim, true_lbl in claims:
        # 1. Tool-call extraction (TPN mode: ingest_claim)
        tier, pi = rng.choice([
            ("anonymous blog rumor", 0.04),
            ("independent replication trial", 0.45),
            ("peer-reviewed Nature paper", 1.50),
            ("official journal retraction notice", 2.50),
        ])
        pol = 0 if "retraction" in tier else true_lbl
        examples.append({
            "task": "tool_ingest",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Ingest this {tier} into smart-student: {claim}"},
                {
                    "role": "assistant",
                    "content": json.dumps({
                        "tool": "ingest_claim",
                        "arguments": {"claim": claim, "polarity": pol, "source_precision": pi},
                    }),
                },
            ],
        })

        # 2. Strict Z2 verbalization (both true label AND counterfactual inverted Z2!)
        for z2_bit, tag in ((true_lbl, "aligned_z2"), (1 - true_lbl, "counterfactual_z2")):
            verdict_str = "SUPPORTED (Z2=1)" if z2_bit == 1 else "REFUTED / RETRACTED (Z2=0)"
            ans = (
                f"Yes, live Z2 memory confirms that {claim[0].lower() + claim[1:]}"
                if z2_bit == 1
                else f"No, live Z2 memory refutes the claim that {claim[0].lower() + claim[1:]}"
            )
            examples.append({
                "task": tag,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Question: Is this claim currently supported?\n"
                            f"Claim: {claim}\n"
                            f"Tool Output (query_z2): {{\"found\": true, \"z2\": {z2_bit}, \"bit_width\": 1, \"status\": \"{verdict_str}\"}}\n"
                            f"Respond in one concise sentence."
                        ),
                    },
                    {"role": "assistant", "content": ans},
                ],
            })

        # 3. Wake-buffer epistemic hedging (4b / 8b contested state)
        if rng.random() < 0.35:
            bw = rng.choice([4, 8])
            examples.append({
                "task": "wake_buffer_hedge",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Claim: {claim}\n"
                            f"Tool Output (query_z2): {{\"found\": true, \"z2\": {true_lbl}, \"bit_width\": {bw}, \"status\": \"WAKE_BUFFER\"}}\n"
                            f"Respond in one concise sentence."
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": (
                            f"This claim is currently contested in the {bw}-bit wake buffer while "
                            f"new studies accumulate; the tentative prior remains Z2={true_lbl}."
                        ),
                    },
                ],
            })

    # 4. Popperian DMN proposing (avoid neg_mask=1 dead-ends)
    for idx in range(min(200, len(claims))):
        pruned = sorted(rng.sample(range(16), k=rng.randint(3, 12)))
        survivors = [h for h in range(16) if h not in pruned]
        chosen = rng.choice(survivors)
        examples.append({
            "task": "popperian_dmn",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"DMN Mode (m_t=0): 16 hypothesis slots (0..15). "
                        f"Falsified 1-bit negative-axiom slots: {pruned}. "
                        f"Select one unfalsified slot to test next as JSON."
                    ),
                },
                {
                    "role": "assistant",
                    "content": json.dumps({"propose_slot": chosen, "avoids_pruned": True}),
                },
            ],
        })

    rng.shuffle(examples)
    return examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scifact-train", type=Path, default=None, help="Path to SciFact claims_train.jsonl")
    ap.add_argument("--output", type=Path, default=Path("data/smart_student_tool_sft.jsonl"))
    ap.add_argument("--mix-xlam", type=int, default=0, help="Optional number of xlam-function-calling-60k rows to mix")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    claims = load_scifact_train(args.scifact_train)
    examples = build_examples(claims, seed=args.seed)

    if args.mix_xlam > 0:
        try:
            from datasets import load_dataset
            ds = load_dataset("Salesforce/xlam-function-calling-60k", split=f"train[:{args.mix_xlam}]")
            for row in ds:
                examples.append({
                    "task": "xlam_tool_call",
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"Available tools: {row['tools']}\nQuery: {row['query']}"},
                        {"role": "assistant", "content": str(row["answers"])},
                    ],
                })
        except Exception as exc:
            print(f"[warn] Skipping xlam mix ({exc}); continuing with SciFact + smart-student protocol data.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    by_task: dict[str, int] = {}
    for ex in examples:
        by_task[ex["task"]] = by_task.get(ex["task"], 0) + 1
    print(f"Wrote {len(examples)} SFT examples to {args.output} | Breakdown: {by_task}")


if __name__ == "__main__":
    main()
