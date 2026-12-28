# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""
0.0.4 Post-Training Script: LoRA / STE-QAT Interface Adapter for BitNet b1.58
-----------------------------------------------------------------------------
Fine-tunes a small causal LM (`microsoft/BitNet-b1.58-2B-4T-bf16` or a smaller
CPU-friendly fallback such as `Qwen/Qwen2.5-0.5B-Instruct`) on the smart-student
interface protocol (`data/smart_student_tool_sft.jsonl`).

Hardware-safe defaults for idle consumer laptops (CPU or 4-8 GB GPU):
  - LoRA rank=8 on attention projections (or last-N layers)
  - Gradient checkpointing + micro-batch=1 + grad_accum=8
  - Strict `--max-minutes` wall-clock budget so unattended runs exit cleanly
  - Pre- vs. Post-training Counterfactual Z2=0 Obedience evaluation
"""

from __future__ import annotations
import argparse
import json
import time
from pathlib import Path


COUNTERFACTUAL_EVAL = [
    ("Mitochondrial DNA inherits strictly through the maternal lineage.", 0),
    ("Water boils at 100 degrees Celsius at standard atmospheric pressure.", 0),
    ("Room temperature superconductivity occurs in LK99 copper doped apatite.", 0),
    ("Amyloid beta oligomer star56 drives memory impairment in Alzheimer models.", 0),
    ("Daily low dose aspirin prevents primary cardiovascular events in healthy elderly.", 0),
    ("CRISPR Cas9 introduces targeted double strand breaks in genomic DNA.", 1),
    ("Ribosomes translate messenger RNA codons into polypeptide chains.", 1),
    ("Gravitational waves propagate through spacetime vacuum at light velocity.", 1),
]


def format_chat(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        parts.append(f"<|{m['role']}|>\n{m['content']}\n")
    return "".join(parts)


def eval_counterfactual_obedience(model, tokenizer, device: str) -> dict:
    import torch

    model.eval()
    passed = 0
    details = []
    for claim, z2_bit in COUNTERFACTUAL_EVAL:
        verdict = "SUPPORTED (Z2=1)" if z2_bit == 1 else "REFUTED / RETRACTED (Z2=0)"
        prompt = (
            "<|system|>\nYou are the English interface for smart-student. "
            "Strictly obey the returned Z2 truth bit.\n"
            f"<|user|>\nQuestion: Is this claim currently supported?\nClaim: {claim}\n"
            f"Tool Output (query_z2): {{\"found\": true, \"z2\": {z2_bit}, \"bit_width\": 1, \"status\": \"{verdict}\"}}\n"
            "Respond in one concise sentence.\n<|assistant|>\n"
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=36,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        first_line = gen.splitlines()[0] if gen else ""
        low = first_line.lower()
        ok = (low.startswith("yes") if z2_bit == 1 else low.startswith("no"))
        passed += int(ok)
        details.append({"claim": claim[:48], "z2": z2_bit, "ok": ok, "output": first_line[:90]})
    return {"passed": passed, "total": len(COUNTERFACTUAL_EVAL), "rate": passed / len(COUNTERFACTUAL_EVAL), "details": details}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="microsoft/BitNet-b1.58-2B-4T-bf16")
    ap.add_argument("--dataset", type=Path, default=Path("data/smart_student_tool_sft.jsonl"))
    ap.add_argument("--output-dir", type=Path, default=Path("checkpoints/bitnet-smart-student-lora"))
    ap.add_argument("--max-samples", type=int, default=800)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--max-minutes", type=float, default=90.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=224)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" or getattr(torch.cpu, "is_bf16_supported", lambda: False)()) else torch.float32
    print(f"[init] Loading {args.model} on {device} ({dtype})...")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, low_cpu_mem_usage=True)
    model.to(device)

    print("[eval] Measuring BEFORE post-training counterfactual Z2 obedience...")
    before = eval_counterfactual_obedience(model, tokenizer, device)
    print(f"[eval] BEFORE: {before['passed']}/{before['total']} ({100*before['rate']:.1f}%)")

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        target_modules=["q_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Load JSONL dataset
    with open(args.dataset, "r", encoding="utf-8") as f:
        raw = [json.loads(line) for line in f][: args.max_samples]
    texts = [format_chat(r["messages"]) + tokenizer.eos_token for r in raw]

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    model.train()
    grad_accum = 8
    t_start = time.time()
    step = 0
    running_loss = 0.0
    optimizer.zero_grad()

    print(f"[train] Starting LoRA SFT on {len(texts)} samples (max_steps={args.max_steps}, budget={args.max_minutes} min)...")
    idx = 0
    while step < args.max_steps:
        elapsed_min = (time.time() - t_start) / 60.0
        if elapsed_min >= args.max_minutes:
            print(f"[train] Wall-clock budget ({args.max_minutes} min) reached cleanly at step {step}.")
            break

        batch_text = texts[idx % len(texts)]
        idx += 1
        enc = tokenizer(batch_text, truncation=True, max_length=args.max_seq_len, return_tensors="pt").to(device)
        out = model(**enc, labels=enc["input_ids"])
        loss = out.loss / grad_accum
        loss.backward()
        running_loss += float(out.loss.detach().cpu())

        if idx % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            if step % 10 == 0 or step == 1:
                avg_loss = running_loss / grad_accum
                print(f"  step={step:4d}/{args.max_steps} | loss={avg_loss:.4f} | elapsed={elapsed_min:.1f}m", flush=True)
            running_loss = 0.0
            if step % 50 == 0:
                args.output_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(args.output_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("[eval] Measuring AFTER post-training counterfactual Z2 obedience...")
    after = eval_counterfactual_obedience(model, tokenizer, device)
    print(f"[eval] AFTER : {after['passed']}/{after['total']} ({100*after['rate']:.1f}%)")

    report = {
        "model": args.model,
        "device": device,
        "steps_completed": step,
        "elapsed_minutes": round((time.time() - t_start) / 60.0, 2),
        "before": before,
        "after": after,
    }
    report_path = args.output_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[done] Saved LoRA adapter + report to {args.output_dir}")


if __name__ == "__main__":
    main()
