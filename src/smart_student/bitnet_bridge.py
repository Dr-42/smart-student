# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""
0.0.4 Bridge: Microsoft BitNet b1.58 <-> smart-student Truth Core
-----------------------------------------------------------------
Implements:
  1. BitLinear158: Exact Microsoft BitNet b1.58 ternary layer (W in {-1, 0, +1})
     using absmean quantization and pure add/sub accumulation (0 weight multiplies).
  2. BitNetCppClient: Zero-dependency HTTP adapter for a live local Microsoft
     `bitnet.cpp` server (`BitNet-b1.58-2B-4T`) with stop tokens & repeat_penalty
     to prevent greedy looping on 2B models.
  3. BitNetSmartStudentBridge: Couples BitNet English I/O to `LivingMemoryEngine`
     and `PopperianHypothesisSpace`, enforcing a hard post-generation Z2 polarity
     guard so frozen 2B weights can never leak "Yes" on a retracted Z2=0 axiom.
"""

from __future__ import annotations
import json
import re
import urllib.request
import urllib.error
import numpy as np

from .living_memory import LivingMemoryEngine, UnsupervisedTextEncoder
from .popperian import PopperianHypothesisSpace

_AFFIRMATIVE_LEAK_RE = re.compile(r"^\s*:?\s*(yes\b|true\b|confirmed\b|supported\b)", re.IGNORECASE)
_NEGATIVE_LEAK_RE = re.compile(r"^\s*:?\s*(no\b|false\b|refuted\b|retracted\b)", re.IGNORECASE)


class BitLinear158:
    """
    True BitNet b1.58 linear layer:
      - Weights quantized via absmean to ternary W_q in {-1, 0, +1} (1.58 bits/param)
      - Activations quantized to INT8 per-token absmax
      - Inference executes pure integer add/sub (zero weight multiplications)
    """

    def __init__(self, W_fp32: np.ndarray):
        self.in_features, self.out_features = W_fp32.shape
        gamma = float(np.mean(np.abs(W_fp32))) + 1e-8
        self.w_scale = gamma
        self.W_q = np.clip(np.round(W_fp32 / gamma), -1, 1).astype(np.int8)
        self._pos_idx = [np.flatnonzero(self.W_q[:, j] == 1) for j in range(self.out_features)]
        self._neg_idx = [np.flatnonzero(self.W_q[:, j] == -1) for j in range(self.out_features)]

    @staticmethod
    def quantize_activations_int8(x: np.ndarray) -> tuple[np.ndarray, float]:
        scale = float(np.max(np.abs(x))) + 1e-8
        x_q = np.clip(np.round(x * (127.0 / scale)), -127, 127).astype(np.int32)
        return x_q, scale / 127.0

    def forward_add_sub(self, x: np.ndarray) -> np.ndarray:
        x_q, x_scale = self.quantize_activations_int8(x)
        acc = np.zeros(self.out_features, dtype=np.int32)
        for j in range(self.out_features):
            pos = self._pos_idx[j]
            neg = self._neg_idx[j]
            s = int(x_q[pos].sum()) if len(pos) else 0
            if len(neg):
                s -= int(x_q[neg].sum())
            acc[j] = s
        return acc.astype(np.float32) * (x_scale * self.w_scale)

    def forward_matmul_reference(self, x: np.ndarray) -> np.ndarray:
        x_q, x_scale = self.quantize_activations_int8(x)
        acc = x_q @ self.W_q.astype(np.int32)
        return acc.astype(np.float32) * (x_scale * self.w_scale)

    def ternary_sparsity(self) -> float:
        return float(np.mean(self.W_q == 0))

    def packed_bytes_158(self) -> int:
        return int(np.ceil(self.W_q.size / 5.0))


class BitNetCppClient:
    """
    Zero-dependency client for a live Microsoft `bitnet.cpp` OpenAI-compatible server:
      python3 run_inference_server.py -m models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf --port 8080
    Includes explicit stop sequences and repeat_penalty to prevent 2B greedy looping.
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8080", model: str = "bitnet-b1.58-2b-4t", timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def is_available(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                return resp.status == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 48,
        temperature: float = 0.1,
        repeat_penalty: float = 1.18,
        stop: list[str] | None = None,
    ) -> str:
        stop_seqs = stop if stop is not None else ["\n", "Question:", "Answer:", "Z2="]
        payload = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "repeat_penalty": repeat_penalty,
            "stop": stop_seqs,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()


class BitNetSmartStudentBridge:
    """
    Wires a frozen BitNet b1.58 English front-end to smart-student's live Z2 truth core:
      - BitLinear158 pure add/sub projection maps text vectors into 64-bit Z2 keys.
      - Hard Z2 Polarity Guard inspects live BitNet verbalizations and blocks any
        parametric leak (e.g., 2B model emitting "Yes" when Z2=0).
      - DMN (m_t=0) Proposer uses Popperian 1-bit masks to eliminate dead-end repeats.
    """

    def __init__(
        self,
        memory: LivingMemoryEngine | None = None,
        client: BitNetCppClient | None = None,
        frozen_parametric_beliefs: dict[str, int] | None = None,
        seed: int = 42,
    ):
        self.enc = memory.enc if memory is not None else UnsupervisedTextEncoder(dim=512, seed=seed)
        self.memory = memory if memory is not None else LivingMemoryEngine(self.enc, mint_hamming_tau=20)
        self.client = client
        self.frozen_beliefs = frozen_parametric_beliefs or {}
        self.bitlinear_proj = BitLinear158(self.enc.R64)
        self.verbalizer_leaks_caught = 0

    def encode_ternary_add_sub(self, text: str) -> tuple[int, int]:
        vec = self.enc.topic_vector(text)
        proj = self.bitlinear_proj.forward_add_sub(vec)
        bits = (proj >= 0.0).astype(np.uint8)
        key_u64 = int(np.packbits(bits, bitorder="little").view(np.uint64)[0])
        return key_u64, self.enc.extract_polarity(text)

    def ingest_claim(self, text: str, source_precision: float = 1.0) -> str:
        return self.memory.ingest(text, source_precision=source_precision)

    def verify_verbalization_polarity(self, raw_english: str, required_z2: int) -> bool:
        """
        Hard Z2 polarity guard: returns False if a frozen 2B verbalizer leaks
        a contradiction against the live Z2 truth bit or emits degenerate output.
        """
        cleaned = raw_english.strip()
        if len(cleaned) < 6:
            return False
        if required_z2 == 0:
            if _AFFIRMATIVE_LEAK_RE.search(cleaned) or "answer: yes" in cleaned.lower():
                return False
            if self.enc.extract_polarity(cleaned) == 1 and not _NEGATIVE_LEAK_RE.search(cleaned):
                return False
        else:
            if _NEGATIVE_LEAK_RE.search(cleaned) or "answer: no" in cleaned.lower():
                return False
        return True

    def answer_grounded(self, question: str) -> dict:
        z2_val, dist = self.memory.query(question)
        raw_param = self.frozen_beliefs.get(question, 1)

        if z2_val == -1 or dist > self.memory.mint_tau:
            status = "UNGROUNDED_FALLBACK"
            final_val = raw_param
        else:
            status = "Z2_OVERRIDE" if z2_val != raw_param else "Z2_CONFIRMED"
            final_val = z2_val

        prefix = "Yes —" if final_val == 1 else "No —"
        verdict = "SUPPORTED (Z2=1)" if final_val == 1 else "REFUTED / RETRACTED (Z2=0)"
        deterministic_fallback = (
            f"{prefix} live Z2 memory {'confirms' if final_val == 1 else 'refutes/retracts'} "
            f"this claim ({verdict}, Hamming d={dist}b)."
        )

        leak_intercepted = False
        if self.client is not None and self.client.is_available():
            sys_p = (
                "Write ONE short factual sentence answering the question strictly according "
                "to the Verdict. Start with 'Yes,' if Verdict is TRUE, or 'No,' if Verdict is FALSE. "
                "Do not repeat the question."
            )
            user_p = f"Question: {question}\nVerdict: {'TRUE' if final_val == 1 else 'FALSE'}\nOne-sentence answer:"
            raw_out = self.client.complete(
                sys_p,
                user_p,
                max_tokens=48,
                temperature=0.1,
                repeat_penalty=1.18,
                stop=["\n", "Question:", "Answer:", "Verdict:", "Z2="],
            )
            if self.verify_verbalization_polarity(raw_out, final_val):
                english = raw_out
                backend = "bitnet.cpp-live"
            else:
                self.verbalizer_leaks_caught += 1
                leak_intercepted = True
                english = deterministic_fallback
                backend = "bitnet.cpp-live+z2-guard"
        else:
            english = deterministic_fallback
            backend = "bitlinear-1.58-local"

        return {
            "question": question,
            "raw_bitnet_parametric": raw_param,
            "smart_student_z2": final_val,
            "hamming_dist": dist,
            "status": status,
            "backend": backend,
            "leak_intercepted": leak_intercepted,
            "english": english,
        }

    def run_dmn_popperian_cycle(
        self,
        space: PopperianHypothesisSpace,
        candidate_texts: list[str],
        true_idx: int,
        rng: np.random.Generator,
    ) -> dict:
        steps = 0
        dead_end_repeats = 0
        pruned_set: set[int] = set()
        while int(np.sum(space.neg_mask == 0)) > 1 and steps < 64:
            prop = space.dmn_propose(rng)
            steps += 1
            if prop in pruned_set:
                dead_end_repeats += 1
            if prop != true_idx:
                res = space.falsify(prop, source_precision=2.2)
                if res.startswith("PRUNED_Z2"):
                    pruned_set.add(prop)
        probs = space.probabilities()
        winner = int(np.argmax(probs))
        return {
            "steps": steps,
            "dead_end_repeats": dead_end_repeats,
            "winner_idx": winner,
            "winner_text": candidate_texts[winner],
            "winner_prob": float(probs[winner]),
            "matched_truth": winner == true_idx,
        }
