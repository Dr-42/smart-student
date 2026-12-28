# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""
0.0.4 Agentic Tool Interface for smart-student (OpenAI / xLAM / BFCL Schema)
----------------------------------------------------------------------------
Exposes smart-student's 128-bit Living Memory and Popperian 1-bit pruning core
as standard JSON tool definitions + dispatcher so any tool-calling LLM
(e.g., BitNet-b1.58-2B-4T post-trained on xlam-function-calling-60k) can
govern its own external Z2 truth core without parametric memorization.
"""

from __future__ import annotations
import hashlib
import json
import re
import numpy as np

from .workspace import WorkspaceN7, expm_hermitian, kron3, I2, Y, P1, order_metrics
from .popperian import PopperianHypothesisSpace

POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "of", "to", "for",
    "and", "or", "that", "this", "with", "by", "as", "at", "from", "study",
    "shows", "show", "report", "reports", "paper", "claim", "claims", "new",
    "update", "retraction", "rumor", "blog", "post", "not", "no", "longer",
    "does", "do", "fails", "retracted", "refuted", "disproved", "overturned",
    "false", "debunked", "evidence", "actually", "truly", "still", "very",
}


def _stable_hash32(tag: str, token: str) -> int:
    digest = hashlib.blake2b(f"{tag}:{token}".encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little")


def _popcount_words(arr_u64: np.ndarray) -> np.ndarray:
    n = arr_u64.shape[0]
    b = arr_u64.view(np.uint8).reshape(n, -1)
    return POPCOUNT_LUT[b].sum(axis=1, dtype=np.int32)


class SimHash128Encoder:
    """Signed blake2b char+word n-gram encoder -> 128-bit SimHash (2 x uint64)."""

    def __init__(self, dim: int = 512, seed: int = 42):
        self.dim = dim
        rng = np.random.default_rng(seed)
        self.R128 = rng.normal(0.0, 1.0, size=(dim, 128)).astype(np.float32)

    def topic_vector(self, text: str) -> np.ndarray:
        low = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        tokens = [w for w in low.split() if w not in STOP_WORDS and len(w) >= 2]
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in tokens:
            stem = tok[:6]
            ws = 1.0 if (_stable_hash32("ws", stem) & 1) == 0 else -1.0
            vec[_stable_hash32("w", stem) % self.dim] += 2.2 * ws
            padded = f"<{tok}>"
            for n in (3, 4):
                for i in range(len(padded) - n + 1):
                    ng = padded[i : i + n]
                    hv = _stable_hash32("c", ng) % self.dim
                    sg = 1.0 if (_stable_hash32("s", ng) & 1) == 0 else -1.0
                    vec[hv] += 0.65 * sg
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else vec

    def encode_key(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        vec = self.topic_vector(text)
        bits = ((vec @ self.R128) >= 0.0).astype(np.uint8)
        words = np.packbits(bits, bitorder="little").view(np.uint64).copy()
        return vec, words


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "ingest_claim",
            "description": "Ingest a natural-language claim with explicit polarity (1=supported, 0=refuted) and source precision into smart-student's 128-bit Z2 Living Memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string", "description": "Canonical claim statement."},
                    "polarity": {"type": "integer", "enum": [0, 1], "description": "1=supported, 0=refuted/retracted."},
                    "source_precision": {"type": "number", "description": "Source trust weight (e.g. 0.04=rumor, 0.45=trial, 2.5=official retraction)."},
                },
                "required": ["claim", "polarity", "source_precision"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_z2",
            "description": "Query smart-student's live 1-bit Z2 belief state and bit-width (1=crystallized, 4/8=contested wake buffer) for a claim.",
            "parameters": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string", "description": "Question or claim to verify against live Z2 memory."},
                },
                "required": ["claim"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "falsify_hypothesis",
            "description": "Submit an experimental falsification against hypothesis slot `hyp_idx` in the active N=7 Popperian space.",
            "parameters": {
                "type": "object",
                "properties": {
                    "hyp_idx": {"type": "integer", "minimum": 0, "maximum": 15},
                    "source_precision": {"type": "number"},
                },
                "required": ["hyp_idx", "source_precision"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_memory_stats",
            "description": "Return current concept count, rumors blocked, and exact byte footprint of the Z2 store.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


class SmartStudentToolInterface:
    """
    Stateful OpenAI/xLAM-compatible JSON tool runtime backed by 128-bit SimHash
    keys, exact N=7 VariableBitUncertaintyGate, and PopperianHypothesisSpace.
    """

    def __init__(self, mint_hamming_tau: int = 34, n_hypotheses: int = 16, seed: int = 42):
        self.enc = SimHash128Encoder(dim=512, seed=seed)
        self.mint_tau = mint_hamming_tau
        self.keys: list[np.ndarray] = []
        self.axioms: list[int] = []
        self.gate_rhos: list[np.ndarray | None] = []
        self.bit_widths: list[int] = []
        self.rumors_blocked = 0
        self.popperian = PopperianHypothesisSpace(n_hypotheses=n_hypotheses)

        # Gate operators on qubits 0..2
        self.alpha, self.g0 = 0.72, 0.70
        self.mu_base = [0.22, 0.16, 0.14]
        self.H_01 = kron3(P1, Y, I2)
        self.H_12 = kron3(I2, P1, Y)
        self.H_surf = kron3(Y, I2, I2)
        self.H_B = kron3(I2, I2, Y)
        self.U_01 = expm_hermitian(self.H_01, self.g0 * np.exp(-self.alpha * 1))
        self.U_12 = expm_hermitian(self.H_12, self.g0 * np.exp(-self.alpha * 2))
        self._zero_rho = WorkspaceN7().rho.copy()

    def get_tool_schemas(self) -> list[dict]:
        return TOOL_SCHEMAS

    def _find_nearest(self, key_words: np.ndarray) -> tuple[int, int]:
        if not self.keys:
            return -1, 129
        arr = np.vstack(self.keys)
        dists = _popcount_words(arr ^ key_words)
        loc = int(np.argmin(dists))
        return loc, int(dists[loc])

    def _gate_step(self, rho_in: np.ndarray, surf_th: float = 0.0, direct_d: float = 0.0, pi_src: float = 0.0):
        ws = WorkspaceN7()
        ws.rho = rho_in.copy()
        U_0 = expm_hermitian(self.H_surf, surf_th) if surf_th > 0 else np.eye(8, dtype=np.complex128)
        theta_B = (np.pi / 4.0) * np.tanh(pi_src * direct_d)
        U_B = expm_hermitian(self.H_B, theta_B) if theta_B > 0 else np.eye(8, dtype=np.complex128)
        ws.apply_subspace_unitary(U_B @ self.U_12 @ self.U_01 @ U_0, [0, 1, 2])
        for q in (0, 1, 2):
            _, Cq, _, _ = order_metrics(ws.partial_trace_single(q))
            mu_eff = self.mu_base[q] * float(np.exp(-10.0 * (Cq ** 2)))
            ws.dephase_qubit(q, mu_eff)
        for q in (0, 1, 2):
            _, _, _, bq = order_metrics(ws.partial_trace_single(q))
            if bq == 1:
                ws.snap_z2(q)
            elif bq == 8:
                ws.dephase_qubit(q, 1.0)
        return ws.rho, (
            order_metrics(ws.partial_trace_single(0))[3],
            order_metrics(ws.partial_trace_single(1))[3],
            order_metrics(ws.partial_trace_single(2)),
        )

    def ingest_claim(self, claim: str, polarity: int, source_precision: float = 1.0) -> dict:
        _, key_words = self.enc.encode_key(claim)
        idx, dist = self._find_nearest(key_words)

        if idx == -1 or dist > self.mint_tau:
            if source_precision < 0.20:
                self.rumors_blocked += 1
                return {"action": "REJECT_LOW_TRUST_NEW", "concept_id": -1, "bit_width": 1}
            self.keys.append(key_words)
            self.axioms.append(int(polarity))
            self.gate_rhos.append(None)
            self.bit_widths.append(1)
            return {"action": "MINT_NEW_Z2", "concept_id": len(self.keys) - 1, "z2": int(polarity), "bit_width": 1}

        if int(polarity) == self.axioms[idx]:
            self.gate_rhos[idx] = None
            self.bit_widths[idx] = 1
            return {"action": "CONFIRM_Z2", "concept_id": idx, "z2": self.axioms[idx], "hamming_dist": dist, "bit_width": 1}

        rho_cur = self.gate_rhos[idx] if self.gate_rhos[idx] is not None else self._zero_rho.copy()
        if source_precision >= 1.5:
            rho_next, (b0, b1, (_, C2, _, b2)) = self._gate_step(rho_cur, direct_d=1.0, pi_src=source_precision)
        elif source_precision >= 0.25:
            rho_next, (b0, b1, (_, C2, _, b2)) = self._gate_step(rho_cur, surf_th=0.52)
        else:
            rho_next, (b0, b1, (_, C2, _, b2)) = self._gate_step(rho_cur, direct_d=1.0, pi_src=source_precision)

        if b2 == 32:
            self.axioms[idx] = int(polarity)
            self.gate_rhos[idx] = None
            self.bit_widths[idx] = 1
            return {"action": "FLIP_Z2", "concept_id": idx, "z2": int(polarity), "C2": round(C2, 4), "bit_width": 1}
        elif max(b0, b1, b2) >= 4:
            self.gate_rhos[idx] = rho_next
            self.bit_widths[idx] = max(b1, b2)
            return {"action": "WAKE_BUFFER", "concept_id": idx, "z2": self.axioms[idx], "bit_width": max(b1, b2)}
        else:
            self.gate_rhos[idx] = None
            self.bit_widths[idx] = 1
            self.rumors_blocked += 1
            return {"action": "BLOCKED_RUMOR", "concept_id": idx, "z2": self.axioms[idx], "bit_width": 1}

    def query_z2(self, claim: str) -> dict:
        _, qk = self.enc.encode_key(claim)
        idx, dist = self._find_nearest(qk)
        if idx < 0 or dist > self.mint_tau:
            return {"found": False, "z2": -1, "bit_width": 0, "hamming_dist": dist}
        return {
            "found": True,
            "concept_id": idx,
            "z2": self.axioms[idx],
            "bit_width": self.bit_widths[idx],
            "hamming_dist": dist,
        }

    def memory_bytes(self) -> int:
        # 16 bytes (128-bit key) + 0.125 bytes (1-bit Z2 axiom) per concept
        return int(len(self.keys) * 16.125)

    def dispatch_tool_call(self, name: str, arguments: str | dict) -> str:
        """Standard OpenAI/xLAM JSON tool-call dispatcher."""
        args = json.loads(arguments) if isinstance(arguments, str) else arguments
        if name == "ingest_claim":
            res = self.ingest_claim(args["claim"], int(args["polarity"]), float(args["source_precision"]))
        elif name == "query_z2":
            res = self.query_z2(args["claim"])
        elif name == "falsify_hypothesis":
            status = self.popperian.falsify(int(args["hyp_idx"]), float(args["source_precision"]))
            res = {"status": status, "alive": int(np.sum(self.popperian.neg_mask == 0))}
        elif name == "get_memory_stats":
            res = {
                "concepts": len(self.keys),
                "rumors_blocked": self.rumors_blocked,
                "memory_bytes": self.memory_bytes(),
            }
        else:
            res = {"error": f"Unknown tool: {name}"}
        return json.dumps(res)
