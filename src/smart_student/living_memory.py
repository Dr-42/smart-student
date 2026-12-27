# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""
Unsupervised Real-Text Living Memory Engine for smart-student 0.0.3.
Combines deterministic SimHash 64-bit key minting with the exact N=7
VariableBitUncertaintyGate and 1-bit Z2 crystallized axiom store.
"""

from __future__ import annotations
import hashlib
import re
import numpy as np

from .index import popcount64
from .workspace import WorkspaceN7, expm_hermitian, kron3, I2, Y, P1, order_metrics

NEGATION_PATTERNS = [
    r"\bnot\b", r"\bno longer\b", r"\bfails to\b", r"\bdoes not\b", r"\bdo not\b",
    r"\bretracted\b", r"\brefuted\b", r"\bdisproved\b", r"\boverturned\b",
    r"\bfalse\b", r"\bineffective\b", r"\bdebunked\b", r"\bno evidence\b",
]
STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "of", "to", "for",
    "and", "or", "that", "this", "with", "by", "as", "at", "from", "study",
    "shows", "show", "report", "reports", "paper", "claim", "claims", "new",
    "update", "retraction", "rumor", "blog", "post", "not", "no", "longer",
    "does", "do", "fails", "retracted", "refuted", "disproved", "overturned",
    "false", "debunked", "evidence", "actually", "truly", "still", "very",
}


def stable_hash32(tag: str, token: str) -> int:
    """Process-deterministic 32-bit hash (immune to PYTHONHASHSEED)."""
    digest = hashlib.blake2b(f"{tag}:{token}".encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little")


class UnsupervisedTextEncoder:
    """
    Zero-label text front-end mapping natural-language claims to:
      - Dense char+word n-gram embedding in R^dim
      - Typo- and paraphrase-tolerant 64-bit SimHash key
      - Claim polarity in {0, 1} (affirmative vs. negated/retracted)
    """

    def __init__(self, dim: int = 512, seed: int = 42):
        self.dim = dim
        rng = np.random.default_rng(seed)
        self.R64 = rng.normal(0.0, 1.0, size=(dim, 64)).astype(np.float32)

    def extract_polarity(self, text: str) -> int:
        low = text.lower()
        for pat in NEGATION_PATTERNS:
            if re.search(pat, low):
                return 0
        return 1

    def topic_vector(self, text: str) -> np.ndarray:
        low = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        tokens = [w for w in low.split() if w not in STOP_WORDS and len(w) >= 2]
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in tokens:
            stem = tok[:6]
            wsign = 1.0 if (stable_hash32("ws", stem) & 1) == 0 else -1.0
            vec[stable_hash32("w", stem) % self.dim] += 2.2 * wsign
            padded = f"<{tok}>"
            for n in (3, 4):
                for i in range(len(padded) - n + 1):
                    ng = padded[i : i + n]
                    hv = stable_hash32("c", ng) % self.dim
                    sign = 1.0 if (stable_hash32("s", ng) & 1) == 0 else -1.0
                    vec[hv] += 0.65 * sign
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else vec

    def encode(self, text: str) -> tuple[np.ndarray, int, int]:
        vec = self.topic_vector(text)
        bits = ((vec @ self.R64) >= 0.0).astype(np.uint8)
        key_u64 = int(np.packbits(bits, bitorder="little").view(np.uint64)[0])
        return vec, key_u64, self.extract_polarity(text)


class LivingMemoryEngine:
    """
    Real-text Living Memory store with unsupervised 64-bit key minting,
    exact N=7 complex gate waking (Path-A drift + Path-B shock), and
    1-bit Z2 re-crystallization.
    """

    def __init__(
        self,
        encoder: UnsupervisedTextEncoder | None = None,
        mint_hamming_tau: int = 20,
        alpha: float = 0.72,
        g0: float = 0.70,
    ):
        self.enc = encoder or UnsupervisedTextEncoder()
        self.mint_tau = mint_hamming_tau
        self.keys: list[int] = []
        self.axioms: list[int] = []
        self.gate_rhos: list[np.ndarray | None] = []
        self.bit_widths: list[int] = []

        self.alpha = alpha
        self.g0 = g0
        self.mu_base = [0.22, 0.16, 0.14]
        self.H_01 = kron3(P1, Y, I2)
        self.H_12 = kron3(I2, P1, Y)
        self.H_surf = kron3(Y, I2, I2)
        self.H_B = kron3(I2, I2, Y)
        self.U_01 = expm_hermitian(self.H_01, self.g0 * np.exp(-self.alpha * 1))
        self.U_12 = expm_hermitian(self.H_12, self.g0 * np.exp(-self.alpha * 2))
        self._zero_rho = WorkspaceN7().rho.copy()

    def _find_nearest(self, key_u64: int) -> tuple[int, int]:
        if not self.keys:
            return -1, 65
        arr = np.array(self.keys, dtype=np.uint64)
        dists = popcount64(arr ^ np.uint64(key_u64))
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
        m0 = order_metrics(ws.partial_trace_single(0))
        m1 = order_metrics(ws.partial_trace_single(1))
        m2 = order_metrics(ws.partial_trace_single(2))
        return ws.rho, (m0[3], m1[3], m2)

    def ingest(self, text: str, source_precision: float = 1.0) -> str:
        _, key_u64, pol = self.enc.encode(text)
        idx, dist = self._find_nearest(key_u64)

        if idx == -1 or dist > self.mint_tau:
            if source_precision < 0.20:
                return "REJECT_LOW_TRUST_NEW"
            self.keys.append(key_u64)
            self.axioms.append(pol)
            self.gate_rhos.append(None)
            self.bit_widths.append(1)
            return f"MINT_NEW_Z2(id={len(self.keys)-1}, val={pol})"

        if pol == self.axioms[idx]:
            self.gate_rhos[idx] = None
            self.bit_widths[idx] = 1
            return f"CONFIRM_Z2(id={idx}, d={dist}b)"

        rho_cur = self.gate_rhos[idx] if self.gate_rhos[idx] is not None else self._zero_rho.copy()
        if source_precision >= 1.5:
            rho_next, (b0, b1, (_, C2, _, b2)) = self._gate_step(rho_cur, direct_d=1.0, pi_src=source_precision)
        elif source_precision >= 0.25:
            rho_next, (b0, b1, (_, C2, _, b2)) = self._gate_step(rho_cur, surf_th=0.52)
        else:
            rho_next, (b0, b1, (_, C2, _, b2)) = self._gate_step(rho_cur, direct_d=1.0, pi_src=source_precision)

        if b2 == 32:
            self.axioms[idx] = pol
            self.gate_rhos[idx] = None
            self.bit_widths[idx] = 1
            return f"FLIP_Z2(id={idx}, 32b->1b, new={pol}, C2={C2:.2f})"
        elif max(b0, b1, b2) >= 4:
            self.gate_rhos[idx] = rho_next
            self.bit_widths[idx] = max(b1, b2)
            return f"WAKE_BUFFER(id={idx}, k0={b0}b/k1={b1}b/k2={b2}b)"
        else:
            self.gate_rhos[idx] = None
            self.bit_widths[idx] = 1
            return f"BLOCKED_RUMOR(id={idx}, stayed=1b)"

    def query(self, question: str) -> tuple[int, int]:
        _, qk, _ = self.enc.encode(question)
        idx, dist = self._find_nearest(qk)
        return (self.axioms[idx], dist) if idx >= 0 else (-1, 65)

    def memory_bytes(self) -> int:
        return int(len(self.keys) * 8.125)
