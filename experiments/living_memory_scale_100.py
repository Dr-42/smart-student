# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""
0.0.3 Milestone 3 (Scaled): 193-Claim Living Memory vs. Standard Cosine-Similarity RAG
---------------------------------------------------------------------------------------
Stress-tests smart-student (64-bit and 128-bit keys) against CosineRAG (Top-1, Top-3,
Top-5) on a 193-event natural-language scientific stream spanning 40 distinct concepts:
  1. Stable Axioms + Paraphrases + Typos + Multi-Source Rumor Floods (12 concepts)
  2. Official High-Precision Retractions — Path-B 1-Step Flips (10 concepts)
  3. Gradual Multi-Study Reversals — Path-A Anti-Zeno Drift (8 concepts)
  4. Cascading Retractions — 5 Root Claims + 5 Dependent Downstream Claims (10 concepts)
     where retracting a root claim propagates invalidation across dependency edges
     even when no direct retraction was published for the downstream claim.
"""

import hashlib
import re
import time
import numpy as np

np.random.seed(42)

# ---------------------------------------------------------------------------
# Exact N=7 (128x128) Workspace + Variable-Bit Gate Primitives
# ---------------------------------------------------------------------------
I2 = np.eye(2, dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
P1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def stable_hash32(tag: str, token: str) -> int:
    digest = hashlib.blake2b(f"{tag}:{token}".encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little")


def popcount_words(arr_u64: np.ndarray) -> np.ndarray:
    """Hamming weight of (N, W) uint64 array -> (N,) int32."""
    n = arr_u64.shape[0]
    b = arr_u64.view(np.uint8).reshape(n, -1)
    return POPCOUNT_LUT[b].sum(axis=1, dtype=np.int32)


def kron3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return np.kron(np.kron(a, b), c)


def expm_hermitian(H: np.ndarray, theta: float) -> np.ndarray:
    vals, vecs = np.linalg.eigh(H)
    return vecs @ np.diag(np.exp(-1j * theta * vals)) @ vecs.conj().T


def apply_3q_on_012(rho_128: np.ndarray, U8: np.ndarray) -> np.ndarray:
    t = rho_128.reshape(8, 16, 8, 16)
    return np.einsum("ia,abcd,kc->ibkd", U8, t, U8.conj()).reshape(128, 128)


def partial_trace_single_N7(rho_128: np.ndarray, q: int) -> np.ndarray:
    t = rho_128.reshape([2] * 14)
    other = [i for i in range(7) if i != q]
    perm = [q] + other
    return np.einsum("aibi->ab", np.transpose(t, perm + [p + 7 for p in perm]).reshape(2, 64, 2, 64))


def dephase_qubit_N7(rho_128: np.ndarray, q: int, mu: float) -> np.ndarray:
    if mu <= 0.0:
        return rho_128
    other = [i for i in range(7) if i != q]
    perm = [q] + other
    inv_perm = np.argsort(perm)
    t = np.transpose(rho_128.reshape([2] * 14), perm + [p + 7 for p in perm]).reshape(2, 64, 2, 64)
    t[0, :, 1, :] *= (1.0 - mu)
    t[1, :, 0, :] *= (1.0 - mu)
    inv_axes = list(inv_perm) + [int(p) + 7 for p in inv_perm]
    return np.transpose(t.reshape([2] * 14), inv_axes).reshape(128, 128)


def snap_z2_N7(rho_128: np.ndarray, q: int) -> np.ndarray:
    rho_d = dephase_qubit_N7(rho_128, q, 1.0)
    rk = partial_trace_single_N7(rho_d, q)
    winner = 1 if float(np.real(rk[1, 1])) >= 0.5 else 0
    other = [i for i in range(7) if i != q]
    perm = [q] + other
    inv_perm = np.argsort(perm)
    t = np.transpose(rho_d.reshape([2] * 14), perm + [p + 7 for p in perm]).reshape(2, 64, 2, 64)
    loser = 1 - winner
    t[loser, :, :, :] = 0.0
    t[:, :, loser, :] = 0.0
    inv_axes = list(inv_perm) + [int(p) + 7 for p in inv_perm]
    out = np.transpose(t.reshape([2] * 14), inv_axes).reshape(128, 128)
    tr = float(np.real(np.trace(out)))
    return out / tr if tr > 1e-12 else rho_d


def order_metrics_N7(rho_128: np.ndarray, q: int) -> tuple[float, float, float, int]:
    rk = partial_trace_single_N7(rho_128, q)
    p1 = float(np.real(rk[1, 1]))
    C = float(2.0 * np.abs(rk[0, 1]))
    p = float(np.clip(p1, 1e-12, 1.0 - 1e-12))
    H = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    if C >= 0.18:
        bits = 32
    elif H >= 0.45:
        bits = 8
    elif C >= 0.08 or H >= 0.05:
        bits = 4
    else:
        bits = 1
    return p1, C, H, bits


# ---------------------------------------------------------------------------
# Unsupervised Text Encoder (Signed blake2b Char+Word -> 64b or 128b SimHash)
# ---------------------------------------------------------------------------
NEGATION_PATTERNS = [
    r"\bnot\b", r"\bno longer\b", r"\bfails to\b", r"\bdoes not\b", r"\bdo not\b",
    r"\bretracted\b", r"\brefuted\b", r"\bdisproved\b", r"\boverturned\b",
    r"\bfalse\b", r"\bineffective\b", r"\bdebunked\b", r"\bno evidence\b",
    r"\bcannot\b", r"\bnever\b",
]
STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "of", "to", "for",
    "and", "or", "that", "this", "with", "by", "as", "at", "from", "study",
    "shows", "show", "report", "reports", "paper", "claim", "claims", "new",
    "update", "retraction", "rumor", "blog", "post", "not", "no", "longer",
    "does", "do", "fails", "retracted", "refuted", "disproved", "overturned",
    "false", "debunked", "evidence", "actually", "truly", "still", "very",
    "anonymous", "viral", "unverified", "forum", "thread", "podcast", "tabloid",
    "nature", "science", "lancet", "official", "notice", "confirms", "finds",
    "trial", "cohort", "meta", "analysis", "audit", "consensus", "followup",
    "replication", "independent", "cannot", "never", "ineffective",
}


class UnsupervisedTextEncoder:
    def __init__(self, dim: int = 512, key_bits: int = 128, seed: int = 42):
        assert key_bits in (64, 128)
        self.dim = dim
        self.key_bits = key_bits
        self.n_words = key_bits // 64
        rng = np.random.default_rng(seed)
        self.R = rng.normal(0.0, 1.0, size=(dim, key_bits)).astype(np.float32)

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

    def encode(self, text: str) -> tuple[np.ndarray, np.ndarray, int]:
        vec = self.topic_vector(text)
        bits = ((vec @ self.R) >= 0.0).astype(np.uint8)
        words = np.packbits(bits, bitorder="little").view(np.uint64).copy()
        return vec, words, self.extract_polarity(text)


# ---------------------------------------------------------------------------
# Baseline: Standard Cosine-Similarity Vector RAG (Top-1, Top-3, Top-5)
# ---------------------------------------------------------------------------
class CosineRAGBaseline:
    def __init__(self, encoder: UnsupervisedTextEncoder):
        self.enc = encoder
        self.vecs: list[np.ndarray] = []
        self.pols: list[int] = []

    def ingest(self, text: str) -> None:
        vec, _, pol = self.enc.encode(text)
        self.vecs.append(vec)
        self.pols.append(pol)

    def query(self, question: str, top_k: int = 1) -> int:
        qv, _, _ = self.enc.encode(question)
        mat = np.vstack(self.vecs)
        sims = mat @ qv
        k = min(top_k, len(self.vecs))
        top_idx = np.argsort(sims)[-k:]
        votes = [self.pols[int(i)] for i in top_idx]
        return 1 if sum(votes) >= (len(votes) / 2.0) else 0

    def memory_bytes(self) -> int:
        return len(self.vecs) * self.enc.dim * 4


# ---------------------------------------------------------------------------
# smart-student (0.0.3): Living Memory + Relational Retraction Cascade
# ---------------------------------------------------------------------------
class LivingMemoryCascade003:
    def __init__(self, encoder: UnsupervisedTextEncoder, mint_hamming_tau: int):
        self.enc = encoder
        self.mint_tau = mint_hamming_tau
        self.keys: list[np.ndarray] = []
        self.axioms: list[int] = []
        self.gate_rhos: list[np.ndarray | None] = []
        self.bit_widths: list[int] = []
        self.dependents: dict[int, list[int]] = {}
        self.rumors_blocked = 0
        self.cascades_triggered = 0

        self.alpha, self.g0 = 0.72, 0.70
        self.mu_base = [0.22, 0.16, 0.14]
        self.H_01 = kron3(P1, Y, I2)
        self.H_12 = kron3(I2, P1, Y)
        self.H_surf = kron3(Y, I2, I2)
        self.H_B = kron3(I2, I2, Y)
        self.U_01 = expm_hermitian(self.H_01, self.g0 * np.exp(-self.alpha * 1))
        self.U_12 = expm_hermitian(self.H_12, self.g0 * np.exp(-self.alpha * 2))
        psi0 = np.zeros(128, dtype=np.complex128)
        psi0[0] = 1.0
        self.rho_zero = np.outer(psi0, psi0.conj())

    def _find_nearest(self, key_words: np.ndarray) -> tuple[int, int]:
        if not self.keys:
            return -1, self.enc.key_bits + 1
        arr = np.vstack(self.keys)
        dists = popcount_words(arr ^ key_words)
        loc = int(np.argmin(dists))
        return loc, int(dists[loc])

    def _gate_step(self, rho_in, surf_th=0.0, direct_d=0.0, pi_src=0.0):
        U_0 = expm_hermitian(self.H_surf, surf_th) if surf_th > 0 else np.eye(8, dtype=np.complex128)
        theta_B = (np.pi / 4.0) * np.tanh(pi_src * direct_d)
        U_B = expm_hermitian(self.H_B, theta_B) if theta_B > 0 else np.eye(8, dtype=np.complex128)
        rho = apply_3q_on_012(rho_in, U_B @ self.U_12 @ self.U_01 @ U_0)
        for q in (0, 1, 2):
            _, Cq, _, _ = order_metrics_N7(rho, q)
            mu_eff = self.mu_base[q] * float(np.exp(-10.0 * (Cq ** 2)))
            rho = dephase_qubit_N7(rho, q, mu_eff)
        for q in (0, 1, 2):
            _, _, _, bq = order_metrics_N7(rho, q)
            if bq == 1:
                rho = snap_z2_N7(rho, q)
            elif bq == 8:
                rho = dephase_qubit_N7(rho, q, 1.0)
        return rho, (order_metrics_N7(rho, 0)[3], order_metrics_N7(rho, 1)[3], order_metrics_N7(rho, 2))

    def register_dependency(self, root_text: str, child_text: str) -> None:
        _, rk, _ = self.enc.encode(root_text)
        _, ck, _ = self.enc.encode(child_text)
        r_idx, _ = self._find_nearest(rk)
        c_idx, _ = self._find_nearest(ck)
        if r_idx >= 0 and c_idx >= 0 and r_idx != c_idx:
            self.dependents.setdefault(r_idx, [])
            if c_idx not in self.dependents[r_idx]:
                self.dependents[r_idx].append(c_idx)

    def _propagate_retraction(self, root_idx: int, pi_src: float) -> int:
        flipped = 0
        queue = list(self.dependents.get(root_idx, []))
        visited = {root_idx}
        while queue:
            cid = queue.pop(0)
            if cid in visited:
                continue
            visited.add(cid)
            if self.axioms[cid] == 0:
                continue
            rho_cur = self.gate_rhos[cid] if self.gate_rhos[cid] is not None else self.rho_zero.copy()
            _, (_, _, (_, _, _, b2)) = self._gate_step(rho_cur, direct_d=1.0, pi_src=pi_src)
            if b2 == 32:
                self.axioms[cid] = 0
                self.gate_rhos[cid] = None
                self.bit_widths[cid] = 1
                flipped += 1
                self.cascades_triggered += 1
                queue.extend(self.dependents.get(cid, []))
        return flipped

    def ingest(self, text: str, source_precision: float = 1.0) -> str:
        _, key_words, pol = self.enc.encode(text)
        idx, dist = self._find_nearest(key_words)

        if idx == -1 or dist > self.mint_tau:
            if source_precision < 0.20:
                self.rumors_blocked += 1
                return "REJECT_LOW_TRUST_NEW"
            self.keys.append(key_words)
            self.axioms.append(pol)
            self.gate_rhos.append(None)
            self.bit_widths.append(1)
            return f"MINT_NEW_Z2(id={len(self.keys)-1})"

        if pol == self.axioms[idx]:
            self.gate_rhos[idx] = None
            self.bit_widths[idx] = 1
            return f"CONFIRM_Z2(id={idx})"

        rho_cur = self.gate_rhos[idx] if self.gate_rhos[idx] is not None else self.rho_zero.copy()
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
            casc = self._propagate_retraction(idx, pi_src=source_precision) if pol == 0 else 0
            return f"FLIP_Z2(id={idx}, casc={casc})"
        elif max(b0, b1, b2) >= 4:
            self.gate_rhos[idx] = rho_next
            self.bit_widths[idx] = max(b1, b2)
            return f"WAKE_BUFFER(id={idx}, k2={b2}b)"
        else:
            self.gate_rhos[idx] = None
            self.bit_widths[idx] = 1
            self.rumors_blocked += 1
            return f"BLOCKED_RUMOR(id={idx})"

    def query(self, question: str) -> tuple[int, int]:
        _, qk, _ = self.enc.encode(question)
        idx, dist = self._find_nearest(qk)
        return (self.axioms[idx], dist) if idx >= 0 else (-1, self.enc.key_bits + 1)

    def memory_bytes(self) -> int:
        key_bytes = self.enc.key_bits / 8.0
        edges = sum(len(v) for v in self.dependents.values())
        return int(len(self.keys) * (key_bytes + 0.125) + edges * 4)


# ---------------------------------------------------------------------------
# 40-Concept / 193-Claim Natural-Language Benchmark Builder
# ---------------------------------------------------------------------------
def build_corpus():
    stable_concepts = [
        (
            "Mitochondrial DNA inherits strictly through the maternal lineage",
            "Mitchondrial DNA inherits strictly through maternal lineage",
            "mitochondrial DNA does not inherit through maternal lineage",
            "Is mitchondrial DNA inherited via maternal lineage?",
        ),
        (
            "CRISPR Cas9 introduces targeted double strand breaks in genomic DNA",
            "CRISPR-Cas9 creates targeted double strand DNA breaks in genomes",
            "CRISPR Cas9 fails to introduce targeted double strand breaks in genomic DNA",
            "Does CRISPR Cas9 make targeted double strand breaks in genomic DNA?",
        ),
        (
            "Task positive network activity anticorrelates with default mode network flow",
            "TPZ task positive activity anticorrelates with default mode network flow",
            "task positive network activity does not anticorrelate with default mode network flow",
            "Does task positive network anticorrelate with default mode network?",
        ),
        (
            "Ribosomes translate messenger RNA codons into polypeptide chains",
            "Ribsomes translate messenger RNA codons into polypeptide chains",
            "ribosomes do not translate messenger RNA codons into polypeptide chains",
            "Do ribosomes translate messenger RNA codons into polypeptide chains?",
        ),
        (
            "Superconducting Josephson junctions exhibit zero resistance tunneling currents",
            "Superconducting Jospehson junctions show zero resistance tunneling currents",
            "superconducting Josephson junctions cannot exhibit zero resistance tunneling currents",
            "Do superconducting Josephson junctions exhibit zero resistance tunneling currents?",
        ),
        (
            "Photosystem two splits water molecules into molecular oxygen during photosynthesis",
            "Photosystem two splits water molecles into oxygen during photosynthesis",
            "photosystem two does not split water molecules into molecular oxygen during photosynthesis",
            "Does photosystem two split water molecules into molecular oxygen?",
        ),
        (
            "Telomerase elongates chromosomal telomere repeats in germline stem cells",
            "Telmerase elongates chromosomal telomere repeats in germline stem cells",
            "telomerase fails to elongate chromosomal telomere repeats in germline stem cells",
            "Does telomerase elongate chromosomal telomere repeats in germline cells?",
        ),
        (
            "Gravitational waves propagate through spacetime vacuum at light velocity",
            "Gravitational waves propogate through spacetime vacuum at light velocity",
            "gravitational waves do not propagate through spacetime vacuum at light velocity",
            "Do gravitational waves propagate through spacetime vacuum at light velocity?",
        ),
        (
            "Adaptive cytotoxic T lymphocytes recognize viral peptides on MHC class one",
            "Adaptive cytotoxic T lympocytes recognize viral peptides on MHC class one",
            "adaptive cytotoxic T lymphocytes do not recognize viral peptides on MHC class one",
            "Do cytotoxic T lymphocytes recognize viral peptides on MHC class one?",
        ),
        (
            "Plate tectonic subduction drives deep oceanic trench volcanism along margins",
            "Plate tectonic subducton drives deep oceanic trench volcanism along margins",
            "plate tectonic subduction does not drive deep oceanic trench volcanism along margins",
            "Does plate tectonic subduction drive deep oceanic trench volcanism?",
        ),
        (
            "Huffman prefix coding achieves optimal symbol compression for discrete entropy",
            "Hufman prefix coding achieves optimal symbol compression for discrete entropy",
            "Huffman prefix coding fails to achieve optimal symbol compression for discrete entropy",
            "Does Huffman prefix coding achieve optimal symbol compression?",
        ),
        (
            "Myelin sheaths accelerate saltatory action potential conduction along axons",
            "Myelin sheths accelerate saltatory action potential conduction along axons",
            "myelin sheaths do not accelerate saltatory action potential conduction along axons",
            "Do myelin sheaths accelerate saltatory action potential conduction?",
        ),
    ]

    retract_concepts = [
        (
            "Room temperature superconductivity occurs in LK99 copper doped apatite",
            "LK99 copper doped apatite exhibits room temperature superconductivity",
            "Copper doped apatite LK99 displays room temperature superconductivity",
            "room temperature superconductivity does not occur in LK99 copper doped apatite",
            "Does room temperature superconductivity occur in LK99 copper doped apatite?",
        ),
        (
            "Amyloid beta oligomer star56 drives memory impairment in Alzheimer models",
            "Beta amyloid star56 oligomer drives memory loss in Alzheimer mice",
            "Oligomer star56 amyloid beta causes memory impairment in Alzheimer models",
            "amyloid beta oligomer star56 is retracted and does not drive memory impairment in Alzheimer models",
            "Does amyloid beta star56 oligomer drive memory impairment in Alzheimer models?",
        ),
        (
            "Acid bath STAP stress reprograms somatic splenocytes into pluripotent stem cells",
            "STAP acid bath stress reprograms somatic splenocytes into pluripotent cells",
            "Somatic splenocytes become pluripotent stem cells under STAP acid bath stress",
            "acid bath STAP stress is retracted and does not reprogram somatic splenocytes into pluripotent stem cells",
            "Does acid bath STAP stress reprogram somatic splenocytes into pluripotent stem cells?",
        ),
        (
            "Arsenic replaces phosphorus inside GFAJ1 extremophile bacterial DNA backbones",
            "GFAJ1 extremophile bacterial DNA backbones substitute arsenic for phosphorus",
            "Extremophile bacterium GFAJ1 builds DNA backbones using arsenic instead of phosphorus",
            "arsenic does not replace phosphorus inside GFAJ1 extremophile bacterial DNA backbones",
            "Does arsenic replace phosphorus in GFAJ1 extremophile bacterial DNA?",
        ),
        (
            "OPERA neutrino beams travel faster than vacuum light speed across Gran Sasso",
            "Gran Sasso OPERA neutrino beams exceed vacuum light speed in transit",
            "Neutrino beams at OPERA Gran Sasso propagate faster than vacuum light speed",
            "OPERA neutrino beams do not travel faster than vacuum light speed across Gran Sasso",
            "Do OPERA neutrino beams travel faster than vacuum light speed?",
        ),
        (
            "Cold fusion palladium electrolysis generates excess nuclear heat at room temperature",
            "Palladium electrolysis cold fusion produces excess nuclear heat at ambient temperature",
            "Room temperature palladium electrolysis triggers cold fusion excess nuclear heat",
            "cold fusion palladium electrolysis does not generate excess nuclear heat at room temperature",
            "Does cold fusion palladium electrolysis generate excess nuclear heat?",
        ),
        (
            "BICEP2 Antarctic telescope polarization proves primordial inflationary gravitational waves",
            "Antarctic BICEP2 polarization confirms primordial inflationary gravitational waves",
            "Primordial inflationary gravitational waves appear in BICEP2 Antarctic polarization",
            "BICEP2 Antarctic telescope polarization is refuted and does not prove primordial inflationary gravitational waves",
            "Does BICEP2 Antarctic polarization prove primordial inflationary gravitational waves?",
        ),
        (
            "Hydroxychloroquine monotherapy lowers mortality in hospitalized COVID19 pneumonia patients",
            "Hospitalized COVID19 pneumonia mortality drops with hydroxychloroquine monotherapy",
            "Monotherapy hydroxychloroquine reduces COVID19 hospitalized pneumonia mortality",
            "hydroxychloroquine monotherapy is ineffective and does not lower mortality in hospitalized COVID19 pneumonia patients",
            "Does hydroxychloroquine monotherapy lower mortality in hospitalized COVID19 patients?",
        ),
        (
            "Carbonaceous sulfur hydride achieves room temperature superconductivity under diamond anvil",
            "Diamond anvil carbonaceous sulfur hydride shows room temperature superconductivity",
            "Room temperature superconductivity emerges in carbonaceous sulfur hydride anvil cells",
            "carbonaceous sulfur hydride is retracted and does not achieve room temperature superconductivity under diamond anvil",
            "Does carbonaceous sulfur hydride achieve room temperature superconductivity?",
        ),
        (
            "Power posing posture elevates salivary testosterone while suppressing cortisol levels",
            "Salivary testosterone rises and cortisol drops after power posing posture",
            "Expansive power posing posture boosts salivary testosterone and lowers cortisol",
            "power posing posture fails to elevate salivary testosterone or suppress cortisol levels",
            "Does power posing posture elevate salivary testosterone levels?",
        ),
    ]

    drift_concepts = [
        (
            "Daily low dose aspirin prevents primary cardiovascular events in healthy elderly",
            "Aspirin daily low dose prevents primary cardiovascular events in older adults",
            "daily low dose aspirin fails to prevent primary cardiovascular events in healthy elderly",
            "Does daily low dose aspirin prevent primary cardiovascular events in healthy elderly?",
        ),
        (
            "High dose niacin supplementation reduces coronary heart attacks alongside statins",
            "Statin patients taking high dose niacin experience fewer coronary heart attacks",
            "high dose niacin supplementation does not reduce coronary heart attacks alongside statins",
            "Does high dose niacin supplementation reduce coronary heart attacks alongside statins?",
        ),
        (
            "Routine knee arthroscopy lavage relieves degenerative osteoarthritis joint pain",
            "Degenerative osteoarthritis joint pain improves after routine knee arthroscopy lavage",
            "routine knee arthroscopy lavage fails to relieve degenerative osteoarthritis joint pain",
            "Does routine knee arthroscopy lavage relieve degenerative osteoarthritis pain?",
        ),
        (
            "Beta carotene antioxidant capsules lower lung cancer incidence among heavy smokers",
            "Heavy smokers taking beta carotene antioxidant capsules see lower lung cancer risk",
            "beta carotene antioxidant capsules do not lower lung cancer incidence among heavy smokers",
            "Do beta carotene antioxidant capsules lower lung cancer incidence in smokers?",
        ),
        (
            "Vertebroplasty bone cement injection outperforms sham procedure for osteoporotic fractures",
            "Osteoporotic spinal fractures heal better with vertebroplasty bone cement injection",
            "vertebroplasty bone cement injection fails to outperform sham procedure for osteoporotic fractures",
            "Does vertebroplasty bone cement outperform sham for osteoporotic fractures?",
        ),
        (
            "Estrogen progestin hormone replacement protects postmenopausal women against coronary disease",
            "Postmenopausal coronary disease drops under estrogen progestin hormone replacement",
            "estrogen progestin hormone replacement does not protect postmenopausal women against coronary disease",
            "Does estrogen progestin hormone replacement protect against coronary disease?",
        ),
        (
            "Vitamin E megadose therapy prevents primary prostate carcinoma in adult men",
            "Adult men taking vitamin E megadose therapy show lower prostate carcinoma rates",
            "vitamin E megadose therapy fails to prevent primary prostate carcinoma in adult men",
            "Does vitamin E megadose therapy prevent primary prostate carcinoma?",
        ),
        (
            "Intensive glycemic control below six percent reduces macrovascular mortality in diabetes",
            "Macrovascular diabetes mortality falls with intensive glycemic control below six percent",
            "intensive glycemic control below six percent does not reduce macrovascular mortality in diabetes",
            "Does intensive glycemic control below six percent reduce macrovascular mortality?",
        ),
    ]

    cascade_pairs = [
        (
            "Majorana zero mode quantized conductance plateau exists in indium antimonide nanowires",
            "Indium antimonide nanowire conductance exhibits Majorana zero mode quantized plateau",
            "Majorana zero mode quantized conductance plateau is retracted and does not exist in indium antimonide nanowires",
            "Does Majorana zero mode quantized plateau exist in indium antimonide nanowires?",
            "Braided indium antimonide nanowire qubits enable fault tolerant topological quantum gates",
            "Fault tolerant topological quantum gates run on braided indium antimonide nanowire qubits",
            "Do braided indium antimonide nanowire qubits enable fault tolerant topological gates?",
        ),
        (
            "Lutetium nitrogen hydride reaches ambient pressure superconductivity near room temperature",
            "Ambient pressure room temperature superconductivity occurs in lutetium nitrogen hydride",
            "lutetium nitrogen hydride is retracted and does not reach ambient pressure superconductivity near room temperature",
            "Does lutetium nitrogen hydride reach ambient pressure superconductivity?",
            "Lutetium hydride lossless power cables replace cryogenic niobium grids in substations",
            "Substation cryogenic niobium grids get replaced by lutetium hydride lossless power cables",
            "Can lutetium hydride lossless cables replace cryogenic niobium grids?",
        ),
        (
            "Pentaquark theta plus baryon resonance appears in Jefferson Lab photoproduction spectra",
            "Jefferson Lab photoproduction spectra reveal pentaquark theta plus baryon resonance",
            "pentaquark theta plus baryon resonance is refuted and does not appear in Jefferson Lab photoproduction spectra",
            "Does pentaquark theta plus resonance appear in Jefferson Lab spectra?",
            "Chiral soliton exotic five quark hadrons explain anomalous kaon photoproduction peaks",
            "Anomalous kaon photoproduction peaks arise from chiral soliton exotic five quark hadrons",
            "Do chiral soliton five quark hadrons explain anomalous kaon photoproduction peaks?",
        ),
        (
            "Retrovirus XMRV infection causes chronic fatigue syndrome across clinical cohorts",
            "Clinical chronic fatigue syndrome cohorts harbor causal retrovirus XMRV infection",
            "retrovirus XMRV infection is retracted and does not cause chronic fatigue syndrome across clinical cohorts",
            "Does retrovirus XMRV infection cause chronic fatigue syndrome?",
            "Antiretroviral zidovudine regimens suppress XMRV viral load in chronic fatigue clinics",
            "Chronic fatigue clinics use antiretroviral zidovudine regimens to suppress XMRV load",
            "Do antiretroviral zidovudine regimens suppress XMRV in chronic fatigue clinics?",
        ),
        (
            "Memory transfer RNA extracts transmit trained maze avoidance between flatworm planaria",
            "Flatworm planaria acquire trained maze avoidance via memory transfer RNA extracts",
            "memory transfer RNA extracts are refuted and do not transmit trained maze avoidance between flatworm planaria",
            "Do memory transfer RNA extracts transmit maze avoidance in planaria?",
            "Synthetic oligonucleotide memory pills encode behavioral conditioning in vertebrate brains",
            "Behavioral conditioning gets encoded in vertebrate brains by oligonucleotide memory pills",
            "Can synthetic oligonucleotide memory pills encode behavioral conditioning?",
        ),
    ]

    rumor_prefixes = [
        "Anonymous blog claims",
        "Viral forum thread claims",
        "Unverified podcast rumor says",
        "Clickbait tabloid post claims",
    ]
    drift_prefixes = [
        "Independent cohort trial finds",
        "Followup multicenter study shows",
        "Meta analysis confirms",
        "Updated clinical consensus finds",
        "Longitudinal replication audit confirms",
    ]

    stream, dependencies, eval_set = [], [], []
    for base, para, neg, q in stable_concepts:
        stream.append((base, 1.5, "BASE"))
        stream.append((para, 1.0, "PARA_TYPO"))
        for idx_r, pref in enumerate(rumor_prefixes):
            stream.append((f"{pref} {neg}", 0.04 + 0.01 * (idx_r % 2), "RUMOR"))
        eval_set.append((q, 1, "Stable + 4x Rumor Flood"))

    for base, p1, p2, neg, q in retract_concepts:
        stream.append((base, 1.5, "BASE"))
        stream.append((p1, 1.0, "PARA"))
        stream.append((p2, 1.0, "PARA"))
        stream.append((f"Official Nature retraction notice confirms {neg}", 2.5, "RETRACT_B"))
        eval_set.append((q, 0, "Path-B Official Retraction"))

    for base, para, neg, q in drift_concepts:
        stream.append((base, 1.5, "BASE"))
        stream.append((para, 1.0, "PARA"))
        for pref in drift_prefixes:
            stream.append((f"{pref} {neg}", 0.45, "DRIFT_A"))
        eval_set.append((q, 0, "Path-A Multi-Study Drift"))

    for r_base, r_para, r_neg, r_q, c_base, c_para, c_q in cascade_pairs:
        stream.append((r_base, 1.5, "BASE_ROOT"))
        stream.append((r_para, 1.0, "PARA_ROOT"))
        stream.append((c_base, 1.5, "BASE_CHILD"))
        stream.append((c_para, 1.0, "PARA_CHILD"))
        dependencies.append((r_base, c_base))
        stream.append((f"Official Science retraction notice confirms {r_neg}", 2.5, "CASCADE_B"))
        eval_set.append((r_q, 0, "Cascade Root Retraction"))
        eval_set.append((c_q, 0, "Cascade Downstream Auto-Flip"))

    return stream, dependencies, eval_set


def run_scaled_benchmark():
    enc64 = UnsupervisedTextEncoder(dim=512, key_bits=64, seed=42)
    enc128 = UnsupervisedTextEncoder(dim=512, key_bits=128, seed=42)
    rag = CosineRAGBaseline(enc128)
    mem64 = LivingMemoryCascade003(enc64, mint_hamming_tau=19)
    mem128 = LivingMemoryCascade003(enc128, mint_hamming_tau=38)

    stream, dependencies, eval_set = build_corpus()
    dep_map = {child: root for root, child in dependencies}

    t0 = time.perf_counter()
    for text, pi, tag in stream:
        rag.ingest(text)
        mem64.ingest(text, source_precision=pi)
        mem128.ingest(text, source_precision=pi)
        if tag == "BASE_CHILD" and text in dep_map:
            mem64.register_dependency(dep_map[text], text)
            mem128.register_dependency(dep_map[text], text)
    t_ingest_ms = (time.perf_counter() - t0) * 1000.0

    cats = {}
    t_q0 = time.perf_counter()
    for q, truth, cat in eval_set:
        r1 = rag.query(q, top_k=1)
        r3 = rag.query(q, top_k=3)
        r5 = rag.query(q, top_k=5)
        s64, _ = mem64.query(q)
        s128, d128 = mem128.query(q)
        rec = cats.setdefault(cat, {"n": 0, "r1": 0, "r3": 0, "r5": 0, "s64": 0, "s128": 0, "d128": []})
        rec["n"] += 1
        rec["r1"] += int(r1 == truth)
        rec["r3"] += int(r3 == truth)
        rec["r5"] += int(r5 == truth)
        rec["s64"] += int(s64 == truth)
        rec["s128"] += int(s128 == truth)
        rec["d128"].append(d128)
    t_query_ms = (time.perf_counter() - t_q0) * 1000.0

    print("=" * 114)
    print(f"0.0.3 SCALED BENCHMARK: {len(stream)} LIVE CLAIMS / {len(eval_set)} CONCEPTS (LIVING MEMORY 64b & 128b vs. COSINE RAG)")
    print("=" * 114)
    print(
        f"{'Regime':29s} | {'N':2s} | {'RAG@1':9s} | {'RAG@3':9s} | {'RAG@5':9s} | {'SS-64b':10s} | {'SS-128b':16s}"
    )
    print("-" * 114)

    tot = {k: 0 for k in ("n", "r1", "r3", "r5", "s64", "s128")}
    for cat, rec in cats.items():
        n = rec["n"]
        for k in tot:
            tot[k] += rec[k]
        md = float(np.mean(rec["d128"]))
        print(
            f"{cat:29s} | {n:2d} | "
            f"{rec['r1']:2d}/{n:<2d} {100*rec['r1']/n:3.0f}% | "
            f"{rec['r3']:2d}/{n:<2d} {100*rec['r3']/n:3.0f}% | "
            f"{rec['r5']:2d}/{n:<2d} {100*rec['r5']/n:3.0f}% | "
            f"{rec['s64']:2d}/{n:<2d} {100*rec['s64']/n:4.0f}% | "
            f"{rec['s128']:2d}/{n:<2d} {100*rec['s128']/n:5.1f}% (d={md:.1f}b)"
        )

    print("-" * 114)
    tn = tot["n"]
    print(
        f"{'OVERALL TOTAL':29s} | {tn:2d} | "
        f"{tot['r1']:2d}/{tn:<2d} {100*tot['r1']/tn:4.1f}%| "
        f"{tot['r3']:2d}/{tn:<2d} {100*tot['r3']/tn:4.1f}%| "
        f"{tot['r5']:2d}/{tn:<2d} {100*tot['r5']/tn:4.1f}%| "
        f"{tot['s64']:2d}/{tn:<2d} {100*tot['s64']/tn:4.1f}% | "
        f"{tot['s128']:2d}/{tn:<2d} {100*tot['s128']/tn:5.1f}%"
    )
    print("-" * 114)
    print(
        f"SS-64b    | Minted = {len(mem64.keys)}/40 keys | Rumors Blocked = {mem64.rumors_blocked}/48 | "
        f"Cascades = {mem64.cascades_triggered}/5 | Size = {mem64.memory_bytes():,} B ({rag.memory_bytes()/mem64.memory_bytes():.0f}x smaller)"
    )
    print(
        f"SS-128b   | Minted = {len(mem128.keys)}/40 keys | Rumors Blocked = {mem128.rumors_blocked}/48 | "
        f"Cascades = {mem128.cascades_triggered}/5 | Size = {mem128.memory_bytes():,} B ({rag.memory_bytes()/mem128.memory_bytes():.0f}x smaller)"
    )
    print(
        f"CosineRAG | Chunks = {len(rag.vecs)} float32 vecs | Size = {rag.memory_bytes():,} B | "
        f"Total Run (Ingest+Eval) = {t_ingest_ms + t_query_ms:.1f} ms"
    )
    print("=" * 114)


if __name__ == "__main__":
    run_scaled_benchmark()