# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""
0.0.3 Relational XOR-Bound Triples & Multi-Hop Contradiction Cascade
--------------------------------------------------------------------
Encodes structured relations (subject, relation, object) into the exact same
64-bit Z2 lattice via non-commutative bitwise permutation binding:

    k_triple = k_subj XOR rotl64(k_rel, 17) XOR rotl64(k_obj, 37)

Unbinding recovers any missing slot in O(1) bitwise ops, and flipping a
foundational 1-bit axiom automatically propagates a Path-A shock through
WorkspaceN7 to flag dependent beliefs for TPN re-verification without
disturbing unrelated axioms.
"""

import hashlib
import numpy as np
from .workspace import WorkspaceN7
from .uncertainty_gate import VariableBitUncertaintyGate
from .index import popcount64

MASK64 = (1 << 64) - 1


def rotl64(x: int, shift: int) -> int:
    x &= MASK64
    return ((x << shift) | (x >> (64 - shift))) & MASK64


def rotr64(x: int, shift: int) -> int:
    x &= MASK64
    return ((x >> shift) | (x << (64 - shift))) & MASK64


def symbol_key64(name: str) -> int:
    """Deterministic 64-bit semantic symbol key (placeholder for learned encoder keys)."""
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def bind_triple(k_subj: int, k_rel: int, k_obj: int) -> int:
    """Non-commutative 64-bit XOR-permutation binding."""
    return (k_subj ^ rotl64(k_rel, 17) ^ rotl64(k_obj, 37)) & MASK64


def unbind_object(k_triple: int, k_subj: int, k_rel: int) -> int:
    """Exact O(1) unbinding of the object key given (triple, subject, relation)."""
    return rotr64((k_triple ^ k_subj ^ rotl64(k_rel, 17)) & MASK64, 37)


class RelationalZ2Graph:
    """
    Relational Tier-3 Z2 belief graph wired to WorkspaceN7 + VariableBitUncertaintyGate.
    Stores 1-bit crystallized triples and propagates Path-A contradiction cascades
    to downstream dependent beliefs when a foundational axiom flips.
    """

    def __init__(self, seed: int = 42):
        self.ws = WorkspaceN7()
        self.gate = VariableBitUncertaintyGate(seed=seed)
        self.symbols: dict[str, int] = {}
        self.triples: dict[int, dict] = {}
        self.dependents: dict[int, list[int]] = {}  # parent_key -> [child_keys]

    def get_symbol(self, name: str) -> int:
        if name not in self.symbols:
            self.symbols[name] = symbol_key64(name)
        return self.symbols[name]

    def add_axiom(
        self, subj: str, rel: str, obj: str, truth_bit: int = 1, depends_on: int | None = None
    ) -> int:
        ks, kr, ko = self.get_symbol(subj), self.get_symbol(rel), self.get_symbol(obj)
        kt = bind_triple(ks, kr, ko)
        self.triples[kt] = {
            "triple": (subj, rel, obj),
            "key": kt,
            "truth_bit": int(truth_bit),
            "bit_width": 1,  # Crystallized Tier-3 Z2
            "status": "CRYSTALLIZED_1b",
        }
        if depends_on is not None:
            self.dependents.setdefault(depends_on, []).append(kt)
        return kt

    def query_object(self, subj: str, rel: str) -> tuple[str | None, int]:
        """Unbind (subj, rel, ?) across all stored triples via exact XOR+popcount."""
        ks, kr = self.get_symbol(subj), self.get_symbol(rel)
        sym_names = list(self.symbols.keys())
        sym_keys = np.array([self.symbols[n] for n in sym_names], dtype=np.uint64)

        best_name, best_d = None, 65
        for kt in self.triples:
            cand_obj = np.uint64(unbind_object(kt, ks, kr))
            dists = popcount64(sym_keys ^ cand_obj)
            loc = int(np.argmin(dists))
            if int(dists[loc]) < best_d:
                best_d = int(dists[loc])
                best_name = sym_names[loc]
        return best_name, best_d

    def apply_paradigm_shift(self, root_key: int, new_bit: int, source_precision: float = 2.5) -> dict:
        """
        1. Hit root_key with Path-B precision shock in WorkspaceN7.
        2. If unlocked (32-bit), flip root_key and propagate a Path-A contradiction
           cascade down all transitive dependent beliefs so they escalate out of 1-bit Z2
           for TPN re-verification—leaving unrelated axioms untouched at 1-bit.
        """
        self.ws.reset()
        _, C2, _, b2 = self.gate.step(self.ws, t=1, direct_delta=1.0, source_precision=source_precision)
        if b2 < 32:
            return {"root_unlocked": False, "flagged_dependents": []}

        # Flip root axiom and re-crystallize
        self.triples[root_key]["truth_bit"] = int(new_bit)
        self.triples[root_key]["bit_width"] = 1
        self.triples[root_key]["status"] = f"FLIPPED_1b(val={new_bit})"

        # Propagate Path-A contradiction wave to downstream dependent beliefs
        flagged = []
        queue = [(child, 1) for child in self.dependents.get(root_key, [])]
        visited = {root_key}
        while queue:
            ckey, hop = queue.pop(0)
            if ckey in visited:
                continue
            visited.add(ckey)
            # Run Path-A sustained shock inside exact N=7 workspace (decays gently with hop)
            self.ws.reset()
            peak_bits = 1
            surf_drive = 0.22 / (1.0 + 0.15 * (hop - 1))
            for step_i in range(1, 14):
                _, _, _, cb = self.gate.step(self.ws, t=step_i, surface_theta=surf_drive if step_i <= 8 else 0.0)
                peak_bits = max(peak_bits, cb)
            if peak_bits >= 4:
                self.triples[ckey]["bit_width"] = peak_bits
                self.triples[ckey]["status"] = f"FLAGGED_REVERIFY({peak_bits}b, hop={hop})"
                flagged.append((self.triples[ckey]["triple"], hop, peak_bits))
                for nxt in self.dependents.get(ckey, []):
                    queue.append((nxt, hop + 1))

        return {"root_unlocked": True, "root_C2": C2, "flagged_dependents": flagged}
