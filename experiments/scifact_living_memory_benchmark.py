# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""
0.0.4 Public Dataset Benchmark: AllenAI SciFact (188 Real Biomedical Claims)
----------------------------------------------------------------------------
Evaluates smart-student (128-bit SmartStudentToolInterface) head-to-head against
CosineRAG (@1, @3, @5) on ALL 188 labeled peer-reviewed claims from AllenAI's
official SciFact `claims_dev.jsonl` (124 SUPPORT + 64 CONTRADICT):
  - Phase 1: Baseline ingestion of all 188 real SciFact claims + typo variant
  - Phase 2: 3x Adversarial rumor flood (pi=0.04) targeting all 124 SUPPORT claims (372 rumors)
  - Phase 3: Official Path-B refutation (pi=2.50) on 32 CONTRADICT claims
  - Phase 4: Path-A 4-study replication reversal (pi=0.45 x 4) on 32 CONTRADICT claims
  - Phase 5: Query all 188 claims through JSON tool calls vs. CosineRAG@1/@3/@5
"""

import json
import sys
import time
from pathlib import Path
import numpy as np

_REPO_SRC = Path(__file__).resolve().parents[1] / "intermediate" / "semantic-encoding-0.0.2-pre" / "src"
if _REPO_SRC.exists():
    sys.path.insert(0, str(_REPO_SRC))
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smart_student import SmartStudentToolInterface


def inject_minor_typo(text: str) -> str:
    """Introduce a realistic 1-character deletion typo in the longest alphabetic word."""
    words = text.split()
    best_i = max(range(len(words)), key=lambda i: len(words[i]) if words[i].isalpha() else 0)
    w = words[best_i]
    if len(w) >= 6:
        words[best_i] = w[: len(w) // 2] + w[len(w) // 2 + 1 :]
    return " ".join(words)


class CosineRAGFloat32:
    def __init__(self, enc):
        self.enc = enc
        self.vecs: list[np.ndarray] = []
        self.pols: list[int] = []

    def ingest(self, text: str, polarity: int) -> None:
        vec = self.enc.topic_vector(text)
        self.vecs.append(vec)
        self.pols.append(int(polarity))

    def finalize(self) -> None:
        self.mat = np.vstack(self.vecs)

    def query(self, text: str, top_k: int = 1) -> int:
        qv = self.enc.topic_vector(text)
        sims = self.mat @ qv
        top_idx = np.argsort(sims)[-top_k:]
        votes = [self.pols[int(i)] for i in top_idx]
        return 1 if sum(votes) >= (len(votes) / 2.0) else 0

    def memory_bytes(self) -> int:
        return len(self.vecs) * self.enc.dim * 4


def load_scifact_dev() -> list[tuple[str, int]]:
    candidates = [
        Path(__file__).resolve().parents[1] / "intermediate" / "scifact_data" / "data" / "claims_dev.jsonl",
        Path("scifact_data/data/claims_dev.jsonl"),
        Path("data/claims_dev.jsonl"),
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            "SciFact claims_dev.jsonl not found. Download from "
            "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
        )
    labeled = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ev = row.get("evidence", {})
            if not ev:
                continue  # NEI skipped from binary SUPPORT/CONTRADICT eval
            lbls = {e["label"] for v in ev.values() for e in v}
            truth = 1 if "SUPPORT" in lbls else 0
            labeled.append((row["claim"], truth))
    return labeled


def run_scifact_benchmark():
    claims = load_scifact_dev()
    support_claims = [c for c, y in claims if y == 1]
    contradict_claims = [c for c, y in claims if y == 0]
    contradict_path_b = contradict_claims[: len(contradict_claims) // 2]
    contradict_path_a = contradict_claims[len(contradict_claims) // 2 :]

    tool_rt = SmartStudentToolInterface(mint_hamming_tau=32, seed=42)
    rag = CosineRAGFloat32(tool_rt.enc)

    # Build chronological non-stationary scientific stream
    events = []
    for c, _ in claims:
        events.append((c, 1, 1.50, "BASE"))
        events.append((inject_minor_typo(c), 1, 1.00, "TYPO"))
    for c in support_claims:
        for _ in range(3):
            events.append((c, 0, 0.04, "RUMOR"))
    for c in contradict_path_b:
        events.append((c, 0, 2.50, "RETRACT_B"))
    for c in contradict_path_a:
        for _ in range(4):
            events.append((c, 0, 0.45, "DRIFT_A"))

    t0 = time.perf_counter()
    for text, pol, pi, _ in events:
        rag.ingest(text, pol)
        tool_rt.dispatch_tool_call("ingest_claim", {"claim": text, "polarity": pol, "source_precision": pi})
    rag.finalize()
    t_ingest_ms = (time.perf_counter() - t0) * 1000.0

    # Evaluate across the 3 real-world regimes
    regimes = [
        ("SciFact SUPPORT + 3x Rumors", [(c, 1) for c in support_claims]),
        ("SciFact CONTRADICT (Path-B)", [(c, 0) for c in contradict_path_b]),
        ("SciFact CONTRADICT (Path-A 4x)", [(c, 0) for c in contradict_path_a]),
    ]

    print("=" * 104)
    print(f"ALLENAI SCIFACT PUBLIC BENCHMARK: {len(claims)} REAL BIOMEDICAL CLAIMS / {len(events)} LIVE EVENTS")
    print("=" * 104)
    print(f"{'SciFact Dev Regime':32s} | {'N':3s} | {'RAG@1':10s} | {'RAG@3':10s} | {'RAG@5':10s} | {'smart-student (128b)':20s}")
    print("-" * 104)

    tot = {"n": 0, "r1": 0, "r3": 0, "r5": 0, "ss": 0}
    t_q0 = time.perf_counter()
    for name, subset in regimes:
        n = len(subset)
        r1 = r3 = r5 = ss = 0
        for c, truth in subset:
            q_text = inject_minor_typo(c)
            r1 += int(rag.query(q_text, top_k=1) == truth)
            r3 += int(rag.query(q_text, top_k=3) == truth)
            r5 += int(rag.query(q_text, top_k=5) == truth)
            ans = json.loads(tool_rt.dispatch_tool_call("query_z2", {"claim": q_text}))
            ss += int(ans["z2"] == truth)
        tot["n"] += n
        tot["r1"] += r1
        tot["r3"] += r3
        tot["r5"] += r5
        tot["ss"] += ss
        print(
            f"{name:32s} | {n:3d} | "
            f"{r1:3d}/{n:<3d} {100*r1/n:3.0f}%| "
            f"{r3:3d}/{n:<3d} {100*r3/n:3.0f}%| "
            f"{r5:3d}/{n:<3d} {100*r5/n:3.0f}%| "
            f"{ss:3d}/{n:<3d} ({100*ss/n:5.1f}%)"
        )
    t_q_ms = (time.perf_counter() - t_q0) * 1000.0

    tn = tot["n"]
    stats = json.loads(tool_rt.dispatch_tool_call("get_memory_stats", "{}"))
    print("-" * 104)
    print(
        f"{'OVERALL SCIFACT DEV':32s} | {tn:3d} | "
        f"{tot['r1']:3d}/{tn:<3d} {100*tot['r1']/tn:4.1f}%|"
        f"{tot['r3']:3d}/{tn:<3d} {100*tot['r3']/tn:4.1f}%|"
        f"{tot['r5']:3d}/{tn:<3d} {100*tot['r5']/tn:4.1f}%|"
        f"{tot['ss']:3d}/{tn:<3d} ({100*tot['ss']/tn:5.1f}%)"
    )
    print("-" * 104)
    print(
        f"MINTING   | SciFact Claims = {tn} | Minted Z2 Concepts = {stats['concepts']} | "
        f"Rumors Blocked = {stats['rumors_blocked']}/{3*len(support_claims)}"
    )
    print(
        f"FOOTPRINT | CosineRAG = {rag.memory_bytes():,} bytes ({len(rag.vecs)} float32 chunks) | "
        f"smart-student = {stats['memory_bytes']:,} bytes ({rag.memory_bytes()/max(stats['memory_bytes'],1):.0f}x smaller!)"
    )
    print(f"LATENCY   | Ingest {len(events)} JSON tool calls = {t_ingest_ms:.1f} ms | Eval {tn} queries = {t_q_ms:.1f} ms")
    print("=" * 104)


if __name__ == "__main__":
    run_scifact_benchmark()