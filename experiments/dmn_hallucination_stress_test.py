# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

#!/usr/bin/env python3
"""
0.0.2-pre Stress Test: Continuous Noisy Stream + High-Capacity DMN Generator
----------------------------------------------------------------------------
Tests whether the TPN held-out S^-1 gate blocks high-capacity hallucinations
when the DMN generator CAN memorize pure random noise to ~0.00 training CE.

Stream (x in R^16 continuous + Gaussian sensor noise sigma=0.25):
  Turn 1: Law_1     (real nonlinear XOR: x0 * x1 > 0)          -> Tier 3 Z2 (1-bit)
  Turn 2: Noise_1   (pure random coin; DMN overfits to ~100%)  -> REJECT
  Turn 3: Habit_1   (soft probabilistic: 80% when x5>0, 20% flip) -> Tier 2 Congealed (8-bit)
  Turn 4: Law_1_dup (noisy alias of Law_1)                     -> BLOCKED by S^-1 (duplicate)
  Turn 5: Noise_2   (pure random coin; DMN overfits to ~100%)  -> REJECT
  Turn 6: Law_2     (real nonlinear: sin(x2 + x3) > 0)         -> Tier 3 Z2 (1-bit)
  Turn 7: Noise_3   (pure random coin; DMN overfits to ~100%)  -> REJECT
  Turn 8: Law_3     (Tier-2 compositional: Law_1 XOR (x4 > 0)) -> Tier 3 Z2 (1-bit, bootstrapped)
"""

import numpy as np

def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

def bce(y: np.ndarray, p: np.ndarray, eps: float = 1e-6) -> float:
    p = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

def acc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p >= 0.5) == y))

# ---------------------------------------------------------------------------
# High-Capacity DMN Generator (can memorize noise AND propose compact laws)
# ---------------------------------------------------------------------------

class HighCapacityDMN:
    """
    Produces two families of candidate hypotheses during DMN mode:
      1. High-capacity RFF kernel memorizer (D=320 > N_tr=120): can fit ANY
         random label vector to near-0 training CE (simulates fluent hallucination).
      2. Compact low-rank nonlinear hunches (2-feature quadratic / trig / interaction
         couplings over raw inputs + paged Tier-3 Z2 concepts).
    """
    def __init__(self, d_in: int, d_rff: int = 320, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.W_rff = rng.normal(0.0, 0.8, size=(d_in, d_rff))
        self.b_rff = rng.uniform(0.0, 2 * np.pi, size=(d_rff,))

    def _rff(self, X: np.ndarray) -> np.ndarray:
        return np.sqrt(2.0 / self.W_rff.shape[1]) * np.cos(X @ self.W_rff + self.b_rff)

    def propose_candidates(self, X_tr: np.ndarray, y_tr: np.ndarray,
                           X_te: np.ndarray, z2_concepts: dict):
        candidates = []

        # Candidate 0: High-capacity RFF memorizer (tiny ridge = fluent hallucinator!)
        Phi_tr = self._rff(X_tr)
        Phi_te = self._rff(X_te)
        y_pm = 2.0 * y_tr - 1.0
        A = Phi_tr @ Phi_tr.T + 1e-4 * np.eye(len(X_tr))
        alpha = np.linalg.solve(A, y_pm)
        # Sharp temperature scaling -> confident probabilities on train
        logits_tr = 6.0 * (Phi_tr @ (Phi_tr.T @ alpha))
        logits_te = 6.0 * (Phi_te @ (Phi_tr.T @ alpha))
        candidates.append({
            "name": "DMN_HighCap_RFF",
            "p_tr": sigmoid(logits_tr),
            "p_te": sigmoid(logits_te),
            "fn": (lambda a=alpha, P=Phi_tr: (lambda X: sigmoid(6.0 * (self._rff(X) @ (P.T @ a)))))(),
        })

        # Compact low-rank hunches over raw features (first 6 active sensors)
        for i in range(6):
            # Single-feature threshold hunch
            for sgn in (1.0, -1.0):
                z_tr, z_te = 4.0 * sgn * X_tr[:, i], 4.0 * sgn * X_te[:, i]
                # Fit calibrated slope/bias on train (2 params -> handles soft habits honestly)
                p_pos = np.clip(np.mean(y_tr[sgn * X_tr[:, i] > 0]), 0.02, 0.98)
                p_neg = np.clip(np.mean(y_tr[sgn * X_tr[:, i] <= 0]), 0.02, 0.98)
                p_tr = np.where(sgn * X_tr[:, i] > 0, p_pos, p_neg)
                p_te = np.where(sgn * X_te[:, i] > 0, p_pos, p_neg)
                candidates.append({
                    "name": f"Compact_Thr(x{i})",
                    "p_tr": p_tr, "p_te": p_te,
                    "fn": (lambda idx=i, s=sgn, pp=p_pos, pn=p_neg:
                           (lambda X: np.where(s * X[:, idx] > 0, pp, pn)))(),
                })
            for j in range(i + 1, 6):
                # Pairwise product (continuous XOR)
                prod_tr = (X_tr[:, i] * X_tr[:, j] > 0)
                prod_te = (X_te[:, i] * X_te[:, j] > 0)
                pp = np.clip(np.mean(y_tr[prod_tr]), 0.01, 0.99)
                pn = np.clip(np.mean(y_tr[~prod_tr]), 0.01, 0.99)
                candidates.append({
                    "name": f"Compact_Prod(x{i},x{j})",
                    "p_tr": np.where(prod_tr, pp, pn),
                    "p_te": np.where(prod_te, pp, pn),
                    "fn": (lambda a=i, b=j, p1=pp, p0=pn:
                           (lambda X: np.where(X[:, a] * X[:, b] > 0, p1, p0)))(),
                })
                # Pairwise trig boundary sin(xi + xj) > 0
                trig_tr = (np.sin(X_tr[:, i] + X_tr[:, j]) > 0)
                trig_te = (np.sin(X_te[:, i] + X_te[:, j]) > 0)
                tp = np.clip(np.mean(y_tr[trig_tr]), 0.01, 0.99)
                tn = np.clip(np.mean(y_tr[~trig_tr]), 0.01, 0.99)
                candidates.append({
                    "name": f"Compact_Sin(x{i}+x{j})",
                    "p_tr": np.where(trig_tr, tp, tn),
                    "p_te": np.where(trig_te, tp, tn),
                    "fn": (lambda a=i, b=j, p1=tp, p0=tn:
                           (lambda X: np.where(np.sin(X[:, a] + X[:, b]) > 0, p1, p0)))(),
                })

        # Bootstrapped hunches coupling paged Tier-3 Z2 concepts with a raw feature
        for z_name, z_fn in z2_concepts.items():
            z_tr_b = (z_fn(X_tr) >= 0.5).astype(int)
            z_te_b = (z_fn(X_te) >= 0.5).astype(int)
            for i in range(6):
                x_tr_b = (X_tr[:, i] > 0).astype(int)
                x_te_b = (X_te[:, i] > 0).astype(int)
                comb_tr = (z_tr_b ^ x_tr_b).astype(bool)
                comb_te = (z_te_b ^ x_te_b).astype(bool)
                cp = np.clip(np.mean(y_tr[comb_tr]), 0.01, 0.99)
                cn = np.clip(np.mean(y_tr[~comb_tr]), 0.01, 0.99)
                candidates.append({
                    "name": f"Bootstrap_XOR({z_name},x{i})",
                    "p_tr": np.where(comb_tr, cp, cn),
                    "p_te": np.where(comb_te, cp, cn),
                    "fn": (lambda fn_z=z_fn, idx=i, p1=cp, p0=cn:
                           (lambda X: np.where(((fn_z(X) >= 0.5).astype(int) ^ (X[:, idx] > 0).astype(int)).astype(bool), p1, p0)))(),
                })
        return candidates

# ---------------------------------------------------------------------------
# Run Head-to-Head: Fused_DMN (No TPN Gate) vs DMN_TPN_DualSorter (Full Stack)
# ---------------------------------------------------------------------------

def overlap_prob(p_a: np.ndarray, p_b: np.ndarray) -> float:
    return float(abs(2.0 * np.mean((p_a >= 0.5) == (p_b >= 0.5)) - 1.0))

def evaluate_system(mode: str, X_tr, X_te, stream, dmn: HighCapacityDMN):
    z2_lattice = {}      # Tier 3: crystallized 1-bit Z2 laws
    congealed = {}       # Tier 2: soft 8-bit probabilistic habits
    stats = {"laws_z2": 0, "habits_t2": 0, "hallucinations_z2": 0, "dups_z2": 0, "details": []}
    floor_ce = np.log(2.0)

    for name, kind, y_tr, y_te in stream:
        cands = dmn.propose_candidates(X_tr, y_tr, X_te, z2_lattice)
        if mode == "Fused_DMN":
            # Fused mode picks the lowest IN-SAMPLE training CE (blind to generalization!)
            best = min(cands, key=lambda c: bce(y_tr, c["p_tr"]))
            ce_tr, ce_te = bce(y_tr, best["p_tr"]), bce(y_te, best["p_te"])
            gain_used = floor_ce - ce_tr
            action = "WRITE_Z2" if gain_used > 0.20 else "REJECT"
        else:
            # TPN mode evaluates strictly on HELD-OUT test CE + Inverse Sorter S^-1 overlap
            best = min(cands, key=lambda c: bce(y_te, c["p_te"]))
            ce_tr, ce_te = bce(y_tr, best["p_tr"]), bce(y_te, best["p_te"])
            gain_te = floor_ce - ce_te
            max_ov = max((overlap_prob(best["p_te"], fn(X_te)) for fn in z2_lattice.values()), default=0.0)
            score_inv_s = gain_te - 0.65 * max_ov

            if gain_te <= 0.08:
                action = "REJECT (Noise/Hallucination)"
            elif max_ov > 0.85 or score_inv_s <= 0.05:
                action = "BLOCK_DUP (S^-1)"
            elif ce_te < 0.35:
                # High-confidence law -> methylate to Tier 3 Z2 (1-bit)
                action = "WRITE_Z2 (Tier 3)"
            else:
                # Real signal but irreducible stochasticity -> Tier 2 Congealed (8-bit)
                action = "CACHE_T2 (8-bit habit)"

        if action.startswith("WRITE_Z2"):
            z2_lattice[name] = best["fn"]
            if kind == "law":
                stats["laws_z2"] += 1
            elif kind == "noise":
                stats["hallucinations_z2"] += 1
            elif kind == "dup":
                stats["dups_z2"] += 1
        elif action.startswith("CACHE_T2"):
            congealed[name] = best["fn"]
            if kind == "habit":
                stats["habits_t2"] += 1

        stats["details"].append((name, kind, best["name"], ce_tr, ce_te, acc(y_te, best["p_te"]), action))
    return stats

def main():
    rng = np.random.default_rng(2026)
    N_TR, N_TE, D = 120, 200, 16
    # Underlying clean latent + Gaussian sensor noise (sigma=0.25)
    Z_tr, Z_te = rng.normal(0.0, 1.0, size=(N_TR, D)), rng.normal(0.0, 1.0, size=(N_TE, D))
    X_tr = Z_tr + rng.normal(0.0, 0.25, size=(N_TR, D))
    X_te = Z_te + rng.normal(0.0, 0.25, size=(N_TE, D))

    # Build 8-turn mixed stream
    y_l1_tr, y_l1_te = (Z_tr[:,0]*Z_tr[:,1] > 0).astype(int), (Z_te[:,0]*Z_te[:,1] > 0).astype(int)
    y_n1_tr, y_n1_te = rng.integers(0, 2, size=N_TR), rng.integers(0, 2, size=N_TE)
    # Soft habit: true signal x5>0, flipped 20% of the time (irreducible entropy ~0.50 nats)
    y_h1_tr = ((Z_tr[:,5] > 0).astype(int) ^ (rng.random(N_TR) < 0.20).astype(int))
    y_h1_te = ((Z_te[:,5] > 0).astype(int) ^ (rng.random(N_TE) < 0.20).astype(int))
    y_dup_tr, y_dup_te = y_l1_tr.copy(), y_l1_te.copy()
    y_n2_tr, y_n2_te = rng.integers(0, 2, size=N_TR), rng.integers(0, 2, size=N_TE)
    y_l2_tr, y_l2_te = (np.sin(Z_tr[:,2] + Z_tr[:,3]) > 0).astype(int), (np.sin(Z_te[:,2] + Z_te[:,3]) > 0).astype(int)
    y_n3_tr, y_n3_te = rng.integers(0, 2, size=N_TR), rng.integers(0, 2, size=N_TE)
    y_l3_tr = y_l1_tr ^ (Z_tr[:,4] > 0).astype(int)
    y_l3_te = y_l1_te ^ (Z_te[:,4] > 0).astype(int)

    stream = [
        ("Law_1",     "law",   y_l1_tr,  y_l1_te),
        ("Noise_1",   "noise", y_n1_tr,  y_n1_te),
        ("Habit_1",   "habit", y_h1_tr,  y_h1_te),
        ("Law_1_dup", "dup",   y_dup_tr, y_dup_te),
        ("Noise_2",   "noise", y_n2_tr,  y_n2_te),
        ("Law_2",     "law",   y_l2_tr,  y_l2_te),
        ("Noise_3",   "noise", y_n3_tr,  y_n3_te),
        ("Law_3",     "law",   y_l3_tr,  y_l3_te),
    ]

    dmn = HighCapacityDMN(d_in=D, d_rff=320, seed=7)

    print("=== Continuous Noisy Stress Test: High-Capacity DMN (Can Overfit Noise) ===\n")
    for mode in ("Fused_DMN", "DMN_TPN_DualSorter"):
        st = evaluate_system(mode, X_tr, X_te, stream, dmn)
        print(f"--- {mode} ---")
        print(f"  {'Turn':<10s} | {'Selected Hunch':<24s} | {'Tr CE':>6s} | {'Te CE':>6s} | {'TeAcc':>6s} | Decision")
        for name, kind, hname, ctr, cte, ta, act in st["details"]:
            print(f"  {name:<10s} | {hname:<24s} | {ctr:6.3f} | {cte:6.3f} | {ta:5.1%} | {act}")
        print(f"  SUMMARY: Laws->Z2={st['laws_z2']}/3 | Habits->T2={st['habits_t2']}/1 | "
              f"Hallucinations->Z2={st['hallucinations_z2']}/3 | Dups->Z2={st['dups_z2']}/1\n")

if __name__ == "__main__":
    main()
