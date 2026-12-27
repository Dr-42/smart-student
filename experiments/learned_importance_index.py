# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""
Two-Tailed Self-Learned Importance-Weighted Bucket Index (0.0.2-pre)
--------------------------------------------------------------------
U-shaped two-tailed recall routing over 1,000,000 64-bit Z2 concepts:

  score(b, q_t, m_t) = (1 - popcount(c_b XOR q_t)/64)
                       + m_t * gamma_rec * exp(-dt_b / tau_rec)   [Left Tail: Immediate TPN relevance]
                       + gamma_est * log(1 + w_b)                 [Right Tail: Established axiom trust]

  - Left Tail (TPN mode, m_t = 1): Immediately learned concepts live in a tiny 2 KB
    recency hot-lane (last 256 writes) + recency-boosted buckets -> instant 100% task recall
    without rebuilding the 1M-key index. Switches OFF in DMN mode (m_t = 0) so daydreaming
    does not tunnel-vision on the current turn.
  - Right Tail (Both modes): Well-established 1-bit Z2 axioms sit in self-learned,
    importance-split binary medoid buckets -> sub-ms cheap & reliable recall.
  - Middle Trough / Cold Fallback: Deprioritized on fast pass; if fast pass misses
    (Hamming distance > 14), triggers an unbiased fallback pass (gamma=0, P=24).
"""

import time
import numpy as np

np.random.seed(42)

POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(arr_u64):
    b = arr_u64.view(np.uint8).reshape(-1, 8)
    return POPCOUNT_LUT[b].sum(axis=1, dtype=np.uint8)


def unpack_u64_to_signed(keys_u64):
    bytes_view = keys_u64.view(np.uint8).reshape(-1, 8)
    bits = np.unpackbits(bytes_view, axis=1, bitorder="little")
    return bits.astype(np.float32) * 2.0 - 1.0


def pack_signed_to_u64(signed_64):
    bits = (signed_64 >= 0).astype(np.uint8)
    packed_bytes = np.packbits(bits, axis=1, bitorder="little")
    return packed_bytes.view(np.uint64).ravel()


def corrupt_key(key_u64, n_flips, rng):
    flips = rng.choice(64, size=n_flips, replace=False)
    mask = np.uint64(0)
    for b in flips:
        mask |= np.uint64(1) << np.uint64(b)
    return np.uint64(key_u64) ^ mask


def build_cognitive_dataset(n_total=1_000_000, n_hot_clusters=64, hot_per_cluster=400, seed=7):
    rng = np.random.default_rng(seed)
    keys = rng.integers(0, np.uint64(2**64 - 1), size=n_total, dtype=np.uint64)
    importance = np.full(n_total, 0.05, dtype=np.float32)

    n_hot = n_hot_clusters * hot_per_cluster
    prototypes = rng.integers(0, np.uint64(2**64 - 1), size=n_hot_clusters, dtype=np.uint64)
    proto_bits = unpack_u64_to_signed(prototypes)

    hot_signed = np.repeat(proto_bits, hot_per_cluster, axis=0)
    flip_mask = rng.random(hot_signed.shape) < 0.14
    hot_signed[flip_mask] *= -1.0
    keys[:n_hot] = pack_signed_to_u64(hot_signed)
    importance[:n_hot] = rng.pareto(1.8, size=n_hot).astype(np.float32) + 1.0
    return keys, importance, n_hot


class TwoTailedImportanceIndex:
    """
    CSR-packed self-learned bucket index + 2 KB TPN recency hot-lane.
    Supports both 1-tail (established only) and 2-tail (TPN recency + established) routing.
    """

    def __init__(self, centroids_u64, bucket_weights, keys_u64, assignments, recency_cap=256):
        self.centroids = centroids_u64.astype(np.uint64)
        self.weights = bucket_weights.astype(np.float32)
        self.n_buckets = len(self.centroids)
        self.bucket_last_t = np.full(self.n_buckets, -1e6, dtype=np.float32)

        order = np.argsort(assignments, kind="mergesort")
        self.sorted_keys = keys_u64[order]
        self.sorted_orig_idx = order.astype(np.int32)
        counts = np.bincount(assignments, minlength=self.n_buckets)
        self.offsets = np.zeros(self.n_buckets + 1, dtype=np.int32)
        np.cumsum(counts, out=self.offsets[1:])

        # Left-tail immediate TPN recency ring buffer (256 x 8B = 2.0 KB)
        self.recency_cap = recency_cap
        self.rec_keys = np.zeros(recency_cap, dtype=np.uint64)
        self.rec_ids = np.full(recency_cap, -1, dtype=np.int32)
        self.rec_times = np.full(recency_cap, -1e6, dtype=np.float32)
        self.rec_ptr = 0
        self.rec_len = 0

    def register_fresh_concept(self, key_u64, concept_id, t_now):
        """Write an immediately learned concept into the 2 KB left-tail recency hot-lane."""
        idx = self.rec_ptr
        self.rec_keys[idx] = np.uint64(key_u64)
        self.rec_ids[idx] = int(concept_id)
        self.rec_times[idx] = float(t_now)
        self.rec_ptr = (self.rec_ptr + 1) % self.recency_cap
        self.rec_len = min(self.rec_len + 1, self.recency_cap)
        # Also mark nearest bucket as recently touched
        c_dist = popcount64(self.centroids ^ np.uint64(key_u64))
        self.bucket_last_t[int(np.argmin(c_dist))] = float(t_now)

    def _scan_buckets(self, q_key, top_b):
        best_d, best_idx, scanned = 65, -1, 0
        for b in top_b:
            s, e = int(self.offsets[b]), int(self.offsets[b + 1])
            if s == e:
                continue
            d = popcount64(self.sorted_keys[s:e] ^ np.uint64(q_key))
            scanned += (e - s)
            loc = int(np.argmin(d))
            if int(d[loc]) < best_d:
                best_d = int(d[loc])
                best_idx = int(self.sorted_orig_idx[s + loc])
        return best_idx, best_d, scanned

    def query(
        self,
        q_key,
        t_now=0.0,
        tpn_mode=1,
        n_probes=6,
        gamma_est=0.06,
        gamma_rec=0.14,
        tau_rec=25.0,
        use_left_tail=True,
        cold_fallback=False,
    ):
        q_u64 = np.uint64(q_key)
        best_idx, best_d, scanned = -1, 65, 0

        # 1. Left Tail (TPN mode m_t = 1): scan tiny 2 KB immediate recency lane (~0.01 ms)
        if use_left_tail and tpn_mode == 1 and self.rec_len > 0:
            r_keys = self.rec_keys[: self.rec_len]
            r_times = self.rec_times[: self.rec_len]
            r_dist = popcount64(r_keys ^ q_u64).astype(np.float32)
            # Recency-weighted match score in the hot lane
            dt = np.maximum(0.0, float(t_now) - r_times)
            r_score = (1.0 - r_dist / 64.0) + gamma_rec * np.exp(-dt / tau_rec)
            loc = int(np.argmax(r_score))
            scanned += self.rec_len
            if int(r_dist[loc]) <= 14:  # Strong immediate-task hit
                best_d = int(r_dist[loc])
                best_idx = int(self.rec_ids[loc])

        # 2. Two-Tailed Bucket Routing (Left Tail recency + Right Tail established trust)
        c_dist = popcount64(self.centroids ^ q_u64).astype(np.float32)
        dt_b = np.maximum(0.0, float(t_now) - self.bucket_last_t)
        left_bonus = (tpn_mode * gamma_rec * np.exp(-dt_b / tau_rec)) if use_left_tail else 0.0
        right_bonus = gamma_est * np.log1p(self.weights)
        c_score = (1.0 - c_dist / 64.0) + left_bonus + right_bonus

        top_b = np.argpartition(c_score, -n_probes)[-n_probes:]
        b_idx, b_d, b_sc = self._scan_buckets(q_u64, top_b)
        scanned += b_sc
        if b_d < best_d:
            best_d, best_idx = b_d, b_idx

        # 3. Optional Cold-Miss Fallback (only fires when fast pass returns weak match > 14 bits)
        if cold_fallback and best_d > 14:
            fb_probes = 24
            fb_b = np.argpartition(c_dist, fb_probes)[:fb_probes]
            f_idx, f_d, f_sc = self._scan_buckets(q_u64, fb_b)
            scanned += f_sc
            if f_d < best_d:
                best_d, best_idx = f_d, f_idx

        return best_idx, best_d, scanned

    def overhead_kb(self):
        return (
            self.centroids.nbytes
            + self.weights.nbytes
            + self.bucket_last_t.nbytes
            + self.offsets.nbytes
            + self.rec_keys.nbytes
            + self.rec_ids.nbytes
            + self.rec_times.nbytes
        ) / 1024.0


def build_learned_index(keys_u64, importance, n_base=192, n_hot_splits=64, seed=42):
    rng = np.random.default_rng(seed)
    n = len(keys_u64)

    sample_w = (importance ** 0.75) + 0.08
    samp_idx = rng.choice(n, size=40_000, replace=False, p=sample_w / sample_w.sum())
    samp_keys = keys_u64[samp_idx]
    samp_imp = importance[samp_idx]
    samp_signed = unpack_u64_to_signed(samp_keys)

    c_idx = rng.choice(len(samp_keys), size=n_base, replace=False, p=samp_imp / samp_imp.sum())
    centroids = samp_keys[c_idx].copy()

    for _ in range(3):
        best_d = np.full(len(samp_keys), 65, dtype=np.uint8)
        best_b = np.zeros(len(samp_keys), dtype=np.int32)
        for b in range(n_base):
            d = popcount64(samp_keys ^ centroids[b])
            m = d < best_d
            best_d[m] = d[m]
            best_b[m] = b
        votes = np.zeros((n_base, 64), dtype=np.float32)
        np.add.at(votes, best_b, samp_signed * samp_imp[:, None])
        nonempty = np.bincount(best_b, minlength=n_base) > 0
        centroids[nonempty] = pack_signed_to_u64(votes)[nonempty]

    bucket_imp = np.zeros(n_base, dtype=np.float32)
    np.add.at(bucket_imp, best_b, samp_imp)
    hot_buckets = np.argsort(bucket_imp)[-n_hot_splits:]

    extra = []
    for hb in hot_buckets:
        members = np.where(best_b == hb)[0]
        if len(members) >= 4:
            sub_s = samp_signed[members]
            var_bit = int(np.argmin(np.abs(sub_s.mean(axis=0))))
            left = members[sub_s[:, var_bit] < 0]
            right = members[sub_s[:, var_bit] >= 0]
            if len(left) > 0 and len(right) > 0:
                centroids[hb] = pack_signed_to_u64((samp_signed[left] * samp_imp[left, None]).sum(axis=0, keepdims=True))[0]
                extra.append(pack_signed_to_u64((samp_signed[right] * samp_imp[right, None]).sum(axis=0, keepdims=True))[0])
                continue
        extra.append(corrupt_key(centroids[hb], 6, rng))

    all_c = np.concatenate([centroids, np.array(extra, dtype=np.uint64)])
    n_b = len(all_c)
    assign = np.empty(n, dtype=np.int32)
    for s in range(0, n, 50_000):
        e = min(n, s + 50_000)
        sub = keys_u64[s:e]
        best_d = np.full(e - s, 65, dtype=np.uint8)
        best_bc = np.zeros(e - s, dtype=np.int32)
        for b in range(n_b):
            d = popcount64(sub ^ all_c[b])
            m = d < best_d
            best_d[m] = d[m]
            best_bc[m] = b
        assign[s:e] = best_bc

    bw = np.zeros(n_b, dtype=np.float32)
    np.add.at(bw, assign, importance)
    mean_imp = bw / np.maximum(np.bincount(assign, minlength=n_b), 1)
    return TwoTailedImportanceIndex(all_c, mean_imp, keys_u64, assign)


def run_benchmark():
    rng = np.random.default_rng(2026)
    print("=" * 102)
    print("TWO-TAILED IMPORTANCE INDEX BENCHMARK (1,000,000 Z2 CONCEPTS + FRESH TPN TASK STREAM)")
    print("=" * 102)

    keys, importance, n_hot = build_cognitive_dataset()
    idx = build_learned_index(keys, importance)

    # Inject 60 brand-new concepts learned in the current TPN task (NOT in hot clusters yet!)
    fresh_ids = np.arange(1_000_000, 1_000_060, dtype=np.int32)
    fresh_keys = rng.integers(0, np.uint64(2**64 - 1), size=60, dtype=np.uint64)
    for step, (fid, fk) in enumerate(zip(fresh_ids, fresh_keys), start=1):
        idx.register_fresh_concept(fk, fid, t_now=float(step))
    t_now = 62.0

    # Three noisy query cohorts (8/64 bits flipped):
    #   1. Fresh Task Concepts (Left Tail)
    #   2. Well-Established Axioms (Right Tail)
    #   3. Cold Long-Tail Background (Middle/Cold)
    fresh_q = [corrupt_key(k, 8, rng) for k in fresh_keys]
    est_targets = rng.choice(n_hot, size=100, replace=False)
    est_q = [corrupt_key(keys[i], 8, rng) for i in est_targets]
    cold_targets = rng.choice(np.arange(n_hot, len(keys)), size=50, replace=False)
    cold_q = [corrupt_key(keys[i], 8, rng) for i in cold_targets]

    def eval_mode(name, tpn_mode, use_left_tail, cold_fallback):
        f_hits, e_hits, c_hits = 0, 0, 0
        ms_list = []
        for fid, qk in zip(fresh_ids, fresh_q):
            ts = time.perf_counter()
            got, _, _ = idx.query(qk, t_now=t_now, tpn_mode=tpn_mode, use_left_tail=use_left_tail, cold_fallback=cold_fallback)
            ms_list.append((time.perf_counter() - ts) * 1000.0)
            if got == int(fid):
                f_hits += 1
        for eid, qk in zip(est_targets, est_q):
            ts = time.perf_counter()
            got, _, _ = idx.query(qk, t_now=t_now, tpn_mode=tpn_mode, use_left_tail=use_left_tail, cold_fallback=cold_fallback)
            ms_list.append((time.perf_counter() - ts) * 1000.0)
            if got == int(eid):
                e_hits += 1
        for cid, qk in zip(cold_targets, cold_q):
            ts = time.perf_counter()
            got, _, _ = idx.query(qk, t_now=t_now, tpn_mode=tpn_mode, use_left_tail=use_left_tail, cold_fallback=cold_fallback)
            ms_list.append((time.perf_counter() - ts) * 1000.0)
            if got == int(cid):
                c_hits += 1
        print(
            f"{name:38s} | Fresh={f_hits/len(fresh_ids)*100:5.1f}% | "
            f"Estab={e_hits/len(est_targets)*100:5.1f}% | Cold={c_hits/len(cold_targets)*100:5.1f}% | "
            f"Mean={np.mean(ms_list):5.2f} ms"
        )

    print(f"Total Index Overhead (256 medoids + 2 KB TPN recency lane): {idx.overhead_kb():.1f} KB")
    print("-" * 102)
    eval_mode("1-Tailed (Established Only)", tpn_mode=1, use_left_tail=False, cold_fallback=False)
    eval_mode("2-Tailed DMN Mode (m_t=0, Broad)", tpn_mode=0, use_left_tail=True, cold_fallback=False)
    eval_mode("2-Tailed TPN Mode (m_t=1, Fast)", tpn_mode=1, use_left_tail=True, cold_fallback=False)
    eval_mode("2-Tailed TPN + Cold Fallback", tpn_mode=1, use_left_tail=True, cold_fallback=True)
    print("=" * 102)


if __name__ == "__main__":
    run_benchmark()