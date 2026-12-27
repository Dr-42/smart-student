# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""Two-Tailed Self-Learned Importance-Weighted Bucket Index for Tier-3 Z2 Lattice."""

import numpy as np

POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(arr_u64: np.ndarray) -> np.ndarray:
    b = arr_u64.view(np.uint8).reshape(-1, 8)
    return POPCOUNT_LUT[b].sum(axis=1, dtype=np.uint8)


def unpack_u64_to_signed(keys_u64: np.ndarray) -> np.ndarray:
    bytes_view = keys_u64.view(np.uint8).reshape(-1, 8)
    bits = np.unpackbits(bytes_view, axis=1, bitorder="little")
    return bits.astype(np.float32) * 2.0 - 1.0


def pack_signed_to_u64(signed_64: np.ndarray) -> np.ndarray:
    bits = (signed_64 >= 0).astype(np.uint8)
    return np.packbits(bits, axis=1, bitorder="little").view(np.uint64).ravel()


class TwoTailedImportanceIndex:
    """
    CSR-packed self-learned binary medoid index + 2 KB TPN recency hot-lane:
      score(b, q, m_t) = (1 - popcount(c_b XOR q)/64)
                         + m_t * gamma_rec * exp(-dt_b / tau_rec)   [Left Tail: TPN Recency]
                         + gamma_est * log(1 + w_b)                 [Right Tail: Established]
    """

    def __init__(self, centroids_u64, bucket_weights, keys_u64, assignments, recency_cap: int = 256):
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

        self.recency_cap = recency_cap
        self.rec_keys = np.zeros(recency_cap, dtype=np.uint64)
        self.rec_ids = np.full(recency_cap, -1, dtype=np.int32)
        self.rec_times = np.full(recency_cap, -1e6, dtype=np.float32)
        self.rec_ptr = 0
        self.rec_len = 0

    def register_fresh_concept(self, key_u64: int, concept_id: int, t_now: float) -> None:
        idx = self.rec_ptr
        self.rec_keys[idx] = np.uint64(key_u64)
        self.rec_ids[idx] = int(concept_id)
        self.rec_times[idx] = float(t_now)
        self.rec_ptr = (self.rec_ptr + 1) % self.recency_cap
        self.rec_len = min(self.rec_len + 1, self.recency_cap)
        c_dist = popcount64(self.centroids ^ np.uint64(key_u64))
        self.bucket_last_t[int(np.argmin(c_dist))] = float(t_now)

    def _scan_buckets(self, q_u64: np.uint64, top_b: np.ndarray) -> tuple[int, int, int]:
        best_d, best_idx, scanned = 65, -1, 0
        for b in top_b:
            s, e = int(self.offsets[b]), int(self.offsets[b + 1])
            if s == e:
                continue
            d = popcount64(self.sorted_keys[s:e] ^ q_u64)
            scanned += (e - s)
            loc = int(np.argmin(d))
            if int(d[loc]) < best_d:
                best_d = int(d[loc])
                best_idx = int(self.sorted_orig_idx[s + loc])
        return best_idx, best_d, scanned

    def query(
        self,
        q_key: int,
        t_now: float = 0.0,
        tpn_mode: int = 1,
        n_probes: int = 6,
        gamma_est: float = 0.06,
        gamma_rec: float = 0.14,
        tau_rec: float = 25.0,
        cold_fallback: bool = True,
    ) -> tuple[int, int, int]:
        q_u64 = np.uint64(q_key)
        best_idx, best_d, scanned = -1, 65, 0

        if tpn_mode == 1 and self.rec_len > 0:
            r_keys = self.rec_keys[: self.rec_len]
            r_times = self.rec_times[: self.rec_len]
            r_dist = popcount64(r_keys ^ q_u64).astype(np.float32)
            dt = np.maximum(0.0, float(t_now) - r_times)
            r_score = (1.0 - r_dist / 64.0) + gamma_rec * np.exp(-dt / tau_rec)
            loc = int(np.argmax(r_score))
            scanned += self.rec_len
            if int(r_dist[loc]) <= 14:
                best_d = int(r_dist[loc])
                best_idx = int(self.rec_ids[loc])

        c_dist = popcount64(self.centroids ^ q_u64).astype(np.float32)
        dt_b = np.maximum(0.0, float(t_now) - self.bucket_last_t)
        c_score = (1.0 - c_dist / 64.0) + (tpn_mode * gamma_rec * np.exp(-dt_b / tau_rec)) + gamma_est * np.log1p(self.weights)
        k_p = min(n_probes, self.n_buckets)
        top_b = np.argpartition(c_score, -k_p)[-k_p:]
        b_idx, b_d, b_sc = self._scan_buckets(q_u64, top_b)
        scanned += b_sc
        if b_d < best_d:
            best_d, best_idx = b_d, b_idx

        if cold_fallback and best_d > 14:
            fb_k = min(24, self.n_buckets)
            fb_b = np.argpartition(c_dist, fb_k - 1)[:fb_k]
            f_idx, f_d, f_sc = self._scan_buckets(q_u64, fb_b)
            scanned += f_sc
            if f_d < best_d:
                best_d, best_idx = f_d, f_idx

        return best_idx, best_d, scanned


def build_learned_index(
    keys_u64: np.ndarray, importance: np.ndarray, n_base: int = 48, n_hot_splits: int = 16, seed: int = 42
) -> TwoTailedImportanceIndex:
    """Build a self-learned importance-weighted bucket index with dynamic hot-bucket splitting."""
    rng = np.random.default_rng(seed)
    n = len(keys_u64)
    samp_n = min(n, 20_000)
    sw = (importance ** 0.75) + 0.08
    samp_idx = rng.choice(n, size=samp_n, replace=False, p=sw / sw.sum())
    samp_keys, samp_imp = keys_u64[samp_idx], importance[samp_idx]
    samp_signed = unpack_u64_to_signed(samp_keys)

    c_idx = rng.choice(samp_n, size=min(n_base, samp_n), replace=False, p=samp_imp / samp_imp.sum())
    centroids = samp_keys[c_idx].copy()
    nb = len(centroids)

    for _ in range(3):
        best_d = np.full(samp_n, 65, dtype=np.uint8)
        best_b = np.zeros(samp_n, dtype=np.int32)
        for b in range(nb):
            d = popcount64(samp_keys ^ centroids[b])
            m = d < best_d
            best_d[m] = d[m]
            best_b[m] = b
        votes = np.zeros((nb, 64), dtype=np.float32)
        np.add.at(votes, best_b, samp_signed * samp_imp[:, None])
        nonempty = np.bincount(best_b, minlength=nb) > 0
        centroids[nonempty] = pack_signed_to_u64(votes)[nonempty]

    bucket_imp = np.zeros(nb, dtype=np.float32)
    np.add.at(bucket_imp, best_b, samp_imp)
    hot_buckets = np.argsort(bucket_imp)[-min(n_hot_splits, nb):]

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
        extra.append(np.uint64(centroids[hb]) ^ np.uint64(0x55AA))

    all_c = np.concatenate([centroids, np.array(extra, dtype=np.uint64)])
    n_tot = len(all_c)
    assign = np.empty(n, dtype=np.int32)
    for s in range(0, n, 50_000):
        e = min(n, s + 50_000)
        sub = keys_u64[s:e]
        best_d = np.full(e - s, 65, dtype=np.uint8)
        best_bc = np.zeros(e - s, dtype=np.int32)
        for b in range(n_tot):
            d = popcount64(sub ^ all_c[b])
            m = d < best_d
            best_d[m] = d[m]
            best_bc[m] = b
        assign[s:e] = best_bc

    bw = np.zeros(n_tot, dtype=np.float32)
    np.add.at(bw, assign, importance)
    mean_imp = bw / np.maximum(np.bincount(assign, minlength=n_tot), 1)
    return TwoTailedImportanceIndex(all_c, mean_imp, keys_u64, assign)
