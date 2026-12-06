// =============================================================================
// tc_core.h  -  shared-memory triangle counters (OpenMP).
//
//  brute_force()        B0  : checks every vertex triple (tiny graphs only).
//  paper_replicated()   B3  : the released TriPIM DPU code, re-created on CPU:
//                             symmetric CSR (Layout A), equal vertex blocks per
//                             thread (like tasklets), 32-bit counter added under
//                             a lock, kernel "scan" (task_tc_base.c) or
//                             "bs" (task_tc_bs.c), line by line.
//  count_symmetric<K>() :     Layout A with one of our kernels (to separate
//                             the effect of the layout from the kernel).
//  count_oriented<K>()  B1/C4: Layout B (degree order, row = N+(x) only).
//  count_marker()       C4  : dense-row accumulator: row x of the adjacency
//                             matrix is expanded into a bitmap, then rows y
//                             are streamed against it (row-major SpGEMM idea).
//  count_hubcore()      C6  : hubs stored as a dense ROW-MAJOR bit matrix and
//                             intersected with AVX2 AND + popcount.
//
//  Thread split options (OpenMP):
//     "equal"   : schedule(static) - equal vertex blocks (paper's tasklets)
//     "dynamic" : schedule(dynamic,64)
//     "cost"    : vertices cut into chunks of equal ESTIMATED work, chunks
//                 handed out dynamically (our cost model, C3)
// =============================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <omp.h>

#include "graph.h"
#include "kernels.h"

enum Split { SPLIT_EQUAL = 0, SPLIT_DYNAMIC, SPLIT_COST };
inline int split_from_name(const std::string &s) {
    if (s == "equal") return SPLIT_EQUAL;
    if (s == "cost") return SPLIT_COST;
    return SPLIT_DYNAMIC;
}
static const char *split_name[3] = {"equal", "dynamic", "cost"};

// ------------------------------------------------------------------ B0 ------
inline count_t brute_force(const EdgeList &g) {
    CSR s = build_symmetric(g);
    auto adj = [&](vid_t a, vid_t b) { return std::binary_search(s.row(a), s.row(a) + s.deg(a), b); };
    count_t t = 0;
    for (vid_t a = 0; a < g.n; a++)
        for (vid_t b = a + 1; b < g.n; b++)
            if (adj(a, b))
                for (vid_t c = b + 1; c < g.n; c++)
                    if (adj(a, c) && adj(b, c)) t++;
    return t;
}

// --------------------------------------------------- B3: paper replica ------
// variant 0 = "scan" (task_tc_base.c), 1 = "bs" (task_tc_bs.c).
// The 32-bit counter is kept on purpose (weakness W4c): see test_overflow.
inline uint32_t paper_replicated(const CSR &s, int variant, vid_t first, vid_t last) {
    uint32_t total = 0;   // 32 bit, as in the released code
#pragma omp parallel
    {
        int T = omp_get_num_threads(), me = omp_get_thread_num();
        vid_t nn = last - first;
        vid_t per = (nn + T - 1) / T;                 // equal vertex block per tasklet
        vid_t b0 = first + std::min<vid_t>(nn, me * per), b1 = first + std::min<vid_t>(nn, (me + 1) * per);
        uint32_t local = 0;
        for (vid_t u = b0; u < b1; u++) {
            const vid_t *Nu = s.row(u);
            eid_t du = s.deg(u);
            for (eid_t i = 0; i < du; i++) {
                vid_t v = Nu[i];
                if (v <= u) continue;
                const vid_t *Nv = s.row(v);
                eid_t dv = s.deg(v);
                for (eid_t j = 0; j < dv; j++) {
                    vid_t w = Nv[j];
                    if (w <= v) continue;
                    if (variant == 0) {               // base: scan all of N(u)
                        for (eid_t k = 0; k < du; k++) {
                            OPS(1);
                            if (Nu[k] != v && w != u && Nu[k] == w) local++;
                        }
                    } else {                          // bs: binary search N(u) from start
                        long L = 0, R = (long)du - 1;
                        while (L <= R) {
                            OPS(1);
                            long mid = L + ((R - L) >> 1);
                            vid_t cur = Nu[mid];
                            if (cur == w) { local++; break; }
                            if (cur < w) L = mid + 1; else R = mid - 1;
                        }
                    }
                }
            }
        }
#pragma omp critical
        total += local;   // mutex_lock / store4B in the DPU code
    }
    return total;
}

// ------------------------------------------- generic driver over vertices ---
// body(v) returns the count of vertex v. Implements the three thread splits.
template <class Body>
inline count_t over_vertices(vid_t first, vid_t last, int split, const std::vector<double> *cost, Body body) {
    count_t total = 0;
    if (split == SPLIT_EQUAL) {
#pragma omp parallel for schedule(static) reduction(+ : total)
        for (int64_t v = first; v < (int64_t)last; v++) total += body((vid_t)v);
    } else if (split == SPLIT_DYNAMIC || cost == nullptr) {
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : total)
        for (int64_t v = first; v < (int64_t)last; v++) total += body((vid_t)v);
    } else {
        // cut [first,last) into ~64 chunks per thread of equal estimated cost
        int T = omp_get_max_threads();
        double sum = 0;
        for (vid_t v = first; v < last; v++) sum += (*cost)[v];
        int nch = std::max(1, T * 64);
        double target = sum / nch;
        std::vector<vid_t> cuts{first};
        double acc = 0;
        for (vid_t v = first; v < last; v++) {
            acc += (*cost)[v];
            if (acc >= target && v + 1 < last) { cuts.push_back(v + 1); acc = 0; }
        }
        cuts.push_back(last);
        int64_t C = (int64_t)cuts.size() - 1;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : total)
        for (int64_t c = 0; c < C; c++)
            for (vid_t v = cuts[c]; v < cuts[c + 1]; v++) total += body(v);
    }
    return total;
}

// Layout A with kernel K: keys = { w in N(v) : w > v } (a suffix of the row).
template <int K>
inline count_t count_symmetric(const CSR &s, int split, vid_t first, vid_t last) {
    return over_vertices(first, last, split, nullptr, [&](vid_t u) -> count_t {
        count_t c = 0;
        const vid_t *Nu = s.row(u);
        eid_t du = s.deg(u);
        const vid_t *it = std::upper_bound(Nu, Nu + du, u);
        for (; it < Nu + du; ++it) {
            vid_t v = *it;
            const vid_t *Nv = s.row(v);
            const vid_t *kv = std::upper_bound(Nv, Nv + s.deg(v), v);
            c += isect<K>(Nu, du, kv, (Nv + s.deg(v)) - kv);
        }
        return c;
    });
}

// Estimated work per vertex for the cost split (merge-like cost model).
inline std::vector<double> vertex_cost(const CSR &o) {
    std::vector<double> c(o.n, 0.0);
#pragma omp parallel for schedule(dynamic, 1024)
    for (int64_t x = 0; x < (int64_t)o.n; x++) {
        double s = 1;
        eid_t dx = o.deg(x);
        for (eid_t i = 0; i < dx; i++) {
            double a = (double)(dx - i - 1), b = (double)o.deg(o.adj[o.off[x] + i]);
            double sh = std::min(a, b), lg = std::max(a, b);
            s += (lg > 16 * sh && sh > 0) ? sh * std::log2(lg / sh + 1) * 2 : a + b;
        }
        c[x] = s;
    }
    return c;
}

// Layout B (ours): for edge x->y at position i of row x, the third vertex z
// must be > y, so only the suffix of row x after y is intersected with N+(y).
template <int K>
inline count_t count_oriented(const CSR &o, int split, const std::vector<double> *cost, vid_t first, vid_t last) {
    return over_vertices(first, last, split, cost, [&](vid_t x) -> count_t {
        count_t c = 0;
        const vid_t *Nx = o.row(x);
        eid_t dx = o.deg(x);
        for (eid_t i = 0; i + 1 < dx; i++) {
            vid_t y = Nx[i];
            c += isect<K>(Nx + i + 1, dx - i - 1, o.row(y), o.deg(y));
        }
        return c;
    });
}

// Dense-row accumulator: bitmap of row x (n bits per thread, 32 KB for
// n = 262,144: fits in L1/L2). Rows y are read sequentially, lookups are O(1).
inline count_t count_marker(const CSR &o, int split, const std::vector<double> *cost, vid_t first = 0, vid_t last = UINT32_MAX) {
    if (last > o.n) last = o.n;
    int T = omp_get_max_threads();
    size_t words = (o.n + 63) / 64;
    std::vector<std::vector<uint64_t>> bm(T, std::vector<uint64_t>(words, 0));
    return over_vertices(first, last, split, cost, [&](vid_t x) -> count_t {
        uint64_t *B = bm[omp_get_thread_num()].data();
        const vid_t *Nx = o.row(x);
        eid_t dx = o.deg(x);
        if (dx < 2) return 0;
        for (eid_t i = 0; i < dx; i++) B[Nx[i] >> 6] |= 1ull << (Nx[i] & 63);
        count_t c = 0;
        for (eid_t i = 0; i < dx; i++) {
            vid_t y = Nx[i];
            const vid_t *Ny = o.row(y);
            eid_t dy = o.deg(y);
            for (eid_t j = 0; j < dy; j++) { OPS(1); c += (B[Ny[j] >> 6] >> (Ny[j] & 63)) & 1; }
        }
        for (eid_t i = 0; i < dx; i++) B[Nx[i] >> 6] = 0;
        return c;
    });
}

// --------------------------------------------------------- C6: hub core -----
// Hubs = the H vertices with the largest degree labels (n-H .. n-1).
// If x is a hub then y > x and z > y are hubs too, so every triangle whose
// LOWEST vertex is a hub lies completely inside the hub core.
// The core is a dense H x H bit matrix. Three storage/access variants:
//   layout 0: ROW-MAJOR, AVX2 (AND + popcount of 256-bit chunks)
//   layout 1: ROW-MAJOR, scalar bit loop      (same work as layout 2)
//   layout 2: COLUMN-MAJOR, scalar bit loop   (row x is strided by H bits)
struct HubCore {
    vid_t H = 0, base = 0;    // hub labels are base .. base+H-1
    size_t rowbits = 0, rowwords = 0;
    std::vector<uint64_t> rm, cm;   // row-major and column-major bit matrices
};

inline HubCore build_hubcore(const CSR &o, vid_t H, bool colmajor) {
    HubCore h;
    h.H = std::min(H, o.n);
    h.base = o.n - h.H;
    h.rowwords = ((h.H + 255) / 256) * 4;   // pad rows to 256 bits for AVX2
    h.rowbits = h.rowwords * 64;
    h.rm.assign((size_t)h.H * h.rowwords, 0);
    for (vid_t x = h.base; x < o.n; x++)
        for (eid_t i = o.off[x]; i < o.off[x + 1]; i++) {
            vid_t z = o.adj[i] - h.base;
            h.rm[(size_t)(x - h.base) * h.rowwords + (z >> 6)] |= 1ull << (z & 63);
        }
    if (colmajor) {
        h.cm.assign((size_t)h.H * h.rowwords, 0);   // column z = bits of all x
        for (vid_t x = h.base; x < o.n; x++)
            for (eid_t i = o.off[x]; i < o.off[x + 1]; i++) {
                vid_t z = o.adj[i] - h.base, xr = x - h.base;
                h.cm[(size_t)z * h.rowwords + (xr >> 6)] |= 1ull << (xr & 63);
            }
    }
    return h;
}

__attribute__((target("avx2,popcnt")))
inline count_t and_popcount_avx2(const uint64_t *a, const uint64_t *b, size_t words) {
    count_t c = 0;
    for (size_t w = 0; w < words; w += 4) {
        __m256i x = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(a + w)),
                                     _mm256_loadu_si256((const __m256i *)(b + w)));
        // popcount of the four 64-bit lanes
        c += __builtin_popcountll(_mm256_extract_epi64(x, 0)) + __builtin_popcountll(_mm256_extract_epi64(x, 1)) +
             __builtin_popcountll(_mm256_extract_epi64(x, 2)) + __builtin_popcountll(_mm256_extract_epi64(x, 3));
    }
    return c;
}

// Triangles whose lowest vertex is a hub, using the chosen core layout.
inline count_t hubcore_count(const CSR &o, const HubCore &h, int layout) {
    count_t total = 0;
    const size_t W = h.rowwords;
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : total)
    for (int64_t xi = 0; xi < (int64_t)h.H; xi++) {
        vid_t x = h.base + (vid_t)xi;
        for (eid_t i = o.off[x]; i < o.off[x + 1]; i++) {
            vid_t yr = o.adj[i] - h.base;
            if (layout == 0) {
                const uint64_t *ra = h.rm.data() + (size_t)xi * W, *rb = h.rm.data() + (size_t)yr * W;
                total += and_popcount_avx2(ra, rb, W);
            } else if (layout == 1) {
                const uint64_t *ra = h.rm.data() + (size_t)xi * W, *rb = h.rm.data() + (size_t)yr * W;
                for (vid_t z = yr + 1; z < h.H; z++)
                    total += ((ra[z >> 6] >> (z & 63)) & (rb[z >> 6] >> (z & 63)) & 1);
            } else {
                // column-major: bit (x,z) lives in column z -> stride of W words
                for (vid_t z = yr + 1; z < h.H; z++) {
                    const uint64_t *col = h.cm.data() + (size_t)z * W;
                    total += ((col[xi >> 6] >> (xi & 63)) & (col[yr >> 6] >> (yr & 63)) & 1);
                }
            }
        }
    }
    return total;
}

// Full count with the hub core: core part + sparse kernel K for the rest.
// K = -1 means: dense-row marker (K6) for the non-hub part.
template <int K>
inline count_t count_hybrid(const CSR &o, const HubCore &h, int split, const std::vector<double> *cost) {
    if constexpr (K < 0) return count_marker(o, split, cost, 0, h.base) + hubcore_count(o, h, 0);
    else return count_oriented<K>(o, split, cost, 0, h.base) + hubcore_count(o, h, 0);
}
