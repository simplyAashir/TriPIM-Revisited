// =============================================================================
// grid.h  -  TriPIM 2D grid partitioning, the paper's local/cross scheme,
//            our corrected ownership rule (C1), task costs and assignment (C3),
//            and packing of blocks into MPI buffers (C2).
//
// Storage rule (same as the paper / builder.h):
//     oriented edge x -> y  is stored in  P[x mod pn][y mod pm]
// Inside P[r][c] the rows are the vertices x with x mod pn = r, local row
// index i = x / pn, and row i holds N+_c(x) = { y in N+(x) : y mod pm = c },
// sorted. The blocks are kept ROW-MAJOR: P[r][0], P[r][1], ... P[r][pm-1]
// for one row band r are next to each other in the task order we use.
//
// Driving blocks: D[r1][r2] = all edges x -> y with x mod pn = r1 and
// y mod pn = r2, taken from every column.
//
// Corrected rule (C1): task (r1, r2, c) counts, for every x -> y in D[r1][r2],
//        | N+_c(x) ∩ N+_c(y) |   using P[r1][c] and P[r2][c].
// A triangle x < y < z is counted only by task (x mod pn, y mod pn, z mod pm),
// exactly once (proof in the report, Section 4).
// =============================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <set>
#include <vector>
#include <omp.h>

#include "graph.h"
#include "kernels.h"

// Light-weight read-only views (they can point into an MPI receive buffer).
struct PView {
    uint32_t rows = 0;
    const uint32_t *off = nullptr;   // rows + 1 entries
    const vid_t *ent = nullptr;
    uint64_t nent = 0;
    inline const vid_t *row(uint32_t i, uint32_t &len) const {
        if (i >= rows) { len = 0; return ent; }
        len = off[i + 1] - off[i];
        return ent + off[i];
    }
    size_t bytes() const { return (rows + 1) * 4ull + nent * 4ull; }
};
struct DView {
    uint64_t ne = 0;
    const vid_t *xy = nullptr;       // x0 y0 x1 y1 ...
    size_t bytes() const { return ne * 8ull; }
};

struct PBlock { uint32_t rows = 0; std::vector<uint32_t> off; std::vector<vid_t> ent; };
struct DBlock { std::vector<vid_t> xy; };

struct Task { uint32_t r1, r2, c; };

struct Blocks {
    int pn = 1, pm = 1;
    vid_t n = 0;
    std::map<int, PBlock> P;   // key r*pm + c
    std::map<int, DBlock> D;   // key r1*pn + r2
    std::map<int, PView> pv;   // views (into P or into a received buffer)
    std::map<int, DView> dv;
    int pkey(int r, int c) const { return r * pm + c; }
    int dkey(int r1, int r2) const { return r1 * pn + r2; }
    void make_views() {
        for (auto &kv : P) {
            PView v;
            v.rows = kv.second.rows; v.off = kv.second.off.data(); v.ent = kv.second.ent.data(); v.nent = kv.second.ent.size();
            pv[kv.first] = v;
        }
        for (auto &kv : D) { DView v; v.ne = kv.second.xy.size() / 2; v.xy = kv.second.xy.data(); dv[kv.first] = v; }
    }
    size_t bytes() const {
        size_t b = 0;
        for (auto &kv : pv) b += kv.second.bytes();
        for (auto &kv : dv) b += kv.second.bytes();
        return b;
    }
};

inline uint32_t band_rows(vid_t n, int pn, int r) { return n > (vid_t)r ? (n - r + pn - 1) / pn : 0; }

// Builds the wanted P and D blocks from oriented edges sorted by (x, y).
// wantP(r,c) / wantD(r1,r2) say which blocks this process must hold.
template <class WP, class WD>
inline Blocks build_blocks(vid_t n, int pn, int pm, const std::vector<std::pair<vid_t, vid_t>> &edges, WP wantP, WD wantD) {
    Blocks B;
    B.pn = pn; B.pm = pm; B.n = n;
    for (int r = 0; r < pn; r++)
        for (int c = 0; c < pm; c++)
            if (wantP(r, c)) { PBlock &p = B.P[B.pkey(r, c)]; p.rows = band_rows(n, pn, r); p.off.assign(p.rows + 1, 0); }
    for (int a = 0; a < pn; a++)
        for (int b = 0; b < pn; b++)
            if (wantD(a, b)) B.D[B.dkey(a, b)];
    // pass 1: row lengths
    std::vector<PBlock *> pptr(pn * pm, nullptr);
    for (auto &kv : B.P) pptr[kv.first] = &kv.second;
    std::vector<DBlock *> dptr(pn * pn, nullptr);
    for (auto &kv : B.D) dptr[kv.first] = &kv.second;
    std::vector<size_t> dcnt(pn * pn, 0);
    for (auto &e : edges) {
        PBlock *p = pptr[(e.first % pn) * pm + (e.second % pm)];
        if (p) p->off[e.first / pn + 1]++;
        if (dptr[(e.first % pn) * pn + (e.second % pn)]) dcnt[(e.first % pn) * pn + (e.second % pn)]++;
    }
    for (auto &kv : B.P) {
        auto &o = kv.second.off;
        for (size_t i = 1; i < o.size(); i++) o[i] += o[i - 1];
        kv.second.ent.resize(o.back());
    }
    for (auto &kv : B.D) kv.second.xy.reserve(2 * dcnt[kv.first]);
    // pass 2: fill (edges sorted by x then y => rows come out sorted)
    std::map<int, std::vector<uint32_t>> pos;
    for (auto &kv : B.P) pos[kv.first] = std::vector<uint32_t>(kv.second.off.begin(), kv.second.off.end() - 1);
    std::vector<uint32_t *> posp(pn * pm, nullptr);
    for (auto &kv : pos) posp[kv.first] = kv.second.data();
    for (auto &e : edges) {
        int k = (e.first % pn) * pm + (e.second % pm);
        if (pptr[k]) pptr[k]->ent[posp[k][e.first / pn]++] = e.second;
        DBlock *d = dptr[(e.first % pn) * pn + (e.second % pn)];
        if (d) { d->xy.push_back(e.first); d->xy.push_back(e.second); }
    }
    B.make_views();
    return B;
}

inline std::vector<std::pair<vid_t, vid_t>> csr_edges(const CSR &o) {
    std::vector<std::pair<vid_t, vid_t>> e;
    e.reserve(o.adj.size());
    for (vid_t x = 0; x < o.n; x++)
        for (eid_t i = o.off[x]; i < o.off[x + 1]; i++) e.push_back({x, o.adj[i]});
    return e;
}

// ----------------------------------------------------- C1: one task --------
template <int K>
inline count_t count_task(const PView &p1, const PView &p2, const DView &d, int pn) {
    count_t t = 0;
#pragma omp parallel for schedule(dynamic, 256) reduction(+ : t)
    for (int64_t e = 0; e < (int64_t)d.ne; e++) {
        vid_t x = d.xy[2 * e], y = d.xy[2 * e + 1];
        uint32_t la, lb;
        const vid_t *a = p1.row(x / pn, la);
        const vid_t *b = p2.row(y / pn, lb);
        if (la == 0 || lb == 0) continue;
        const vid_t *a2 = std::upper_bound(a, a + la, y);   // z must be > y
        t += isect<K>(a2, (a + la) - a2, b, lb);
    }
    return t;
}

// --------------------------------------------- B4: the paper's scheme -------
// Algorithm 3 (local) and Algorithm 4 (cross), as in the paper and in the
// repository's tc_p.cc: tasks only ever read partitions of ONE column.
//   local(P)      = sum over x->y in P of |N_P(x) ∩ N_P(y)|
//   cross(P1, P2) = sum over x->y in P1 of |N_P1(x) ∩ N_P2(y)|, r1 < r2
// (N_P(v) is v's row in P, empty when v is not in P's row band.)
struct PaperResult { count_t local = 0, cross = 0; };
template <int K>
inline PaperResult paper_scheme(const Blocks &B) {
    PaperResult R;
    int pn = B.pn, pm = B.pm;
    auto one = [&](const PView &P1, int r1, const PView &P2, int r2) -> count_t {
        count_t t = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : t)
        for (int64_t i = 0; i < (int64_t)P1.rows; i++) {
            vid_t x = (vid_t)i * pn + r1;
            uint32_t la;
            const vid_t *a = P1.row((uint32_t)i, la);
            for (uint32_t k = 0; k < la; k++) {
                vid_t y = a[k];
                if ((int)(y % pn) != r2) continue;   // y has no row in P2
                uint32_t lb;
                const vid_t *b = P2.row(y / pn, lb);
                t += isect<K>(a + k + 1, la - k - 1, b, lb);
            }
            (void)x;
        }
        return t;
    };
    for (int c = 0; c < pm; c++)
        for (int r = 0; r < pn; r++) R.local += one(B.pv.at(B.pkey(r, c)), r, B.pv.at(B.pkey(r, c)), r);
    for (int c = 0; c < pm; c++)
        for (int r1 = 0; r1 < pn; r1++)
            for (int r2 = r1 + 1; r2 < pn; r2++)
                R.cross += one(B.pv.at(B.pkey(r1, c)), r1, B.pv.at(B.pkey(r2, c)), r2);
    return R;
}

// ------------------------------------------------------ tasks and costs -----
// Tasks are numbered in ROW-MAJOR order of (r1, r2, c): c changes fastest.
inline std::vector<Task> make_tasks(int pn, int pm) {
    std::vector<Task> t;
    for (int a = 0; a < pn; a++)
        for (int b = 0; b < pn; b++)
            for (int c = 0; c < pm; c++) t.push_back({(uint32_t)a, (uint32_t)b, (uint32_t)c});
    return t;
}

// Kernel cost model (number of element steps):
//   merge-like  : la + lb
//   gallop      : 2 * short * log2(long/short + 1)   (when long > 16 short)
inline double pair_cost(double la, double lb) {
    double s = std::min(la, lb), l = std::max(la, lb);
    if (s <= 0) return 1;
    return 1 + ((l > 16 * s) ? 2 * s * std::log2(l / s + 1) : la + lb);
}

inline std::vector<double> task_costs(const Blocks &B, const std::vector<Task> &tasks) {
    std::vector<double> w(tasks.size(), 0);
    int pn = B.pn;
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t t = 0; t < (int64_t)tasks.size(); t++) {
        const Task &k = tasks[t];
        const PView &p1 = B.pv.at(B.pkey(k.r1, k.c)), &p2 = B.pv.at(B.pkey(k.r2, k.c));
        const DView &d = B.dv.at(B.dkey(k.r1, k.r2));
        double s = 0;
        for (uint64_t e = 0; e < d.ne; e++) {
            uint32_t la, lb;
            p1.row(d.xy[2 * e] / pn, la);
            p2.row(d.xy[2 * e + 1] / pn, lb);
            s += pair_cost(la * 0.5, lb);   // about half of row x lies after y
        }
        w[t] = s;
    }
    return w;
}

// Assignment strategies
//   "block" : equal number of consecutive tasks per rank (the paper's equal split)
//   "rr"    : round robin
//   "lpt"   : largest task first to the least loaded rank (Graham's LPT rule)
//   "glpt"  : LPT on GROUPS (r1, r2, *): all p_m tasks of one driving block go
//             to the same rank, so each D block is held by one rank only
//   "cube"  : 3D split of the task cube (r1, r2, c) into Ra x Rb x Rc boxes,
//             like a 3D matrix-multiply decomposition. A rank then needs only
//             (pn/Ra)(pn/Rb) driving blocks and (pn/Ra + pn/Rb)(pm/Rc) column
//             blocks: data per rank falls as R^(2/3).
inline void factor3(int R, int pn, int pm, int &a, int &b, int &c) {
    double best = 1e30;
    a = b = c = 0;
    for (int x = 1; x <= R; x++) if (R % x == 0)
        for (int y = 1; y <= R / x; y++) if ((R / x) % y == 0) {
            int z = R / x / y;
            if (x > pn || y > pn || z > pm) continue;
            // data per rank ~ x*y driving share + (x+y)*z column share
            double d = 2.0 / (x * y) + 1.0 / (x * z) + 1.0 / (y * z);
            if (d < best - 1e-12) { best = d; a = x; b = y; c = z; }
        }
}

inline std::vector<int> assign_tasks(const std::vector<double> &w, int R, const std::string &how, int pn = 0, int pm = 0) {
    size_t T = w.size();
    std::vector<int> owner(T, 0);
    auto lpt = [&](const std::vector<double> &cost, std::vector<int> &own) {
        std::vector<size_t> ord(cost.size());
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return cost[a] > cost[b]; });
        std::vector<double> load(R, 0);
        own.assign(cost.size(), 0);
        for (size_t t : ord) {
            int best = (int)(std::min_element(load.begin(), load.end()) - load.begin());
            own[t] = best;
            load[best] += cost[t];
        }
    };
    if (how == "rr") {
        for (size_t t = 0; t < T; t++) owner[t] = (int)(t % R);
    } else if (how == "lpt") {
        lpt(w, owner);
    } else if (how == "glpt" && pn > 0 && pm > 0) {
        std::vector<double> g(pn * pn, 0);
        for (size_t t = 0; t < T; t++) g[t / pm] += w[t];   // tasks are row-major (r1,r2,c)
        std::vector<int> gown;
        lpt(g, gown);
        for (size_t t = 0; t < T; t++) owner[t] = gown[t / pm];
    } else if (how == "cube" && pn > 0 && pm > 0) {
        int a, b, c;
        factor3(R, pn, pm, a, b, c);
        if (a == 0) { lpt(w, owner); return owner; }   // grid too small: fall back
        for (size_t t = 0; t < T; t++) {
            int r1 = (int)(t / pm) / pn, r2 = (int)(t / pm) % pn, cc = (int)(t % pm);
            int i = r1 * a / pn, j = r2 * b / pn, k = cc * c / pm;
            owner[t] = (i * b + j) * c + k;
        }
    } else {   // block
        for (size_t t = 0; t < T; t++) owner[t] = (int)((t * R) / T);
    }
    return owner;
}

inline double imbalance(const std::vector<double> &w, const std::vector<int> &owner, int R) {
    std::vector<double> load(R, 0);
    for (size_t t = 0; t < w.size(); t++) load[owner[t]] += w[t];
    double mx = *std::max_element(load.begin(), load.end());
    double avg = std::accumulate(load.begin(), load.end(), 0.0) / R;
    return avg > 0 ? mx / avg : 1.0;
}

// Blocks that rank r needs for its tasks.
struct Need { std::set<int> P, D; };
inline std::vector<Need> needs(const std::vector<Task> &tasks, const std::vector<int> &owner, int R, int pn, int pm) {
    std::vector<Need> nd(R);
    for (size_t t = 0; t < tasks.size(); t++) {
        auto &k = tasks[t];
        nd[owner[t]].P.insert(k.r1 * pm + k.c);
        nd[owner[t]].P.insert(k.r2 * pm + k.c);
        nd[owner[t]].D.insert(k.r1 * pn + k.r2);
    }
    return nd;
}
inline size_t need_bytes(const Blocks &B, const Need &nd) {
    size_t b = 0;
    for (int k : nd.P) b += B.pv.at(k).bytes();
    for (int k : nd.D) b += B.dv.at(k).bytes();
    return b;
}

// Order of a rank's tasks: "row" = row-major (r1, r2, c) - the same driving
// block D[r1][r2] is used pm times in a row and the column blocks of one row
// band are visited left to right; "col" = column-major (c, r1, r2) - the
// order of the loops in the paper's Algorithms 3-4 / tc_p.cc.
inline void order_tasks(std::vector<Task> &t, const std::string &order) {
    if (order == "col")
        std::stable_sort(t.begin(), t.end(), [](const Task &a, const Task &b) {
            return std::tie(a.c, a.r1, a.r2) < std::tie(b.c, b.r1, b.r2);
        });
    else
        std::stable_sort(t.begin(), t.end(), [](const Task &a, const Task &b) {
            return std::tie(a.r1, a.r2, a.c) < std::tie(b.r1, b.r2, b.c);
        });
}

// -------------------------------------------------------- MPI packing -------
// Buffer = [ntask][tasks][nP][P blocks][nD][D blocks]; all fields are 4-byte
// words so views can point straight into the receive buffer (zero copy).
inline void put32(std::vector<uint32_t> &b, uint64_t v) { b.push_back((uint32_t)v); }
inline void put64(std::vector<uint32_t> &b, uint64_t v) { b.push_back((uint32_t)(v & 0xffffffffu)); b.push_back((uint32_t)(v >> 32)); }

inline std::vector<uint32_t> pack_rank(const Blocks &B, const std::vector<Task> &mytasks, const Need &nd) {
    std::vector<uint32_t> b;
    put64(b, mytasks.size());
    for (auto &t : mytasks) { put32(b, t.r1); put32(b, t.r2); put32(b, t.c); }
    put64(b, nd.P.size());
    for (int k : nd.P) {
        const PView &p = B.pv.at(k);
        put32(b, k); put32(b, p.rows); put64(b, p.nent);
        b.insert(b.end(), p.off, p.off + p.rows + 1);
        b.insert(b.end(), p.ent, p.ent + p.nent);
    }
    put64(b, nd.D.size());
    for (int k : nd.D) {
        const DView &d = B.dv.at(k);
        put32(b, k); put64(b, d.ne);
        b.insert(b.end(), d.xy, d.xy + 2 * d.ne);
    }
    return b;
}

inline void unpack_rank(const std::vector<uint32_t> &b, Blocks &B, std::vector<Task> &mytasks) {
    size_t i = 0;
    auto get32 = [&]() { return b[i++]; };
    auto get64 = [&]() { uint64_t lo = b[i++], hi = b[i++]; return lo | (hi << 32); };
    uint64_t nt = get64();
    mytasks.resize(nt);
    for (auto &t : mytasks) { t.r1 = get32(); t.r2 = get32(); t.c = get32(); }
    uint64_t np = get64();
    for (uint64_t q = 0; q < np; q++) {
        int k = get32();
        PView p;
        p.rows = get32(); p.nent = get64();
        p.off = b.data() + i; i += p.rows + 1;
        p.ent = b.data() + i; i += p.nent;
        B.pv[k] = p;
    }
    uint64_t nd = get64();
    for (uint64_t q = 0; q < nd; q++) {
        int k = get32();
        DView d;
        d.ne = get64();
        d.xy = b.data() + i; i += 2 * d.ne;
        B.dv[k] = d;
    }
}

// Runs a rank's tasks in the given order and returns the 64-bit count.
template <int K>
inline count_t run_tasks(const Blocks &B, const std::vector<Task> &tasks, std::vector<double> *task_time = nullptr) {
    count_t total = 0;
    for (size_t t = 0; t < tasks.size(); t++) {
        Timer tm;
        const Task &k = tasks[t];
        total += count_task<K>(B.pv.at(B.pkey(k.r1, k.c)), B.pv.at(B.pkey(k.r2, k.c)), B.dv.at(B.dkey(k.r1, k.r2)), B.pn);
        if (task_time) task_time->push_back(tm.sec());
    }
    return total;
}
