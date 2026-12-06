// =============================================================================
// graph.h  -  graph input, synthetic generators and CSR ("row-major") layouts.
//
//  * EdgeList  : clean undirected edge list, every edge once as (u < v).
//  * gen_gap() : a port of the GAP Benchmark Suite generator (Kronecker with
//                Graph500 parameters, and uniform random). Same seeds and same
//                arithmetic, so we get exactly the graphs used by the TriPIM
//                paper (we checked: Kron_13_20 -> 1,744,952 triangles).
//                Original code: S. Beamer, GAP Benchmark Suite, BSD licence,
//                https://github.com/sbeamer/gapbs (generator.h).
//  * CSR       : Compressed Sparse Row = the adjacency matrix stored ROW-MAJOR.
//                Row v of the matrix (the neighbour list of v) is one
//                contiguous, sorted array. Every kernel in this project reads
//                rows front-to-back, which is the cache-friendly direction.
//
//  Two CSR layouts are built:
//   - Layout A (paper / released DPU code): symmetric CSR, original ids. Each
//     edge is stored twice and the kernel filters "v > u", "w > v" at run time.
//   - Layout B (ours): vertices relabelled by degree, every edge stored ONCE
//     from the lower to the higher label ("oriented"). Rows hold only N+(v).
// =============================================================================
#pragma once

#include <algorithm>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include <omp.h>

#include "common.h"

struct EdgeList {
    vid_t n = 0;                                  // number of vertices
    std::vector<std::pair<vid_t, vid_t>> e;       // undirected edges, u < v
    size_t m() const { return e.size(); }
};

// --------------------------------------------------------------- clean -------
// Remove self loops and duplicates, store each edge as (min, max), sort.
// n = largest id + 1 (this is what GAP does as well).
inline void clean_edges(EdgeList &g) {
    std::vector<std::pair<vid_t, vid_t>> out;
    out.reserve(g.e.size());
    vid_t mx = 0;
    for (auto &p : g.e) {
        if (p.first == p.second) continue;
        vid_t a = std::min(p.first, p.second), b = std::max(p.first, p.second);
        out.push_back({a, b});
        mx = std::max(mx, b);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    g.e.swap(out);
    vid_t n0 = 0;
    for (auto &p : g.e) n0 = std::max(n0, p.second);
    g.n = g.e.empty() ? 0 : n0 + 1;
    (void)mx;
}

// ------------------------------------------------- GAP generator (ported) ---
namespace gap {
static const int64_t kRandSeed = 27491095;     // same seed as GAP util.h
static const int64_t block_size = 1 << 18;      // same blocking as GAP

// Maps a 32-bit Mersenne Twister to [0, max_value] without bias (GAP UniDist).
struct UniDist {
    std::mt19937 &rng;
    bool no_mod;
    uint32_t mod, cutoff;
    UniDist(uint32_t max_value, std::mt19937 &r) : rng(r) {
        no_mod = rng.max() == max_value;
        mod = max_value + 1;
        uint32_t rem = rng.max() % mod;
        cutoff = (rem == mod - 1) ? 0 : rng.max() - rem;
    }
    int32_t operator()() {
        uint32_t x = rng();
        if (no_mod) return x;
        if (cutoff != 0)
            while (x >= cutoff) x = rng();
        return x % mod;
    }
};
struct GEdge {
    int32_t u, v;
    GEdge() : u(0), v(0) {}
    GEdge(int32_t a, int32_t b) : u(a), v(b) {}
};
}  // namespace gap

// scale: n = 2^scale ; degree: generated edges = n * degree (as in GAP).
inline EdgeList gen_gap(int scale, int degree, bool uniform) {
    int64_t n = 1ll << scale, m = n * degree;
    std::vector<gap::GEdge> el(m);
    if (uniform) {
#pragma omp parallel
        {
            std::mt19937 rng;
            gap::UniDist ud((uint32_t)(n - 1), rng);
#pragma omp for
            for (int64_t blk = 0; blk < m; blk += gap::block_size) {
                rng.seed(gap::kRandSeed + blk / gap::block_size);
                for (int64_t e = blk; e < std::min(blk + gap::block_size, m); e++)
                    el[e] = gap::GEdge(ud(), ud());
            }
        }
    } else {
        const uint32_t mx = std::numeric_limits<uint32_t>::max();
        const uint32_t A = 0.57 * mx, B = 0.19 * mx, C = 0.19 * mx;  // Graph500
#pragma omp parallel
        {
            std::mt19937 rng;
#pragma omp for
            for (int64_t blk = 0; blk < m; blk += gap::block_size) {
                rng.seed(gap::kRandSeed + blk / gap::block_size);
                for (int64_t e = blk; e < std::min(blk + gap::block_size, m); e++) {
                    int32_t s = 0, d = 0;
                    for (int depth = 0; depth < scale; depth++) {
                        uint32_t r = rng();
                        s <<= 1;
                        d <<= 1;
                        if (r < A + B) {
                            if (r > A) d++;
                        } else {
                            s++;
                            if (r > A + B + C) d++;
                        }
                    }
                    el[e] = gap::GEdge(s, d);
                }
            }
        }
        // GAP permutes the ids so that hubs are not all at small ids.
        std::vector<int32_t> perm(n);
        std::iota(perm.begin(), perm.end(), 0);
        std::mt19937 rng(gap::kRandSeed);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (auto &x : el) x = gap::GEdge(perm[x.u], perm[x.v]);
    }
    EdgeList g;
    g.e.resize(m);
    for (int64_t i = 0; i < m; i++) g.e[i] = {(vid_t)el[i].u, (vid_t)el[i].v};
    clean_edges(g);
    return g;
}

// ------------------------------------------------------- text edge lists ----
// Reads "u v" per line (GAP .el, SNAP .txt). Lines starting with # or % are
// comments. Extra columns (weights) are ignored.
inline EdgeList read_text_edges(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) die("cannot open " + path);
    EdgeList g;
    std::vector<char> buf(1 << 24);
    std::string carry;
    size_t got;
    auto parse_line = [&](const char *s, const char *end) {
        while (s < end && (*s == ' ' || *s == '\t')) s++;
        if (s >= end || *s == '#' || *s == '%') return;
        uint64_t a = 0, b = 0;
        bool ok1 = false, ok2 = false;
        while (s < end && *s >= '0' && *s <= '9') { a = a * 10 + (*s - '0'); s++; ok1 = true; }
        while (s < end && (*s == ' ' || *s == '\t' || *s == ',')) s++;
        while (s < end && *s >= '0' && *s <= '9') { b = b * 10 + (*s - '0'); s++; ok2 = true; }
        if (ok1 && ok2) g.e.push_back({(vid_t)a, (vid_t)b});
    };
    while ((got = std::fread(buf.data(), 1, buf.size(), f)) > 0) {
        size_t start = 0;
        for (size_t i = 0; i < got; i++) {
            if (buf[i] == '\n') {
                if (!carry.empty()) {
                    carry.append(buf.data() + start, i - start);
                    parse_line(carry.data(), carry.data() + carry.size());
                    carry.clear();
                } else {
                    parse_line(buf.data() + start, buf.data() + i);
                }
                start = i + 1;
            }
        }
        carry.append(buf.data() + start, got - start);
    }
    if (!carry.empty()) parse_line(carry.data(), carry.data() + carry.size());
    std::fclose(f);
    clean_edges(g);
    return g;
}

// ---------------------------------------------------- binary edge file ------
// Format: "TCG1" | uint64 n | uint64 m | m x (uint32 u, uint32 v), u < v.
// The MPI peer-exchange mode reads slices of this file in parallel.
inline void save_bin(const EdgeList &g, const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) die("cannot write " + path);
    uint64_t n = g.n, m = g.m();
    std::fwrite("TCG1", 1, 4, f);
    std::fwrite(&n, 8, 1, f);
    std::fwrite(&m, 8, 1, f);
    std::vector<vid_t> tmp(2 * g.m());
    for (size_t i = 0; i < g.m(); i++) { tmp[2 * i] = g.e[i].first; tmp[2 * i + 1] = g.e[i].second; }
    std::fwrite(tmp.data(), 4, tmp.size(), f);
    std::fclose(f);
}
inline void bin_header(const std::string &path, uint64_t &n, uint64_t &m) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) die("cannot open " + path);
    char mg[4];
    if (std::fread(mg, 1, 4, f) != 4 || std::memcmp(mg, "TCG1", 4) != 0) die("bad file " + path);
    if (std::fread(&n, 8, 1, f) != 1 || std::fread(&m, 8, 1, f) != 1) die("bad header " + path);
    std::fclose(f);
}
// Read edges [first, first+count) of the file (count = -1 : all).
inline EdgeList load_bin(const std::string &path, uint64_t first = 0, int64_t count = -1) {
    uint64_t n, m;
    bin_header(path, n, m);
    if (count < 0) count = (int64_t)(m - first);
    EdgeList g;
    g.n = (vid_t)n;
    std::vector<vid_t> tmp(2 * count);
    FILE *f = std::fopen(path.c_str(), "rb");
    std::fseek(f, 20 + (long)(first * 8), SEEK_SET);
    if (std::fread(tmp.data(), 4, tmp.size(), f) != tmp.size()) die("short read " + path);
    std::fclose(f);
    g.e.resize(count);
    for (int64_t i = 0; i < count; i++) g.e[i] = {tmp[2 * i], tmp[2 * i + 1]};
    return g;
}

// Loads a graph from: "kron:S:D", "urand:S:D", a .bin file or a text file.
inline EdgeList load_graph(const std::string &spec) {
    if (spec.rfind("kron:", 0) == 0 || spec.rfind("urand:", 0) == 0) {
        bool uni = spec[0] == 'u';
        size_t a = spec.find(':'), b = spec.find(':', a + 1);
        int s = std::atoi(spec.substr(a + 1, b - a - 1).c_str());
        int d = std::atoi(spec.substr(b + 1).c_str());
        return gen_gap(s, d, uni);
    }
    if (spec.size() > 4 && spec.substr(spec.size() - 4) == ".bin") return load_bin(spec);
    return read_text_edges(spec);
}

// ------------------------------------------------------------------ CSR -----
struct CSR {
    vid_t n = 0;
    std::vector<eid_t> off;   // off[v] .. off[v+1] = row v
    std::vector<vid_t> adj;   // concatenated rows (sorted inside each row)
    eid_t deg(vid_t v) const { return off[v + 1] - off[v]; }
    const vid_t *row(vid_t v) const { return adj.data() + off[v]; }
    size_t bytes() const { return off.size() * sizeof(eid_t) + adj.size() * sizeof(vid_t); }
};

// Builds CSR from (src,dst) pairs given by a callback; rows are sorted.
template <class F>
inline CSR build_csr(vid_t n, size_t nent, F for_each_entry) {
    CSR c;
    c.n = n;
    c.off.assign((size_t)n + 1, 0);
    for_each_entry([&](vid_t s, vid_t) { c.off[s + 1]++; });
    for (vid_t v = 0; v < n; v++) c.off[v + 1] += c.off[v];
    c.adj.resize(nent);
    std::vector<eid_t> pos(c.off.begin(), c.off.end() - 1);
    for_each_entry([&](vid_t s, vid_t d) { c.adj[pos[s]++] = d; });
#pragma omp parallel for schedule(dynamic, 1024)
    for (int64_t v = 0; v < (int64_t)n; v++) std::sort(c.adj.begin() + c.off[v], c.adj.begin() + c.off[v + 1]);
    return c;
}

// Layout A: symmetric CSR on original ids (what the released DPU code uses).
inline CSR build_symmetric(const EdgeList &g) {
    return build_csr(g.n, 2 * g.m(), [&](auto emit) {
        for (auto &p : g.e) { emit(p.first, p.second); emit(p.second, p.first); }
    });
}

// Degree order: rank[v] = position of v when sorted by (degree, id).
// Low-degree vertices get small labels, hubs get the largest labels.
inline std::vector<vid_t> degree_rank(const EdgeList &g) {
    std::vector<vid_t> deg(g.n, 0);
    for (auto &p : g.e) { deg[p.first]++; deg[p.second]++; }
    std::vector<vid_t> ord(g.n);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](vid_t a, vid_t b) {
        return deg[a] != deg[b] ? deg[a] < deg[b] : a < b;
    });
    std::vector<vid_t> rank(g.n);
    for (vid_t i = 0; i < g.n; i++) rank[ord[i]] = i;
    return rank;
}

// Layout B: oriented CSR on degree labels; row x holds N+(x) = { y > x }.
// Each triangle x<y<z then appears exactly once: z in N+(x) and N+(y).
inline CSR build_oriented(const EdgeList &g, const std::vector<vid_t> &rank) {
    return build_csr(g.n, g.m(), [&](auto emit) {
        for (auto &p : g.e) {
            vid_t a = rank[p.first], b = rank[p.second];
            if (a < b) emit(a, b); else emit(b, a);
        }
    });
}

// Column-major copy of the same oriented matrix (CSC = in-neighbours N-(z)).
// Only used by the row-major vs column-major experiment.
inline CSR transpose(const CSR &c) {
    return build_csr(c.n, c.adj.size(), [&](auto emit) {
        for (vid_t v = 0; v < c.n; v++)
            for (eid_t i = c.off[v]; i < c.off[v + 1]; i++) emit(c.adj[i], v);
    });
}
