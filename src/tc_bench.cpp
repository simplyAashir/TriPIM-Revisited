// =============================================================================
// tc_bench.cpp  -  single-process driver (OpenMP + SIMD). Every experiment
// that does not need MPI is a "--mode" of this program. Each measurement is
// printed as one "RESULT,key=value,..." line; scripts/collect.py turns these
// lines into CSV files.
//
//   --mode convert   --graph SPEC --out file.bin      make a binary edge file
//   --mode info      --graph SPEC                     n, m, degrees, triangles
//   --mode verify                                     correctness suite (E1)
//   --mode overflow  [--n 3000]                       32-bit counter test (W4c)
//   --mode kernels   --graph SPEC [--threads 1]       layout x kernel (E5, RM)
//   --mode threads   --graph SPEC                     OpenMP scaling + splits
//   --mode hubcore   --graph SPEC [--H 2048]          row- vs column-major (RM)
//   --mode grid      --graph SPEC [--ranks 4]         paper scheme vs C1, plan
//
// SPEC = kron:SCALE:DEG | urand:SCALE:DEG | file.bin | file.el | snap.txt
// =============================================================================
#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include <omp.h>

#include "common.h"
#include "graph.h"
#include "grid.h"
#include "kernels.h"
#include "tc_core.h"

#ifdef TC_COUNT_OPS
static const char *BUILD = "ops";
#else
static const char *BUILD = "fast";
#endif

static std::string g_name;   // short graph name for the CSV

// median of `reps` timed runs of f(); f returns the triangle count
template <class F>
static double timed(int reps, F f, count_t &result, uint64_t *ops = nullptr) {
    std::vector<double> ts;
    for (int r = 0; r < reps; r++) {
#ifdef TC_COUNT_OPS
        uint64_t total_ops = 0;
#pragma omp parallel reduction(+ : total_ops)
        { tl_ops = 0; }
#endif
        Timer t;
        result = f();
        ts.push_back(t.sec());
#ifdef TC_COUNT_OPS
#pragma omp parallel reduction(+ : total_ops)
        { total_ops += tl_ops; }
        if (ops) *ops = total_ops;
#else
        if (ops) *ops = 0;
#endif
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

static std::string short_name(const std::string &spec) {
    std::string s = spec;
    size_t p = s.find_last_of('/');
    if (p != std::string::npos) s = s.substr(p + 1);
    for (auto &ch : s) if (ch == ':') ch = '_';
    size_t d = s.find_last_of('.');
    if (d != std::string::npos && d > 0) s = s.substr(0, d);
    return s;
}

// ----------------------------------------------------------- verify (E1) ----
static EdgeList from_pairs(std::vector<std::pair<vid_t, vid_t>> e) {
    EdgeList g; g.e = std::move(e); clean_edges(g); return g;
}
static EdgeList random_graph(int n, double p, std::mt19937 &rng) {
    std::uniform_real_distribution<double> U(0, 1);
    std::vector<std::pair<vid_t, vid_t>> e;
    for (int a = 0; a < n; a++)
        for (int b = a + 1; b < n; b++)
            if (U(rng) < p) e.push_back({(vid_t)a, (vid_t)b});
    if (e.empty()) e.push_back({0, 1});
    return from_pairs(e);
}
// skewed random graph (few hubs), closer to Kronecker graphs
static EdgeList skewed_graph(int n, int m, std::mt19937 &rng) {
    std::vector<std::pair<vid_t, vid_t>> e;
    std::uniform_real_distribution<double> U(0, 1);
    for (int i = 0; i < m; i++) {
        vid_t a = (vid_t)(n * U(rng) * U(rng)), b = (vid_t)(n * U(rng) * U(rng));
        e.push_back({a, b});
    }
    return from_pairs(e);
}

static int check(const std::string &what, const std::string &graph, count_t got, count_t want, int &fails) {
    bool ok = got == want;
    if (!ok) { fails++; std::printf("FAIL %-40s graph=%s got=%llu want=%llu\n", what.c_str(), graph.c_str(), (unsigned long long)got, (unsigned long long)want); }
    return ok;
}

static void mode_verify(const Args &A) {
    std::vector<std::pair<std::string, EdgeList>> G;
    // hand-checkable graphs with known answers
    G.push_back({"one_triangle", from_pairs({{0, 1}, {0, 2}, {1, 2}})});            // 1
    {   std::vector<std::pair<vid_t, vid_t>> e;                                     // K8 -> 56
        for (int a = 0; a < 8; a++) for (int b = a + 1; b < 8; b++) e.push_back({(vid_t)a, (vid_t)b});
        G.push_back({"K8", from_pairs(e)}); }
    {   std::vector<std::pair<vid_t, vid_t>> e;                                     // wheel, 7 rim -> 7
        for (int i = 1; i <= 7; i++) { e.push_back({0, (vid_t)i}); e.push_back({(vid_t)i, (vid_t)(i % 7 + 1)}); }
        G.push_back({"wheel7", from_pairs(e)}); }
    {   std::vector<std::pair<vid_t, vid_t>> e;                                     // K4,4 bipartite -> 0
        for (int a = 0; a < 4; a++) for (int b = 4; b < 8; b++) e.push_back({(vid_t)a, (vid_t)b});
        G.push_back({"K44_bipartite", from_pairs(e)}); }
    {   std::vector<std::pair<vid_t, vid_t>> e;                                     // star -> 0
        for (int i = 1; i < 20; i++) e.push_back({0, (vid_t)i});
        G.push_back({"star20", from_pairs(e)}); }
    std::mt19937 rng(12345);
    int nrand = (int)A.num("random", 60);
    for (int i = 0; i < nrand; i++) {
        if (i % 2 == 0) G.push_back({"rand" + std::to_string(i), random_graph(20 + (i * 7) % 120, 0.05 + 0.3 * ((i * 13) % 10) / 10.0, rng)});
        else G.push_back({"skew" + std::to_string(i), skewed_graph(30 + (i * 11) % 200, 300 + (i * 37) % 1500, rng)});
    }
    int fails = 0, checks = 0;
    int maxgrid = (int)A.num("maxgrid", 6);
    double miss_sum = 0; int miss_n = 0;
    for (auto &kv : G) {
        const std::string &nm = kv.first;
        const EdgeList &g = kv.second;
        count_t ref = brute_force(g);
        CSR s = build_symmetric(g);
        auto rk = degree_rank(g);
        CSR o = build_oriented(g, rk);
        auto cost = vertex_cost(o);
        for (int T : {1, 3}) {
            omp_set_num_threads(T);
            checks++; check("paper_replicated_scan T" + std::to_string(T), nm, paper_replicated(s, 0, 0, s.n), ref, fails);
            checks++; check("paper_replicated_bs T" + std::to_string(T), nm, paper_replicated(s, 1, 0, s.n), ref, fails);
            for (int k = 0; k < K_COUNT; k++) {
                checks++;
                check(std::string("symmetric ") + kernel_name[k], nm, dispatch_kernel(k, [&]<int K>() { return count_symmetric<K>(s, SPLIT_DYNAMIC, 0, s.n); }), ref, fails);
                for (int sp = 0; sp < 3; sp++) {
                    checks++;
                    check(std::string("oriented ") + kernel_name[k] + " " + split_name[sp], nm,
                          dispatch_kernel(k, [&]<int K>() { return count_oriented<K>(o, sp, &cost, 0, o.n); }), ref, fails);
                }
            }
            checks++; check("marker", nm, count_marker(o, SPLIT_COST, &cost), ref, fails);
            for (vid_t H : {(vid_t)1, (vid_t)5, (vid_t)17, (vid_t)64, o.n}) {
                HubCore hc = build_hubcore(o, H, true);
                checks++; check("hybrid H=" + std::to_string(H), nm, count_hybrid<K_ADAPTIVE_SIMD>(o, hc, SPLIT_DYNAMIC, nullptr), ref, fails);
                count_t rest = count_oriented<K_MERGE>(o, SPLIT_DYNAMIC, nullptr, 0, hc.base);
                checks++; check("hubcore rowmajor-scalar H=" + std::to_string(H), nm, rest + hubcore_count(o, hc, 1), ref, fails);
                checks++; check("hubcore colmajor H=" + std::to_string(H), nm, rest + hubcore_count(o, hc, 2), ref, fails);
            }
        }
        omp_set_num_threads(2);
        auto edges = csr_edges(o);
        for (int pn = 1; pn <= maxgrid; pn++)
            for (int pm = 1; pm <= maxgrid; pm++) {
                Blocks B = build_blocks(o.n, pn, pm, edges, [](int, int) { return true; }, [](int, int) { return true; });
                auto tasks = make_tasks(pn, pm);
                for (int k : {K_MERGE, K_GALLOP, K_ADAPTIVE_SIMD}) {
                    count_t got = dispatch_kernel(k, [&]<int K>() { return run_tasks<K>(B, tasks); });
                    checks++; check("grid C1 " + std::to_string(pn) + "x" + std::to_string(pm) + " " + kernel_name[k], nm, got, ref, fails);
                }
                // MPI path without MPI: pack/unpack every rank's share, sum.
                auto w = task_costs(B, tasks);
                for (int R : {2, 3, 4})
                for (std::string how : {"block", "rr", "lpt", "glpt", "cube"}) {
                    auto own = assign_tasks(w, R, how, pn, pm);
                    auto nd = needs(tasks, own, R, pn, pm);
                    count_t sum = 0;
                    for (int r = 0; r < R; r++) {
                        std::vector<Task> mine;
                        for (size_t t = 0; t < tasks.size(); t++) if (own[t] == r) mine.push_back(tasks[t]);
                        auto buf = pack_rank(B, mine, nd[r]);
                        Blocks RB; RB.pn = pn; RB.pm = pm; RB.n = o.n;
                        std::vector<Task> got;
                        unpack_rank(buf, RB, got);
                        order_tasks(got, r % 2 ? "col" : "row");
                        sum += run_tasks<K_ADAPTIVE_SIMD>(RB, got);
                    }
                    checks++; check("pack/unpack " + how + " " + std::to_string(R) + " ranks " + std::to_string(pn) + "x" + std::to_string(pm), nm, sum, ref, fails);
                }
                PaperResult pr = paper_scheme<K_MERGE>(B);
                if (pn == 1 && pm == 1) { checks++; check("paper scheme 1x1 (must be exact)", nm, pr.local + pr.cross, ref, fails); }
                if (ref > 0 && (pn > 1 || pm > 1)) { miss_sum += 1.0 - (double)(pr.local + pr.cross) / ref; miss_n++; }
            }
    }
    std::printf("verify: %d graphs, %d checks, %d failures\n", (int)G.size(), checks, fails);
    std::printf("paper scheme (Alg 3-4): average missed share over all grids > 1x1 = %.1f%%\n", 100 * miss_sum / std::max(1, miss_n));
    Row().add("exp", "verify").add("graphs", (int)G.size()).add("checks", checks).add("fails", fails)
         .add("paper_avg_missed", miss_sum / std::max(1, miss_n)).add("maxgrid", maxgrid).print();
    if (fails) std::exit(2);
}

// ------------------------------------------- counterexample (W1, demo) ----
// One triangle {0,1,2} on a 2 x 3 grid: shows where its edges are stored,
// what the paper's scheme returns and what C1 returns.
static void mode_counter(const Args &A) {
    int pn = (int)A.num("pn", 2), pm = (int)A.num("pm", 3);
    EdgeList g = from_pairs({{0, 1}, {0, 2}, {1, 2}});
    auto rk = degree_rank(g);
    CSR o = build_oriented(g, rk);
    auto edges = csr_edges(o);
    std::printf("Graph: one triangle {0,1,2}. Grid %d x %d. Edge x->y goes to P[x mod %d][y mod %d]\n", pn, pm, pn, pm);
    for (auto &e : edges) std::printf("  edge %u->%u  stored in P[%u][%u]  (column %u)\n", e.first, e.second, e.first % pn, e.second % pm, e.second % pm);
    Blocks B = build_blocks(o.n, pn, pm, edges, [](int, int) { return true; }, [](int, int) { return true; });
    PaperResult pr = paper_scheme<K_MERGE>(B);
    count_t c1 = run_tasks<K_MERGE>(B, make_tasks(pn, pm));
    std::printf("Paper scheme (Alg. 3 local + Alg. 4 cross): local=%llu cross=%llu total=%llu   <-- wrong\n",
                (unsigned long long)pr.local, (unsigned long long)pr.cross, (unsigned long long)(pr.local + pr.cross));
    std::printf("Our rule C1 (%d tasks): total=%llu   <-- correct; owner task = (0 mod %d, 1 mod %d, 2 mod %d) = (%d,%d,%d)\n",
                pn * pn * pm, (unsigned long long)c1, pn, pn, pm, 0 % pn, 1 % pn, 2 % pm);
    Row().add("exp", "counter").add("paper", pr.local + pr.cross).add("c1", c1).print();
}

// --------------------------------------------------------- overflow (W4c) --
static void mode_overflow(const Args &A) {
    int n = (int)A.num("n", 3000);
    std::vector<std::pair<vid_t, vid_t>> e;
    for (int a = 0; a < n; a++) for (int b = a + 1; b < n; b++) e.push_back({(vid_t)a, (vid_t)b});
    EdgeList g = from_pairs(e);
    count_t exact = (count_t)n * (n - 1) * (n - 2) / 6;
    CSR s = build_symmetric(g);
    uint32_t c32 = paper_replicated(s, 1, 0, s.n);
    auto rk = degree_rank(g);
    CSR o = build_oriented(g, rk);
    count_t c64 = count_oriented<K_ADAPTIVE_SIMD>(o, SPLIT_DYNAMIC, nullptr, 0, o.n);
    std::printf("K_%d: exact C(n,3) = %llu, paper 32-bit counter = %u, ours 64-bit = %llu\n", n,
                (unsigned long long)exact, c32, (unsigned long long)c64);
    Row().add("exp", "overflow").add("n", n).add("exact", exact).add("paper32", (unsigned long long)c32).add("ours64", c64).print();
}

// ----------------------------------------------------------------- info -----
static void mode_info(const EdgeList &g) {
    std::vector<vid_t> deg(g.n, 0);
    for (auto &p : g.e) { deg[p.first]++; deg[p.second]++; }
    vid_t mx = g.n ? *std::max_element(deg.begin(), deg.end()) : 0;
    auto rk = degree_rank(g);
    CSR o = build_oriented(g, rk);
    eid_t maxout = 0;
    for (vid_t v = 0; v < o.n; v++) maxout = std::max(maxout, o.deg(v));
    count_t t = count_oriented<K_ADAPTIVE_SIMD>(o, SPLIT_DYNAMIC, nullptr, 0, o.n);
    CSR s = build_symmetric(g);
    std::printf("graph %s: n=%u m=%zu maxdeg=%u max_outdeg=%llu triangles=%llu sym_csr_MB=%.2f oriented_csr_MB=%.2f\n",
                g_name.c_str(), g.n, g.m(), mx, (unsigned long long)maxout, (unsigned long long)t, s.bytes() / 1e6, o.bytes() / 1e6);
    Row().add("exp", "info").add("graph", g_name).add("n", g.n).add("m", (unsigned long long)g.m()).add("maxdeg", mx)
         .add("max_outdeg", (unsigned long long)maxout).add("triangles", t).add("sym_mb", s.bytes() / 1e6).add("ori_mb", o.bytes() / 1e6).print();
}

// --------------------------------------------- kernels and layouts (E5) -----
static void mode_kernels(const Args &A, const EdgeList &g) {
    int T = (int)A.num("threads", 1), reps = (int)A.num("reps", 3);
    omp_set_num_threads(T);
    Timer tb;
    CSR s = build_symmetric(g);
    double t_sym = tb.sec();
    tb.reset();
    auto rk = degree_rank(g);
    CSR o = build_oriented(g, rk);
    double t_ori = tb.sec();
    auto cost = vertex_cost(o);
    count_t c = 0; uint64_t ops = 0;
    std::string skip = A.str("skip", "");
    auto out = [&](const char *layout, const std::string &kern, const char *split, double t, count_t cnt, double prep) {
        Row().add("exp", "kernels").add("build", BUILD).add("graph", g_name).add("threads", T).add("layout", layout)
             .add("kernel", kern).add("split", split).add("time", t).add("prep", prep).add("count", cnt).add("ops", (unsigned long long)ops).print();
        std::printf("  %-10s %-18s %-8s %9.4f s  count=%llu ops=%llu\n", layout, kern.c_str(), split, t, (unsigned long long)cnt, (unsigned long long)ops);
    };
    // Paper replica (Layout A, released DPU code). The "scan" kernel is
    // quadratic per edge; it is skipped on big graphs (--skip scan).
    if (skip.find("scan") == std::string::npos) {
        double t = timed(reps, [&] { return (count_t)paper_replicated(s, 0, 0, s.n); }, c, &ops);
        out("A_paper", "paper_base_scan", "equal", t, c, t_sym);
    }
    {
        double t = timed(reps, [&] { return (count_t)paper_replicated(s, 1, 0, s.n); }, c, &ops);
        out("A_paper", "paper_bs", "equal", t, c, t_sym);
    }
    // Layout A with our kernels; "--skip asym" keeps only K5 (saves time on big graphs)
    for (int k = 0; k < K_COUNT; k++) {
        if (skip.find("asym") != std::string::npos && k != K_COUNT - 1) continue;
        double t = timed(reps, [&] { return dispatch_kernel(k, [&]<int K>() { return count_symmetric<K>(s, SPLIT_DYNAMIC, 0, s.n); }); }, c, &ops);
        out("A_sym", kernel_name[k], "dynamic", t, c, t_sym);
    }
    for (int k = 0; k < K_COUNT; k++) {
        double t = timed(reps, [&] { return dispatch_kernel(k, [&]<int K>() { return count_oriented<K>(o, SPLIT_DYNAMIC, &cost, 0, o.n); }); }, c, &ops);
        out("B_oriented", kernel_name[k], "dynamic", t, c, t_ori);
    }
    {
        double t = timed(reps, [&] { return count_marker(o, SPLIT_DYNAMIC, &cost); }, c, &ops);
        out("B_oriented", "K6_dense_row", "dynamic", t, c, t_ori);
    }
}

// ---------------------------------------------------- OpenMP threads --------
static void mode_threads(const Args &A, const EdgeList &g) {
    int maxT = (int)A.num("maxthreads", omp_get_num_procs());
    int reps = (int)A.num("reps", 3);
    CSR s = build_symmetric(g);
    auto rk = degree_rank(g);
    CSR o = build_oriented(g, rk);
    auto cost = vertex_cost(o);
    int best = kernel_from_name(A.str("kernel", "K5"));
    count_t c = 0;
    // thread counts for the strong-scaling curve: dense enough to show where
    // the speedup bends (P-cores -> E-cores, cores -> hyper-threads)
    std::vector<int> Ts;
    std::string tlist = A.str("tlist", "");   // e.g. "1,2,4,8,20" (default: dense list)
    if (!tlist.empty()) {
        for (size_t i = 0; i < tlist.size();) {
            size_t j = tlist.find(',', i); if (j == std::string::npos) j = tlist.size();
            int T = std::atoi(tlist.substr(i, j - i).c_str()); if (T >= 1 && T <= maxT) Ts.push_back(T);
            i = j + 1;
        }
    } else {
        for (int T : {1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 48, 64})
            if (T <= maxT) Ts.push_back(T);
    }
    if (Ts.empty() || Ts.back() != maxT) Ts.push_back(maxT);
    for (int T : Ts) {
        omp_set_num_threads(T);
        double t0 = timed(reps, [&] { return (count_t)paper_replicated(s, 1, 0, s.n); }, c);
        Row().add("exp", "threads").add("graph", g_name).add("threads", T).add("config", "paper_bs_equal").add("time", t0).add("count", c).print();
        std::printf("  T=%d paper_bs_equal %.4f\n", T, t0);
        for (int sp = 0; sp < 3; sp++) {
            double t = timed(reps, [&] { return dispatch_kernel(best, [&]<int K>() { return count_oriented<K>(o, sp, &cost, 0, o.n); }); }, c);
            std::string cfg = std::string("ours_") + kernel_name[best] + "_" + split_name[sp];
            Row().add("exp", "threads").add("graph", g_name).add("threads", T).add("config", cfg).add("time", t).add("count", c).print();
            std::printf("  T=%d %s %.4f\n", T, cfg.c_str(), t);
        }
        double tm = timed(reps, [&] { return count_marker(o, SPLIT_COST, &cost); }, c);
        Row().add("exp", "threads").add("graph", g_name).add("threads", T).add("config", "ours_K6_dense_row_cost").add("time", tm).add("count", c).print();
    }
    // per-thread work balance of "equal" vs "cost" split (estimated work)
    for (int T : {2, 4}) {
        for (int sp : {SPLIT_EQUAL, SPLIT_COST}) {
            std::vector<double> load(T, 0);
            if (sp == SPLIT_EQUAL) {
                vid_t per = (o.n + T - 1) / T;
                for (vid_t v = 0; v < o.n; v++) load[std::min<int>(T - 1, v / per)] += cost[v];
            } else {   // cost chunks handed round robin (approximates dynamic)
                double sum = 0; for (double x : cost) sum += x;
                double target = sum / (T * 64), acc = 0; int ch = 0;
                for (vid_t v = 0; v < o.n; v++) { load[ch % T] += cost[v]; acc += cost[v]; if (acc >= target) { acc = 0; ch++; } }
            }
            double mx = *std::max_element(load.begin(), load.end()), avg = 0;
            for (double x : load) avg += x / T;
            Row().add("exp", "thread_balance").add("graph", g_name).add("threads", T).add("split", split_name[sp]).add("lambda", mx / avg).print();
        }
    }
}

// --------------------------------------------- hub core: row vs column ------
static void mode_hubcore(const Args &A, const EdgeList &g) {
    int T = (int)A.num("threads", 1), reps = (int)A.num("reps", 3);
    omp_set_num_threads(T);
    auto rk = degree_rank(g);
    CSR o = build_oriented(g, rk);
    count_t full = count_oriented<K_ADAPTIVE_SIMD>(o, SPLIT_DYNAMIC, nullptr, 0, o.n);
    double tfull = 0;
    { count_t c = 0; tfull = timed(reps, [&] { return count_oriented<K_ADAPTIVE_SIMD>(o, SPLIT_DYNAMIC, nullptr, 0, o.n); }, c); }
    Row().add("exp", "hybrid").add("graph", g_name).add("threads", T).add("H", 0).add("rest", "K5").add("time", tfull).add("count", full).add("core_share", 0.0).print();
    { count_t c = 0; double t6 = timed(reps, [&] { return count_marker(o, SPLIT_DYNAMIC, nullptr); }, c);
      Row().add("exp", "hybrid").add("graph", g_name).add("threads", T).add("H", 0).add("rest", "K6").add("time", t6).add("count", c).add("core_share", 0.0).print();
      std::printf("  no hub core: K5 %.4f s  K6 %.4f s\n", tfull, t6); }
    std::vector<long> Hs;
    for (long h : {512, 1024, 2048, 4096, 8192, 16384}) if (h < (long)o.n) Hs.push_back(h);
    for (long H : Hs) {
        Timer tb;
        HubCore hc = build_hubcore(o, (vid_t)H, H <= A.num("H", 8192));
        double tbuild = tb.sec();
        count_t c = 0;
        double t = timed(reps, [&] { return count_hybrid<K_ADAPTIVE_SIMD>(o, hc, SPLIT_DYNAMIC, nullptr); }, c);
        count_t c6 = 0;
        double t6 = timed(reps, [&] { return count_hybrid<-1>(o, hc, SPLIT_DYNAMIC, nullptr); }, c6);
        count_t core = hubcore_count(o, hc, 0);
        Row().add("exp", "hybrid").add("graph", g_name).add("threads", T).add("H", H).add("rest", "K5").add("time", t).add("build", tbuild)
             .add("count", c).add("core_share", (double)core / std::max<count_t>(1, full)).print();
        Row().add("exp", "hybrid").add("graph", g_name).add("threads", T).add("H", H).add("rest", "K6").add("time", t6).add("build", tbuild)
             .add("count", c6).add("core_share", (double)core / std::max<count_t>(1, full)).print();
        std::printf("  hybrid H=%ld  K5-rest %.4f s  K6-rest %.4f s (+build %.4f)  count=%llu/%llu core share=%.1f%%\n", H, t, t6, tbuild, (unsigned long long)c, (unsigned long long)c6, 100.0 * core / std::max<count_t>(1, full));
        if (H <= A.num("H", 8192)) {
            for (int layout : {0, 1, 2}) {
                count_t cc = 0;
                double tl = timed(reps, [&] { return hubcore_count(o, hc, layout); }, cc);
                const char *nm[3] = {"row_major_avx2", "row_major_scalar", "col_major_scalar"};
                Row().add("exp", "rowcol").add("graph", g_name).add("threads", T).add("H", H).add("layout", nm[layout]).add("time", tl).add("count", cc).print();
                std::printf("     core %-17s %.4f s count=%llu\n", nm[layout], tl, (unsigned long long)cc);
            }
        }
    }
}

// ------------------------------------------- grid: paper vs C1, plan --------
static void mode_grid(const Args &A, const EdgeList &g) {
    int T = (int)A.num("threads", omp_get_num_procs());
    omp_set_num_threads(T);
    int reps = (int)A.num("reps", 1);
    auto rk = degree_rank(g);
    CSR o = build_oriented(g, rk);
    count_t ref = count_oriented<K_ADAPTIVE_SIMD>(o, SPLIT_DYNAMIC, nullptr, 0, o.n);
    auto edges = csr_edges(o);
    size_t whole = o.bytes();
    int maxk = (int)A.num("maxgrid", 8);
    int R = (int)A.num("ranks", 4);
    for (int k = 1; k <= maxk; k++) {
        int pn = k, pm = k;
        Timer tb;
        Blocks B = build_blocks(o.n, pn, pm, edges, [](int, int) { return true; }, [](int, int) { return true; });
        double tbuild = tb.sec();
        PaperResult pr = paper_scheme<K_MERGE>(B);
        auto tasks = make_tasks(pn, pm);
        count_t c1 = 0;
        double tc1 = timed(reps, [&] { return run_tasks<K_ADAPTIVE_SIMD>(B, tasks); }, c1);
        Row().add("exp", "grid_correct").add("graph", g_name).add("pn", pn).add("pm", pm).add("ref", ref)
             .add("paper_local", pr.local).add("paper_cross", pr.cross).add("paper_total", pr.local + pr.cross)
             .add("paper_missed", 1.0 - (double)(pr.local + pr.cross) / std::max<count_t>(1, ref))
             .add("c1_count", c1).add("c1_time", tc1).add("build", tbuild).print();
        std::printf("  grid %dx%d: ref=%llu paper=%llu (missed %.1f%%) C1=%llu  %.3fs\n", pn, pm, (unsigned long long)ref,
                    (unsigned long long)(pr.local + pr.cross), 100.0 * (1.0 - (double)(pr.local + pr.cross) / std::max<count_t>(1, ref)),
                    (unsigned long long)c1, tc1);
        // memory and balance plan for R ranks
        Timer tw;
        auto w = task_costs(B, tasks);
        double tcost = tw.sec();
        for (std::string how : {"block", "rr", "lpt", "glpt", "cube"}) {
            auto own = assign_tasks(w, R, how, pn, pm);
            auto nd = needs(tasks, own, R, pn, pm);
            size_t mx = 0, sum = 0;
            for (int r = 0; r < R; r++) { size_t b = need_bytes(B, nd[r]); mx = std::max(mx, b); sum += b; }
            Row().add("exp", "grid_plan").add("graph", g_name).add("pn", pn).add("pm", pm).add("ranks", R).add("assign", how)
                 .add("lambda_est", imbalance(w, own, R)).add("max_rank_mb", mx / 1e6).add("sum_rank_mb", sum / 1e6)
                 .add("whole_mb", whole / 1e6).add("cost_time", tcost).add("tasks", (int)tasks.size()).print();
        }
        // row-major vs column-major task order (all tasks, one process)
        for (std::string ord : {"row", "col"}) {
            auto tt = tasks;
            order_tasks(tt, ord);
            count_t c = 0;
            double t = timed(std::max(reps, 3), [&] { return run_tasks<K_ADAPTIVE_SIMD>(B, tt); }, c);
            Row().add("exp", "task_order").add("graph", g_name).add("pn", pn).add("pm", pm).add("order", ord).add("time", t).add("count", c).print();
        }
    }
}

// ------------------------------- memory per worker vs number of ranks (E2) --
// Uses the real blocks of the graph; only the assignment is varied. This
// lets us look at DPU-like rank counts (up to 2,560) that we cannot run.
static void mode_memplan(const Args &A, const EdgeList &g) {
    auto rk = degree_rank(g);
    CSR o = build_oriented(g, rk);
    CSR s = build_symmetric(g);
    auto edges = csr_edges(o);
    int k = (int)A.num("grid", 8);
    Blocks B = build_blocks(o.n, k, k, edges, [](int, int) { return true; }, [](int, int) { return true; });
    auto tasks = make_tasks(k, k);
    auto w = task_costs(B, tasks);
    size_t maxpart = 0;   // paper scheme: one partition P[r][c] per DPU
    for (auto &kv : B.pv) maxpart = std::max(maxpart, kv.second.bytes());
    for (int R : {1, 2, 4, 8, 16, 27, 32, 64, 128, 256, 512}) {
        if (R > (int)tasks.size()) break;
        for (std::string how : {"lpt", "glpt", "cube"}) {
            auto own = assign_tasks(w, R, how, k, k);
            auto nd = needs(tasks, own, R, k, k);
            size_t mx = 0, sum = 0;
            for (int r = 0; r < R; r++) { size_t b = need_bytes(B, nd[r]); mx = std::max(mx, b); sum += b; }
            Row().add("exp", "memplan").add("graph", g_name).add("grid", k).add("ranks", R).add("assign", how)
                 .add("max_rank_mb", mx / 1e6).add("total_mb", sum / 1e6).add("lambda_est", imbalance(w, own, R))
                 .add("sym_csr_mb", s.bytes() / 1e6).add("ori_csr_mb", o.bytes() / 1e6).add("paper_part_mb", maxpart / 1e6).print();
            std::printf("  R=%4d %-5s max/rank %8.2f MB  total %8.2f MB  lambda %.3f   (whole sym %.1f, oriented %.1f MB)\n", R, how.c_str(),
                        mx / 1e6, sum / 1e6, imbalance(w, own, R), s.bytes() / 1e6, o.bytes() / 1e6);
        }
    }
}

int main(int argc, char **argv) {
    Args A(argc, argv);
    std::string mode = A.str("mode", "info");
    if (A.has("threads") && mode != "kernels" && mode != "hubcore") omp_set_num_threads((int)A.num("threads", 1));
    if (mode == "verify") { mode_verify(A); return 0; }
    if (mode == "overflow") { mode_overflow(A); return 0; }
    if (mode == "counter") { mode_counter(A); return 0; }
    std::string spec = A.str("graph", "kron:12:16");
    g_name = A.str("name", short_name(spec));
    Timer tl;
    EdgeList g = load_graph(spec);
    double tload = tl.sec();
    std::fprintf(stderr, "[load] %s: n=%u m=%zu in %.2fs\n", g_name.c_str(), g.n, g.m(), tload);
    if (mode == "convert") {
        std::string out = A.str("out", "");
        if (out.empty()) die("--out file.bin required");
        save_bin(g, out);
        std::printf("wrote %s (n=%u, m=%zu)\n", out.c_str(), g.n, g.m());
    } else if (mode == "info") mode_info(g);
    else if (mode == "kernels") mode_kernels(A, g);
    else if (mode == "threads") mode_threads(A, g);
    else if (mode == "hubcore") mode_hubcore(A, g);
    else if (mode == "grid") mode_grid(A, g);
    else if (mode == "memplan") mode_memplan(A, g);
    else die("unknown mode " + mode);
    return 0;
}
