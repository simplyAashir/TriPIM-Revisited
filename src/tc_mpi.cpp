// =============================================================================
// tc_mpi.cpp  -  the PIM execution model on MPI (+ OpenMP inside each rank,
//                + AVX2 inside the kernel).
//
// Mapping:  UPMEM host CPU  -> rank 0        DPU           -> one MPI rank
//           DPU MRAM        -> private memory of a rank (MPI processes share
//                              nothing)       tasklets     -> OpenMP threads
//           host<->DPU copy -> MPI_Bcast / MPI_Scatterv from rank 0
//
// Modes
//   --mode replicated : the released TriPIM code. Rank 0 broadcasts the WHOLE
//                       CSR graph to every rank (MPI_Bcast); each rank counts
//                       an equal range of vertices. --layout A --kernel paper_bs
//                       is the faithful replica (32-bit counts per rank).
//   --mode host       : ours (C1+C2+C3). Rank 0 builds the 2D grid, the
//                       p_n^2 * p_m tasks of the corrected rule, estimates
//                       their cost, assigns them (LPT), and sends every rank
//                       ONLY the blocks its tasks need (MPI_Scatterv).
//                       Results: MPI_Reduce on 64-bit integers.
//   --mode peer       : same tasks, but every rank reads a slice of the binary
//                       edge file and the blocks are built by an all-to-all
//                       exchange (MPI_Allreduce + MPI_Alltoall(v)). Shows what
//                       the "everything through the host" PIM rule costs.
//
// Output: one RESULT line from rank 0 with every phase time, bytes moved,
// peak memory per rank and the measured load imbalance.
// =============================================================================
#include <mpi.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>
#include <omp.h>

#include "common.h"
#include "graph.h"
#include "grid.h"
#include "kernels.h"
#include "tc_core.h"

static int R, me;

// MPI counts are int: send big arrays in chunks of at most 1 GiB.
template <class T>
static void bcast_vec(std::vector<T> &v, MPI_Datatype dt) {
    uint64_t n = v.size();
    MPI_Bcast(&n, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    v.resize(n);
    const uint64_t chunk = (1ull << 30) / sizeof(T);
    for (uint64_t i = 0; i < n; i += chunk) MPI_Bcast(v.data() + i, (int)std::min(chunk, n - i), dt, 0, MPI_COMM_WORLD);
}

struct Phases { double load = 0, prep = 0, plan = 0, dist = 0, count = 0, reduce = 0, total = 0; };

// Gathers one double per rank on rank 0.
static std::vector<double> gather_d(double x) {
    std::vector<double> all(R);
    MPI_Gather(&x, 1, MPI_DOUBLE, all.data(), 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    return all;
}
static double vmax(const std::vector<double> &v) { return *std::max_element(v.begin(), v.end()); }
static double vavg(const std::vector<double> &v) { return std::accumulate(v.begin(), v.end(), 0.0) / v.size(); }

static void report(const Args &A, const std::string &mode, const std::string &gname, count_t total, const Phases &ph,
                   double bytes_moved, double my_data_bytes, double my_count_time, const std::string &extra_k = "", const std::string &extra_v = "",
                   int pn = 0, int pm = 0, double lambda_est = 0) {
    auto rss = gather_d(peak_rss_mb());
    auto data = gather_d(my_data_bytes / 1e6);
    auto ct = gather_d(my_count_time);
    if (me != 0) return;
    double worker_rss = 0, worker_data = 0;
    for (int r = 1; r < R; r++) { worker_rss = std::max(worker_rss, rss[r]); worker_data = std::max(worker_data, data[r]); }
    if (R == 1) { worker_rss = rss[0]; worker_data = data[0]; }
    Row row;
    row.add("exp", "mpi").add("mode", mode).add("graph", gname).add("ranks", R).add("threads", omp_get_max_threads())
       .add("kernel", A.str("kernel", "K5")).add("layout", A.str("layout", "B")).add("assign", A.str("assign", "lpt"))
       .add("order", A.str("order", "row")).add("pn", pn).add("pm", pm).add("count", total)
       .add("t_load", ph.load).add("t_prep", ph.prep).add("t_plan", ph.plan).add("t_dist", ph.dist)
       .add("t_count", ph.count).add("t_reduce", ph.reduce).add("t_total", ph.total)
       .add("moved_mb", bytes_moved / 1e6).add("rank0_rss_mb", rss[0]).add("max_worker_rss_mb", worker_rss)
       .add("rank0_data_mb", data[0]).add("max_worker_data_mb", worker_data)
       .add("lambda_meas", vavg(ct) > 0 ? vmax(ct) / vavg(ct) : 1.0).add("lambda_est", lambda_est);
    if (!extra_k.empty()) row.add(extra_k, extra_v);
    row.print();
    std::printf("[%s] R=%d T=%d count=%llu total=%.3fs (load %.3f prep %.3f plan %.3f dist %.3f count %.3f) moved=%.1fMB worker_data=%.1fMB rank0_rss=%.0fMB worker_rss=%.0fMB\n",
                mode.c_str(), R, omp_get_max_threads(), (unsigned long long)total, ph.total, ph.load, ph.prep, ph.plan, ph.dist, ph.count,
                bytes_moved / 1e6, worker_data, rss[0], worker_rss);
}

// ------------------------------------------------------------ replicated ----
static void run_replicated(const Args &A, const std::string &spec, const std::string &gname) {
    Phases ph;
    Timer tt;
    std::string layout = A.str("layout", "B");
    std::string kname = A.str("kernel", "K5");
    bool paper = kname == "paper_bs" || kname == "paper_scan";
    CSR g;
    std::vector<double> cost;
    Timer t;
    EdgeList el;
    if (me == 0) el = load_graph(spec);
    ph.load = t.sec(); t.reset();
    if (me == 0) {
        if (layout == "A") g = build_symmetric(el);
        else { auto rk = degree_rank(el); g = build_oriented(el, rk); }
        el = EdgeList();
    }
    ph.prep = t.sec();
    MPI_Barrier(MPI_COMM_WORLD); t.reset();
    // host -> every DPU: the WHOLE graph (released code, tc.c lines 274-295)
    uint32_t n = g.n;
    MPI_Bcast(&n, 1, MPI_UINT32_T, 0, MPI_COMM_WORLD);
    g.n = n;
    bcast_vec(g.off, MPI_UINT64_T);
    bcast_vec(g.adj, MPI_UINT32_T);
    MPI_Barrier(MPI_COMM_WORLD);
    ph.dist = t.sec();
    double moved = (double)(R - 1) * g.bytes();
    // vertex range of this rank: equal (paper) or equal estimated cost (ours)
    t.reset();
    vid_t first = (vid_t)((uint64_t)n * me / R), last = (vid_t)((uint64_t)n * (me + 1) / R);
    if (A.str("rank_split", "equal") == "cost" && layout == "B") {
        cost = vertex_cost(g);
        // cut [0,n) into R ranges of equal estimated work (same on all ranks)
        double sum = std::accumulate(cost.begin(), cost.end(), 0.0), acc = 0;
        std::vector<vid_t> cut(R + 1, n);
        cut[0] = 0;
        int next = 1;
        for (vid_t v = 0; v < n && next < R; v++) {
            acc += cost[v];
            while (next < R && acc >= sum * next / R) cut[next++] = v + 1;
        }
        first = cut[me]; last = cut[me + 1];
    }
    ph.plan = t.sec();
    MPI_Barrier(MPI_COMM_WORLD); t.reset();
    count_t mine = 0;
    int split = split_from_name(A.str("split", paper ? "equal" : "dynamic"));
    if (paper) mine = paper_replicated(g, kname == "paper_scan" ? 0 : 1, first, last);   // 32-bit per rank
    else if (layout == "A") mine = dispatch_kernel(kernel_from_name(kname), [&]<int K>() { return count_symmetric<K>(g, split, first, last); });
    else if (kname == "K6") {   // dense-row marker kernel
        if (cost.empty() && split == SPLIT_COST) cost = vertex_cost(g);
        mine = count_marker(g, split, &cost, first, last);
    } else {
        if (cost.empty() && split == SPLIT_COST) cost = vertex_cost(g);
        mine = dispatch_kernel(kernel_from_name(kname), [&]<int K>() { return count_oriented<K>(g, split, &cost, first, last); });
    }
    double myct = t.sec();
    MPI_Barrier(MPI_COMM_WORLD);
    ph.count = t.sec(); t.reset();
    count_t total = 0;
    MPI_Reduce(&mine, &total, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    ph.reduce = t.sec();
    ph.total = tt.sec();
    report(A, "replicated", gname, total, ph, moved, (double)g.bytes(), myct, "rank_split", A.str("rank_split", "equal"));
}

// --------------------------------------------- helpers for grid modes -------
static void pick_grid(const Args &A, int &pn, int &pm) {
    int k = (int)A.num("grid", 2);
    pn = (int)A.num("pn", k);
    pm = (int)A.num("pm", k);
}

template <int K>
static count_t count_mine(const Blocks &B, std::vector<Task> &tasks, const std::string &order) {
    order_tasks(tasks, order);
    return run_tasks<K>(B, tasks);
}

// ------------------------------------------------------------ host-only -----
static void run_host(const Args &A, const std::string &spec, const std::string &gname) {
    Phases ph;
    Timer tt, t;
    int pn, pm;
    pick_grid(A, pn, pm);
    std::string how = A.str("assign", "lpt");
    double budget = A.real("budget", 0);   // MB per worker; 0 = use --grid
    bool host_works = A.num("host_works", 1) != 0;
    int workers = host_works ? R : R - 1;
    if (workers < 1) die("host mode with --host_works 0 needs at least 2 ranks");
    std::vector<std::vector<uint32_t>> bufs;
    double lambda_est = 0;
    Blocks full;
    std::vector<int> grid_pick(2, 0);
    if (me == 0) {
        EdgeList el = load_graph(spec);
        ph.load = t.sec(); t.reset();
        auto rk = degree_rank(el);
        CSR o = build_oriented(el, rk);
        el = EdgeList();
        auto edges = csr_edges(o);
        ph.prep = t.sec(); t.reset();
        // choose the grid: smallest k x k whose largest per-worker share fits
        int kmin = budget > 0 ? 1 : pn, kmax = budget > 0 ? (int)A.num("maxgrid", 16) : pn;
        std::vector<Task> tasks;
        std::vector<int> own;
        std::vector<Need> nd;
        for (int k = kmin; k <= kmax; k++) {
            if (budget > 0) { pn = pm = k; }
            full = build_blocks(o.n, pn, pm, edges, [](int, int) { return true; }, [](int, int) { return true; });
            tasks = make_tasks(pn, pm);
            auto w = task_costs(full, tasks);
            own = assign_tasks(w, workers, how, pn, pm);
            lambda_est = imbalance(w, own, workers);
            nd = needs(tasks, own, workers, pn, pm);
            size_t mx = 0;
            for (int r = 0; r < workers; r++) mx = std::max(mx, need_bytes(full, nd[r]));
            std::printf("[plan] grid %dx%d: largest worker share %.1f MB (budget %.1f MB), lambda_est %.3f\n", pn, pm, mx / 1e6, budget, lambda_est);
            if (budget <= 0 || mx / 1e6 <= budget) break;
        }
        grid_pick[0] = pn; grid_pick[1] = pm;
        // pack one buffer per rank (rank 0 gets one too if it works)
        bufs.resize(R);
        for (int r = 0; r < R; r++) {
            int wid = host_works ? r : r - 1;
            if (wid < 0) { bufs[r] = pack_rank(full, {}, Need{}); continue; }
            std::vector<Task> mine;
            for (size_t i = 0; i < tasks.size(); i++) if (own[i] == wid) mine.push_back(tasks[i]);
            bufs[r] = pack_rank(full, mine, nd[wid]);
        }
        ph.plan = t.sec();
    }
    MPI_Bcast(grid_pick.data(), 2, MPI_INT, 0, MPI_COMM_WORLD);
    pn = grid_pick[0]; pm = grid_pick[1];
    MPI_Barrier(MPI_COMM_WORLD); t.reset();
    // host -> DPUs: every rank gets only its own blocks (MPI_Scatterv)
    std::vector<int> counts(R), displs(R);
    std::vector<uint32_t> sendbuf;
    double moved = 0;
    if (me == 0) {
        size_t off = 0;
        for (int r = 0; r < R; r++) {
            if (bufs[r].size() > (size_t)INT_MAX) die("rank buffer too large for one Scatterv; use a bigger grid");
            counts[r] = (int)bufs[r].size(); displs[r] = (int)off; off += bufs[r].size();
            if (r > 0) moved += bufs[r].size() * 4.0;
        }
        if (off > (size_t)INT_MAX) die("total buffer too large for one Scatterv; use fewer/larger ranks");
        sendbuf.reserve(off);
        for (auto &b : bufs) sendbuf.insert(sendbuf.end(), b.begin(), b.end());
        bufs.clear(); bufs.shrink_to_fit();
    }
    int mycount = 0;
    MPI_Scatter(counts.data(), 1, MPI_INT, &mycount, 1, MPI_INT, 0, MPI_COMM_WORLD);
    std::vector<uint32_t> recv(mycount);
    MPI_Scatterv(sendbuf.data(), counts.data(), displs.data(), MPI_UINT32_T, recv.data(), mycount, MPI_UINT32_T, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    ph.dist = t.sec();
    if (me == 0) { sendbuf.clear(); sendbuf.shrink_to_fit(); }
    Blocks B; B.pn = pn; B.pm = pm;
    std::vector<Task> mytasks;
    unpack_rank(recv, B, mytasks);
    // count
    t.reset();
    std::string order = A.str("order", "row");
    count_t mine = dispatch_kernel(kernel_from_name(A.str("kernel", "K5")), [&]<int K>() { return count_mine<K>(B, mytasks, order); });
    double myct = t.sec();
    MPI_Barrier(MPI_COMM_WORLD);
    ph.count = t.sec(); t.reset();
    count_t total = 0;
    MPI_Reduce(&mine, &total, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    ph.reduce = t.sec();
    ph.total = tt.sec();
    double my_data = recv.size() * 4.0;
    report(A, "host", gname, total, ph, moved, my_data, myct, "budget_mb", std::to_string(budget), pn, pm, lambda_est);
}

// ---------------------------------------------------------- peer exchange ---
static void run_peer(const Args &A, const std::string &spec, const std::string &gname) {
    if (spec.size() < 4 || spec.substr(spec.size() - 4) != ".bin") die("peer mode needs a .bin graph (tc_bench --mode convert)");
    Phases ph;
    Timer tt, t;
    int pn, pm;
    pick_grid(A, pn, pm);
    std::string how = A.str("assign", "lpt");
    uint64_t n64, m;
    bin_header(spec, n64, m);
    vid_t n = (vid_t)n64;
    // 1) every rank reads its own slice of the edge file (parallel I/O)
    uint64_t f = m * me / R, l = m * (me + 1) / R;
    EdgeList mine_el = load_bin(spec, f, (int64_t)(l - f));
    ph.load = t.sec(); t.reset();
    // 2) global degrees -> identical degree order on every rank
    std::vector<uint32_t> deg(n, 0), gdeg(n, 0);
    for (auto &p : mine_el.e) { deg[p.first]++; deg[p.second]++; }
    MPI_Allreduce(deg.data(), gdeg.data(), (int)n, MPI_UINT32_T, MPI_SUM, MPI_COMM_WORLD);
    std::vector<vid_t> ord(n);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](vid_t a, vid_t b) { return gdeg[a] != gdeg[b] ? gdeg[a] < gdeg[b] : a < b; });
    std::vector<vid_t> rk(n);
    for (vid_t i = 0; i < n; i++) rk[ord[i]] = i;
    std::vector<std::pair<vid_t, vid_t>> loc;
    loc.reserve(mine_el.m());
    for (auto &p : mine_el.e) { vid_t a = rk[p.first], b = rk[p.second]; loc.push_back(a < b ? std::make_pair(a, b) : std::make_pair(b, a)); }
    mine_el = EdgeList();
    // column degrees d_c(x) for the cost model
    std::vector<uint32_t> dc((size_t)n * pm, 0), gdc((size_t)n * pm, 0);
    for (auto &e : loc) dc[(size_t)e.first * pm + e.second % pm]++;
    MPI_Allreduce(dc.data(), gdc.data(), (int)((size_t)n * pm), MPI_UINT32_T, MPI_SUM, MPI_COMM_WORLD);
    dc.clear(); dc.shrink_to_fit();
    ph.prep = t.sec(); t.reset();
    // 3) task costs from local driving edges, summed over ranks; LPT on all
    auto tasks = make_tasks(pn, pm);
    std::vector<double> w(tasks.size(), 0), gw(tasks.size(), 0);
    for (auto &e : loc)
        for (int c = 0; c < pm; c++) {
            size_t ti = ((size_t)(e.first % pn) * pn + (e.second % pn)) * pm + c;
            w[ti] += pair_cost(gdc[(size_t)e.first * pm + c] * 0.5, gdc[(size_t)e.second * pm + c]);
        }
    MPI_Allreduce(w.data(), gw.data(), (int)w.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    gdc.clear(); gdc.shrink_to_fit();
    auto own = assign_tasks(gw, R, how, pn, pm);
    double lambda_est = imbalance(gw, own, R);
    auto nd = needs(tasks, own, R, pn, pm);
    // which ranks need P block k / D block k
    std::vector<std::vector<int>> pdest(pn * pm), ddest(pn * pn);
    for (int r = 0; r < R; r++) { for (int k : nd[r].P) pdest[k].push_back(r); for (int k : nd[r].D) ddest[k].push_back(r); }
    ph.plan = t.sec();
    MPI_Barrier(MPI_COMM_WORLD); t.reset();
    // 4) route every local edge to the ranks that need it (Alltoallv)
    std::vector<std::vector<vid_t>> out(R);
    std::vector<char> mark(R);
    for (auto &e : loc) {
        std::fill(mark.begin(), mark.end(), 0);
        for (int r : pdest[(e.first % pn) * pm + e.second % pm]) mark[r] = 1;
        for (int r : ddest[(e.first % pn) * pn + e.second % pn]) mark[r] = 1;
        for (int r = 0; r < R; r++) if (mark[r]) { out[r].push_back(e.first); out[r].push_back(e.second); }
    }
    loc.clear(); loc.shrink_to_fit();
    std::vector<int> sc(R), rc(R), sd(R), rd(R);
    double moved = 0;
    for (int r = 0; r < R; r++) { sc[r] = (int)out[r].size(); if (r != me) moved += out[r].size() * 4.0; }
    MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, MPI_COMM_WORLD);
    size_t so = 0, ro = 0;
    for (int r = 0; r < R; r++) { sd[r] = (int)so; so += sc[r]; rd[r] = (int)ro; ro += rc[r]; }
    std::vector<vid_t> sbuf; sbuf.reserve(so);
    for (auto &v : out) { sbuf.insert(sbuf.end(), v.begin(), v.end()); v.clear(); v.shrink_to_fit(); }
    std::vector<vid_t> rbuf(ro);
    MPI_Alltoallv(sbuf.data(), sc.data(), sd.data(), MPI_UINT32_T, rbuf.data(), rc.data(), rd.data(), MPI_UINT32_T, MPI_COMM_WORLD);
    sbuf.clear(); sbuf.shrink_to_fit();
    double gmoved = 0;
    MPI_Reduce(&moved, &gmoved, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    // 5) build my blocks from what I received
    std::vector<std::pair<vid_t, vid_t>> recv(ro / 2);
    for (size_t i = 0; i < recv.size(); i++) recv[i] = {rbuf[2 * i], rbuf[2 * i + 1]};
    rbuf.clear(); rbuf.shrink_to_fit();
    std::sort(recv.begin(), recv.end());
    const Need &my = nd[me];
    Blocks B = build_blocks(n, pn, pm, recv, [&](int r, int c) { return my.P.count(r * pm + c) > 0; },
                            [&](int a, int b) { return my.D.count(a * pn + b) > 0; });
    recv.clear(); recv.shrink_to_fit();
    MPI_Barrier(MPI_COMM_WORLD);
    ph.dist = t.sec();
    std::vector<Task> mytasks;
    for (size_t i = 0; i < tasks.size(); i++) if (own[i] == me) mytasks.push_back(tasks[i]);
    t.reset();
    std::string order = A.str("order", "row");
    count_t mine = dispatch_kernel(kernel_from_name(A.str("kernel", "K5")), [&]<int K>() { return count_mine<K>(B, mytasks, order); });
    double myct = t.sec();
    MPI_Barrier(MPI_COMM_WORLD);
    ph.count = t.sec(); t.reset();
    count_t total = 0;
    MPI_Reduce(&mine, &total, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    ph.reduce = t.sec();
    ph.total = tt.sec();
    report(A, "peer", gname, total, ph, gmoved, (double)B.bytes(), myct, "", "", pn, pm, lambda_est);
}

int main(int argc, char **argv) {
    int prov;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &prov);
    MPI_Comm_size(MPI_COMM_WORLD, &R);
    MPI_Comm_rank(MPI_COMM_WORLD, &me);
    Args A(argc, argv);
    if (A.has("threads")) omp_set_num_threads((int)A.num("threads", 1));
    std::string spec = A.str("graph", "kron:12:16");
    std::string gname = A.str("name", spec);
    std::string mode = A.str("mode", "host");
    if (mode == "replicated") run_replicated(A, spec, gname);
    else if (mode == "host") run_host(A, spec, gname);
    else if (mode == "peer") run_peer(A, spec, gname);
    else if (me == 0) std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    MPI_Finalize();
    return 0;
}
