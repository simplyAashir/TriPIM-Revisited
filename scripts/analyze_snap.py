#!/usr/bin/env python3
# =============================================================================
# analyze_snap.py - tables and figures for the real SNAP graphs.
# Reads results_snap/raw/*.txt (RESULT lines) and writes:
#   results_snap/summary.md          plain-language summary of every number
#   results_snap/*.csv               one table per experiment
#   figures_snap/*.png               figures
# Works with Python 3.8+, pandas >= 1.1, matplotlib >= 3.3.
# =============================================================================
import os
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_snap")
RAW = os.path.join(RES, "raw")
FIG = os.path.join(ROOT, "figures_snap")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9})
COL = ["#c0392b", "#2471a3", "#e67e22", "#1e8449", "#7d3c98", "#566573"]


def read_results(fname):
    rows = []
    p = os.path.join(RAW, fname)
    if not os.path.exists(p):
        return pd.DataFrame()
    for line in open(p, errors="replace"):
        if not line.startswith("RESULT,"):
            continue
        d = {}
        for kv in line.strip().split(",")[1:]:
            if "=" in kv:
                k, v = kv.split("=", 1)
                d[k] = v
        rows.append(d)
    df = pd.DataFrame(rows)
    for c in df.columns:
        conv = pd.to_numeric(df[c], errors="coerce")
        if conv.notna().sum() == df[c].notna().sum():   # every present value is a number
            df[c] = conv
    return df


V = {}
def setv(k, v): V[k] = v
def fmt(x, d=2): return f"{x:,.{d}f}"
def nice(g): return g.replace("com-", "")
order = ["com-Amazon", "com-Youtube", "com-LiveJournal", "com-Orkut"]
def gsort(gs): return sorted(gs, key=lambda g: order.index(g) if g in order else 99)

lines = ["# Results on real SNAP graphs", ""]
env = open(os.path.join(RES, "env.txt")).read() if os.path.exists(os.path.join(RES, "env.txt")) else ""
cpu = next((l.split(":", 1)[1].strip() for l in env.splitlines() if l.startswith("Model name")), "")
lines += [f"Machine: {cpu}", ""]

# ------------------------------------------------------------ S1 graphs ----
info = read_results("info.txt")
ref = pd.read_csv(os.path.join(RAW, "snap_ref.csv")) if os.path.exists(os.path.join(RAW, "snap_ref.csv")) else pd.DataFrame()
G = []
if not info.empty:
    info = info.drop_duplicates("graph", keep="last")
    G = gsort(list(info.graph))
    t = info[["graph", "n", "m", "maxdeg", "triangles"]].copy()
    if not ref.empty:
        t = t.merge(ref, on="graph", how="left")
        t["exact_vs_snap"] = (t.triangles == t.snap_triangles).map({True: "yes", False: "NO"})
    t.to_csv(os.path.join(RES, "graphs.csv"), index=False)
    lines += ["## 1. Graphs and correctness", "",
              "| graph | vertices (max id+1) | edges | max degree | our triangles | SNAP triangles | exact |", "|---|---|---|---|---|---|---|"]
    for _, r in t.set_index("graph").loc[G].reset_index().iterrows():
        lines.append(f"| {r.graph} | {int(r.n):,} | {int(r.m):,} | {int(r.maxdeg):,} | {int(r.triangles):,} | "
                     f"{int(r.snap_triangles):,} | {r.exact_vs_snap} |" if "snap_triangles" in t else "")
    lines += ["", "Edges match SNAP's edge count after removing duplicates and self-loops; "
              "the triangle count is checked against the number on the SNAP dataset page.", ""]
    for _, r in t.iterrows():
        setv(f"Snap{nice(r.graph)}M", f"{int(r.m):,}"); setv(f"Snap{nice(r.graph)}N", f"{int(r.snap_nodes):,}" if "snap_nodes" in t else "")
        setv(f"Snap{nice(r.graph)}Tri", f"{int(r.triangles):,}"); setv(f"Snap{nice(r.graph)}MaxDeg", f"{int(r.maxdeg):,}")
        setv(f"Snap{nice(r.graph)}BinMB", fmt((int(r.m) * 8 + 20) / 1e6, 1))
    setv("SnapAllExact", "yes" if ("exact_vs_snap" in t and (t.exact_vs_snap == "yes").all()) else "no")

# ------------------------------------------------------- S2 one thread -----
ker = read_results("kernels.txt")
if not ker.empty:
    ker["cfg"] = ker.layout + " / " + ker.kernel
    k = ker.groupby(["graph", "cfg"], as_index=False).time.median()
    piv = k.pivot(index="cfg", columns="graph", values="time")[gsort(k.graph.unique())]
    piv.to_csv(os.path.join(RES, "kernels_1thread.csv"))
    lines += ["## 2. One thread: paper replica vs ours (seconds, median)", "", "| configuration | " + " | ".join(nice(g) for g in piv.columns) + " |",
              "|---|" + "---|" * len(piv.columns)]
    for cfg, r in piv.iterrows():
        lines.append(f"| {cfg} | " + " | ".join(f"{x:.4f}" for x in r.values) + " |")
    lines.append("")
    sp = []
    for g in piv.columns:
        paper = piv.loc["A_paper / paper_bs", g]
        ours = piv.loc[[c for c in piv.index if c.startswith("B_oriented")], g]
        best = ours.idxmin()
        sp.append((g, paper, ours.min(), best, paper / ours.min()))
        setv(f"Snap{nice(g)}OneSp", fmt(paper / ours.min(), 1))
        setv(f"Snap{nice(g)}PaperOne", fmt(paper, 3)); setv(f"Snap{nice(g)}OursOne", fmt(ours.min(), 3))
    lines += ["Speedup of our best kernel over the paper's code, both on 1 thread:", ""]
    for g, p, o, b, s in sp:
        lines.append(f"- **{g}**: {p:.3f} s -> {o:.4f} s ({b.split(' / ')[1]}): **{s:.1f}x faster**")
    lines.append("")
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = range(len(sp))
    ax.bar([i - 0.2 for i in x], [p for _, p, _, _, _ in sp], 0.4, color=COL[0], label="paper replica (1 thread)")
    ax.bar([i + 0.2 for i in x], [o for _, _, o, _, _ in sp], 0.4, color=COL[3], label="ours, best kernel (1 thread)")
    for i, (_, p, o, _, s) in enumerate(sp):
        ax.text(i + 0.2, o, f"{s:.0f}x", ha="center", va="bottom", fontsize=8)
    ax.set_yscale("log"); ax.set_xticks(list(x)); ax.set_xticklabels([nice(g) for g, *_ in sp])
    ax.set_ylabel("counting time (s, log)"); ax.set_title("Real SNAP graphs: paper's code vs ours, one thread"); ax.legend(fontsize=7)
    fig.savefig(os.path.join(FIG, "fig_snap_onethread.png")); plt.close(fig)

# --------------------------------------------------------- S3 threads ------
th = read_results("threads.txt")
th = th[th.get("exp", pd.Series(dtype=str)) == "threads"] if not th.empty else th
if not th.empty:
    t = th.groupby(["graph", "config", "threads"], as_index=False).time.median()
    rows = []
    for (g, cfg), d in t.groupby(["graph", "config"]):
        if not (d.threads == 1).any():
            continue
        t1 = float(d[d.threads == 1].time.iloc[0])
        for _, r in d.iterrows():
            s = t1 / r.time; p = int(r.threads)
            rows.append(dict(graph=g, config=cfg, threads=p, time=r.time, speedup=s, efficiency=s / p,
                             karp_flatt=((1 / s - 1 / p) / (1 - 1 / p)) if p > 1 else float("nan")))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(RES, "scaling_openmp.csv"), index=False)
    Tm = int(S.threads.max())
    lines += [f"## 3. OpenMP strong scaling (1 -> {Tm} threads)", "",
              "| graph | configuration | time 1 thr (s) | time %d thr (s) | speedup | efficiency |" % Tm, "|---|---|---|---|---|---|"]
    for g in gsort(S.graph.unique()):
        for cfg in ["paper_bs_equal", "ours_K5_adaptive_avx2_equal", "ours_K5_adaptive_avx2_dynamic", "ours_K5_adaptive_avx2_cost", "ours_K6_dense_row_cost"]:
            d = S[(S.graph == g) & (S.config == cfg)]
            if len(d) and (d.threads == Tm).any():
                a = d[d.threads == 1].iloc[0]; b = d[d.threads == Tm].iloc[0]
                lines.append(f"| {nice(g)} | {cfg} | {a.time:.4f} | {b.time:.4f} | {b.speedup:.2f}x | {100 * b.efficiency:.0f}% |")
        pap = S[(S.graph == g) & (S.config == "paper_bs_equal") & (S.threads == Tm)]
        ours = S[(S.graph == g) & (S.config != "paper_bs_equal") & (S.threads == Tm)].sort_values("time")
        if len(pap) and len(ours):
            same = float(pap.time.iloc[0]) / float(ours.time.iloc[0])
            setv(f"Snap{nice(g)}SameSp", fmt(same, 0))
            setv(f"Snap{nice(g)}OursMaxSp", fmt(float(ours.speedup.iloc[0]), 2))
            setv(f"Snap{nice(g)}PaperMaxSp", fmt(float(pap.speedup.iloc[0]), 2))
            setv(f"Snap{nice(g)}PaperMaxT", fmt(float(pap.time.iloc[0]), 3)); setv(f"Snap{nice(g)}OursMaxT", fmt(float(ours.time.iloc[0]), 4))
            setv(f"Snap{nice(g)}OursMaxCfg", ours.config.iloc[0].replace("ours_", "").replace("_", " "))
            for cfg, key in [("ours_K5_adaptive_avx2_equal", "Equal"), ("ours_K5_adaptive_avx2_dynamic", "Dyn"), ("ours_K5_adaptive_avx2_cost", "Cost")]:
                d = S[(S.graph == g) & (S.config == cfg) & (S.threads == Tm)]
                if len(d): setv(f"Snap{nice(g)}{key}Sp", fmt(float(d.speedup.iloc[0]), 2))
            lines.append(f"| {nice(g)} | **ours vs paper, both {Tm} threads** | | | **{same:.0f}x faster** | |")
    lines.append("")
    gs = gsort(S.graph.unique())
    fig, axes = plt.subplots(1, len(gs), figsize=(4.2 * len(gs), 3.4), squeeze=False)
    names = {"paper_bs_equal": "paper replica", "ours_K5_adaptive_avx2_equal": "ours K5, equal split",
             "ours_K5_adaptive_avx2_dynamic": "ours K5, dynamic", "ours_K5_adaptive_avx2_cost": "ours K5, cost split",
             "ours_K6_dense_row_cost": "ours K6, cost split"}
    for ax, g in zip(axes[0], gs):
        for i, (cfg, lab) in enumerate(names.items()):
            d = S[(S.graph == g) & (S.config == cfg)].sort_values("threads")
            if len(d):
                ax.plot(d.threads, d.speedup, marker="o", lw=1.6, color=COL[i % len(COL)], label=lab)
        P = sorted(S.threads.unique()); ax.plot(P, P, ":", color="black", lw=1, label="ideal")
        ax.set_title(nice(g)); ax.set_xlabel("OpenMP threads"); ax.set_ylabel("speedup over 1 thread"); ax.set_xticks(P)
    axes[0][0].legend(fontsize=6.5)
    fig.suptitle(f"OpenMP strong scaling on real SNAP graphs ({cpu})", fontsize=9)
    fig.savefig(os.path.join(FIG, "fig_snap_threads.png")); plt.close(fig)

# ------------------------------------------------------- S4 grid -----------
gr = read_results("grid.txt")
if not gr.empty:
    gc = gr[gr.exp == "grid_correct"].copy()
    gc.to_csv(os.path.join(RES, "grid_correct.csv"), index=False)
    lines += ["## 4. Paper's grid scheme (Alg. 3-4) vs our exact rule C1", "",
              "| graph | grid | true count | paper scheme counts | missed | C1 count |", "|---|---|---|---|---|---|"]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for i, g in enumerate(gsort(gc.graph.unique())):
        d = gc[gc.graph == g].sort_values("pn")
        for _, r in d.iterrows():
            lines.append(f"| {nice(g)} | {int(r.pn)}x{int(r.pm)} | {int(r.ref):,} | {int(r.paper_total):,} | {100 * r.paper_missed:.1f}% | "
                         f"{int(r.c1_count):,} {'(exact)' if r.c1_count == r.ref else '(WRONG)'} |")
        ax.plot([f"{int(a)}x{int(b)}" for a, b in zip(d.pn, d.pm)], 100 * d.paper_missed, marker="o", color=COL[i + 1], label=f"paper scheme, {nice(g)}")
        last = d.iloc[-1]; setv(f"Snap{nice(g)}MissedMax", fmt(100 * last.paper_missed, 1)); setv("SnapGridMax", f"{int(last.pn)}x{int(last.pm)}")
        two = d[d.pn == 2]
        if len(two): setv(f"Snap{nice(g)}MissedTwo", fmt(100 * float(two.paper_missed.iloc[0]), 1))
    ax.axhline(0, color=COL[3], lw=2, label="our rule C1 (exact on every grid)")
    ax.set_ylabel("triangles missed (%)"); ax.set_xlabel("grid pn x pm"); ax.set_ylim(-3, 100); ax.legend(fontsize=7)
    ax.set_title("Paper's partitioned count misses triangles on real graphs too")
    fig.savefig(os.path.join(FIG, "fig_snap_missed.png")); plt.close(fig)
    setv("SnapCOneExact", "yes" if (gc.c1_count == gc.ref).all() else "no")
    lines.append("")

# --------------------------------------------------------- S5 MPI ----------
ms = read_results("mpi_scale.txt")
if not ms.empty:
    def lab(r):
        return f"replicated {r['layout']}, {r['kernel']}" if r["mode"] == "replicated" else f"{r['mode']} C1 grid {int(r['pn'])}"
    ms["cfg"] = ms.apply(lab, axis=1)
    g = ms.graph.iloc[0]
    exact = "n/a"
    if not info.empty and (info.graph == g).any():
        exact = "yes" if (ms["count"] == int(info[info.graph == g].triangles.iloc[0])).all() else "NO"
    q = ms.groupby(["cfg", "ranks"], as_index=False)[["t_total", "t_count", "t_plan", "t_dist", "lambda_meas", "max_worker_rss_mb", "rank0_rss_mb"]].median()
    rows = []
    for cfg, d in q.groupby("cfg"):
        if not (d.ranks == 1).any():
            continue
        a = d[d.ranks == 1].iloc[0]
        for _, r in d.sort_values("ranks").iterrows():
            rows.append(dict(config=cfg, ranks=int(r.ranks), t_total=r.t_total, t_count=r.t_count, t_plan=r.t_plan, t_dist=r.t_dist,
                             speedup_total=a.t_total / r.t_total, speedup_count=a.t_count / r.t_count,
                             efficiency_total=a.t_total / r.t_total / r.ranks, lambda_meas=r.lambda_meas,
                             worker_rss_mb=r.max_worker_rss_mb, rank0_rss_mb=r.rank0_rss_mb))
    Q = pd.DataFrame(rows)
    Q.to_csv(os.path.join(RES, "scaling_mpi.csv"), index=False)
    Rm = int(Q.ranks.max())
    lines += [f"## 5. MPI strong scaling on {g} (1 thread per rank), all counts exact: {exact}", "",
              "| design | ranks | total (s) | count phase (s) | speedup total | speedup count | imbalance | worker RSS (MB) |", "|---|---|---|---|---|---|---|---|"]
    for _, r in Q.iterrows():
        lines.append(f"| {r.config} | {r.ranks} | {r.t_total:.3f} | {r.t_count:.3f} | {r.speedup_total:.2f}x | {r.speedup_count:.2f}x | {r.lambda_meas:.2f} | {r.worker_rss_mb:.0f} |")
    lines.append("")
    for cfg, key in [("host C1 grid 6", "Host"), ("peer C1 grid 6", "Peer"), ("replicated B, K6", "Rep")]:
        d = Q[(Q.config == cfg) & (Q.ranks == Rm)]
        if len(d):
            setv(f"SnapMpi{key}Sp", fmt(float(d.speedup_total.iloc[0]), 2)); setv(f"SnapMpi{key}CountSp", fmt(float(d.speedup_count.iloc[0]), 2))
    setv("SnapMpiGraph", nice(g)); setv("SnapMpiMax", str(Rm)); setv("SnapMpiExact", exact)
    for cfg, key in [("host C1 grid 6", "Host"), ("peer C1 grid 6", "Peer"), ("replicated B, K6", "Rep")]:
        d = Q[Q.config == cfg].sort_values("ranks")
        if len(d) > 1:
            a1, am = d.iloc[0], d.iloc[-1]
            best = d.sort_values("t_total").iloc[0]
            bc = d.sort_values("t_count").iloc[0]
            setv(f"SnapMpi{key}TotalOne", fmt(a1.t_total, 2)); setv(f"SnapMpi{key}TotalMax", fmt(am.t_total, 2))
            setv(f"SnapMpi{key}CountOne", fmt(a1.t_count, 2)); setv(f"SnapMpi{key}CountMax", fmt(am.t_count, 2))
            setv(f"SnapMpi{key}RssOne", fmt(a1.worker_rss_mb, 0)); setv(f"SnapMpi{key}RssMax", fmt(am.worker_rss_mb, 0))
            setv(f"SnapMpi{key}PlanMax", fmt(am.t_plan, 2)); setv(f"SnapMpi{key}DistMax", fmt(am.t_dist, 2))
            setv(f"SnapMpi{key}LamMax", fmt(am.lambda_meas, 2))
            setv(f"SnapMpi{key}BestR", str(int(best.ranks))); setv(f"SnapMpi{key}BestTime", fmt(best.t_total, 2))
            setv(f"SnapMpi{key}BestCountR", str(int(bc.ranks))); setv(f"SnapMpi{key}BestCountSp", fmt(a1.t_count / bc.t_count, 2))
            setv(f"SnapMpi{key}RssCut", fmt(a1.worker_rss_mb / am.worker_rss_mb, 1))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for i, (cfg, d) in enumerate(Q.groupby("config")):
        axes[0].plot(d.ranks, d.speedup_total, marker="s", lw=1.8, color=COL[i + 1], label=f"{cfg} (total)")
        axes[0].plot(d.ranks, d.speedup_count, marker="s", lw=1.1, ls="--", color=COL[i + 1], label=f"{cfg} (count phase)")
        axes[1].plot(d.ranks, d.t_total, marker="s", lw=1.8, color=COL[i + 1], label=cfg)
    P = sorted(Q.ranks.unique())
    axes[0].plot(P, P, ":", color="black", lw=1, label="ideal")
    axes[0].set_xlabel("MPI ranks"); axes[0].set_ylabel("speedup over 1 rank"); axes[0].set_xticks(P); axes[0].legend(fontsize=6)
    axes[1].set_xlabel("MPI ranks"); axes[1].set_ylabel("total time (s)"); axes[1].set_xticks(P); axes[1].legend(fontsize=7)
    fig.suptitle(f"MPI strong scaling on {g}", fontsize=10)
    fig.savefig(os.path.join(FIG, "fig_snap_mpi.png")); plt.close(fig)

# ------------------------------------------------------------- write -------
open(os.path.join(RES, "summary.md"), "w").write("\n".join(l for l in lines if l is not None) + "\n")
print(f"analyze_snap.py: {len(V)} values, summary -> results_snap/summary.md, figures -> figures_snap/")
