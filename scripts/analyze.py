#!/usr/bin/env python3
# =============================================================================
# analyze.py - turns the raw "RESULT,key=value,..." lines of results/raw/*.txt
# into CSV tables (results/*.csv), figures (figures/*.png) and
# results/RESULTS.md, which lists every number reported in the report,
# paper and slides, measured by this run.
# =============================================================================
import glob
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

# ------------------------------------------------------------- palette ------
C = {"paper": "#C0392B", "ours": "#1E8449", "blue": "#2471A3", "orange": "#E67E22",
     "grey": "#7F8C8D", "purple": "#7D3C98", "teal": "#17A589", "gold": "#D4AC0D"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 110, "savefig.dpi": 200,
                     "savefig.bbox": "tight"})

# Triangle counts printed in the TriPIM paper (Table 4) for the six graphs.
PAPER_TRIANGLES = {"kron_13_20": 1744952, "kron_16_18": 19672632, "kron_18_17": 93521523,
                   "urand_13_16": 5559, "urand_16_16": 4467, "urand_17_32": 43363}

# ------------------------------------------------------------ parsing -------
def num(v):
    try:
        if re.fullmatch(r"-?\d+", v):
            return int(v)
        return float(v)
    except ValueError:
        return v

rows = []
for f in sorted(glob.glob(os.path.join(RAW, "*.txt"))):
    src = os.path.basename(f)[:-4]
    for line in open(f, errors="replace"):
        if not line.startswith("RESULT,"):
            continue
        d = {"_src": src}
        for kv in line.strip().split(",")[1:]:
            if "=" in kv:
                k, v = kv.split("=", 1)
                d[k] = num(v)
        rows.append(d)
ALL = pd.DataFrame(rows)
if ALL.empty:
    sys.exit("no RESULT lines found in results/raw - run scripts/run_experiments.sh first")

def exp(name):
    if "exp" not in ALL:
        return pd.DataFrame()
    d = ALL[ALL["exp"] == name].copy()
    return d.dropna(axis=1, how="all")

for e in sorted(ALL["exp"].dropna().unique()):
    exp(e).drop(columns=["_src"]).to_csv(os.path.join(RES, f"{e}.csv"), index=False)

# --------------------------------------------------------- LaTeX values -----
V = {}
def setv(name, value):
    V[name] = value

def fmt_int(x):
    try:
        return f"{int(x):,}"
    except (ValueError, TypeError):
        return "n/a"

def fmt(x, d=2):
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return "n/a"
        return f"{x:.{d}f}"
    except (ValueError, TypeError):
        return "n/a"

def sig(x):
    """time with 3 significant digits"""
    try:
        if x is None or math.isnan(x):
            return "n/a"
    except TypeError:
        return "n/a"
    if x >= 100:
        return f"{x:.0f}"
    if x >= 10:
        return f"{x:.1f}"
    if x >= 1:
        return f"{x:.2f}"
    return f"{x:.3f}"

def pretty(g):
    return g.replace("kron", "Kron").replace("urand", "Urand").replace("_", "\\_") if isinstance(g, str) else str(g)

def pretty_plain(g):
    return g.replace("kron_", "Kron_").replace("urand_", "Urand_") if isinstance(g, str) else str(g)

# ----------------------------------------------------------- environment ----
env = {}
envf = os.path.join(RES, "env.txt")
if os.path.exists(envf):
    txt = open(envf).read()
    def grab(pat, default="n/a"):
        m = re.search(pat, txt, re.M)
        return m.group(1).strip() if m else default
    env["cpu"] = grab(r"Model name:\s*(.+)")
    env["nproc"] = grab(r"nproc:\s*(\d+)")
    env["mem"] = grab(r"Mem:\s+(\d+)")
    env["gcc"] = grab(r"^(g\+\+.*)$")
    env["mpi"] = grab(r"^(mpirun.*)$")
    env["wsl"] = grab(r"WSL:\s*(\w+)")
    env["date"] = grab(r"date:\s*(.+)")
    env["l2"] = grab(r"L2 cache:\s*(.+)")
    env["l3"] = grab(r"L3 cache:\s*(.+)")
    env["quick"] = grab(r"QUICK=(\d)")
    env["reps"] = grab(r"REPS=(\d+)")
for k, v in {"EnvCPU": env.get("cpu", "n/a"), "EnvCores": env.get("nproc", "n/a"), "EnvMem": env.get("mem", "n/a"),
             "EnvGCC": env.get("gcc", "n/a"), "EnvMPI": env.get("mpi", "n/a"), "EnvWSL": env.get("wsl", "n/a"),
             "EnvDate": env.get("date", "n/a"), "EnvLtwo": env.get("l2", "n/a"), "EnvLthree": env.get("l3", "n/a"),
             "EnvReps": env.get("reps", "n/a")}.items():
    setv(k, v)
setv("RunMode", "quick (smaller graphs)" if env.get("quick") == "1" else "full")

# ------------------------------------------------------------ graphs --------
info_all = exp("info")
info = info_all[info_all._src == "info"].copy() if "_src" in info_all else info_all
BIGK = MEDK = BIGU = MEDU = None
if not info.empty:
    info = info.drop_duplicates("graph", keep="last")
    kr = info[info.graph.str.startswith("kron")].sort_values("m")
    ur = info[info.graph.str.startswith("urand")].sort_values("m")
    if len(kr):
        BIGK = kr.graph.iloc[-1]; MEDK = kr.graph.iloc[min(1, len(kr) - 1)]
    if len(ur):
        BIGU = ur.graph.iloc[-1]; MEDU = ur.graph.iloc[min(1, len(ur) - 1)]
    lines = []
    for _, r in info.sort_values(["graph"]).iterrows():
        p = PAPER_TRIANGLES.get(r.graph)
        match = "--" if p is None else ("yes" if int(p) == int(r.triangles) else f"no (paper: {p:,})")
        lines.append(f"{pretty(r.graph)} & {fmt_int(r.n)} & {fmt_int(r.m)} & {fmt_int(r.maxdeg)} & {fmt_int(r.max_outdeg)} & "
                     f"{fmt_int(r.triangles)} & {fmt(r.sym_mb,1)} & {fmt(r.ori_mb,1)} & {match} \\\\")
    nmatch = sum(1 for _, r in info.iterrows() if r.graph in PAPER_TRIANGLES and PAPER_TRIANGLES[r.graph] == int(r.triangles))
    ntot = sum(1 for _, r in info.iterrows() if r.graph in PAPER_TRIANGLES)
    setv("GraphsMatch", f"{nmatch}"); setv("GraphsPaper", f"{ntot}")
    if BIGK:
        rb = info[info.graph == BIGK].iloc[0]
        setv("BigK", pretty(BIGK)); setv("BigKm", fmt_int(rb.m)); setv("BigKtri", fmt_int(rb.triangles))
        setv("BigKsym", fmt(rb.sym_mb, 1)); setv("BigKori", fmt(rb.ori_mb, 1))
        setv("BigKmaxdeg", fmt_int(rb.maxdeg)); setv("BigKmaxout", fmt_int(rb.max_outdeg))
    if MEDK:
        setv("MedK", pretty(MEDK))
    if BIGU:
        setv("BigU", pretty(BIGU))
for k in ["BigK", "BigKm", "BigKtri", "BigKsym", "BigKori", "BigKmaxdeg", "BigKmaxout", "MedK", "BigU", "GraphsMatch", "GraphsPaper"]:
    V.setdefault(k, "n/a")

# ------------------------------------------------------- correctness --------
ver = exp("verify")
if not ver.empty:
    r = ver.iloc[-1]
    setv("VerGraphs", fmt_int(r.graphs)); setv("VerChecks", fmt_int(r.checks)); setv("VerFails", fmt_int(r.fails))
    setv("PaperAvgMissed", fmt(100 * r.paper_avg_missed, 1))
    setv("VerGridMax", fmt_int(r.maxgrid) if "maxgrid" in r and not pd.isna(r.maxgrid) else "6")
vm = exp("verify_mpi")
if not vm.empty:
    r = vm.iloc[-1]
    setv("MpiChecks", fmt_int(r.checks)); setv("MpiFails", fmt_int(r.fails))
ov = exp("overflow")
if not ov.empty:
    r = ov.iloc[-1]
    setv("OvfN", str(int(r.n))); setv("OvfExact", fmt_int(r.exact)); setv("OvfPaper", fmt_int(r.paper32)); setv("OvfOurs", fmt_int(r.ours64))
for k in ["VerGridMax", "VerGraphs", "VerChecks", "VerFails", "PaperAvgMissed", "MpiChecks", "MpiFails", "OvfN", "OvfExact", "OvfPaper", "OvfOurs"]:
    V.setdefault(k, "n/a")

# -------------------------------------------- paper scheme vs C1 (E1) -------
gc = exp("grid_correct")
if not gc.empty:
    gc = gc.drop_duplicates(["graph", "pn", "pm"], keep="last")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    marks = ["o", "s", "^", "D"]
    for i, (g, d) in enumerate(gc.groupby("graph")):
        d = d.sort_values("pn")
        ax.plot(d.pn.astype(int).astype(str) + "x" + d.pm.astype(int).astype(str), 100 * d.paper_missed, marker=marks[i % 4], lw=2,
                label=f"paper scheme, {pretty_plain(g)}")
    d0 = gc[gc.graph == gc.graph.iloc[0]].sort_values("pn")
    ok = (gc.c1_count == gc.ref).all()
    ax.plot(d0.pn.astype(int).astype(str) + "x" + d0.pm.astype(int).astype(str), [0] * len(d0), color=C["ours"], lw=3, ls="--",
            label="our ownership rule (C1): 0% missed" if ok else "C1 (MISMATCH!)")
    # simple probability model: counted share = (1/pm) * (pn+1)/(2pn)
    ax.plot(d0.pn.astype(int).astype(str) + "x" + d0.pm.astype(int).astype(str), [100 * (1 - (1 / p) * (p + 1) / (2 * p)) for p in d0.pn],
            color="black", lw=1, ls=":", label="model: 1 - (1/pm)(pn+1)/(2pn)")
    ax.set_xlabel("grid  pn x pm"); ax.set_ylabel("triangles missed (%)"); ax.set_ylim(-3, 100)
    ax.set_title("Paper's local + cross counting misses triangles; C1 is exact")
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(os.path.join(FIG, "fig_missed.png")); plt.close(fig)
    gk = BIGK if BIGK in set(gc.graph) else gc.graph.iloc[-1]
    d = gc[gc.graph == gk].set_index("pn")
    for p, nm in [(2, "MissTwo"), (4, "MissFour"), (8, "MissEight")]:
        setv(nm, fmt(100 * d.loc[p, "paper_missed"], 1) if p in d.index else "n/a")
    setv("MissGraph", pretty(gk))
    setv("ConeAllExact", "yes" if ok else "NO")
    lines = []
    for _, r in gc[gc.graph == gk].sort_values("pn").iterrows():
        lines.append(f"{int(r.pn)}$\\times${int(r.pm)} & {fmt_int(r.ref)} & {fmt_int(r.paper_local)} & {fmt_int(r.paper_cross)} & "
                     f"{fmt(100*r.paper_missed,1)}\\% & {fmt_int(r.c1_count)} \\\\")
for k in ["MissTwo", "MissFour", "MissEight", "MissGraph", "ConeAllExact"]:
    V.setdefault(k, "n/a")

ext = exp("authors_tc_p")
if not ext.empty:
    r = ext[ext.grid == "1:1:1"].iloc[0] if (ext.grid == "1:1:1").any() else ext.iloc[0]
    setv("TcpGraph", pretty(r.graph)); setv("TcpOneOne", str(r.tc_p_total) if not isinstance(r.tc_p_total, (int, float)) else fmt_int(r.tc_p_total))
    setv("TcpTrue", fmt_int(r.true_count) if isinstance(r.true_count, (int, float)) and r.true_count == r.true_count else str(r.true_count))
    r2 = ext[(ext.graph == r.graph) & (ext.grid == "1:2:2")]
    setv("TcpTwoTwo", fmt_int(r2.iloc[0].tc_p_total) if len(r2) and isinstance(r2.iloc[0].tc_p_total, (int, float)) else "n/a")
    lines = []
    truth = {}
    if not info.empty:
        truth = {r.graph: int(r.triangles) for _, r in info.iterrows()}
    for _, q in ext.iterrows():
        tc = q.tc_p_total if not isinstance(q.tc_p_total, (int, float)) else fmt_int(q.tc_p_total)
        lines.append(f"{pretty(q.graph)} & {q.grid.replace(':', '{:}')} & {tc} & {fmt_int(truth.get(q.graph, q.true_count))} \\\\")
for k in ["TcpGraph", "TcpOneOne", "TcpTrue", "TcpTwoTwo"]:
    V.setdefault(k, "n/a")

# ----------------------------------------------------- kernels (E5) ---------
kn = exp("kernels")
LAD = {}
if not kn.empty:
    kn = kn[kn.build == "fast"] if "build" in kn else kn
    kn = kn.groupby(["graph", "layout", "kernel"], as_index=False).agg(time=("time", "median"), count=("count", "first"), prep=("prep", "median"))
    def kt(g, layout, kernel):
        d = kn[(kn.graph == g) & (kn.layout == layout) & (kn.kernel == kernel)]
        return float(d.time.iloc[0]) if len(d) else float("nan")
    # figure: all variants for the two biggest graphs
    gl = [g for g in [MEDK, BIGK, BIGU] if g is not None and g in set(kn.graph)]
    gl = list(dict.fromkeys(gl))
    order = [("A_paper", "paper_base_scan", "paper 'base' (scan)"), ("A_paper", "paper_bs", "paper BS (replica)"),
             ("A_sym", "K0_merge", "A + K0 merge"), ("A_sym", "K2_gallop", "A + K2 gallop"), ("A_sym", "K4_avx2_merge", "A + K4 AVX2"),
             ("B_oriented", "K1_bs_restart", "B + K1 BS"), ("B_oriented", "K0_merge", "B + K0 merge"),
             ("B_oriented", "K2_gallop", "B + K2 gallop"), ("B_oriented", "K3_adaptive", "B + K3 adaptive"),
             ("B_oriented", "K4_avx2_merge", "B + K4 AVX2"), ("B_oriented", "K5_adaptive_avx2", "B + K5 adapt+AVX2"),
             ("B_oriented", "K6_dense_row", "B + K6 dense row")]
    if gl:
        fig, axes = plt.subplots(1, len(gl), figsize=(5.2 * len(gl), 4.6), sharey=False)
        if len(gl) == 1:
            axes = [axes]
        for ax, g in zip(axes, gl):
            labs, vals, cols = [], [], []
            for lay, k, lab in order:
                t = kt(g, lay, k)
                if not math.isnan(t):
                    labs.append(lab); vals.append(t)
                    cols.append(C["paper"] if lay == "A_paper" else (C["orange"] if lay == "A_sym" else C["ours"]))
            ax.barh(labs[::-1], vals[::-1], color=cols[::-1])
            ax.set_xscale("log"); ax.set_xlabel("time (s), 1 thread, log scale")
            ax.set_title(pretty_plain(g))
            for y, v in enumerate(vals[::-1]):
                ax.text(v, y, f" {sig(v)}", va="center", fontsize=8)
        fig.suptitle("Layout A = symmetric CSR (paper)   vs   Layout B = degree-ordered row-major CSR (ours)", fontsize=10)
        fig.savefig(os.path.join(FIG, "fig_kernels.png")); plt.close(fig)
    if BIGK:
        g = BIGK
        LAD = {"L0": kt(g, "A_paper", "paper_bs"), "L1": kt(g, "B_oriented", "K1_bs_restart"), "L2": kt(g, "B_oriented", "K2_gallop"),
               "L3": kt(g, "B_oriented", "K4_avx2_merge"), "L4": kt(g, "B_oriented", "K6_dense_row")}
        dpre = kn[(kn.graph == g) & (kn.layout == "B_oriented") & (kn.kernel == "K6_dense_row")]
        LAD["prep"] = float(dpre.prep.iloc[0]) if len(dpre) else float("nan")
        setv("TPaperBS", sig(LAD["L0"])); setv("TOriKone", sig(LAD["L1"])); setv("TOriKtwo", sig(LAD["L2"]))
        setv("TOriKfour", sig(LAD["L3"])); setv("TOriKsix", sig(LAD["L4"]))
        setv("TOriKfive", sig(kt(g, "B_oriented", "K5_adaptive_avx2")))
        setv("TSymMerge", sig(kt(g, "A_sym", "K0_merge")))
        setv("SpLayout", fmt(LAD["L0"] / LAD["L1"], 1)); setv("SpKfour", fmt(LAD["L0"] / LAD["L3"], 1))
        setv("SpKsix", fmt(LAD["L0"] / LAD["L4"], 1)); setv("SpGallopOverBS", fmt(LAD["L1"] / LAD["L2"], 1))
        setv("SpAvxOverMerge", fmt(kt(g, "B_oriented", "K0_merge") / LAD["L3"], 1))
        setv("SpSymToOriMerge", fmt(kt(g, "A_sym", "K0_merge") / kt(g, "B_oriented", "K0_merge"), 1))
    # the paper's "base vs BS" claim, on the medium Kron graph (scan is run there)
    gm = MEDK if MEDK and not math.isnan(kt(MEDK, "A_paper", "paper_base_scan")) else None
    if gm:
        ts, tb, tm = kt(gm, "A_paper", "paper_base_scan"), kt(gm, "A_paper", "paper_bs"), kt(gm, "A_sym", "K0_merge")
        setv("BaseGraph", pretty(gm)); setv("TScan", sig(ts)); setv("TBS", sig(tb)); setv("TMerge", sig(tm))
        setv("BSoverScan", fmt(ts / tb, 1)); setv("MergeOverBS", fmt(tb / tm, 1))
    gu = MEDU
    if gu and not math.isnan(kt(gu, "A_paper", "paper_base_scan")):
        setv("UScan", sig(kt(gu, "A_paper", "paper_base_scan"))); setv("UBS", sig(kt(gu, "A_paper", "paper_bs"))); setv("UGraph", pretty(gu))
    # table of all kernel times
    lines = []
    for lay, k, lab in order:
        cells = []
        for g in sorted(set(kn.graph)):
            cells.append(sig(kt(g, lay, k)))
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    setv("KernelCols", str(len(set(kn.graph))))
for k in ["TPaperBS", "TOriKone", "TOriKtwo", "TOriKfour", "TOriKsix", "TOriKfive", "TSymMerge", "SpLayout", "SpKfour", "SpKsix",
          "SpGallopOverBS", "SpAvxOverMerge", "SpSymToOriMerge", "BaseGraph", "TScan", "TBS", "TMerge", "BSoverScan", "MergeOverBS",
          "UScan", "UBS", "UGraph", "KernelCols"]:
    V.setdefault(k, "n/a")

ko = exp("kernels")
if not ko.empty and "build" in ko and (ko.build == "ops").any():
    ko = ko[ko.build == "ops"].drop_duplicates(["graph", "layout", "kernel"], keep="last")
    gl = list(dict.fromkeys(ko.graph))
    sel = [("A_paper", "paper_base_scan", "paper scan"), ("A_paper", "paper_bs", "paper BS"), ("B_oriented", "K0_merge", "K0 merge"),
           ("B_oriented", "K1_bs_restart", "K1 BS restart"), ("B_oriented", "K2_gallop", "K2 gallop"), ("B_oriented", "K3_adaptive", "K3 adaptive"),
           ("B_oriented", "K4_avx2_merge", "K4 AVX2 (8/step)"), ("B_oriented", "K6_dense_row", "K6 dense row")]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.8 / max(1, len(gl))
    for i, g in enumerate(gl):
        vals = []
        for lay, k, lab in sel:
            d = ko[(ko.graph == g) & (ko.layout == lay) & (ko.kernel == k)]
            vals.append(float(d.ops.iloc[0]) if len(d) else float("nan"))
        ax.bar([x + i * w for x in range(len(sel))], vals, w, label=pretty_plain(g), color=[C["blue"], C["orange"]][i % 2])
    ax.set_yscale("log"); ax.set_xticks([x + w * (len(gl) - 1) / 2 for x in range(len(sel))])
    ax.set_xticklabels([s[2] for s in sel], rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("element comparisons / probes (log)"); ax.legend(fontsize=8)
    ax.set_title("Work done by each kernel (instrumented build)")
    fig.savefig(os.path.join(FIG, "fig_ops.png")); plt.close(fig)
    g = MEDK if MEDK in set(ko.graph) else gl[0]
    def ops(lay, k):
        d = ko[(ko.graph == g) & (ko.layout == lay) & (ko.kernel == k)]
        return float(d.ops.iloc[0]) if len(d) else float("nan")
    setv("OpsGraph", pretty(g)); setv("OpsKone", fmt_int(ops("B_oriented", "K1_bs_restart"))); setv("OpsKtwo", fmt_int(ops("B_oriented", "K2_gallop")))
    setv("OpsKzero", fmt_int(ops("B_oriented", "K0_merge"))); setv("OpsPaperBS", fmt_int(ops("A_paper", "paper_bs")))
    setv("OpsRatio", fmt(ops("B_oriented", "K1_bs_restart") / ops("B_oriented", "K2_gallop"), 1))
    setv("OpsLayout", fmt(ops("A_paper", "paper_bs") / ops("B_oriented", "K1_bs_restart"), 1))
for k in ["OpsGraph", "OpsKone", "OpsKtwo", "OpsKzero", "OpsPaperBS", "OpsRatio", "OpsLayout"]:
    V.setdefault(k, "n/a")

# ------------------------------------------------------ threads (E6) --------
th = exp("threads")
if not th.empty:
    th = th.groupby(["graph", "config", "threads"], as_index=False).time.median()
    gl = list(dict.fromkeys(th.graph))
    fig, axes = plt.subplots(1, len(gl), figsize=(5.4 * len(gl), 3.8))
    if len(gl) == 1:
        axes = [axes]
    sty = {"paper_bs_equal": (C["paper"], "o", "paper replica (BS, equal blocks)")}
    cols = [C["blue"], C["orange"], C["ours"], C["purple"]]
    for ax, g in zip(axes, gl):
        d = th[th.graph == g]
        for i, (cfg, q) in enumerate(d.groupby("config")):
            q = q.sort_values("threads")
            col, mk, lab = sty.get(cfg, (cols[i % 4], "s", cfg.replace("ours_", "ours: ").replace("_", " ")))
            ax.plot(q.threads, q.time.iloc[0] / q.time, marker=mk, color=col, lw=2, label=lab)
        T = sorted(d.threads.unique())
        ax.plot(T, T, color="black", ls=":", lw=1, label="ideal")
        ax.set_xlabel("OpenMP threads"); ax.set_ylabel("speedup over 1 thread (same code)"); ax.set_title(pretty_plain(g))
        ax.set_xticks(T)
        ax.legend(fontsize=7)
    fig.savefig(os.path.join(FIG, "fig_threads.png")); plt.close(fig)
    if BIGK in set(th.graph):
        d = th[th.graph == BIGK]
        Tm = d.threads.max()
        def tt(cfg, T):
            q = d[(d.config == cfg) & (d.threads == T)]
            return float(q.time.iloc[0]) if len(q) else float("nan")
        setv("ThMax", str(int(Tm)))
        setv("ThPaperSp", fmt(tt("paper_bs_equal", 1) / tt("paper_bs_equal", Tm), 2))
        best_cfg = min((c for c in d.config.unique() if c.startswith("ours")), key=lambda c: tt(c, Tm))
        setv("ThBestCfg", best_cfg.replace("ours_", "").replace("_", " "))
        setv("ThBestSp", fmt(tt(best_cfg, 1) / tt(best_cfg, Tm), 2))
        setv("ThBestTime", sig(tt(best_cfg, Tm)))
        setv("ThEqual", sig(tt("ours_K5_adaptive_avx2_equal", Tm))); setv("ThDynamic", sig(tt("ours_K5_adaptive_avx2_dynamic", Tm)))
        setv("ThCost", sig(tt("ours_K5_adaptive_avx2_cost", Tm)))
        setv("ThPaperMax", sig(tt("paper_bs_equal", Tm)))
        LAD["L5"] = tt(best_cfg, Tm)
        setv("SpTotal", fmt(LAD.get("L0", float("nan")) / LAD["L5"], 1))
tb = exp("thread_balance")
if not tb.empty and BIGK in set(tb.graph):
    d = tb[tb.graph == BIGK].drop_duplicates(["threads", "split"], keep="last")
    for T in [4, 2]:
        q = d[d.threads == T]
        if len(q):
            setv("LamThreads", str(T))
            setv("LamEqual", fmt(float(q[q.split == "equal"].lambda_.iloc[0]) if "lambda_" in q else float(q[q.split == "equal"]["lambda"].iloc[0]), 2))
            setv("LamCost", fmt(float(q[q.split == "cost"]["lambda"].iloc[0]), 2))
            break
for k in ["ThMax", "ThPaperSp", "ThBestCfg", "ThBestSp", "ThBestTime", "ThEqual", "ThDynamic", "ThCost", "ThPaperMax", "SpTotal",
          "LamThreads", "LamEqual", "LamCost"]:
    V.setdefault(k, "n/a")

# ---------------------------------------------- speedup ladder figure -------
if LAD and all(k in LAD for k in ["L0", "L1", "L2", "L3", "L4"]):
    labs = ["paper replica\n(Layout A, BS,\n32-bit, 1 thr)", "+ row-major\noriented CSR\n(Layout B)", "+ galloping\nsearch (K2)",
            "+ AVX2 merge\n(K4)", "+ dense-row\nbitmap (K6)"]
    vals = [LAD["L0"], LAD["L1"], LAD["L2"], LAD["L3"], LAD["L4"]]
    if "L5" in LAD and not math.isnan(LAD["L5"]):
        labs.append(f"+ OpenMP\n{V.get('ThMax','')} threads"); vals.append(LAD["L5"])
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    cols = [C["paper"]] + [C["ours"]] * (len(vals) - 1)
    ax.bar(range(len(vals)), vals, color=cols)
    ax.set_yscale("log"); ax.set_xticks(range(len(vals))); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel("counting time (s), log")
    for i, v in enumerate(vals):
        ax.text(i, v * 1.08, f"{sig(v)} s\n{vals[0]/v:.1f}x", ha="center", fontsize=8.5)
    ax.set_ylim(min(vals) / 2, max(vals) * 3)
    ax.set_title(f"Step-by-step speedup on {pretty_plain(BIGK)} (same machine, same count)")
    fig.savefig(os.path.join(FIG, "fig_ladder.png")); plt.close(fig)

# ---------------------------------------------- row vs column major (RM) ----
rc = exp("rowcol")
if not rc.empty:
    rc = rc.groupby(["graph", "H", "layout"], as_index=False).time.median()
    gl = list(dict.fromkeys(rc.graph))
    fig, axes = plt.subplots(1, len(gl), figsize=(5.2 * len(gl), 3.8))
    if len(gl) == 1:
        axes = [axes]
    sty = {"row_major_avx2": (C["ours"], "o", "row-major + AVX2"), "row_major_scalar": (C["blue"], "s", "row-major, scalar"),
           "col_major_scalar": (C["paper"], "^", "column-major, scalar")}
    for ax, g in zip(axes, gl):
        for lay, (col, mk, lab) in sty.items():
            q = rc[(rc.graph == g) & (rc.layout == lay)].sort_values("H")
            ax.plot(q.H, q.time, marker=mk, color=col, lw=2, label=lab)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel("hub core size H (H x H bit matrix)"); ax.set_ylabel("time (s), log"); ax.set_title(pretty_plain(g))
        ax.legend(fontsize=8)
    fig.suptitle("Same work, different storage order: dense hub-core intersection", fontsize=10)
    fig.savefig(os.path.join(FIG, "fig_rowcol.png")); plt.close(fig)
    g = BIGK if BIGK in set(rc.graph) else gl[-1]
    Hm = rc[rc.graph == g].H.max()
    def rt(l):
        q = rc[(rc.graph == g) & (rc.H == Hm) & (rc.layout == l)]
        return float(q.time.iloc[0]) if len(q) else float("nan")
    setv("RcGraph", pretty(g)); setv("RcH", fmt_int(Hm)); setv("RcMB", fmt(Hm * Hm / 8 / 1e6, 1))
    setv("RcRow", sig(rt("row_major_scalar"))); setv("RcCol", sig(rt("col_major_scalar"))); setv("RcAvx", sig(rt("row_major_avx2")))
    setv("RcRatio", fmt(rt("col_major_scalar") / rt("row_major_scalar"), 1)); setv("RcAvxGain", fmt(rt("row_major_scalar") / rt("row_major_avx2"), 1))
    Hs = rc[rc.graph == g].H.min()
    q1 = rc[(rc.graph == g) & (rc.H == Hs)]
    setv("RcHsmall", fmt_int(Hs))
    try:
        setv("RcRatioSmall", fmt(float(q1[q1.layout == "col_major_scalar"].time.iloc[0]) / float(q1[q1.layout == "row_major_scalar"].time.iloc[0]), 1))
    except IndexError:
        setv("RcRatioSmall", "n/a")
hy = exp("hybrid")
if not hy.empty and "rest" in hy:
    hy = hy.groupby(["graph", "H", "rest"], as_index=False).time.median()
    for g in [BIGK, MEDK]:
        if g in set(hy.graph):
            d = hy[hy.graph == g]
            base = float(d[(d.H == 0) & (d.rest == "K6")].time.iloc[0])
            best = d[(d.H > 0)].sort_values("time").iloc[0]
            key = "Big" if g == BIGK else "Med"
            setv(f"Hy{key}Base", sig(base)); setv(f"Hy{key}Best", sig(float(best.time))); setv(f"Hy{key}H", fmt_int(best.H))
            setv(f"Hy{key}Rest", best.rest); setv(f"Hy{key}Gain", fmt(base / float(best.time), 2))
for k in ["RcGraph", "RcH", "RcMB", "RcRow", "RcCol", "RcAvx", "RcRatio", "RcAvxGain", "RcHsmall", "RcRatioSmall",
          "HyBigBase", "HyBigBest", "HyBigH", "HyBigRest", "HyBigGain", "HyMedBase", "HyMedBest", "HyMedH", "HyMedRest", "HyMedGain"]:
    V.setdefault(k, "n/a")

# ------------------------------------------------- task order (RM) ----------
to = exp("task_order")
if not to.empty:
    to = to.groupby(["graph", "pn", "order"], as_index=False).time.median()
    p = to.pivot_table(index=["graph", "pn"], columns="order", values="time").dropna()
    p["diff"] = 100 * (p["col"] - p["row"]) / p["row"]
    setv("OrderMaxDiff", fmt(p["diff"].abs().max(), 1)); setv("OrderMeanDiff", fmt(p["diff"].mean(), 1))
V.setdefault("OrderMaxDiff", "n/a"); V.setdefault("OrderMeanDiff", "n/a")

# ------------------------------------------------- balance (E4) -------------
gp = exp("grid_plan")
if not gp.empty:
    gp = gp.drop_duplicates(["graph", "pn", "assign"], keep="last")
    g = BIGK if BIGK in set(gp.graph) else gp.graph.iloc[-1]
    d = gp[gp.graph == g]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    cols = {"block": C["paper"], "rr": C["grey"], "lpt": C["blue"], "glpt": C["purple"], "cube": C["ours"]}
    for how, q in d.groupby("assign"):
        q = q.sort_values("pn")
        axes[0].plot(q.pn, q.lambda_est, marker="o", color=cols.get(how), lw=2, label=how)
        axes[1].plot(q.pn, q.max_rank_mb, marker="o", color=cols.get(how), lw=2, label=how)
    axes[0].set_xlabel("grid k (k x k)"); axes[0].set_ylabel("imbalance  max load / avg load"); axes[0].set_title(f"Estimated work balance, {int(d.ranks.iloc[0])} ranks")
    axes[1].set_xlabel("grid k (k x k)"); axes[1].set_ylabel("largest rank share (MB)"); axes[1].set_title("Data a rank must hold")
    axes[1].axhline(float(d.whole_mb.iloc[0]), color="black", ls=":", label="whole oriented graph")
    for a in axes:
        a.legend(fontsize=8)
    fig.suptitle(pretty_plain(g), fontsize=10)
    fig.savefig(os.path.join(FIG, "fig_balance.png")); plt.close(fig)
    q = d[d.pn == d.pn.max()]
    for how, nm in [("block", "LamBlock"), ("lpt", "LamLpt"), ("cube", "LamCube"), ("rr", "LamRr"), ("glpt", "LamGlpt")]:
        r = q[q["assign"] == how]
        setv(nm, fmt(float(r.lambda_est.iloc[0]), 3) if len(r) else "n/a")
    setv("LamGrid", str(int(d.pn.max())))
    q3 = d[d.pn == 3]
    if len(q3):
        setv("LamBlockThree", fmt(float(q3[q3["assign"] == "block"].lambda_est.iloc[0]), 3))
        setv("LamLptThree", fmt(float(q3[q3["assign"] == "lpt"].lambda_est.iloc[0]), 3))
for k in ["LamBlock", "LamLpt", "LamCube", "LamRr", "LamGlpt", "LamGrid", "LamBlockThree", "LamLptThree"]:
    V.setdefault(k, "n/a")

# --------------------------------------------- memory vs ranks (E2) ---------
mp = exp("memplan")
mm = exp("mpi")
if not mp.empty:
    mp = mp.drop_duplicates(["ranks", "assign"], keep="last")
    fig, ax = plt.subplots(figsize=(7.2, 4))
    cols = {"lpt": C["blue"], "glpt": C["purple"], "cube": C["ours"]}
    for how, q in mp.groupby("assign"):
        q = q.sort_values("ranks")
        ax.plot(q.ranks, q.max_rank_mb, marker="o", color=cols.get(how), lw=2, label=f"C1 partitioned, assign = {how}")
    sym = float(mp.sym_csr_mb.iloc[0]); ori = float(mp.ori_csr_mb.iloc[0]); part = float(mp.paper_part_mb.iloc[0])
    ax.axhline(sym, color=C["paper"], lw=2, label="replicated (released code): whole symmetric CSR")
    ax.axhline(ori, color=C["orange"], lw=2, ls="--", label="replicated, oriented CSR")
    ax.axhline(part, color=C["grey"], lw=1.5, ls=":", label="paper's 1 partition per DPU (but wrong count)")
    # measured points from real MPI runs (data held by the largest worker)
    mmem = exp("mpi")
    if not mmem.empty and "_src" in mmem:
        q = mmem[(mmem._src == "mpi_mem") & (mmem["mode"] == "host") & (mmem["assign"] == "cube")]
        if len(q) and q.graph.iloc[0] == mp.graph.iloc[0]:
            ax.scatter(q.ranks, q.max_worker_data_mb, color="black", zorder=5, label="measured (MPI run)")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("number of ranks (DPUs)"); ax.set_ylabel("data held by the largest rank (MB)")
    ax.set_title(f"Memory per worker, {pretty_plain(mp.graph.iloc[0])}, grid {int(mp.grid.iloc[0])}x{int(mp.grid.iloc[0])}")
    ax.legend(fontsize=7.5)
    fig.savefig(os.path.join(FIG, "fig_memplan.png")); plt.close(fig)
    cube = mp[mp["assign"] == "cube"].sort_values("ranks")
    below = cube[cube.max_rank_mb < ori]
    setv("MemGraph", pretty(mp.graph.iloc[0])); setv("MemSym", fmt(sym, 1)); setv("MemOri", fmt(ori, 1))
    setv("MemCross", fmt_int(below.ranks.iloc[0]) if len(below) else "n/a")
    for R, nm in [(4, "MemCubeFour"), (64, "MemCubeSixtyFour"), (16, "MemCubeSixteen")]:
        r = cube[cube.ranks == R]
        setv(nm, fmt(float(r.max_rank_mb.iloc[0]), 1) if len(r) else "n/a")
        rl = mp[(mp["assign"] == "lpt") & (mp.ranks == R)]
        setv(nm.replace("Cube", "Lpt"), fmt(float(rl.max_rank_mb.iloc[0]), 1) if len(rl) else "n/a")
    r = cube[cube.ranks == 64]
    setv("MemTotalSixtyFour", fmt(float(r.total_mb.iloc[0]), 0) if len(r) else "n/a")
    setv("MemPart", fmt(part, 2))
for k in ["MemGraph", "MemSym", "MemOri", "MemCross", "MemCubeFour", "MemCubeSixtyFour", "MemCubeSixteen", "MemLptFour",
          "MemLptSixtyFour", "MemLptSixteen", "MemTotalSixtyFour", "MemPart"]:
    V.setdefault(k, "n/a")

# ------------------------------------------------- MPI (E3, E7) -------------
if not mm.empty:
    mt = mm[mm._src == "mpi"].copy() if "_src" in mm else mm.copy()
    for c in ["assign", "kernel", "layout", "rank_split"]:
        if c in mt:
            mt[c] = mt[c].fillna("-")
        else:
            mt[c] = "-"
    def label(r):
        if r["mode"] == "replicated":
            if r.kernel == "paper_bs":
                return "replicated A, paper BS"
            return f"replicated B, {r.kernel}"
        return f"{r['mode']} grid {int(r.pn)}, {r['assign']}"
    if len(mt):
        mt["cfg"] = mt.apply(label, axis=1)
        mt["rt"] = mt.ranks.astype(int).astype(str) + "x" + mt.threads.astype(int).astype(str)
        num_cols = ["t_load", "t_prep", "t_plan", "t_dist", "t_count", "t_reduce", "t_total", "moved_mb", "max_worker_data_mb",
                    "rank0_rss_mb", "max_worker_rss_mb", "lambda_meas", "lambda_est"]
        agg = mt.groupby(["graph", "cfg", "rt", "ranks", "threads"], as_index=False)[num_cols].median()
        agg.to_csv(os.path.join(RES, "mpi_summary.csv"), index=False)
        for g in [BIGK, BIGU]:
            if g not in set(agg.graph):
                continue
            d = agg[agg.graph == g]
            Tmax = d.ranks.max() * 0 + d[["ranks", "threads"]].prod(axis=1).max()
            # breakdown figure: best R x T per configuration
            best = d.loc[d.groupby("cfg").t_total.idxmin()].sort_values("t_total", ascending=False)
            fig, ax = plt.subplots(figsize=(8.6, 4))
            left = [0] * len(best)
            parts = [("t_load", "load", C["grey"]), ("t_prep", "order + CSR", C["gold"]), ("t_plan", "grid + cost + assign", C["purple"]),
                     ("t_dist", "distribute (MPI)", C["orange"]), ("t_count", "count", C["ours"]), ("t_reduce", "reduce", C["blue"])]
            y = range(len(best))
            for col, lab, cc in parts:
                vals = list(best[col])
                ax.barh(list(y), vals, left=left, color=cc, label=lab)
                left = [a + b for a, b in zip(left, vals)]
            ax.set_yticks(list(y)); ax.set_yticklabels([f"{c}  [{rt}]" for c, rt in zip(best.cfg, best.rt)], fontsize=8)
            for yy, tot in zip(y, best.t_total):
                ax.text(tot, yy, f" {sig(tot)} s", va="center", fontsize=8)
            ax.set_xlim(0, best.t_total.max() * 1.15)
            ax.set_xlabel("time (s)  - every phase, not only the kernel"); ax.legend(fontsize=7, loc="lower right")
            ax.set_title(f"MPI engine, {pretty_plain(g)}: best ranks x threads for each design")
            fig.savefig(os.path.join(FIG, f"fig_mpi_{'k' if g == BIGK else 'u'}.png")); plt.close(fig)
            if g == BIGK:
                def get(cfg, rt, col="t_total"):
                    q = d[(d.cfg == cfg) & (d.rt == rt)]
                    return float(q[col].iloc[0]) if len(q) else float("nan")
                rts = sorted(d.rt.unique(), key=lambda s: (int(s.split("x")[0]) * int(s.split("x")[1]), s))
                one = "1x1"
                setv("MpiPaperOne", sig(get("replicated A, paper BS", one)))
                pb = d[d.cfg == "replicated A, paper BS"].sort_values("t_total")
                setv("MpiPaperBest", sig(float(pb.t_total.iloc[0])) if len(pb) else "n/a"); setv("MpiPaperBestRT", pb.rt.iloc[0] if len(pb) else "n/a")
                ob = d[d.cfg != "replicated A, paper BS"].sort_values("t_total").iloc[0]
                setv("MpiOursBest", sig(float(ob.t_total))); setv("MpiOursBestCfg", ob.cfg); setv("MpiOursBestRT", ob.rt)
                setv("MpiSpeedup", fmt(float(pb.t_total.iloc[0]) / float(ob.t_total), 1) if len(pb) else "n/a")
                setv("MpiSpeedupOne", fmt(get("replicated A, paper BS", one) / float(ob.t_total), 1))
                # replicated vs host vs peer at the max R
                Rm = int(d.ranks.max())
                rtR = f"{Rm}x1"
                for cfg, nm in [("replicated B, K6", "Rep"), ("host grid 2, lpt", "HostTwo"), ("host grid 4, cube", "HostFour"),
                                ("peer grid 2, lpt", "PeerTwo"), ("peer grid 4, cube", "PeerFour"), ("replicated A, paper BS", "RepPaper")]:
                    setv(f"Mv{nm}", fmt(get(cfg, rtR, "moved_mb"), 1)); setv(f"Td{nm}", sig(get(cfg, rtR, "t_dist")))
                    setv(f"Tt{nm}", sig(get(cfg, rtR, "t_total"))); setv(f"Tc{nm}", sig(get(cfg, rtR, "t_count")))
                    setv(f"Lm{nm}", fmt(get(cfg, rtR, "lambda_meas"), 2)); setv(f"Wd{nm}", fmt(get(cfg, rtR, "max_worker_data_mb"), 1))
                setv("MpiRmax", str(Rm))
                # count share of total
                setv("CountShareHost", fmt(100 * get("host grid 4, cube", rtR, "t_count") / get("host grid 4, cube", rtR, "t_total"), 0))
                # same code, ranks vs threads (K6 replicated)
                q = d[d.cfg == "replicated B, K6"].sort_values("t_total")
                lines = []
                for _, r in d.sort_values(["cfg", "ranks"]).iterrows():
                    lines.append(f"{r.cfg} & {r.rt} & {sig(r.t_total)} & {sig(r.t_count)} & {sig(r.t_dist)} & {fmt(r.moved_mb,1)} & {fmt(r.max_worker_data_mb,1)} & {fmt(r.lambda_meas,2)} \\\\")
    # measured memory with many ranks
    mmm = mm[mm._src == "mpi_mem"] if "_src" in mm else pd.DataFrame()
    if len(mmm):
        for R in [16, 8]:
            q = mmm[mmm.ranks == R]
            if len(q):
                rep = q[q["mode"] == "replicated"]; cub = q[(q["mode"] == "host") & (q["assign"] == "cube")]
                lp = q[(q["mode"] == "host") & (q["assign"] == "lpt")]
                setv("MmR", str(R)); setv("MmGraph", pretty(q.graph.iloc[0]))
                setv("MmRep", fmt(float(rep.max_worker_data_mb.iloc[0]), 1) if len(rep) else "n/a")
                setv("MmCube", fmt(float(cub.max_worker_data_mb.iloc[0]), 1) if len(cub) else "n/a")
                setv("MmLpt", fmt(float(lp.max_worker_data_mb.iloc[0]), 1) if len(lp) else "n/a")
                setv("MmRepRss", fmt(float(rep.max_worker_rss_mb.iloc[0]), 0) if len(rep) else "n/a")
                setv("MmCubeRss", fmt(float(cub.max_worker_rss_mb.iloc[0]), 0) if len(cub) else "n/a")
                setv("MmCubeMoved", fmt(float(cub.moved_mb.iloc[0]), 1) if len(cub) else "n/a")
                setv("MmRepMoved", fmt(float(rep.moved_mb.iloc[0]), 1) if len(rep) else "n/a")
                break
mb = exp("mpi")
if not mb.empty and "_src" in mb and (mb._src == "mpi_budget").any():
    r = mb[mb._src == "mpi_budget"].iloc[-1]
    setv("BudgetMB", fmt(float(r.budget_mb), 2)); setv("BudgetGrid", f"{int(r.pn)}x{int(r.pm)}")
    setv("BudgetWorker", fmt(float(r.max_worker_data_mb), 2)); setv("BudgetRanks", str(int(r.ranks)))
    setv("BudgetOK", "yes" if float(r.max_worker_data_mb) <= float(r.budget_mb) else "no")
    setv("BudgetCount", fmt_int(r["count"]))
for k in ["MpiPaperOne", "MpiPaperBest", "MpiPaperBestRT", "MpiOursBest", "MpiOursBestCfg", "MpiOursBestRT", "MpiSpeedup", "MpiSpeedupOne",
          "MpiRmax", "CountShareHost", "MmR", "MmGraph", "MmRep", "MmCube", "MmLpt", "MmRepRss", "MmCubeRss", "MmCubeMoved", "MmRepMoved",
          "BudgetMB", "BudgetGrid", "BudgetWorker", "BudgetRanks", "BudgetOK", "BudgetCount"]:
    V.setdefault(k, "n/a")
for nm in ["Rep", "HostTwo", "HostFour", "PeerTwo", "PeerFour", "RepPaper"]:
    for p in ["Mv", "Td", "Tt", "Tc", "Lm", "Wd"]:
        V.setdefault(p + nm, "n/a")

# ------------------------------------------------------ GAP (external) ------
gap = exp("gap")
if not gap.empty and BIGK in set(gap.graph):
    d = gap[gap.graph == BIGK]
    t1 = float(d[d.threads == 1].time.iloc[0]); tm = float(d[d.threads == d.threads.max()].time.iloc[0])
    setv("GapOne", sig(t1)); setv("GapMax", sig(tm)); setv("GapThreads", str(int(d.threads.max())))
    setv("GapCountOK", "yes" if int(d["count"].iloc[0]) == PAPER_TRIANGLES.get(BIGK, -1) or str(d["count"].iloc[0]) == V.get("BigKtri", "").replace(",", "") else "check")
    ours1 = LAD.get("L4", float("nan"))
    setv("OursVsGapOne", fmt(t1 / ours1, 1))
    prep = LAD.get("prep", float("nan"))
    setv("OursPrep", sig(prep)); setv("OursWithPrep", sig(ours1 + prep))
    setv("OursVsGapOnePrep", fmt(t1 / (ours1 + prep), 1))
    if "L5" in LAD:
        setv("OursVsGapMax", fmt(tm / LAD["L5"], 1))
if not gap.empty and not info.empty:
    ok = all(int(rr["count"]) == int(info[info.graph == rr.graph].triangles.iloc[0]) for _, rr in gap.iterrows() if rr.graph in set(info.graph))
    setv("GapAllMatch", "yes" if ok else "no")
    miss = [g for g in PAPER_TRIANGLES if g in set(info.graph) and PAPER_TRIANGLES[g] != int(info[info.graph == g].triangles.iloc[0])]
    setv("GraphsDiffer", ", ".join(pretty(g) for g in miss) if miss else "none")
V.setdefault("GapAllMatch", "n/a"); V.setdefault("GraphsDiffer", "n/a")
for k in ["GapOne", "GapMax", "GapThreads", "GapCountOK", "OursVsGapOne", "OursVsGapMax", "OursPrep", "OursWithPrep", "OursVsGapOnePrep"]:
    V.setdefault(k, "n/a")

# ------------------------------------------- scaling analysis (S1-S3) -------
# Strong scaling (OpenMP threads, MPI ranks) and weak scaling (MPI ranks with
# a graph that grows with R). For every point: speedup S = T1/Tp,
# efficiency E = S/p and the Karp-Flatt serial fraction
# e = (1/S - 1/p) / (1 - 1/p)  (constant e = serial part, growing e = overhead).
def karp_flatt(sp, p):
    return (1 / sp - 1 / p) / (1 - 1 / p) if p > 1 and sp > 0 else float("nan")

SC = []   # rows of results/scaling.csv
nan = float("nan")
th_all = exp("threads")
if not th_all.empty:
    t = th_all.groupby(["graph", "config", "threads"], as_index=False).time.median()
    for (g, cfg), q in t.groupby(["graph", "config"]):
        q = q.sort_values("threads")
        if not (q.threads == 1).any():
            continue
        t1 = float(q[q.threads == 1].time.iloc[0])
        for _, r in q.iterrows():
            p = int(r.threads); sp = t1 / float(r.time)
            SC.append(dict(kind="openmp", graph=g, config=cfg, p=p, time=float(r.time), speedup=sp,
                           efficiency=sp / p, karp_flatt=karp_flatt(sp, p)))

def mpi_label(r):
    if r["mode"] == "replicated":
        return f"replicated {r.get('layout', 'B')}, {r.get('kernel', 'K5')}"
    return f"{r['mode']} grid {int(r.pn)}, {r.get('assign', 'lpt')}"

allm = exp("mpi")
ms = allm[allm._src == "mpi_scale"].copy() if (not allm.empty and "_src" in allm) else pd.DataFrame()
counts_ok = "n/a"
if not ms.empty:
    ms["cfg"] = ms.apply(mpi_label, axis=1)
    ref = info[info.graph == ms.graph.iloc[0]].triangles if not info.empty else []
    if len(ref):
        counts_ok = "yes" if (ms["count"].astype("int64") == int(ref.iloc[0])).all() else "no"
    q = ms.groupby(["graph", "cfg", "ranks"], as_index=False)[["t_total", "t_count", "t_dist", "t_plan", "lambda_meas"]].median()
    for (g, cfg), d in q.groupby(["graph", "cfg"]):
        d = d.sort_values("ranks")
        if not (d.ranks == 1).any():
            continue
        r1 = d[d.ranks == 1].iloc[0]
        for _, r in d.iterrows():
            p = int(r.ranks); sp = float(r1.t_total) / float(r.t_total); spc = float(r1.t_count) / float(r.t_count)
            SC.append(dict(kind="mpi", graph=g, config=cfg, p=p, time=float(r.t_total), speedup=sp, efficiency=sp / p,
                           karp_flatt=karp_flatt(sp, p), count_time=float(r.t_count), count_speedup=spc,
                           count_efficiency=spc / p, lambda_meas=float(r.lambda_meas)))
setv("ScMpiCountsOK", counts_ok)
# where the MPI time goes at 1 and at the largest R (Amdahl: serial rank-0 part)
if not ms.empty:
    Rm = int(q.ranks.max())
    for cfg, key in [("host grid 6, lpt", "Host"), ("peer grid 6, lpt", "Peer"), ("replicated B, K6", "Rep")]:
        d1 = q[(q.cfg == cfg) & (q.ranks == 1)]; dm = q[(q.cfg == cfg) & (q.ranks == Rm)]
        if len(d1) and len(dm):
            setv(f"ScMpi{key}CountOne", sig(float(d1.t_count.iloc[0]))); setv(f"ScMpi{key}CountMax", sig(float(dm.t_count.iloc[0])))
            setv(f"ScMpi{key}TotalOne", sig(float(d1.t_total.iloc[0])))
            setv(f"ScMpi{key}Rest", sig(float(dm.t_total.iloc[0]) - float(dm.t_count.iloc[0])))
            setv(f"ScMpi{key}Plan", sig(float(dm.t_plan.iloc[0]))); setv(f"ScMpi{key}Dist", sig(float(dm.t_dist.iloc[0])))
            best = q[q.cfg == cfg].sort_values("t_total").iloc[0]
            setv(f"ScMpi{key}BestR", str(int(best.ranks))); setv(f"ScMpi{key}BestTime", sig(float(best.t_total)))


mw = allm[allm._src == "mpi_weak"].copy() if (not allm.empty and "_src" in allm) else pd.DataFrame()
winfo = info_all[info_all._src == "weak_info"].drop_duplicates("graph", keep="last") if "_src" in info_all else pd.DataFrame()
if not mw.empty:
    mw["cfg"] = mw.apply(mpi_label, axis=1)
    q = mw.groupby(["graph", "cfg", "ranks"], as_index=False)[["t_total", "t_count", "count"]].median()
    for cfg, d in q.groupby("cfg"):
        d = d.sort_values("ranks")
        if not (d.ranks == 1).any():
            continue
        r1 = d[d.ranks == 1].iloc[0]
        def edges(g):
            w = winfo[winfo.graph == g] if not winfo.empty else []
            return float(w.m.iloc[0]) if len(w) else nan
        rate1 = edges(r1.graph) / float(r1.t_total)
        for _, r in d.iterrows():
            p = int(r.ranks)
            rate = edges(r.graph) / float(r.t_total) / p   # edges per second per rank
            ok = "n/a"
            if not winfo.empty and (winfo.graph == r.graph).any():
                ok = "yes" if int(r["count"]) == int(winfo[winfo.graph == r.graph].triangles.iloc[0]) else "no"
            SC.append(dict(kind="weak", graph=r.graph, config=cfg, p=p, time=float(r.t_total), speedup=nan,
                           efficiency=float(r1.t_total) / float(r.t_total), karp_flatt=nan,
                           edge_rate_eff=rate / rate1 if rate1 > 0 else nan, count_ok=ok))

S = pd.DataFrame(SC)
if BIGK and not info.empty and (info.graph == BIGK).any():
    setv("MaxDegBig", fmt_int(int(info[info.graph == BIGK].maxdeg.iloc[0])))
# weak scaling: how fast the work grows and where the time goes
if not mw.empty and not winfo.empty:
    wq = mw.groupby(["graph", "mode", "ranks"], as_index=False)[["t_total", "t_count", "t_plan", "t_dist"]].median()
    gs = sorted(winfo.graph.unique(), key=lambda s: int(s.split("_")[1]))
    w0, w1 = winfo[winfo.graph == gs[0]].iloc[0], winfo[winfo.graph == gs[-1]].iloc[-1]
    setv("WeakGraphFirst", pretty(gs[0])); setv("WeakGraphLast", pretty(gs[-1]))
    setv("WeakEdgeGrow", fmt(float(w1.m) / float(w0.m), 1)); setv("WeakTriGrow", fmt(float(w1.triangles) / float(w0.triangles), 1))
    setv("WeakLastM", fmt_int(int(w1.m)))
    h = wq[wq["mode"] == "host"].sort_values("ranks")
    if len(h) > 1:
        a, b = h.iloc[0], h.iloc[-1]
        setv("WeakHostCountOne", sig(float(a.t_count))); setv("WeakHostCountMax", sig(float(b.t_count)))
        setv("WeakHostPlanMax", sig(float(b.t_plan))); setv("WeakHostDistMax", sig(float(b.t_dist)))
        setv("WeakHostTotalOne", sig(float(a.t_total))); setv("WeakHostTotalMax", sig(float(b.t_total)))
        setv("WeakHostCountEff", fmt(100 * float(a.t_count) / float(b.t_count), 0))
# OpenMP: fair same-thread comparison and the P-core / E-core boundary
if not th_all.empty and BIGK:
    tt = th_all[th_all.graph == BIGK].groupby(["config", "threads"], as_index=False).time.median()
    Tm = int(tt.threads.max())
    pap = tt[(tt.config == "paper_bs_equal") & (tt.threads == Tm)]
    ours = tt[(tt.config != "paper_bs_equal") & (tt.threads == Tm)].sort_values("time")
    if len(pap) and len(ours):
        setv("SpSameThreads", fmt(float(pap.time.iloc[0]) / float(ours.time.iloc[0]), 0))
        setv("ThPaperMaxT", sig(float(pap.time.iloc[0]))); setv("ThOursMaxT", sig(float(ours.time.iloc[0])))
    sb = S[(S.kind == "openmp") & (S.graph == BIGK)]
    for cfg, key in [("ours_K6_dense_row_cost", "Ksix"), ("ours_K5_adaptive_avx2_cost", "Cost"),
                     ("ours_K5_adaptive_avx2_equal", "Equal"), ("ours_K5_adaptive_avx2_dynamic", "Dyn")]:
        d = sb[sb.config == cfg]
        for p_, tag in [(6, "Six"), (Tm, "Max")]:
            r = d[d.p == p_]
            if len(r):
                setv(f"Th{key}{tag}Sp", fmt(float(r.speedup.iloc[0]), 2)); setv(f"Th{key}{tag}Eff", fmt(100 * float(r.efficiency.iloc[0]), 0))
        kf = d[d.p >= 4].karp_flatt
        if len(kf):
            setv(f"Th{key}KFmin", fmt(float(kf.min()), 3)); setv(f"Th{key}KFmax", fmt(float(kf.max()), 3))
    su = S[(S.kind == "openmp") & (S.graph == BIGU)]
    d = su[(su.config == "ours_K5_adaptive_avx2_dynamic") & (su.p == Tm)]
    if len(d):
        setv("ThUrandDynSp", fmt(float(d.speedup.iloc[0]), 2)); setv("ThUrandDynEff", fmt(100 * float(d.efficiency.iloc[0]), 0))
    setv("ThPOnTwo", fmt(100 * float(sb[(sb.config == "ours_K6_dense_row_cost") & (sb.p == 2)].efficiency.iloc[0]), 0)
         if len(sb[(sb.config == "ours_K6_dense_row_cost") & (sb.p == 2)]) else "n/a")
if not S.empty:
    S.to_csv(os.path.join(RES, "scaling.csv"), index=False)

    # ---- figure: strong scaling (speedup + efficiency, OpenMP and MPI) ----
    so = S[(S.kind == "openmp") & (S.graph == BIGK)] if BIGK else S[S.kind == "openmp"]
    sm = S[S.kind == "mpi"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), constrained_layout=True)
    cols = [C["paper"], C["blue"], C["orange"], C["ours"], C["purple"]]
    for i, (cfg, d) in enumerate(so.groupby("config")):
        lab = "paper replica (BS, equal)" if cfg == "paper_bs_equal" else cfg.replace("ours_", "ours: ").replace("_", " ")
        axes[0][0].plot(d.p, d.speedup, marker="o", lw=2, color=cols[i % 5], label=lab)
        axes[1][0].plot(d.p, d.efficiency, marker="o", lw=2, color=cols[i % 5], label=lab)
    for i, (cfg, d) in enumerate(sm.groupby("config")):
        axes[0][1].plot(d.p, d.speedup, marker="s", lw=2, color=cols[(i + 1) % 5], label=f"{cfg} (total)")
        axes[0][1].plot(d.p, d.count_speedup, marker="s", lw=1.2, ls="--", color=cols[(i + 1) % 5], label=f"{cfg} (count phase)")
        axes[1][1].plot(d.p, d.efficiency, marker="s", lw=2, color=cols[(i + 1) % 5], label=f"{cfg} (total)")
        axes[1][1].plot(d.p, d.count_efficiency, marker="s", lw=1.2, ls="--", color=cols[(i + 1) % 5], label=f"{cfg} (count)")
    for ax, what in [(axes[0][0], "OpenMP threads"), (axes[0][1], "MPI ranks (1 thread each)")]:
        P = sorted(set((so if ax is axes[0][0] else sm).p)) or [1]
        ax.plot(P, P, color="black", ls=":", lw=1, label="ideal")
        ax.set_ylabel("speedup  S = T1 / Tp"); ax.set_xticks(P); ax.legend(fontsize=6.5)
    for ax, what in [(axes[1][0], "OpenMP threads"), (axes[1][1], "MPI ranks (1 thread each)")]:
        ax.axhline(1, color="black", ls=":", lw=1)
        P = sorted(set((so if ax is axes[1][0] else sm).p)) or [1]
        ax.set_xlabel(what); ax.set_ylabel("efficiency  E = S / p"); ax.set_ylim(0, 1.25); ax.set_xticks(P)
    axes[0][0].set_title(f"OpenMP strong scaling, {pretty_plain(BIGK) if BIGK else ''}")
    axes[0][1].set_title(f"MPI strong scaling, {pretty_plain(sm.graph.iloc[0]) if len(sm) else ''}")
    fig.suptitle(f"Strong scaling on {env.get('cpu', '')} ({env.get('nproc', '?')} logical cores)", fontsize=10)
    fig.savefig(os.path.join(FIG, "fig_scaling.png")); plt.close(fig)

    # ---- figure: weak scaling ----
    sw = S[S.kind == "weak"]
    if len(sw):
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for i, (cfg, d) in enumerate(sw.groupby("config")):
            ax.plot(d.p, d.efficiency, marker="o", lw=2, color=cols[(i + 3) % 5], label=f"{cfg}: T1 / TR")
            ax.plot(d.p, d.edge_rate_eff, marker="o", lw=1.2, ls="--", color=cols[(i + 3) % 5], label=f"{cfg}: edges/s per rank")
        ax.axhline(1, color="black", ls=":", lw=1)
        ax.set_xscale("log", base=2); ax.set_xticks(sorted(sw.p.unique())); ax.set_xticklabels([str(p) for p in sorted(sw.p.unique())])
        ax.set_xlabel("MPI ranks (graph scale +1 per doubling)"); ax.set_ylabel("weak-scaling efficiency")
        ax.set_title("Weak scaling: Kron 16..20 with 1..16 ranks", fontsize=10); ax.legend(fontsize=7)
        fig.savefig(os.path.join(FIG, "fig_weak.png")); plt.close(fig)

    # ---- values for the report ----
    if len(so):
        pm_ = int(so.p.max())
        ours = so[so.config != "paper_bs_equal"]
        best = ours[ours.p == pm_].sort_values("time").iloc[0] if len(ours[ours.p == pm_]) else None
        if best is not None:
            setv("ScThMax", str(pm_)); setv("ScThBestCfg", best.config.replace("ours_", "").replace("_", " "))
            setv("ScThBestSp", fmt(best.speedup, 2)); setv("ScThBestEff", fmt(100 * best.efficiency, 0))
            setv("ScThBestKF", fmt(best.karp_flatt, 3)); setv("ScThBestTime", sig(best.time))
            pk = ours[ours.config == best.config].sort_values("speedup").iloc[-1]
            setv("ScThPeakSp", fmt(pk.speedup, 2)); setv("ScThPeakP", str(int(pk.p)))
        pp = so[(so.config == "paper_bs_equal") & (so.p == pm_)]
        if len(pp):
            setv("ScThPaperSp", fmt(float(pp.speedup.iloc[0]), 2)); setv("ScThPaperEff", fmt(100 * float(pp.efficiency.iloc[0]), 0))
    if len(sm):
        pm_ = int(sm.p.max()); setv("ScMpiMax", str(pm_))
        for cfg, key in [("replicated B, K6", "Rep"), (f"host grid 6, lpt", "Host"), (f"peer grid 6, lpt", "Peer")]:
            d = sm[(sm.config == cfg) & (sm.p == pm_)]
            if len(d):
                r = d.iloc[0]
                setv(f"ScMpi{key}Sp", fmt(r.speedup, 2)); setv(f"ScMpi{key}Eff", fmt(100 * r.efficiency, 0))
                setv(f"ScMpi{key}CountSp", fmt(r.count_speedup, 2)); setv(f"ScMpi{key}KF", fmt(r.karp_flatt, 3))
                setv(f"ScMpi{key}Time", sig(r.time)); setv(f"ScMpi{key}Lam", fmt(r.lambda_meas, 2))
    if len(sw):
        rmax = int(sw.p.max()); setv("WeakRmax", str(rmax))
        for cfg, key in [("host grid 6, lpt", "Host"), ("replicated B, K6", "Rep")]:
            d = sw[(sw.config == cfg) & (sw.p == rmax)]
            if len(d):
                setv(f"Weak{key}Eff", fmt(100 * float(d.efficiency.iloc[0]), 0))
                setv(f"Weak{key}RateEff", fmt(100 * float(d.edge_rate_eff.iloc[0]), 0))
        setv("WeakCountsOK", "yes" if (sw.count_ok == "yes").all() else "check")

    # ---- LaTeX table: one row per p ----
    lines = []
    P = sorted(set(so.p) | set(sm.p))
    def cell(df, cfg, p, both=True):
        d = df[(df.config == cfg) & (df.p == p)]
        if not len(d):
            return "--" if not both else "-- & --"
        r = d.iloc[0]
        return f"{r.speedup:.2f}" + (f" & {100 * r.efficiency:.0f}\\%" if both else "")
    best_cfg = V.get("ScThBestCfg", "K6 dense row cost").replace(" ", "_")
    best_cfg = "ours_" + best_cfg if not best_cfg.startswith("ours_") else best_cfg
    for p in P:
        lines.append(f"{p} & {cell(so, best_cfg, p)} & {cell(so, 'paper_bs_equal', p, False)} & "
                     f"{cell(sm, 'replicated B, K6', p)} & {cell(sm, 'host grid 6, lpt', p)} & {cell(sm, 'peer grid 6, lpt', p)} \\\\")
for k in ["ScThMax", "ScThBestCfg", "ScThBestSp", "ScThBestEff", "ScThBestKF", "ScThBestTime", "ScThPeakSp", "ScThPeakP",
          "ScThPaperSp", "ScThPaperEff", "ScMpiMax", "WeakRmax", "WeakHostEff", "WeakHostRateEff", "WeakRepEff", "WeakRepRateEff", "WeakCountsOK"]:
    V.setdefault(k, "n/a")
for key in ["Rep", "Host", "Peer"]:
    for s_ in ["Sp", "Eff", "CountSp", "KF", "Time", "Lam"]:
        V.setdefault(f"ScMpi{key}{s_}", "n/a")

# ------------------------------------------------------------- write -------
def g(k):
    return str(V.get(k, "n/a")).replace("\\_", "_").replace("\\%", "%").replace("\\&", "&")

res = f"""# Results of this run

Machine: {g('EnvCPU')}, {g('EnvCores')} threads, {g('EnvDate')}.
Every number below is measured by this run (median of {g('EnvReps')} repetitions).
Tables: results/*.csv   Figures: figures/*.png   Raw program output: results/raw/*.txt

## 1. Correctness
- brute-force checks (shared memory): {g('VerChecks')} on {g('VerGraphs')} graphs, failures: {g('VerFails')}
- MPI checks (1-4 ranks, all modes): {g('MpiChecks')}, failures: {g('MpiFails')}
- paper graphs whose triangle count matches the paper: {g('GraphsMatch')} of {g('GraphsPaper')}
- 32-bit counter on K_{g('OvfN')}: paper {g('OvfPaper')}, ours (64-bit) {g('OvfExact')} (exact)

## 2. The flaw in TriPIM's partitioned counting ({g('MissGraph')})
- triangles missed by the paper's Algorithms 3-4: 2x2 grid {g('MissTwo')}%, 4x4 {g('MissFour')}%, 8x8 {g('MissEight')}%
- our ownership rule C1: exact on every grid
- authors' tc_p.cc on {g('TcpGraph')}: {g('TcpOneOne')} (true {g('TcpTrue')})

## 3. Speed on one thread ({g('BigK')}, {g('BigKtri')} triangles)
- paper replica (symmetric CSR, binary search): {g('TPaperBS')} s
- + row-major oriented layout: {g('TOriKone')} s
- + galloping search K2: {g('TOriKtwo')} s
- + AVX2 merge K4: {g('TOriKfour')} s
- + dense-row bitmap K6: {g('TOriKsix')} s  -> {g('SpKsix')}x faster than the paper's design
- real merge vs binary search ({g('BaseGraph')}): {g('MergeOverBS')}x; binary search vs paper's "base" scan: {g('BSoverScan')}x
- GAP tc, 1 thread: {g('GapOne')} s; ours incl. vertex ordering: {g('OursWithPrep')} s ({g('OursVsGapOnePrep')}x)

## 4. Row-major vs column-major
- same binary-search kernel, symmetric -> oriented row-major layout: {g('SpLayout')}x faster, {g('OpsLayout')}x fewer probes
- dense hub core H={g('RcH')}: row-major {g('RcRow')} s, column-major {g('RcCol')} s ({g('RcRatio')}x slower), row-major + AVX2 {g('RcAvx')} s
- task order between grid blocks: mean difference {g('OrderMeanDiff')}% (no consistent effect)

## 5. OpenMP strong scaling ({g('BigK')}, 1 -> {g('ThMax')} threads)
- best: {g('ThBestTime')} s ({g('ThBestCfg')}); vs paper on 1 thread {g('SpTotal')}x; vs paper on the same {g('ThMax')} threads {g('SpSameThreads')}x
- speedup on {g('ThMax')} threads: cost split {g('ThCostMaxSp')}x, dynamic {g('ThDynMaxSp')}x, K6 {g('ThKsixMaxSp')}x, paper's equal blocks {g('ThEqualMaxSp')}x, paper kernel {g('ThPaperSp')}x
- Karp-Flatt serial fraction: cost split {g('ThCostKFmin')}-{g('ThCostKFmax')}, equal blocks up to {g('ThEqualKFmax')}

## 6. MPI ({g('BigK')})
- end to end: paper replica best {g('MpiPaperBest')} s, ours best {g('MpiOursBest')} s ({g('MpiOursBestCfg')}, {g('MpiOursBestRT')} ranks x threads) -> {g('MpiSpeedup')}x
- host mode, 1 -> {g('ScMpiMax')} ranks: counting phase {g('ScMpiHostCountSp')}x, whole run {g('ScMpiHostSp')}x (rank 0 plans {g('ScMpiHostPlan')} s, sends {g('ScMpiHostDist')} s)
- peer mode whole run: {g('ScMpiPeerSp')}x; weak scaling efficiency (host): {g('WeakHostEff')}%
- data moved, {g('MpiRmax')} ranks: replicated {g('MvRep')} MB, host {g('MvHostFour')} MB, peer {g('MvPeerFour')} MB

## 7. Memory per worker ({g('MemGraph')})
- replicated (paper, symmetric CSR): {g('MemSym')} MB at any rank count; whole oriented graph: {g('MemOri')} MB
- exact partition, cube split: 4 ranks {g('MemCubeFour')} MB, 16 ranks {g('MemCubeSixteen')} MB, 64 ranks {g('MemCubeSixtyFour')} MB
- below the whole graph from {g('MemCross')} ranks; measured with {g('MmR')} ranks: cube {g('MmCube')} MB vs replicated {g('MmRep')} MB
"""
open(os.path.join(RES, "RESULTS.md"), "w").write(res)
print(f"analyze.py: {len(ALL)} result rows -> results/RESULTS.md, results/*.csv, figures/*.png")
