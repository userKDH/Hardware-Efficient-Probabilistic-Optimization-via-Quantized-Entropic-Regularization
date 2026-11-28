#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TSPLIB conventional-metaheuristic benchmark + A* scaling figures for SI.

No changes to benchmark solver are needed. Only post-processes CSV files.

Typical project layout:
  project/
    plot_benchmark_si.py
    benchmark_results/
      bays29/budget_1000000/final_runs.csv
      att48/budget_1000000/final_runs.csv
      ...
      pcb1173/budget_1000000/final_runs.csv
      astar_scaling.csv

Usage:
  python plot_benchmark_si.py
  python plot_benchmark_si.py --root "D:/TSP_CPU_Benchmark/benchmark_results"
  python plot_benchmark_si.py --root ./benchmark_results --out ./si_figures
  python plot_benchmark_si.py --root ./example/benchmark_results --allow-partial

Outputs: PNG (450 dpi), PDF, SVG, and audit CSVs; figures are in English.
"""
from __future__ import annotations
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")  # no need to keep a PyCharm plot window open
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np

ORDER = ["bays29", "att48", "kroA100", "ch150", "gr202", "gil262", "lin318", "att532", "pcb1173"]
N_CITIES = {"bays29":29, "att48":48, "kroA100":100, "ch150":150, "gr202":202,
            "gil262":262, "lin318":318, "att532":532, "pcb1173":1173}
# Historical known optimum lengths used by the uploaded M3 program.
REF_LENGTH = {"bays29":2020, "att48":10628, "kroA100":21282, "ch150":6528,
              "gr202":40160, "gil262":2378, "lin318":42029,
              "att532":27686, "pcb1173":56892,
              "burma14":3323, "ulysses16":6859, "gr17":2085, "ulysses22":7013,
              "gr24":1272, "fri26":937}
ALGORITHMS = ("M3", "ILS", "GA", "ACO")
DISPLAY = {"M3":"M3", "ILS":"ILS", "GA":"GA", "ACO":"ACO (MMAS-inspired)"}
# Consistent shapes and a colorblind-accessible scientific palette.
COLORS = {"M3":"#2166ac", "ILS":"#1b9e77", "GA":"#d95f02", "ACO":"#7570b3"}
MARKERS = {"M3":"o", "ILS":"s", "GA":"^", "ACO":"D"}
OFFSETS = {"M3":0.964, "ILS":0.988, "GA":1.012, "ACO":1.036}  # x-only jitter for visibility


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows


def to_float(val: str, label: str, path: Path) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {label}={val!r} in {path}") from exc
    if not math.isfinite(x):
        raise ValueError(f"Nonfinite {label} in {path}: {val!r}")
    return x


def to_int(val: str, label: str, path: Path) -> int:
    x = to_float(val, label, path)
    if not x.is_integer():
        raise ValueError(f"Noninteger {label}={val} in {path}")
    return int(x)


def require_fields(rows: list[dict], names: list[str], path: Path) -> None:
    missing = set(names) - set(rows[0])
    if missing:
        raise ValueError(f"{path} lacks CSV columns: {sorted(missing)}")


def find_final_files(root: Path, budget: int) -> dict[str, Path]:
    """Find files by metadata, detect duplicates; never silently mix budget directories."""
    if root.is_file():
        candidates = [root]
    else:
        if not root.exists():
            raise FileNotFoundError(f"Results directory not found: {root}")
        candidates = sorted(set(root.rglob("final_runs.csv")) |
                            set(root.rglob("*_final_runs.csv")) |
                            set(root.rglob("final_runs_*.csv")))
    found: dict[str, Path] = {}
    for p in candidates:
        # Do not fail on unrelated other-budget files.
        if p.name == "final_runs.csv" and any(part.startswith("budget_") and part != f"budget_{budget}"
                                                 for part in p.parts):
            continue
        rows = read_csv(p)
        if "instance" not in rows[0] or "budget_steps_M3" not in rows[0]:
            continue
        cases = {r["instance"].strip() for r in rows}
        budgets = {r["budget_steps_M3"].strip() for r in rows}
        if len(cases) != 1 or len(budgets) != 1:
            raise ValueError(f"Each final_runs.csv must contain exactly one instance and one budget: {p}")
        case = cases.pop()
        if case not in N_CITIES:
            continue
        if to_int(budgets.pop(), "budget_steps_M3", p) != budget:
            continue
        if case in found:
            raise ValueError(f"Multiple files for {case}:\n  {found[case]}\n  {p}\n"
                             "Use --root pointing to only one formal results directory.")
        found[case] = p
    return found


def summarize_final(paths: dict[str, Path], expected_runs: int, restarts: int):
    stats = []
    audit = []
    hashes = {}
    for case in ORDER:
        if case not in paths:
            continue
        p = paths[case]
        rows = read_csv(p)
        require_fields(rows, ["instance", "n_cities", "algorithm", "replicate", "status",
                              "best_length", "best_gap_pct", "elapsed_wall_s",
                              "reference_wall_budget_s", "matrix_sha256", "m3_restarts"], p)
        per_method = defaultdict(list)
        seen = set()
        for r in rows:
            algo = r["algorithm"].strip()
            if algo not in ALGORITHMS:
                continue
            if r["status"].strip().lower() != "ok":
                raise ValueError(f"Invalid status {r['status']!r}: {case}, {algo}, {p}")
            if to_int(r["n_cities"], "n_cities", p) != N_CITIES[case]:
                raise ValueError(f"Mismatched n_cities in {p}")
            rep = to_int(r["replicate"], "replicate", p)
            key = (algo, rep)
            if key in seen:
                raise ValueError(f"Duplicate replicate {key} in {p}")
            seen.add(key)
            length = to_float(r["best_length"], "best_length", p)
            gap = to_float(r["best_gap_pct"], "best_gap_pct", p)
            computed = (length - REF_LENGTH[case]) / REF_LENGTH[case] * 100.0
            if abs(computed - gap) > 1e-5:
                raise ValueError(f"Gap does not match best_length: {case} {algo} {rep} "
                                 f"stored={gap:.8g}, recomputed={computed:.8g}, file={p}")
            if gap < -1e-6:
                raise ValueError(f"Negative gap vs known optimum: {case} {algo}: {gap}")
            if algo == "M3":
                if to_int(r["m3_restarts"], "m3_restarts", p) != restarts:
                    raise ValueError(f"M3 restarts mismatch in {p}: expected {restarts}")
            digest = r["matrix_sha256"].strip()
            if not digest:
                raise ValueError(f"Empty matrix sha256: {p}")
            if case in hashes and hashes[case] != digest:
                raise ValueError(f"Distance matrix hashes differ between algorithms for {case}: {p}")
            hashes[case] = digest
            per_method[algo].append(r)
        missing_methods = set(ALGORITHMS) - set(per_method)
        if missing_methods:
            raise ValueError(f"Missing algorithm(s) in {p}: {sorted(missing_methods)}")
        for algo in ALGORITHMS:
            data = per_method[algo]
            if len(data) != expected_runs:
                raise ValueError(f"{case}/{algo} has {len(data)} runs; expected {expected_runs}: {p}")
            gaps = np.asarray([float(r["best_gap_pct"]) for r in data], dtype=float)
            times = np.asarray([float(r["elapsed_wall_s"]) for r in data], dtype=float)
            refs = np.asarray([float(r["reference_wall_budget_s"]) for r in data], dtype=float)
            if np.any(times <= 0) or np.any(refs <= 0):
                raise ValueError(f"Nonpositive time or reference time in {p}")
            # A constant calibration reference is expected per instance and budget.
            if not np.allclose(refs, refs[0], rtol=1e-8, atol=1e-10):
                raise ValueError(f"Calibration reference changes within {case} data: {p}")
            def sd(x): return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
            base = dict(instance=case, n_cities=N_CITIES[case], algorithm=algo, n_runs=len(data))
            stats.append({**base,
                "mean_gap_pct":float(np.mean(gaps)), "sd_gap_pct":sd(gaps),
                "median_gap_pct":float(np.median(gaps)), "p90_gap_pct":float(np.quantile(gaps, 0.9)),
                "min_gap_pct":float(np.min(gaps)), "max_gap_pct":float(np.max(gaps)),
                "mean_wall_s":float(np.mean(times)), "sd_wall_s":sd(times),
                "reference_wall_budget_s":float(refs[0]),
                "mean_wall_ratio":float(np.mean(times / refs)),
                "sd_wall_ratio":sd(times / refs),
                "matrix_sha256":hashes[case], "source_csv":str(p.resolve())})
            audit.append({**base,
                          "reference_wall_budget_s":float(refs[0]),
                          "mean_wall_s":float(np.mean(times)), "sd_wall_s":sd(times),
                          "mean_wall_ratio":float(np.mean(times / refs)),
                          "sd_wall_ratio":sd(times / refs),
                          "max_wall_overrun_pct": float(np.max(100 * (times / refs - 1))),
                          "min_wall_overrun_pct": float(np.min(100 * (times / refs - 1)))})
    return stats, audit, hashes


def save_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def set_style() -> None:
    plt.rcParams.update({
        "font.family":"serif", "font.serif":["Arial", "DejaVu Serif"],
        "mathtext.fontset":"dejavuserif", "font.size":11.5,
        "axes.linewidth":0.8, "axes.labelsize":12, "axes.titlesize":12,
        "xtick.labelsize":10.6, "ytick.labelsize":10.6,
        "legend.fontsize":11, "savefig.dpi":450,
        "pdf.fonttype":42, "ps.fonttype":42,
        "figure.facecolor":"white", "axes.facecolor":"white",
    })


def save_figure(fig, outdir: Path, stem: str):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(outdir / f"{stem}.{ext}", dpi=450,
                    bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def meta_xaxis(ax, cases: list[str]) -> None:
    ns = [N_CITIES[c] for c in cases]
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{n}\n{c}" for n, c in zip(ns, cases)], rotation=0)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Number of cities, $n$ (TSPLIB instance)")
    ax.set_xlim(min(ns)*0.82, max(ns)*1.25)
    ax.grid(axis="y", alpha=0.24, linewidth=0.65)
    ax.set_axisbelow(True)


def plot_meta(stats, outdir, cases, ymax=None):
    lookup = {(r["instance"], r["algorithm"]):r for r in stats}
    # Broken y-axis: emphasize 0-40% while retaining the high GA gaps up to 700%.
    fig, (ax_high, ax_low) = plt.subplots(
        2, 1, sharex=True, figsize=(10.7, 4.85),
        gridspec_kw={"height_ratios": [1.15, 3.85], "hspace": 0.06})
    for algo in ALGORITHMS:
        rr = [lookup[(case,algo)] for case in cases]
        xs = np.array([r["n_cities"]*OFFSETS[algo] for r in rr], dtype=float)
        avg = np.array([r["mean_gap_pct"] for r in rr])
        sd = np.array([r["sd_gap_pct"] for r in rr])
        # Gap cannot be negative: truncate only the lower end of symmetric SD for display.
        err = np.vstack([np.minimum(avg, sd), sd])
        # Draw all observations only in the enlarged 0-40% panel.
        ax_low.errorbar(xs, avg, yerr=err, color=COLORS[algo], label=DISPLAY[algo],
                        marker=MARKERS[algo], linestyle="-", linewidth=1.7,
                        markersize=5.3, capsize=3.0, capthick=0.9, elinewidth=1.05)
        # In the upper panel, do not draw markers for means below the break.
        # Keep the continuous line so the GA curve enters through the break.
        high = avg > 40
        if np.any(high):
            ax_high.plot(xs, avg, color=COLORS[algo], linestyle="-", linewidth=1.7)
            ax_high.errorbar(xs[high], avg[high], yerr=err[:, high],
                             color=COLORS[algo], marker=MARKERS[algo],
                             linestyle="none", markersize=5.3,
                             capsize=3.0, capthick=0.9, elinewidth=1.05)

    ax_low.set_ylim(0, 40)
    upper_limit = ymax if ymax is not None and ymax > 40 else 700
    ax_high.set_ylim(40, upper_limit)
    ax_low.set_yticks([0, 10, 20, 30, 40])
    ax_high.set_yticks([tick for tick in (100, 300, 500, 700) if tick <= upper_limit])
    fig.text(0.025, 0.49, "Best-so-far optimality gap (%)",
             va="center", rotation="vertical", fontsize=12)
    meta_xaxis(ax_low, cases)
    ax_high.grid(axis="y", alpha=0.24, linewidth=0.65)
    ax_high.set_axisbelow(True)
    ax_high.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

    # Small diagonal slashes mark the discontinuity on both sides of the y-axis.
    ax_high.spines["bottom"].set_visible(False)
    ax_low.spines["top"].set_visible(False)
    d = 0.008
    kw = dict(color="black", clip_on=False, linewidth=0.9)
    ax_high.plot((-d, +d), (-d, +d), transform=ax_high.transAxes, **kw)
    ax_high.plot((1-d, 1+d), (-d, +d), transform=ax_high.transAxes, **kw)
    ax_low.plot((-d, +d), (1-d, 1+d), transform=ax_low.transAxes, **kw)
    ax_low.plot((1-d, 1+d), (1-d, 1+d), transform=ax_low.transAxes, **kw)

    handles, labels = ax_low.get_legend_handles_labels()
    ax_high.legend(handles, labels, ncol=4, frameon=False,
                   loc="upper center", bbox_to_anchor=(0.5,1.45))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.82, bottom=0.17)
    save_figure(fig, outdir, "Fig_S_metaheuristics_mean_SD")


def plot_time_audit(audit, outdir, cases, threshold):
    lookup={(r["instance"],r["algorithm"]):r for r in audit}
    fig, ax=plt.subplots(figsize=(10.7,4.0))
    for algo in ALGORITHMS:
        rr=[lookup[(c,algo)] for c in cases]
        xs=np.array([r["n_cities"]*OFFSETS[algo] for r in rr],float)
        yy=np.array([r["mean_wall_ratio"] for r in rr],float)
        sd=np.array([r["sd_wall_ratio"] for r in rr],float)
        ax.errorbar(xs,yy,yerr=sd,label=DISPLAY[algo],color=COLORS[algo],
                    marker=MARKERS[algo],linestyle="-",linewidth=1.5,
                    markersize=5,capsize=2.5,elinewidth=0.9)
    ax.axhline(1, color="black", linestyle="--", linewidth=1.05,
               label="Calibrated M3 reference")
    if threshold>0:
        ax.axhspan(1-threshold,1+threshold,facecolor="#aaaaaa",alpha=0.13,
                   label=f"±{threshold*100:.0f}% reference band")
    ax.set_ylabel("Measured wall time / calibrated time")
    meta_xaxis(ax,cases)
    ax.legend(ncol=3,frameon=False,loc="upper center",bbox_to_anchor=(0.5,1.26))
    fig.subplots_adjust(left=0.085,right=0.985,top=0.77,bottom=0.20)
    save_figure(fig,outdir,"Fig_S_walltime_audit")


def parse_astar(path:Path, final_hashes):
    rows=read_csv(path)
    require_fields(rows,["instance","n_cities","time_cap_s","memory_soft_limit_mb",
                         "best_length","gap_pct","status","optimality_proven",
                         "elapsed_wall_s","expanded_nodes","observed_rss_mb",
                         "distance_matrix_sha256"],path)
    seen=set(); out=[]
    for r in rows:
        name=r["instance"].strip()
        if name in seen:
            raise ValueError(f"Duplicate A* instance {name}: {path}")
        seen.add(name)
        n=to_int(r["n_cities"],"n_cities",path)
        cap=to_float(r["time_cap_s"],"time_cap_s",path)
        mem=to_float(r["memory_soft_limit_mb"],"memory_soft_limit_mb",path)
        gap=to_float(r["gap_pct"],"gap_pct",path)
        best=to_float(r["best_length"],"best_length",path)
        if name in REF_LENGTH:
            expected=(best-REF_LENGTH[name])/REF_LENGTH[name]*100
            if abs(expected-gap)>1e-4:
                raise ValueError(f"A* gap inconsistent for {name}: file={gap}, derived={expected}")
        proven=r["optimality_proven"].strip().lower()=="true"
        status=r["status"].strip().lower()
        if proven and abs(gap)>1e-6:
            raise ValueError(f"Proven optimal, but nonzero gap for {name}")
        if status == "optimality_proven" and not proven:
            raise ValueError(f"Contradictory A* status in {name}")
        if status not in {"optimality_proven","timeout","memory_limit","memory_limit_observed","no_solution","error"}:
            print(f"WARNING: unrecognized A* status {status} for {name}; treating as incomplete")
        if name in final_hashes and final_hashes[name] != r["distance_matrix_sha256"].strip():
            raise ValueError(f"Distance matrix mismatch between A* and metaheuristics for {name}")
        out.append({"instance":name,"n_cities":n,"status":status,"optimality_proven":proven,
                    "elapsed_wall_s":to_float(r["elapsed_wall_s"],"elapsed_wall_s",path),
                    "time_cap_s":cap,"gap_pct":gap,"best_length":best,
                    "expanded_nodes":to_int(r["expanded_nodes"],"expanded_nodes",path),
                    "observed_rss_mb":to_float(r["observed_rss_mb"],"observed_rss_mb",path),
                    "memory_soft_limit_mb":mem})
    return sorted(out,key=lambda x:(x["n_cities"],x["instance"]))


def astar_xaxis(ax, rr):
    x=np.arange(len(rr))
    ax.set_xticks(x)
    # ax.set_xticklabels([f"{r['instance']}\n$n={r['n_cities']}$" for r in rr],rotation=35,ha="right")
    ax.set_xticklabels([f"{r['instance']}" for r in rr], rotation=35, ha="center")
    ax.set_xlim(-0.55,len(rr)-0.45)
    ax.grid(axis="y",alpha=0.23,linewidth=0.65)
    ax.set_axisbelow(True)
    return x


def plot_astar(rr,outdir):
    x=np.arange(len(rr))
    passed=[i for i,r in enumerate(rr) if r["optimality_proven"]]
    notpassed=[i for i,r in enumerate(rr) if not r["optimality_proven"]]
    green="#19826d"; orange="#c16a36"
    fig,(a,b)=plt.subplots(1,2,figsize=(12.3,4.8),gridspec_kw={"width_ratios":[1.12,1]},sharex=True)
    caps=sorted(set(round(r["time_cap_s"],6) for r in rr))
    for j in passed:
        a.scatter(j,rr[j]["elapsed_wall_s"],marker="o",s=46,
                  facecolors=green,edgecolors="white",linewidth=0.65,zorder=4)
        b.scatter(j,rr[j]["gap_pct"],marker="o",s=46,
                  facecolors=green,edgecolors="white",linewidth=0.65,zorder=4)
    for j in notpassed:
        r=rr[j]
        # A timeout is right-censored for *time-to-optimality*, even though the solver terminated.
        a.scatter(j,r["time_cap_s"] if r["status"]=="timeout" else r["elapsed_wall_s"],
                  marker="^",s=62,facecolors="white",edgecolors=orange,
                  linewidth=1.45,zorder=5)
        b.scatter(j,r["gap_pct"],marker="^",s=62,facecolors="white",
                  edgecolors=orange,linewidth=1.45,zorder=5)
    for cap in caps:
        a.axhline(cap,ls="--",color="#888888",lw=1.0,zorder=0)
        if cap >= 10:
            a.text(len(rr)-0.53,cap*0.89,f"{cap:g} s cap",ha="right",va="top",fontsize=8.2,color="#555555")
    a.set_yscale("log")
    a.set_ylim(bottom=min(min(r["elapsed_wall_s"] for r in rr)*0.65,0.05),
               top=max(max(caps)*1.43,max(r["elapsed_wall_s"] for r in rr)*1.2))
    a.set_ylabel("Time to termination or censoring (s, log scale)")
    b.set_ylabel("Best feasible tour gap vs. reference (%)")
    b.set_ylim(bottom=-0.9)
    astar_xaxis(a,rr);astar_xaxis(b,rr)
    a.text(-0.08,1.05,"a",transform=a.transAxes,fontweight="bold",fontsize=13)
    b.text(-0.08,1.05,"b",transform=b.transAxes,fontweight="bold",fontsize=13)
    handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=green,
                    markeredgecolor="white",markersize=8,label="Optimality proven"),
             Line2D([0],[0],marker="^",color="none",markerfacecolor="white",
                    markeredgecolor=orange,markeredgewidth=1.5,markersize=8,
                    label="No proof by resource limit (censored)")]
    fig.legend(handles=handles,loc="upper center",ncol=2,frameon=False,bbox_to_anchor=(0.5,1.045))
    fig.subplots_adjust(left=0.078,right=0.99,top=0.86,bottom=0.27,wspace=0.26)
    save_figure(fig,outdir,"Fig_S_Astar_scaling_runtime_gap")

    # Optional diagnostic plot. RSS is sampled/observed process RSS; not necessarily peak usage.
    fig,(a,b)=plt.subplots(1,2,figsize=(12.3,4.4),sharex=True)
    for j,r in enumerate(rr):
        kw={"marker":"o" if r["optimality_proven"] else "^",
            "facecolors":green if r["optimality_proven"] else "white",
            "edgecolors":green if r["optimality_proven"] else orange,
            "linewidth":1.25,"s":56,"zorder":4}
        a.scatter(j,max(r["expanded_nodes"],1),**kw)
        b.scatter(j,r["observed_rss_mb"],**kw)
    a.set_yscale("log")
    a.set_ylabel("A* expanded nodes (log scale)")
    b.set_ylabel("Observed process RSS (MB)")
    for limit in sorted({r["memory_soft_limit_mb"] for r in rr}):
        b.axhline(limit,ls="--",lw=1.0,color="#888888")
    astar_xaxis(a,rr);astar_xaxis(b,rr)
    a.text(-0.08,1.05,"a",transform=a.transAxes,fontweight="bold",fontsize=13)
    b.text(-0.08,1.05,"b",transform=b.transAxes,fontweight="bold",fontsize=13)
    fig.legend(handles=handles,loc="upper center",ncol=2,frameon=False,bbox_to_anchor=(0.5,1.045))
    fig.subplots_adjust(left=0.083,right=0.99,top=0.85,bottom=0.28,wspace=0.28)
    save_figure(fig,outdir,"Fig_S_Astar_resource_diagnostics")


def main(argv=None):
    ap=argparse.ArgumentParser(description="Publication-quality TSP CPU benchmark and A* scaling figures")
    ap.add_argument("--root",type=Path,default=Path(__file__).resolve().parent / "TSPLIB/benchmark_results",
                    help="Folder with <instance>/budget_<B>/final_runs.csv (or one final_runs.csv)")
    ap.add_argument("--astar",type=Path,default=None,
                    help="A* CSV; default <root>/astar_scaling.csv")
    ap.add_argument("--out",type=Path,default=Path(__file__).resolve().parent / "SI_benchmark_figures_reproduced")
    ap.add_argument("--budget",type=int,default=1000000)
    ap.add_argument("--expected-runs",type=int,default=10)
    ap.add_argument("--m3-restarts",type=int,default=20)
    ap.add_argument("--allow-partial",action="store_true",help="Preview incomplete nine-instance data")
    ap.add_argument("--gap-ymax",type=float,default=700,help="Optional fixed y-axis max (%)")
    ap.add_argument("--audit-threshold",type=float,default=0.10,
                    help="Warn if observed time/reference differs by more than this fraction; default 0.10")
    args=ap.parse_args(argv)
    if args.expected_runs<2 or args.m3_restarts<1 or args.budget<1:
        ap.error("--expected-runs >= 2, --m3-restarts >= 1, --budget >= 1 required")
    root=args.root.expanduser().resolve()
    out=args.out.expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    astar=args.astar.expanduser().resolve() if args.astar is not None else (root.parent if root.is_file() else root)/"astar_scaling.csv"
    files=find_final_files(root,args.budget)
    cases=[case for case in ORDER if case in files]
    missing=[case for case in ORDER if case not in files]
    print("[INPUT] Final runs:")
    for case in cases:print(f"  {case:9s} -> {files[case]}")
    if missing:
        print(f"[WARNING] Missing instances ({len(missing)}): {', '.join(missing)}")
        if not args.allow_partial:
            raise SystemExit("Cannot create the formal nine-instance figure. Place all nine final_runs.csv "
                             "files under --root, or add --allow-partial for a labeled preview.")
    if not cases:raise SystemExit("No matching final_runs.csv found for chosen budget")
    stats,audit,hashes=summarize_final(files,args.expected_runs,args.m3_restarts)
    set_style()
    plot_meta(stats,out,cases,args.gap_ymax)
    plot_time_audit(audit,out,cases,args.audit_threshold)
    save_csv(stats,out/"metaheuristic_summary_mean_SD.csv")
    save_csv(audit,out/"walltime_audit_summary.csv")
    print("\n[SUMMARY] Mean +/- sample SD of best-so-far gap, in percent:")
    for case in cases:
        text=" | ".join(f"{algo} {next(r for r in stats if r['instance']==case and r['algorithm']==algo)['mean_gap_pct']:.3f}%"
                        for algo in ALGORITHMS)
        print(f"  {case:9s}: {text}")
    print("\n[TIME AUDIT] Mean observed/reference ratio:")
    for r in audit:
        marker=" !!" if abs(r["mean_wall_ratio"]-1)>args.audit_threshold else ""
        print(f"  {r['instance']:9s} {r['algorithm']:3s} : {r['mean_wall_ratio']:.3f}{marker}")
    if astar.exists():
        arows=parse_astar(astar,hashes)
        save_csv(arows,out/"astar_scaling_checked.csv")
        plot_astar(arows,out)
        print(f"\n[A*] {len(arows)} instances, {sum(r['optimality_proven'] for r in arows)} proven optimal; {astar}")
    else:
        print(f"\n[WARNING] A* CSV not found: {astar} -- A* plots skipped")
    (out/"FIGURE_NOTES.txt").write_text(
        "Figure: metaheuristic mean +/- sample SD of best-so-far reference gap (%), "
        f"{args.expected_runs} independent final runs per algorithm per TSPLIB instance. "
        "Lower SD ends below zero are truncated at zero for plotting; all SD values "
        "remain unmodified in metaheuristic_summary_mean_SD.csv. "
        "Horizontal marker offsets are solely for visual legibility; x tick labels give the true city counts. "
        f"M3: {args.m3_restarts} independent {args.budget}-proposal runs per replicate. "
        "Other metaheuristics: timed against calibrated M3 reference, so actual runtime "
        "may differ; consult walltime audit.\n\n"
        "Figure: A* scalability. Filled circles: solution optimality proven. "
        "Open triangles: not proven within time/resource limit; timeout markers in "
        "time plot are right-censored at the allowed time cap, not 'time to optimum'. "
        "The gap plotted for incomplete A* runs is the incumbent tour's gap relative "
        "to the known reference optimum, NOT an A* certificate or lower bound. "
        "Observed RSS is not necessarily peak RSS. City count alone does not determine hardness.\n",
        encoding="utf-8")
    print(f"\n[OK] Figures and CSVs saved in: {out}")

if __name__=="__main__":
    main()
