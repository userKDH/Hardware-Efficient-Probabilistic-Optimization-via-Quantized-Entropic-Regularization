"""Dedicated exact-search study, separate from the M3-time-matched heuristic study."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from benchmark import ROOT,_load_config,_affinity
from algorithms import time_astar
from tsp_core import load_problem


def main():
    ap=argparse.ArgumentParser(description="Exact A* scaling with time and resource limits")
    ap.add_argument("--config",default=str(ROOT/"config.json"))
    ap.add_argument("--instances",nargs="+",default=["burma14","ulysses16","gr17","ulysses22","gr24","fri26","bays29","att48","kroA100"])
    ap.add_argument("--seconds",type=float,default=60.0)
    ap.add_argument("--memory-mb",type=float,default=2048)
    ap.add_argument("--max-cities",type=int,default=100)
    args=ap.parse_args()
    if args.seconds<=0:raise ValueError("--seconds must be positive")
    c=_load_config(args.config)
    _affinity(c)
    rows=[]
    out=Path(c["output_dir"])/"astar_scaling.csv"
    out.parent.mkdir(parents=True,exist_ok=True)
    for instance in args.instances:
        problem=load_problem(instance,c["data_dir"])
        r=time_astar(problem.D,args.seconds,args.memory_mb,args.max_cities)
        gap=(100*(r.best_length-problem.optimum)/problem.optimum if r.best_length is not None and problem.optimum else "")
        row={"instance":instance,"n_cities":len(problem.D),"distance_matrix_sha256":problem.matrix_sha256,
             "time_cap_s":args.seconds,"memory_soft_limit_mb":args.memory_mb,
             "best_length":r.best_length if r.best_length is not None else "",
             "gap_pct":gap,"status":r.status,"optimality_proven":r.completed,
             "elapsed_wall_s":r.elapsed_s,"expanded_nodes":r.operations,
             "observed_rss_mb":r.peak_rss_mb,"details_json":json.dumps(r.extra)}
        rows.append(row)
        print(f"{instance:12s} n={len(problem.D):4d} {r.status:28s} gap={gap} time={r.elapsed_s:.3f}s")
        with out.open("w",newline="",encoding="utf-8-sig") as f:
            wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
    print(f"Saved {out}")

if __name__=="__main__":main()
