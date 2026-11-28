"""Standalone replacement for the final-repeat portion of the original M3 program.

Independent of CPU cross-family wall-clock budgets. For each old grid-search
budget, reads the best temperature pair and runs 100 fresh test seeds.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
from benchmark import ROOT, _load_config, _m3_params, _check_original_loader, _affinity
from compiled_solvers import warmup
from algorithms import fixed_anneal
from tsp_core import load_problem


def main():
    ap=argparse.ArgumentParser(description="Standalone fixed-step M3 runs with previously tuned parameters")
    ap.add_argument("--config",default=str(ROOT/"config.json"))
    ap.add_argument("--instance",default=None)
    ap.add_argument("--budgets",nargs="+",type=int,
                    default=[1000,3000,10000,30000,100000,300000,1000000])
    ap.add_argument("--runs",type=int,default=100)
    ap.add_argument("--seed-start",type=int,default=100)
    args=ap.parse_args()
    c=_load_config(args.config)
    if args.instance:c["instance"]=args.instance
    _affinity(c)
    p=load_problem(c["instance"],c["data_dir"],known_optimum=c.get("known_optimum"))
    print(_check_original_loader(c,p.D))
    warmup()
    root=Path(c["output_dir"])/"M3_fixed_steps"/c["instance"]
    root.mkdir(parents=True,exist_ok=True)
    for b in args.budgets:
        if b<=0 or b%c["K"]:raise ValueError(f"Invalid budget={b}")
        cc=dict(c);cc["budget"]=int(b)
        par=_m3_params(cc)
        rows=[]
        for s in range(args.seed_start,args.seed_start+args.runs):
            r=fixed_anneal(p.D,s,b,par["T0"],par["T1"],par["K"],"M3")
            rows.append({"instance":c["instance"],"algorithm":"M3",
                         "seed":s,"budget":b,"K":par["K"],"L":b//par["K"],
                         "T0":par["T0"],"T1":par["T1"],
                         "best_length":r.best_length,
                         "gap_ratio":(r.best_length-p.optimum)/p.optimum if p.optimum else "",
                         "gap_pct":100*(r.best_length-p.optimum)/p.optimum if p.optimum else "",
                         "elapsed_wall_s":r.elapsed_s,"operations":r.operations,
                         "matrix_sha256":p.matrix_sha256,"params_source":par["source"]})
        out=root/f"M3_{c['instance']}_final_runs_{b}.csv"
        with out.open("w",newline="",encoding="utf-8-sig") as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
        print(f"done: {len(rows)} runs, B={b}, saved {out}")

if __name__=="__main__":main()
