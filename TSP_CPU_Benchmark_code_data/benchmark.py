"""Unified TSP CPU benchmark, run with --stage check/calibrate/tune/final/report.
Read README.md before running. Only the config.json file needs editing.
"""
from __future__ import annotations
# Must set these environment variables before importing numpy/numba.
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import csv
import importlib.util
import itertools
import json
import platform
import statistics
import sys
import time
from pathlib import Path
import numpy as np
import psutil
import numba
from tsp_core import load_problem,tour_length,export_explicit_tsp
from algorithms import (
    fixed_m3_restarts,
    time_ga, time_ils, time_aco,
    time_astar, time_lkh
)
from compiled_solvers import warmup, _delta,_reverse

ROOT=Path(__file__).resolve().parent

def _load_config(path):
    config_path = Path(path).expanduser().resolve()
    c=json.loads(config_path.read_text(encoding="utf8"))
    def resolve_path(value):
        return str((config_path.parent / Path(value).expanduser()).resolve())
    c["instance"]=str(c.get("instance","att48"))
    c["data_dir"]=resolve_path(c.get("data_dir", "./TSPLIB"))
    c["params_root_dir"]=resolve_path(c.get("params_root_dir","./old_scan_results"))
    c["output_dir"]=resolve_path(c.get("output_dir","./benchmark_results"))
    c.setdefault("budget",1000000)
    c.setdefault("K",50)
    c.setdefault("run_seeds_start",100)
    c.setdefault("final_runs",30)
    c.setdefault("calibration_runs",5)
    c.setdefault("tune_runs",5)
    c.setdefault("memory_limit_mb",2048)
    c.setdefault("core_id",None)
    c.setdefault("algorithms",["M3","ILS","GA","Astar"])
    c.setdefault("astar_max_cities",29)
    c.setdefault("lkh_binary","")
    c.setdefault("original_python_file","")
    for key in ("original_python_file", "archived_m3_params_file", "explicit_file", "lkh_binary"):
        if c.get(key):
            c[key] = resolve_path(c[key])
    c.setdefault("steps_per_m3_reference",1)
    c.setdefault("m3_restarts",1)
    if int(c["m3_restarts"]) < 1 or int(c["m3_restarts"]) > 1000:
        raise ValueError("m3_restarts must be between 1 and 1000")
    c["budget"]=int(c["budget"])
    c["K"]=int(c["K"])
    if c["budget"]<=0 or c["K"]<2 or c["budget"]%c["K"]!=0:raise ValueError("budget must be positive and divisible by K")
    if int(c["steps_per_m3_reference"]) != 1:
        raise ValueError("steps_per_m3_reference must be 1 to preserve B proposals per M3 restart")
    return c


def _results_dir(c):
    p=Path(c["output_dir"])/c["instance"]/f"budget_{c['budget']}"
    p.mkdir(parents=True,exist_ok=True)
    return p


def _affinity(c):
    p=psutil.Process()
    available=p.cpu_affinity() if hasattr(p,"cpu_affinity") else None
    core=c.get("core_id")
    if core is not None:
        if available is None:raise RuntimeError("CPU affinity is unavailable through psutil on this OS")
        if int(core) not in available:
            raise ValueError(f"core_id={core} is not in the allowed CPU list {available}")
        p.cpu_affinity([int(core)])
    return available, p.cpu_affinity() if available is not None else None


def _metadata(c,p):
    vmem=psutil.virtual_memory()
    meta={"timestamp_local":time.strftime("%Y-%m-%d %H:%M:%S %z"),
          "platform":platform.platform(),"python":sys.version,"numpy":np.__version__,
          "numba":numba.__version__,"psutil":psutil.__version__,
          "logical_cpu_count":psutil.cpu_count(logical=True),
          "physical_cpu_count":psutil.cpu_count(logical=False),
          "cpu_model":platform.processor(),"affinity":psutil.Process().cpu_affinity() if hasattr(psutil.Process(),"cpu_affinity") else None,
          "ram_total_gb":round(vmem.total/2**30,2),"ram_available_gb":round(vmem.available/2**30,2),
          "workload":c,"distance_matrix_sha256":p.matrix_sha256,
          "distance_matrix_n":int(len(p.D)),"distance_matrix_bytes":int(p.D.nbytes),
          "input_file":str(p.source_file),"known_optimum":p.optimum}
    (_results_dir(c)/"environment.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf8")


def _param_path(c):
    name=c["instance"];b=c["budget"]
    root=Path(c["params_root_dir"])
    # User's original path: {root}/{name}/gridsearch_outputs_{name}_budget_{b}/M3/M3_{name}_fine_summary_{b}_+-0.5.csv
    return root/name/f"gridsearch_outputs_{name}_budget_{b}"/"M3"/f"M3_{name}_fine_summary_{b}_+-0.5.csv"


def _m3_params(c):
    if c.get("m3_params_override"):
        params=c["m3_params_override"]
        if params["T0"]<=params["T1"] or params["T1"]<=0:raise ValueError("T0 > T1 > 0")
        return {"T0":float(params["T0"]),"T1":float(params["T1"]),"K":c["K"],"source":"manual_override"}
    path=_param_path(c)
    # Original grid-search CSVs take precedence; the archive contains only the
    # temperatures actually recorded in the supplied calibration files.
    if not path.exists() and c.get("archived_m3_params_file"):
        archived = _read_json(Path(c["archived_m3_params_file"]))
        entry = archived.get(c["instance"], {}).get(str(c["budget"]))
        if entry is not None:
            if entry["K"] != c["K"] or entry["K"] * entry["L"] != c["budget"]:
                raise ValueError("Archived M3 parameters do not match K and budget")
            T0, T1 = float(entry["T0"]), float(entry["T1"])
            if not (T0 > T1 > 0):
                raise ValueError("Invalid archived M3 temperature pair")
            problem = load_problem(c["instance"], c["data_dir"],
                                   explicit_file=c.get("explicit_file"),
                                   known_optimum=c.get("known_optimum"))
            if problem.matrix_sha256 != entry["matrix_sha256"]:
                raise ValueError("Archived M3 parameters refer to a different distance matrix")
            return {"T0": T0, "T1": T1, "K": entry["K"],
                    "source": str(c["archived_m3_params_file"]) + "#" + c["instance"]}
    if not path.exists():
        raise FileNotFoundError(f"M3 parameter file not found: {path}\nSet params_root_dir or m3_params_override in config.json")
    with path.open("r",encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f);r=next(reader,None)
    if not r:raise ValueError(f"Empty CSV: {path}")
    K=int(float(r.get("K",c["K"])))
    L=int(float(r.get("L",c["budget"]//K)))
    if K*L!=c["budget"] or K!=c["K"]:
        raise ValueError(f"Stored parameters K={K}, L={L}, K*L={K*L} do not match the configured budget")
    T0,T1=float(r["T0"]),float(r["T1"])
    if not (T0>T1>0):raise ValueError("M3 temperatures must satisfy T0 > T1 > 0")
    return {"T0":T0,"T1":T1,"K":K,"source":str(path)}


def _read_json(path):
    if not path.is_file():raise FileNotFoundError(f"Missing {path}; run the preceding stage first")
    return json.loads(path.read_text(encoding="utf8"))


def _write_csv(path,rows):
    if not rows:return
    keys=list(rows[0])
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore")
        w.writeheader();w.writerows(rows)


def _check_original_loader(c,D):
    f=c.get("original_python_file")
    if not f:return "Historical parser comparison not configured (optional)"
    path=Path(f).expanduser().resolve()
    spec=importlib.util.spec_from_file_location("original_user_reference",str(path))
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    D0,_=mod.load_tsp_instance(c["instance"],c["data_dir"])
    if D0.shape != D.shape:
        raise ValueError("Historical and shared matrix dimensions differ")
    different=np.argwhere(D0!=D)
    if len(different):
        x,y=different[0]
        raise ValueError(f"Historical and shared matrices differ in {len(different)} entries; first: D0[{x},{y}]={D0[x,y]}, D[{x},{y}]={D[x,y]}。"
                         "Resolve the parser discrepancy before reusing historical tuning parameters.");
    return "Historical and shared distance matrices match entry by entry"


def do_check(c,p):
    print("[1] Compile Numba kernels and run internal checks (first compilation may take time)")
    warmup()
    print("[2] Verify M3 rule / 2-opt incremental delta")
    rg=np.random.default_rng(100)
    for _ in range(2000):
        n=len(p.D)
        t=rg.permutation(n).astype(np.int64)
        i=int(rg.integers(0,n));k=int(rg.integers(0,n-1))
        if k>=i:k+=1
        d=int(_delta(t,p.D,i,k))
        before=tour_length(t,p.D)
        _reverse(t,i,k)
        after=tour_length(t,p.D)
        if after-before!=d:raise AssertionError(f"2-opt delta differs from full recomputation: {after-before} != {d}")
    print("[3] Checked 2,000 random 2-opt deltas.")
    print("[4]",_check_original_loader(c,p.D))
    best=p.optimum if p.optimum is not None else "not provided"
    print(f"[5] instance={p.name} n={len(p.D)}, optimum={best}, SHA256={p.matrix_sha256[:20]}...")
    print("Do not compare gaps across versions if their distance matrices differ.")


def do_calibrate(c,p):
    par=_m3_params(c);out=_results_dir(c)
    warmup()
    runs=[]
    for j in range(int(c["calibration_runs"])):
        seed=810000+j
        res=fixed_m3_restarts(p.D,seed,c["budget"],par["T0"],par["T1"],par["K"],c["m3_restarts"])
        runs.append({"seed":seed,"elapsed_s":res.elapsed_s,"best_length":res.best_length,"operations":res.operations})
        print(f"M3 calibration {j+1}/{c['calibration_runs']}: {res.elapsed_s:.5f}s best={res.best_length}")
    duration=statistics.median(r["elapsed_s"] for r in runs)
    saved={"method":"M3", "budget_steps_per_restart":c["budget"],
           "m3_restarts":c["m3_restarts"],"total_m3_attempts":c["budget"]*c["m3_restarts"],
           "time_budget_seconds":duration,
           "calibration_runs":runs,"M3_params":par,"matrix_sha256":p.matrix_sha256}
    (out/"calibration.json").write_text(json.dumps(saved,ensure_ascii=False,indent=2),encoding="utf8")
    print(f"Calibrated wall-time budget: {duration:.5f}s (M3: {c['m3_restarts']} restarts x {c['budget']} attempts; median elapsed time)")
    if duration<0.20:
        print("WARNING: Budget below 0.2 s: scheduling noise may be substantial. Consider recalibration with more restarts.")


def _candidate_grid(method):
    if method=="GA":
        return [{"population":pop,"mutation":mut,"tournament":tour,"crossover":0.9,"elite":2}
                for pop,mut,tour in itertools.product((32,64),(.10,.30),(3,5))]
    if method=="ILS":
        return [{"stall_factor":v} for v in (3.,8.,16.)]
    if method == "ACO":
        return [
            {
                "ants": a,
                "alpha": 1,
                "beta": b,
                "rho": r,
                "candidate_size": 20,
                "local_factor": 2
            }
            for a, b, r in itertools.product(
                (8, 16),
                (2.0, 4.0),
                (0.10, 0.30)
            )
        ]
    raise ValueError(method)


def _run_method(method,c,p,seed,budget_sec,param,parM3,tsp_matrix_file=None):
    if method == "M3":
        return fixed_m3_restarts(p.D,seed,c["budget"],parM3["T0"],parM3["T1"],parM3["K"],c["m3_restarts"])
    if method in {"Sigmoid","Metropolis","TA"}:
        raise ValueError("Do not reuse M3 temperatures for other acceptance rules; tune them independently.")
    if method=="GA":return time_ga(p.D,seed,budget_sec,param,c["memory_limit_mb"])
    if method=="ILS":return time_ils(p.D,seed,budget_sec,param,c["memory_limit_mb"])
    if method=="Astar":return time_astar(p.D,budget_sec,c["memory_limit_mb"],c["astar_max_cities"])
    if method=="LKH":return time_lkh(p.D,seed,budget_sec,c.get("lkh_binary"),tsp_matrix_file,c["memory_limit_mb"])
    if method == "ACO":
        return time_aco(
            p.D,
            seed,
            budget_sec,
            param,
            c["memory_limit_mb"]
        )
    raise ValueError(f"Unknown method {method}")


def do_tune(c,p):
    out=_results_dir(c);cal=_read_json(out/"calibration.json")
    if cal["matrix_sha256"]!=p.matrix_sha256:raise ValueError("Calibration matrix differs from the current matrix")
    warmup()
    sec=float(cal["time_budget_seconds"])
    start=time.perf_counter()
    choices={};rows=[]
    for method in c["algorithms"]:
        if method not in ("GA","ILS","ACO"):continue
        print(f"Start {method} hyperparameter search: candidates={len(_candidate_grid(method))}")
        scored=[]
        for ci,params in enumerate(_candidate_grid(method)):
            gaps=[]
            for j in range(int(c["tune_runs"])):
                seed=51000+j
                r=_run_method(method,c,p,seed,sec,params,cal["M3_params"])
                gaps.append((r.best_length-p.optimum)/p.optimum if p.optimum else r.best_length)
            score=0.5*np.median(gaps)+0.5*np.quantile(gaps,0.9)
            entry={"method":method,"params":params,"score":float(score),"median":float(np.median(gaps)),
                   "q90":float(np.quantile(gaps,0.9)),"num_seeds":len(gaps)}
            scored.append(entry);rows.append({**{k:v for k,v in entry.items() if k!="params"},"params":json.dumps(params)})
            print(f"  {ci+1:02d} {params}: score={score:.6f}")
        scored.sort(key=lambda z:z["score"])
        choices[method]=scored[0]["params"]
        print(f"Selected {method}: {choices[method]}")
    (_results_dir(c)/"tuned_baselines.json").write_text(json.dumps({"chosen":choices,"all":rows,
       "training_seed_start":51000,"training_runs":c["tune_runs"],"time_budget_seconds":sec,
       "matrix_sha256":p.matrix_sha256},ensure_ascii=False,indent=2),encoding="utf8")
    _write_csv(out/"tuning_all_candidates.csv",rows)
    print(f"Tuning completed in {time.perf_counter()-start:.2f}s. Default training and final seeds are disjoint.")


def do_final(c,p):
    out=_results_dir(c)
    cal=_read_json(out/"calibration.json")
    tuned=_read_json(out/"tuned_baselines.json") if any(x in ("GA","ILS","ACO") for x in c["algorithms"]) else {"chosen":{}}
    if cal["matrix_sha256"]!=p.matrix_sha256 or tuned.get("matrix_sha256",p.matrix_sha256)!=p.matrix_sha256:
        raise ValueError("Matrix fingerprints differ; do not mix parameter sets")
    if cal.get("m3_restarts",1)!=c["m3_restarts"] or cal.get("budget_steps_per_restart",c["budget"])!=c["budget"]:
        raise ValueError("M3 restarts or budget changed; rerun calibrate and tune")
    if any(x in ("GA", "ILS", "ACO") for x in c["algorithms"]):
        if tuned["time_budget_seconds"] != cal["time_budget_seconds"]:
            raise ValueError("Tuning reference differs from calibration; rerun tune")
        if any(x not in tuned["chosen"] for x in c["algorithms"] if x in ("GA", "ILS", "ACO")):
            raise ValueError("Missing tuned baseline parameters; rerun tune")
    warmup()
    sec=float(cal["time_budget_seconds"])
    m3par=cal["M3_params"]
    if not np.isclose(m3par["T0"],_m3_params(c)["T0"]) or not np.isclose(m3par["T1"],_m3_params(c)["T1"]):
        raise ValueError("M3 parameters changed; rerun calibrate")
    tspmatrix=out/"same_distance_matrix_for_LKH.tsp"
    if "LKH" in c["algorithms"]:export_explicit_tsp(p.D,tspmatrix,name=p.name)
    rows=[]
    n=int(c["final_runs"])
    print(f"Start FINAL: algorithms={c['algorithms']}, runs={n}, time={sec:.6g}s, budget={c['budget']}")
    for replicate in range(n):
        seed=int(c["run_seeds_start"])+replicate
        # Interleaving mitigates drift in CPU temperature/load across algorithms.
        methods=list(c["algorithms"])
        methods=methods[replicate % len(methods):]+methods[:replicate % len(methods)]
        for method in methods:
            if method == "Astar" and replicate > 0:
                continue  # deterministic exact search: one run per instance and time limit is sufficient
            params=tuned["chosen"].get(method,{})
            cpu_st=time.process_time()
            res=_run_method(method,c,p,seed,sec,params,m3par,tsp_matrix_file=tspmatrix)
            cpu_elapsed=time.process_time()-cpu_st if method!="LKH" else None
            gap=100*(res.best_length-p.optimum)/p.optimum if res.best_length is not None and p.optimum else ""
            row={"instance":c["instance"],"n_cities":len(p.D),"algorithm":method,
                 "replicate":replicate,"seed":seed,"budget_steps_M3":c["budget"],
                 "reference_wall_budget_s":sec,"elapsed_wall_s":res.elapsed_s,
                 "elapsed_process_cpu_s":cpu_elapsed,"observed_process_rss_mb":res.peak_rss_mb,
                 "elapsed_over_reference_pct":100*(res.elapsed_s/sec-1) if sec>0 else "",
                 "m3_restarts":c["m3_restarts"] if method=="M3" else "",
                 "status":res.status,"proven_optimal":res.completed,
                 "best_length":res.best_length if res.best_length is not None else "",
                 "best_gap_pct":gap,"operation_count":res.operations,
                 "parameters":json.dumps(params,sort_keys=True),
                 "matrix_sha256":p.matrix_sha256,"extra":json.dumps(res.extra,sort_keys=True)}
            rows.append(row)
            _write_csv(out/"final_runs.csv",rows)
            # Recover tours for auditing; disabled by default because can generate many files.
            if bool(c.get("save_tour_files",False)) and res.best_tour is not None:
                tour_dir=out/"final_tours";tour_dir.mkdir(exist_ok=True)
                np.save(tour_dir/f"{method}_seed_{seed}.npy",res.best_tour)
            print(f"run {replicate+1:3}/{n}, {method:8s}, time={res.elapsed_s:.4f}s, "
                  f"gap={gap if gap!='' else 'NA'}, status={res.status}")
    do_report(c,p)


def do_report(c,p):
    path=_results_dir(c)/"final_runs.csv"
    if not path.is_file():
        print("Missing final_runs.csv; run --stage final first");return
    with path.open("r",newline="",encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
    out=[]
    for method in c["algorithms"]:
        rr=[r for r in rows if r["algorithm"]==method]
        success=[r for r in rr if r["best_gap_pct"]!=""]
        gg=np.array([float(r["best_gap_pct"]) for r in success]) if success else np.empty(0)
        tt=np.array([float(r["elapsed_wall_s"]) for r in rr]) if rr else np.empty(0)
        output={"method":method,"rows":len(rr),"feasible_runs":len(success),
                "median_gap_pct":float(np.median(gg)) if len(gg) else "",
                "q90_gap_pct":float(np.quantile(gg,.9)) if len(gg) else "",
                "best_gap_pct":float(np.min(gg)) if len(gg) else "",
                "mean_wall_s":float(np.mean(tt)) if len(tt) else "",
                "std_wall_s":float(np.std(tt)) if len(tt) else "",
                "optimality_proven_runs":sum(str(r["proven_optimal"]).lower()=="true" for r in rr),
                "statuses":";".join(sorted(set(r["status"] for r in rr)))}
        out.append(output)
    _write_csv(_results_dir(c)/"summary.csv",out)
    print("\n======== FINAL SUMMARY ========")
    for r in out:print(r)


def main():
    ap=argparse.ArgumentParser(description="TSP traditional CPU baseline benchmark")
    ap.add_argument("--config",default=str(ROOT/"config.json"))
    ap.add_argument("--instance",help="Override the configured instance, e.g. att48")
    ap.add_argument("--budget",type=int,help="Override the number of proposals per M3 restart")
    ap.add_argument("--stage",required=True,choices=["check","calibrate","tune","final","report"])
    a=ap.parse_args();c=_load_config(a.config)
    if a.instance: c["instance"]=a.instance
    if a.budget is not None:
        c["budget"]=a.budget
        if c["budget"]<=0 or c["budget"]%c["K"]!=0:
            raise ValueError("--budget must be positive and divisible by K")
    available,assigned=_affinity(c)
    print(f"CPU affinity: {assigned}; originally available logical CPUs: {available}")
    p=load_problem(c["instance"],c["data_dir"],
                   explicit_file=c.get("explicit_file"), known_optimum=c.get("known_optimum"))
    _metadata(c,p)
    if a.stage=="check":do_check(c,p)
    elif a.stage=="calibrate":do_calibrate(c,p)
    elif a.stage=="tune":do_tune(c,p)
    elif a.stage=="final":do_final(c,p)
    else:do_report(c,p)

if __name__=="__main__":main()
