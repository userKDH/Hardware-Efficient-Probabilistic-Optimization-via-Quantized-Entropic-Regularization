"""Uniform outcome object, budgeted algorithm adapters, an admissible A* and optional LKH-3."""
from __future__ import annotations
from dataclasses import dataclass,field
from functools import lru_cache
from pathlib import Path
import heapq
import math
import os
import subprocess
import tempfile
import time
import numpy as np
import psutil
from compiled_solvers import (anneal, ils_init, ils_chunk, ga_init, ga_chunk,
                              aco_seed_and_nearest, aco_build_ant,
                              aco_improve_best_ant, aco_pheromone_update)
from tsp_core import tour_length,validate_tour,export_explicit_tsp

@dataclass
class Result:
    method: str
    best_length: int|None
    best_tour: np.ndarray|None
    elapsed_s: float
    status: str="ok"
    completed: bool=False
    operations: int=0
    peak_rss_mb: float=0.0
    extra:dict=field(default_factory=dict)


def _rss():
    """Observed resident memory of the current process (not an exact per-run peak)."""
    return psutil.Process(os.getpid()).memory_info().rss/(1024*1024)


def fixed_anneal(D,seed,steps,T0,T1,K=50,method="M3"):
    rules={"M3":0,"Sigmoid":1,"Metropolis":2,"TA":3}
    if method not in rules: raise ValueError(method)
    st=time.perf_counter()
    best,t,attempt,accept,mid,improv=anneal(D,int(seed),int(steps),float(T0),float(T1),int(K),rules[method])
    elapsed=time.perf_counter()-st
    out=Result(method,int(best),np.asarray(t),elapsed,operations=int(attempt),peak_rss_mb=_rss(),completed=False,
               extra={"accepted":int(accept),"middle_band_attempts":int(mid),"record_improvements":int(improv)})
    check_result(out,D)
    return out


def fixed_m3_restarts(D, seed, steps, T0, T1, K, restarts=1):
    """Optional CPU-only multistart protocol: independent <=steps M3 runs.

    This is NOT the original one-run Fig.2c protocol when restarts > 1.
    It should be described separately, including total attempts = steps*restarts.
    """
    count = int(restarts)
    if count < 1:
        raise ValueError("restarts must be >=1")
    start = time.perf_counter()
    best = None
    total_acc = total_mid = total_imp = 0
    best_tour = None
    for j in range(count):
        sub_seed = (int(seed) + j * 1000003) % (2**31-1)
        r = fixed_anneal(D, sub_seed, steps, T0, T1, K, "M3")
        total_acc += r.extra["accepted"]
        total_mid += r.extra["middle_band_attempts"]
        total_imp += r.extra["record_improvements"]
        if best is None or r.best_length < best:
            best = r.best_length
            best_tour = r.best_tour.copy()
    out = Result("M3", int(best), best_tour, time.perf_counter()-start,
                 operations=int(steps)*count, peak_rss_mb=_rss(),
                 extra={"restarts":count, "accepted":total_acc,
                        "middle_band_attempts":total_mid,
                        "record_improvements":total_imp})
    check_result(out,D)
    return out


def time_ils(D,seed,seconds,params,memory_mb=0):
    st=time.perf_counter();limit=st+seconds
    t,bt,e,be=ils_init(D,int(seed))
    stall=0;tries=0;kicks=0;status="ok"
    stall_limit=max(1,int(float(params.get("stall_factor",6.0))*len(D)))
    rss=_rss(); next_rss_check=st+0.05
    # Numba core: batch of 256 proposals; check timer after every batch.
    while time.perf_counter()<limit:
        t,bt,e,be,stall,moves,k=ils_chunk(D,t,bt,e,be,stall,256,stall_limit)
        tries+=int(moves);kicks+=int(k)
        now=time.perf_counter()
        if now>=next_rss_check:
            rss=max(rss,_rss())
            next_rss_check=now+0.05
            if memory_mb and rss>memory_mb:
                status="memory_limit_observed";break
    rss=max(rss,_rss())
    result=Result("ILS",int(be),bt,time.perf_counter()-st,status=status,
                  completed=False,operations=tries,peak_rss_mb=rss,
                  extra={"kicks":kicks,"stall_factor":params.get("stall_factor",6.)})
    check_result(result,D);return result

def time_ga(D,seed,seconds,params,memory_mb=0):
    st=time.perf_counter();limit=st+seconds
    pop_size=int(params.get("population",64))
    cross=float(params.get("crossover",0.90));mut=float(params.get("mutation",0.2))
    elite=int(params.get("elite",2));tourn=int(params.get("tournament",3))
    if not (4<=pop_size<=512 and 1<=elite<pop_size and 2<=tourn<=pop_size and
            0<=cross<=1 and 0<=mut<=1):raise ValueError("Invalid GA parameters")
    pop,lengths,bt,be=ga_init(D,int(seed),pop_size)
    evaluations=pop_size;gens=0;status="ok"
    rss=_rss();next_rss_check=st+0.05
    # Complete one whole generation at a time. Measured overshoot is reported.
    while time.perf_counter()<limit:
        pop,lengths,bt,be,ops=ga_chunk(D,pop,lengths,bt,be,1,cross,mut,elite,tourn)
        evaluations+=int(ops);gens+=1
        now=time.perf_counter()
        if now>=next_rss_check:
            rss=max(rss,_rss())
            next_rss_check=now+0.05
            if memory_mb and rss>memory_mb:
                status="memory_limit_observed";break
    rss=max(rss,_rss())
    result=Result("GA",int(be),bt,time.perf_counter()-st,status=status,
                  completed=False,operations=evaluations,peak_rss_mb=rss,
                  extra={"generations":gens})
    check_result(result,D);return result

def time_aco(D, seed, seconds, params, memory_mb=0):
    """Single-core, time-limited MMAS-inspired ACO with nearest-neighbor
    candidate lists and a fixed-length 2-opt search on the iteration-best ant.
    Count neighbor preprocessing, construction, improvement and pheromone update
    within the timer. Check the deadline after EACH ant construction.
    """
    start = time.perf_counter()
    deadline = start + float(seconds)
    n = len(D)
    ants = int(params.get("ants", 16))
    alpha = int(params.get("alpha", 1))
    beta = float(params.get("beta", 3.0))
    rho = float(params.get("rho", 0.2))
    candidate_size = min(n-1, int(params.get("candidate_size", 20)))
    local_factor = int(params.get("local_factor", 2))
    if not (ants >= 1 and alpha in (1, 2) and 0 < rho < 1 and
            0.1 <= beta <= 10 and candidate_size >= 1 and local_factor >= 0):
        raise ValueError("ACO parameters outside the supported range")

    # ACO-specific preprocessing is inside the wall-clock budget.
    # Never assume the diagonal is the first sorted entry: distinct cities
    # can also have zero distance (or tied distances). Explicitly omit self.
    ordered = np.argsort(D, axis=1, kind="stable")
    candidate = np.empty((n, candidate_size), dtype=np.int64)
    for i in range(n):
        candidate[i, :] = ordered[i, ordered[i, :] != i][:candidate_size]
    candidate = np.ascontiguousarray(candidate)
    eta = np.ascontiguousarray(1.0 / np.maximum(D, 1).astype(np.float64)**beta)
    best_tour, best = aco_seed_and_nearest(D, int(seed))
    tau = np.full((n,n), 1.0/(rho*max(1,int(best))), dtype=np.float64)
    iterations = 0
    constructed = 0
    improved_moves = 0
    local_attempts = 0
    gen_best = None
    gen_best_tour = None
    ants_in_gen = 0
    status = "ok"
    peak = _rss()

    while time.perf_counter() < deadline:
        candidate_tour, candidate_cost = aco_build_ant(D, tau, eta, candidate, alpha)
        constructed += 1
        ants_in_gen += 1
        if candidate_cost < best:
            best = candidate_cost
            best_tour = candidate_tour.copy()
        if gen_best is None or candidate_cost < gen_best:
            gen_best = candidate_cost
            gen_best_tour = candidate_tour.copy()

        if ants_in_gen == ants:
            # Complete one colony generation. Apply same 2-opt delta/reversal
            # primitives that ILS and M3 use. Work counts within time budget.
            attempts = local_factor*n
            if attempts:
                gen_best_tour, gen_best, improved = aco_improve_best_ant(
                    D, gen_best_tour, int(gen_best), attempts)
                local_attempts += attempts
                improved_moves += int(improved)
            if gen_best < best:
                best = gen_best
                best_tour = gen_best_tour.copy()
            aco_pheromone_update(tau, best_tour, int(best), rho)
            iterations += 1
            ants_in_gen = 0
            gen_best = None
            gen_best_tour = None
        # Observational soft limit: this does not forcibly cap OS memory.
        if memory_mb and (constructed % 4 == 0):
            peak = max(peak, _rss())
            if peak > memory_mb:
                status = "memory_limit_observed"
                break

    # A partially completed colony is still an anytime solver: tours built
    # before the deadline contribute to its incumbent. Its pheromone update
    # is not performed until the generation completes.
    peak = max(peak, _rss())
    output = Result("ACO", int(best), best_tour, time.perf_counter()-start,
        status=status, operations=int(constructed), peak_rss_mb=peak,
        extra={"variant":"MMAS_inspired_candidate_list_plus_iteration_best_2opt",
               "ants":ants, "alpha":alpha, "beta":beta, "rho":rho,
               "candidate_size":candidate_size,"local_factor":local_factor,
               "generations":iterations,"complete_tours":constructed,
               "partial_generation_ants":ants_in_gen,
               "local_2opt_attempts":local_attempts,
               "local_2opt_improvements":improved_moves})
    check_result(output, D)
    return output


def _nearest_neighbor(D):
    n=len(D);tour=[0];unused=set(range(1,n))
    while unused:
        cur=tour[-1];v=min(unused,key=lambda j:(int(D[cur,j]),j))
        tour.append(v);unused.remove(v)
    return np.asarray(tour,dtype=np.int64)


def time_astar(D,seconds,memory_mb=2048,max_cities=29):
    """Optimal A*/DP-state search (subset,last) with admissible MST lower bound.

    Immutable parent-node records avoid a subtle bug: the cheapest-known parent
    of a DP state can change AFTER a child was generated. A mutable global
    parent-state table can then reconstruct a path inconsistent with its g score.
    """
    n=len(D)
    if n>max_cities:
        return Result("Astar",None,None,0.,status=f"skipped_n_gt_{max_cities}")
    st=time.perf_counter();limit=st+seconds
    first=_nearest_neighbor(D)
    inc=int(tour_length(first,D));best_t=first.copy()
    allmask=(1<<(n-1))-1
    d=D.tolist()
    @lru_cache(maxsize=5000)
    def mst(mask):
        if not mask:return 0
        vs=[j+1 for j in range(n-1) if mask & (1<<j)]
        if len(vs)<=1:return 0
        others=set(vs[1:]);dist={j:int(d[vs[0]][j]) for j in others}
        weight=0
        while others:
            u=min(others,key=lambda j:dist[j]);weight+=dist[u]
            others.remove(u)
            for v in others:
                w=d[u][v]
                if w<dist[v]:dist[v]=w
        return weight

    @lru_cache(maxsize=100000)
    def bound(mask,last):
        if mask==0:return int(d[last][0])
        m1=10**30;m2=10**30
        for j in range(1,n):
            if (mask>>(j-1))&1:
                if d[last][j]<m1:m1=d[last][j]
                if d[0][j]<m2:m2=d[0][j]
        return mst(mask)+m1+m2

    # Every queued node holds a unique immutable path record. State-best-g is
    # only for pruning and never used to reconstruct a previously found route.
    records=[(0,-1)]  # (last_city,parent_record_id), root city 0
    heap=[(bound(allmask,0),0,allmask,0,0)]  # (f,g,remaining,last,record_id)
    gbest={(allmask,0):0}
    expanded=0;generated=1;status="ok";proven=False
    nearest={i:sorted(range(1,n),key=lambda j:(d[i][j],j)) for i in range(n)}
    peak=_rss()
    while heap:
        if (expanded & 31)==0:
            if time.perf_counter()>=limit:status="timeout";break
            peak=max(peak,_rss())
            if memory_mb and peak>memory_mb:status="memory_limit_observed";break
        f,g,mask,last,record_id=heapq.heappop(heap)
        if gbest.get((mask,last))!=g:continue
        if f>=inc:
            proven=True;break
        expanded+=1
        if mask==0:
            candidate=g+int(d[last][0])
            if candidate<inc:
                route=[];k=record_id
                while k!=-1:
                    node_city,parent=records[k]
                    route.append(node_city);k=parent
                route.reverse()
                inc=candidate
                best_t=np.asarray(route,dtype=np.int64)
            continue
        for v in nearest[last]:
            bit=1<<(v-1)
            if not (mask&bit):continue
            newmask=mask^bit
            ng=g+int(d[last][v])
            if ng>=inc:continue
            newf=ng+bound(newmask,v)
            if newf>=inc:continue
            key=(newmask,v)
            if ng<gbest.get(key,10**30):
                gbest[key]=ng
                child_id=len(records)
                records.append((v,record_id))
                heapq.heappush(heap,(newf,ng,newmask,v,child_id))
                generated+=1
    else:
        proven=True
    result=Result("Astar",inc,best_t,time.perf_counter()-st,
       status="optimality_proven" if proven else status,completed=proven,
       operations=expanded,peak_rss_mb=max(peak,_rss()),
       extra={"generated_states":generated,"frontier_size":len(heap),
              "incumbent_length":inc,"immutable_path_records":len(records),
              "mst_cache_size":mst.cache_info().currsize,
              "states_stored":len(gbest)})
    check_result(result,D)
    return result

def _parse_lkh_tour(path,n):
    if not path.is_file():return None
    lines=path.read_text(encoding="utf8",errors="replace").splitlines()
    try: i=next(i for i,line in enumerate(lines) if line.strip()=="TOUR_SECTION")+1
    except StopIteration:return None
    seq=[]
    for line in lines[i:]:
        for item in line.split():
            if item=="-1" or item.upper()=="EOF":break
            seq.append(int(item)-1)
        if "-1" in line or "EOF" in line.upper():break
    if len(seq)!=n:return None
    return np.asarray(seq,dtype=np.int64)


def time_lkh(D,seed,seconds,lkh_binary,tsp_matrix_file,mem_mb=2048):
    """Optional LKH executable; compiled LKH NOT bundled. Prebuilt input matrix outside timer.
    OUTPUT_TOUR_FILE is written whenever a better tour is found by supported LKH versions.
    External process startup/reading and LKH's own setup ARE charged against the budget.
    """
    if not lkh_binary:return Result("LKH",None,None,0,status="skipped_no_executable")
    exe=Path(lkh_binary).expanduser().resolve()
    if not exe.is_file():raise FileNotFoundError(f"LKH executable not found: {exe}")
    with tempfile.TemporaryDirectory(prefix="tsp_lkh_") as td:
        par=Path(td)/"run.par";tourfile=Path(td)/"best.tour"
        par.write_text(f"PROBLEM_FILE = {Path(tsp_matrix_file).resolve()}\nRUNS = 999999\nSEED = {int(seed)+1}\n"
                       f"TOTAL_TIME_LIMIT = {float(seconds):.8f}\nTIME_LIMIT = {float(seconds):.8f}\n"
                       f"OUTPUT_TOUR_FILE = {tourfile}\nTRACE_LEVEL = 0\nSTOP_AT_OPTIMUM = NO\n",encoding="utf8")
        st=time.perf_counter();status="ok"
        proc=subprocess.Popen([str(exe),str(par)],cwd=td,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        p=psutil.Process(proc.pid)
        peak=0.0
        while proc.poll() is None and time.perf_counter()-st<seconds:
            try:peak=max(peak,p.memory_info().rss/(1024*1024))
            except psutil.Error:pass
            if mem_mb and peak>mem_mb:status="memory_limit_observed";break
            time.sleep(min(0.01,max(0.001,seconds/50)))
        if proc.poll() is None:
            proc.kill();proc.communicate()
            if status=="ok":status="time_limit"
        else:
            err=proc.communicate()[1]
            if proc.returncode not in (0,None):status=f"exit_{proc.returncode}:{err[:250].decode(errors='replace')}"
        tour=_parse_lkh_tour(tourfile,len(D))
        best=tour_length(tour,D) if tour is not None else None
        elapsed=time.perf_counter()-st
        result=Result("LKH",best,tour,elapsed,status=status,completed=False,
                      operations=0,peak_rss_mb=peak)
        if tour is not None:check_result(result,D)
        else:result.status=f"{status};no_tour_file"
        return result


def check_result(result,D):
    if result.best_tour is None:return
    validate_tour(result.best_tour,len(D))
    actual=tour_length(result.best_tour,D)
    if actual!=result.best_length:
        raise AssertionError(f"{result.method} result mismatch: recorded={result.best_length}, recomputed tour length={actual}")
