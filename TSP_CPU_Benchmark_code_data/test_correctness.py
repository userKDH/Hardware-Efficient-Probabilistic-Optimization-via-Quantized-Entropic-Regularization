"""Run: python test_correctness.py. No user TSPLIB files needed."""
from __future__ import annotations
import itertools
import math
from pathlib import Path
import tempfile
import numpy as np
from compiled_solvers import warmup, _delta, _reverse, anneal, _ox
from algorithms import fixed_m3_restarts, time_astar, time_ga, time_ils
from tsp_core import tour_length, export_explicit_tsp, load_problem


def brute_force(D):
    n = len(D)
    best = 10**20
    for path in itertools.permutations(range(1,n)):
        t = (0,)+path
        e = sum(int(D[t[i],t[(i+1)%n]]) for i in range(n))
        if e < best: best = e
    return best


def main():
    warmup()
    r = np.random.default_rng(7319)
    for n in [5,6,8,12,29]:
        pts = r.uniform(0,100,(n,2))
        D = np.ascontiguousarray(np.floor(np.sqrt(np.sum((pts[:,None,:]-pts[None,:,:])**2,axis=2)) + 0.5).astype(np.int64))
        for _ in range(200):
            tour=r.permutation(n).astype(np.int64)
            i=int(r.integers(0,n)); k=int(r.integers(0,n-1))
            if k>=i:k+=1
            old=tour_length(tour,D)
            d=int(_delta(tour,D,i,k))
            _reverse(tour,i,k)
            assert tour_length(tour,D)==old+d
        best,t,steps,*_ = anneal(D,42,10000,100.,1.,50,0)
        assert best == tour_length(t,D) and steps==10000
        assert math.isclose(math.log(3),1.0986122886681098)
        ils=time_ils(D,42,.02,{"stall_factor":3})
        ga=time_ga(D,42,.02,{"population":32,"mutation":.3,"elite":2,"tournament":3,"crossover":.9})
        for x in [ils,ga]:assert x.best_length==tour_length(x.best_tour,D)
        # Parser roundtrip; all solvers subsequently consume exactly this D.
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/f"test{n}.tsp"
            export_explicit_tsp(D,path)
            v=load_problem(f"test{n}",td,explicit_file=path)
            assert np.array_equal(v.D,D)
        print(f"n={n}: 2-opt, M3, ILS, GA, FULL_MATRIX pass")
    for n in [5,6,7,8,9]:
        for repeat in range(3):
            pts=r.integers(0,50,(n,2))
            D=np.ascontiguousarray(np.floor(np.sqrt(np.sum((pts[:,None,:]-pts[None,:,:])**2,axis=2))+0.5).astype(np.int64))
            exact=brute_force(D)
            res=time_astar(D,10.0,memory_mb=1024,max_cities=12)
            assert res.status=="optimality_proven",(n,repeat,res.status,res.extra)
            assert res.best_length==exact, (n,repeat,exact,res.best_length)
        print(f"n={n}: A* equals exhaustive optimum (3 independent cases)")
    print("ALL TESTS PASSED")

if __name__=="__main__":main()
