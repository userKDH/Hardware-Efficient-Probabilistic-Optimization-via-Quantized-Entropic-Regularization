"""Numba-compiled single-core implementations. All kernels use identical D and 2-opt helpers."""
from __future__ import annotations
import math
import numpy as np
from numba import njit

@njit(cache=True)
def _len(t,D):
    total=0
    n=len(t)
    for a in range(n): total+=D[t[a],t[(a+1)%n]]
    return total

@njit(cache=True)
def _delta(t,D,i,k):
    if i>k: i,k=k,i
    n=len(t)
    if k==i+1 or (i==0 and k==n-1):return 0
    a=t[i];b=t[i+1];c=t[k];d=t[(k+1)%n]
    return D[a,c]+D[b,d]-D[a,b]-D[c,d]

@njit(cache=True)
def _reverse(t,i,k):
    if i>k:i,k=k,i
    if k==i+1 or (i==0 and k==len(t)-1):return
    lo=i+1; hi=k
    while lo<hi:
        t[lo],t[hi]=t[hi],t[lo]
        lo+=1;hi-=1

@njit(cache=True)
def anneal(D,seed,steps,T0,T1,K,rule):
    """rule 0=M3, 1=sigmoid/Barker, 2=Metropolis, 3=threshold accepting.
    M3 uses a fair coin for -T ln(3) <= delta <= T ln(3).
    The original CPU implementation includes both boundary points in this band.
    Only this band consumes an acceptance random variate.
    Invalid 2-opt cut pairs still count as attempts, as in the original upload.
    """
    np.random.seed(seed)
    n=len(D)
    t=np.random.permutation(n).astype(np.int64)
    e=_len(t,D)
    best=e
    best_t=t.copy()
    alpha=(T1/T0)**(1.0/(K-1))
    attempts=0; accepted=0; mid=0; improvements=0
    for s in range(steps):
        level=min(K-1,(s*K)//steps)
        T=T0*alpha**level
        i=np.random.randint(0,n)
        k=np.random.randint(0,n-1)
        if k>=i:k+=1
        d=_delta(t,D,i,k)
        accept=False
        if rule==0:
            thr=T*1.0986122886681098
            if d< -thr:accept=True
            elif d<=thr:
                mid+=1
                accept=np.random.random()<0.5
        elif rule==1:
            z=d/T
            if z>40.:accept=False
            elif z < -40.:accept=True
            else:accept=np.random.random() < (1.0/(1.0+math.exp(z)))
        elif rule==2:
            if d<=0:accept=True
            else:accept=np.random.random()<math.exp(-d/T)
        elif rule==3:
            accept=(d<=T)  # For TA, T0/T1 mean threshold0/threshold1, not temperature.
        else:raise ValueError("unknown rule")
        attempts+=1
        if accept:
            accepted+=1
            _reverse(t,i,k)
            e+=d
            if e<best:
                best=e;best_t=t.copy();improvements+=1
    return best,best_t,attempts,accepted,mid,improvements

@njit(cache=True)
def _kick_double_bridge(t):
    """Four-cut double-bridge kick; O(n), used when the search stagnates."""
    n=len(t)
    if n<8:
        for z in range(3):
            i=np.random.randint(0,n);k=np.random.randint(0,n-1)
            if k>=i:k+=1
            _reverse(t,i,k)
        return
    cuts=np.empty(4,dtype=np.int64)
    for z in range(4):
        val=np.random.randint(1,n)
        while True:
            ok=True
            for q in range(z):
                if cuts[q]==val:ok=False;break
            if ok:break
            val=np.random.randint(1,n)
        cuts[z]=val
    cuts.sort()
    a,b,c,d=cuts[0],cuts[1],cuts[2],cuts[3]
    new_t=np.empty(n,dtype=np.int64)
    p=0
    for start,end in ((0,a),(c,d),(b,c),(a,b),(d,n)):
        for j in range(start,end):new_t[p]=t[j];p+=1
    for j in range(n):t[j]=new_t[j]

@njit(cache=True)
def ils_init(D,seed):
    np.random.seed(seed)
    t=np.random.permutation(len(D)).astype(np.int64)
    e=_len(t,D)
    return t,t.copy(),e,e

@njit(cache=True)
def ils_chunk(D,t,best_t,e,best,stall,steps,stall_limit):
    """ILS-style randomized first-improvement 2-opt, followed by double-bridge kicks."""
    n=len(D)
    tries=0;kicks=0
    for z in range(steps):
        i=np.random.randint(0,n);k=np.random.randint(0,n-1)
        if k>=i:k+=1
        d=_delta(t,D,i,k)
        tries+=1
        if d<0:
            _reverse(t,i,k);e+=d;stall=0
            if e<best:best=e;best_t=t.copy()
        else:stall+=1
        if stall>=stall_limit:
            t=best_t.copy()
            _kick_double_bridge(t)
            e=_len(t,D)
            if e<best:best=e;best_t=t.copy()
            kicks+=1
            stall=0
    return t,best_t,e,best,stall,tries,kicks

@njit(cache=True)
def ga_init(D,seed,pop_size):
    np.random.seed(seed)
    n=len(D)
    p=np.empty((pop_size,n),dtype=np.int64)
    lengths=np.empty(pop_size,dtype=np.int64)
    for i in range(pop_size):
        p[i]=np.random.permutation(n)
        lengths[i]=_len(p[i],D)
    bi=np.argmin(lengths)
    return p,lengths,p[bi].copy(),int(lengths[bi])

@njit(cache=True)
def _tournament(lengths,k):
    best=np.random.randint(0,len(lengths))
    for x in range(k-1):
        j=np.random.randint(0,len(lengths))
        if lengths[j]<lengths[best]:best=j
    return best

@njit(cache=True)
def _ox(a,b):
    """Order crossover O(n), valid permutation tour."""
    n=len(a)
    i=np.random.randint(0,n);k=np.random.randint(0,n)
    if i>k:i,k=k,i
    out=np.full(n,-1,dtype=np.int64)
    used=np.zeros(n,dtype=np.uint8)
    for x in range(i,k+1):out[x]=a[x];used[a[x]]=1
    pos=(k+1)%n
    for z in range(n):
        city=b[(k+1+z)%n]
        if used[city]==0:
            out[pos]=city
            pos=(pos+1)%n
    return out

@njit(cache=True)
def ga_chunk(D,pop,lengths,best_t,best,gens,crossover,mutation,elite,tourn):
    psize,n=pop.shape
    evaluations=0
    for gen in range(gens):
        order=np.argsort(lengths)
        nxt=np.empty_like(pop)
        nlength=np.empty_like(lengths)
        for i in range(elite):
            nxt[i]=pop[order[i]]
            nlength[i]=lengths[order[i]]
        for i in range(elite,psize):
            x=pop[_tournament(lengths,tourn)]
            if np.random.random()<crossover:
                y=pop[_tournament(lengths,tourn)]
                t=_ox(x,y)
            else:t=x.copy()
            if np.random.random()<mutation:
                lo=np.random.randint(0,n);hi=np.random.randint(0,n)
                if lo>hi:lo,hi=hi,lo
                while lo<hi:
                    t[lo],t[hi]=t[hi],t[lo];lo+=1;hi-=1
            nxt[i]=t
            e=_len(t,D)
            evaluations+=1
            nlength[i]=e
            if e<best:best=e;best_t=t.copy()
        pop=nxt;lengths=nlength
    return pop,lengths,best_t,best,evaluations


def warmup():
    rng=np.random.default_rng(123)
    pts=rng.integers(0,100,(9,2))
    D=np.ascontiguousarray(np.rint(np.linalg.norm(pts[:,None]-pts[None,:],axis=2)).astype(np.int64))
    anneal(D,4,100,10.,0.01,5,0)
    anneal(D,4,50,10.,0.01,5,1)
    anneal(D,4,50,10.,0.01,5,2)
    anneal(D,4,50,10.,0.01,5,3)
    t,bt,e,be=ils_init(D,4)
    ils_chunk(D,t,bt,e,be,0,25,12)
    p,l,b,bv=ga_init(D,4,8)
    ga_chunk(D,p,l,b,bv,2,0.9,0.2,1,3)
    # Warm up ACO kernels before entering any timed experiment.
    nt = np.argsort(D, axis=1)[:,1:5].copy()
    eta = np.ascontiguousarray(1.0/np.maximum(D,1).astype(np.float64)**2)
    tt, ll = aco_seed_and_nearest(D, 4)
    tau = np.full((len(D),len(D)),1.0/(0.1*max(1,ll)))
    ant, cost = aco_build_ant(D,tau,eta,nt,1)
    ant,cost,_ = aco_improve_best_ant(D,ant,cost,10)
    aco_pheromone_update(tau,ant,cost,0.1)

# -----------------------------------------------------------------------------
# MMAS-inspired ant colony optimization with candidate lists and optional 2-opt
# All operations are JIT-compiled, seeded independently, and single-threaded.
# -----------------------------------------------------------------------------
@njit(cache=True)
def aco_seed_and_nearest(D, seed):
    """Seed numba RNG, generate one nearest-neighbor incumbent tour (cost included)."""
    np.random.seed(int(seed))
    n = len(D)
    t = np.empty(n, dtype=np.int64)
    used = np.zeros(n, dtype=np.uint8)
    t[0] = 0
    used[0] = 1
    for i in range(1, n):
        prev = t[i-1]
        pick = -1
        bestdist = 9223372036854775807
        for v in range(n):
            if used[v] == 0:
                d = D[prev,v]
                if d < bestdist:
                    bestdist = d
                    pick = v
        t[i] = pick
        used[pick] = 1
    return t, _len(t, D)


@njit(cache=True)
def aco_build_ant(D, tau, eta, candidate, alpha):
    """Construct one complete Hamiltonian tour with candidate-list roulette sampling.

    If the candidate list is exhausted, consider all remaining unvisited cities.
    Supports zero-distance distinct cities by using eta=1/max(distance,1)^beta.
    """
    n = len(D)
    tour = np.empty(n, dtype=np.int64)
    used = np.zeros(n, dtype=np.uint8)
    city = np.random.randint(0, n)
    tour[0] = city
    used[city] = 1
    for pos in range(1,n):
        # candidate-list probability weights; fallback to all unvisited nodes.
        count=0
        tot=0.0
        for z in range(candidate.shape[1]):
            v = candidate[city,z]
            if used[v] == 0:
                ph = tau[city,v]
                w = ph * eta[city,v] if alpha == 1 else ph*ph*eta[city,v]
                tot += w
                count += 1
        if count == 0:
            for v in range(n):
                if used[v] == 0:
                    ph = tau[city,v]
                    tot += ph * eta[city,v] if alpha == 1 else ph*ph*eta[city,v]
        cut=np.random.random()*tot
        cumulative=0.0
        pick=-1
        if count>0:
            for z in range(candidate.shape[1]):
                v=candidate[city,z]
                if used[v] == 0:
                    ph=tau[city,v]
                    cumulative += ph * eta[city,v] if alpha == 1 else ph*ph*eta[city,v]
                    pick=v
                    if cumulative >= cut:
                        break
        else:
            for v in range(n):
                if used[v] == 0:
                    ph=tau[city,v]
                    cumulative += ph * eta[city,v] if alpha == 1 else ph*ph*eta[city,v]
                    pick=v
                    if cumulative >= cut:
                        break
        # The final nonempty candidate always gives a valid pick even if cut
        # lands on a floating point rounding boundary.
        if pick < 0:
            for v in range(n):
                if used[v] == 0:
                    pick=v
                    break
        tour[pos]=pick
        used[pick]=1
        city=pick
    return tour, _len(tour,D)


@njit(cache=True)
def aco_improve_best_ant(D, tour, length, attempts):
    """Random first-improvement 2-opt, for iteration-best tour only."""
    n=len(D)
    improvements=0
    for z in range(attempts):
        i=np.random.randint(0,n)
        k=np.random.randint(0,n-1)
        if k>=i:k+=1
        delta=_delta(tour,D,i,k)
        if delta<0:
            _reverse(tour,i,k)
            length+=delta
            improvements+=1
    return tour,length,improvements


@njit(cache=True)
def aco_pheromone_update(tau, route, route_len, rho):
    """Global-best MMAS-like pheromone update with symmetric [0.05*tmax,tmax] limits."""
    n=len(tau)
    tau_max=1.0/(rho*max(1.0,float(route_len)))
    tau_min=0.05*tau_max
    evaporate=1.0-rho
    for i in range(n):
        tau[i,i]=tau_min
        for j in range(i+1,n):
            value=tau[i,j]*evaporate
            if value<tau_min:value=tau_min
            elif value>tau_max:value=tau_max
            tau[i,j]=value
            tau[j,i]=value
    deposit=1.0/max(1.0,float(route_len))
    for z in range(n):
        a=route[z];b=route[(z+1)%n]
        value=tau[a,b]+deposit
        if value>tau_max:value=tau_max
        tau[a,b]=value
        tau[b,a]=value
