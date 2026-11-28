"""Shared TSPLIB parser and tour validation; uses one integer distance matrix for all solvers."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import math
import re
import numpy as np

INSTANCE_FILES = {
    "bays29": "bays29.tsp.txt", "att48": "att48.tsp.txt",
    "kroA100": "kroA100.tsp.txt", "ch150": "ch150.tsp.txt",
    "gr202": "gr202.tsp.txt", "gil262": "gil262.tsp.txt",
    "lin318": "lin318.tsp.txt", "att532": "att532.tsp.txt",
    "pcb1173": "pcb1173.tsp.txt",
    "burma14": "burma14.tsp.txt", "ulysses16": "ulysses16.tsp.txt",
    "gr17": "gr17.tsp.txt", "ulysses22": "ulysses22.tsp.txt",
    "gr24": "gr24.tsp.txt", "fri26": "fri26.tsp.txt",
}
BEST_KNOWN = {
    "bays29":2020,"att48":10628,"kroA100":21282,"ch150":6528,
    "gr202":40160,"gil262":2378,"lin318":42029,"att532":27686,
    "pcb1173":56892,"burma14":3323,"ulysses16":6859,"gr17":2085,
    "ulysses22":7013,"gr24":1272,"fri26":937,
}

@dataclass
class Problem:
    name: str
    D: np.ndarray
    optimum: int | None
    source_file: Path
    matrix_sha256: str


def _get_header(lines, key, default=None):
    match = re.compile(r"^" + re.escape(key) + r"\s*:?\s+(.+)$", re.I)
    for line in lines:
        m = match.match(line.strip())
        if m:
            return m.group(1).strip()
    if default is not None:
        return default
    raise ValueError(f"Missing TSPLIB field or section: {key}")


def _section(lines, marker):
    for i, line in enumerate(lines):
        if line.strip().upper() == marker:
            return lines[i+1:]
    raise ValueError(f"Missing TSPLIB field or section: {marker}")


def _nint(x):
    # TSPLIB nint(x) = floor(x+0.5) for nonnegative distances, NOT Python round().
    return int(x + 0.5)


def _geo_rad(value):
    deg = int(value)
    minute = value - deg
    return 3.141592 * (deg + 5.0 * minute / 3.0) / 180.0


def _distance(x, y, xx, yy, kind):
    if kind == "EUC_2D":
        return _nint(math.hypot(x-xx, y-yy))
    if kind == "ATT":
        rij = math.sqrt(((x-xx)**2 + (y-yy)**2) / 10.0)
        tij = _nint(rij)
        return tij + (1 if tij < rij else 0)
    if kind == "GEO":
        lat1, lon1, lat2, lon2 = map(_geo_rad, (x,y,xx,yy))
        q1 = math.cos(lon1-lon2)
        q2 = math.cos(lat1-lat2)
        q3 = math.cos(lat1+lat2)
        c = 0.5*((1+q1)*q2-(1-q1)*q3)
        return int(6378.388*math.acos(min(1.,max(-1.,c)))+1.0)
    raise ValueError(kind)


def load_problem(name, data_dir, explicit_file=None, known_optimum=None):
    root = Path(data_dir).expanduser().resolve()
    if explicit_file:
        path = Path(explicit_file).expanduser().resolve()
    else:
        names = [INSTANCE_FILES.get(name, f"{name}.tsp.txt"), f"{name}.tsp", f"{name}.tsp.txt"]
        path = next((root/p for p in names if (root/p).is_file()), root/names[0])
    if not path.is_file():
        raise FileNotFoundError(f"Instance file not found: {path}. Place the TSP input file in data_dir.")
    lines = path.read_text(encoding="utf8", errors="replace").splitlines()
    n = int(_get_header(lines,"DIMENSION"))
    kind = _get_header(lines,"EDGE_WEIGHT_TYPE").upper()
    D = np.zeros((n,n),dtype=np.int64)
    if kind == "EXPLICIT":
        fmt = _get_header(lines,"EDGE_WEIGHT_FORMAT", "FULL_MATRIX").upper()
        raw=[]
        for line in _section(lines,"EDGE_WEIGHT_SECTION"):
            if line.strip().upper() == "EOF": break
            if line.strip(): raw.extend(map(int,line.split()))
        if fmt == "FULL_MATRIX":
            if len(raw)!=n*n: raise ValueError(f"FULL_MATRIX expected {n*n} entries, got {len(raw)}")
            D = np.asarray(raw,dtype=np.int64).reshape((n,n)).copy()
        elif fmt in {"LOWER_DIAG_ROW", "UPPER_DIAG_ROW", "LOWER_ROW", "UPPER_ROW"}:
            offset=0
            for i in range(n):
                if fmt=="LOWER_DIAG_ROW": js=range(i+1)
                elif fmt=="UPPER_DIAG_ROW": js=range(i,n)
                elif fmt=="LOWER_ROW": js=range(i)
                else: js=range(i+1,n)
                for j in js:
                    if offset>=len(raw): raise ValueError("Too few EDGE_WEIGHT_SECTION entries")
                    D[i,j]=D[j,i]=raw[offset]; offset+=1
            if offset!=len(raw): raise ValueError("Too many EDGE_WEIGHT_SECTION entries")
        else: raise NotImplementedError(f"Unsupported EXPLICIT/{fmt}")
    elif kind in {"ATT", "EUC_2D", "GEO"}:
        coords=[]
        for line in _section(lines,"NODE_COORD_SECTION"):
            s=line.strip()
            if s.upper()=="EOF" or s.endswith("_SECTION"): break
            if not s:continue
            a=s.split()
            if len(a)>=3: coords.append((int(a[0]),float(a[1]),float(a[2])))
        coords.sort(key=lambda z:z[0])
        if len(coords)!=n or len(set(i for i,_,_ in coords))!=n:
            raise ValueError(f"Coordinate count or node IDs do not match: n={n}, read={len(coords)}")
        for i in range(n):
            _,xi,yi=coords[i]
            for j in range(i+1,n):
                _,xj,yj=coords[j]
                D[i,j]=D[j,i]=_distance(xi,yi,xj,yj,kind)
    else:raise NotImplementedError(f"Unsupported {kind}")
    if np.any(D<0) or not np.array_equal(D,D.T) or np.any(np.diag(D)!=0):
        raise ValueError("Only nonnegative symmetric TSP matrices with a zero diagonal are supported")
    D=np.ascontiguousarray(D,dtype=np.int64)
    opt = known_optimum if known_optimum is not None else BEST_KNOWN.get(name)
    return Problem(name,D,int(opt) if opt is not None else None,path,hashlib.sha256(D.tobytes()).hexdigest())


def tour_length(tour, D):
    a=np.asarray(tour,dtype=np.int64)
    validate_tour(a,len(D))
    return int(np.sum(D[a,np.roll(a,-1)],dtype=np.int64))


def validate_tour(tour,n):
    a=np.asarray(tour)
    if a.ndim!=1 or a.size!=n or not np.array_equal(np.sort(a),np.arange(n)):
        raise ValueError(f"Invalid returned tour: length={a.size}, expected={n}")


def export_explicit_tsp(D,filepath,name="BENCHMARK"):
    filepath=Path(filepath)
    with filepath.open("w",encoding="utf8") as f:
        f.write(f"NAME : {name}\nTYPE : TSP\nDIMENSION : {len(D)}\n")
        f.write("EDGE_WEIGHT_TYPE : EXPLICIT\nEDGE_WEIGHT_FORMAT : FULL_MATRIX\nEDGE_WEIGHT_SECTION\n")
        for row in D:
            f.write(" ".join(str(int(v)) for v in row)+"\n")
        f.write("EOF\n")
