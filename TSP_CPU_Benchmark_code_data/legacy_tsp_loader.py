"""Historical distance parser extracted from ORIGINAL_DO_NOT_EDIT.py.
Only this parser is needed for the optional compatibility check.
Its distance arithmetic and supported instances are preserved.
"""
from __future__ import annotations
import numpy as np
from pathlib import Path
import re
# ------------------------------------------------------------------------------------
# Historical TSPLIB parser (distance-matrix compatibility check only)
# ------------------------------------------------------------------------------------
# =========================
# Distance functions
# =========================

def distance_ATT(a, b, c, d):
    x_d = a - c
    y_d = b - d
    rij = ((x_d ** 2 + y_d ** 2) / 10.0) ** 0.5
    tij = round(rij)
    if tij < rij:
        dij = tij + 1
    else:
        dij = tij
    return dij


def distance_2D(a: float, b: float, c: float, d: float):
    return round(((a - c) ** 2 + (b - d) ** 2) ** 0.5)


def transform_GEO(a: float):
    PI = 3.141592
    deg = int(a)   # Historical GEO conversion
    minute = a - deg
    rad = PI * (deg + 5.0 * minute / 3.0) / 180.0
    return rad


def distance_GEO(a: float, b: float, c: float, d: float):
    RRR = 6378.388
    q1 = np.cos(transform_GEO(b) - transform_GEO(d))
    q2 = np.cos(transform_GEO(a) - transform_GEO(c))
    q3 = np.cos(transform_GEO(a) + transform_GEO(c))
    dij = int(RRR * np.arccos(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)) + 1.0)
    return dij

# =========================
# Instance metadata
# =========================

INSTANCE_FILE_MAP = {
    "bays29": "bays29.tsp.txt",
    "att48": "att48.tsp.txt",
    "kroA100": "kroA100.tsp.txt",
    "ch150": "ch150.tsp.txt",
    "gil262": "gil262.tsp.txt",
    "lin318": "lin318.tsp.txt",
    "gr202": "gr202.tsp.txt",
    "att532": "att532.tsp.txt",
    "pcb1173": "pcb1173.tsp.txt"
}

BEST_KNOWN_MAP = {
    "bays29": 2020,
    "att48": 10628,
    "kroA100": 21282,
    "ch150": 6528,
    "gil262": 2378,
    "gr202": 40160,
    "lin318": 42029,
    "att532": 27686,
    "pcb1173": 56892
}

# =========================
# TSPLIB parsing helpers
# =========================

def _get_header_value(lines, key, cast=str):
    """
    Parse headers such as:
    DIMENSION: 29
    EDGE_WEIGHT_TYPE : GEO
    """
    pattern = re.compile(rf"^{re.escape(key)}\s*:\s*(.+)$", re.IGNORECASE)
    for line in lines:
        m = pattern.match(line.strip())
        if m:
            return cast(m.group(1).strip())
    raise ValueError(f"Header field not found: {key}")


def _find_section_start(lines, section_name):
    target = section_name.strip().upper()
    for i, line in enumerate(lines):
        if line.strip().upper() == target:
            return i + 1
    raise ValueError(f"Section not found: {section_name}")


def _parse_explicit_full_matrix(lines, n):
    start = _find_section_start(lines, "EDGE_WEIGHT_SECTION")
    numbers = []

    for line in lines[start:]:
        s = line.strip()
        if not s:
            continue
        if s.upper() == "EOF":
            break
        numbers.extend(map(int, s.split()))

    if len(numbers) != n * n:
        raise ValueError(
            f"EXPLICIT FULL_MATRIX entry count mismatch: expected {n*n} entries, got {len(numbers)} entries"
        )

    return np.array(numbers, dtype=int).reshape((n, n))


def _parse_node_coords(lines, n):
    start = _find_section_start(lines, "NODE_COORD_SECTION")
    coords = []

    for line in lines[start:]:
        s = line.strip()
        if not s:
            continue
        if s.upper() == "EOF":
            break

        parts = s.split()
        if len(parts) < 3:
            continue

        idx = int(parts[0])
        x = float(parts[1])
        y = float(parts[2])
        coords.append((idx, x, y))

    coords.sort(key=lambda t: t[0])

    if len(coords) != n:
        raise ValueError(f"Coordinate count mismatch: expected {n} entries, got {len(coords)} entries")

    return coords


def _build_distance_matrix(coords, distance_func):
    n = len(coords)
    dist_matrix = np.zeros((n, n), dtype=int)

    for i in range(n):
        _, xi, yi = coords[i]
        for j in range(i + 1, n):
            _, xj, yj = coords[j]
            d = distance_func(xi, yi, xj, yj)
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d

    return dist_matrix


# =========================
# Load the historical distance matrix and reference optimum
# =========================

def load_tsp_instance(instance_name: str, base_dir: str = "/mnt/data"):
    """
    Load the distance matrix and known optimum for a named TSP instance.

    Supported instances:
    bays29, att48, kroA100, ch150, gil262, gr202, lin318, att532, pcb1173

    Parameters
    ----
    instance_name : str
        Instance name
    base_dir : str
        Directory containing TSP files

    Returns
    ----
    dist_matrix : np.ndarray
        shape = (n, n), dtype = int
    best_known : int
        Known optimum
    """
    if instance_name not in INSTANCE_FILE_MAP:
        raise ValueError(
            f"Unknown instance: {instance_name}, available: {list(INSTANCE_FILE_MAP.keys())}"
        )

    file_path = Path(base_dir) / INSTANCE_FILE_MAP[instance_name]
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    n = _get_header_value(lines, "DIMENSION", cast=int)
    edge_weight_type = _get_header_value(lines, "EDGE_WEIGHT_TYPE", cast=str).upper()

    if edge_weight_type == "EXPLICIT":
        dist_matrix = _parse_explicit_full_matrix(lines, n)

    elif edge_weight_type == "ATT":
        coords = _parse_node_coords(lines, n)
        dist_matrix = _build_distance_matrix(coords, distance_ATT)

    elif edge_weight_type == "EUC_2D":
        coords = _parse_node_coords(lines, n)
        dist_matrix = _build_distance_matrix(coords, distance_2D)

    elif edge_weight_type == "GEO":
        coords = _parse_node_coords(lines, n)
        dist_matrix = _build_distance_matrix(coords, distance_GEO)

    else:
        raise NotImplementedError(f"Unsupported EDGE_WEIGHT_TYPE: {edge_weight_type}")

    return dist_matrix, BEST_KNOWN_MAP[instance_name]
