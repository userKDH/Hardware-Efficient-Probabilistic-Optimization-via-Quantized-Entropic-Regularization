"""Audit the supplied data without rerunning timed optimizers or changing results."""
from pathlib import Path
import csv
import json
import math
import statistics
import numpy as np
from tsp_core import load_problem
from plot_benchmark_si import find_final_files, summarize_final, parse_astar

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'TSPLIB'
RESULTS = DATA / 'benchmark_results'
FIGURES = DATA / 'SI_benchmark_figures'
BUDGET = 1_000_000


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def same_number(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10)


def compare_tables(actual, path, ignore=()):
    stored = read_csv(path)
    assert len(actual) == len(stored), path
    for a, b in zip(actual, stored):
        assert set(a) == set(b), path
        for k, v in a.items():
            if k in ignore:
                continue
            if isinstance(v, (float, int)) and not isinstance(v, bool):
                assert same_number(v, b[k]), (path, k, v, b[k])
            else:
                assert str(v) == b[k], (path, k, v, b[k])


def main():
    files = find_final_files(RESULTS, BUDGET)
    assert len(files) == 9
    stats, audit, hashes = summarize_final(files, 10, 20)
    archive = json.loads((ROOT / 'archived_m3_parameters.json').read_text())
    for case, path in files.items():
        p = load_problem(case, DATA)
        cal = json.loads((path.parent / 'calibration.json').read_text())
        tune = json.loads((path.parent / 'tuned_baselines.json').read_text())
        env = json.loads((path.parent / 'environment.json').read_text())
        entry = archive[case][str(BUDGET)]
        assert p.matrix_sha256 == hashes[case] == cal['matrix_sha256'] == tune['matrix_sha256'] == env['distance_matrix_sha256'] == entry['matrix_sha256']
        assert entry['T0'] == cal['M3_params']['T0'] and entry['T1'] == cal['M3_params']['T1']
        assert entry['K'] == cal['M3_params']['K'] == 50 and entry['L'] == 20000
        assert cal['budget_steps_per_restart'] == BUDGET and cal['m3_restarts'] == 20
        assert cal['total_m3_attempts'] == BUDGET * 20
        assert [r['seed'] for r in cal['calibration_runs']] == list(range(810000,810010))
        assert all(r['operations'] == BUDGET * 20 for r in cal['calibration_runs'])
        sec = cal['time_budget_seconds']
        assert same_number(sec, statistics.median(r['elapsed_s'] for r in cal['calibration_runs']))
        assert same_number(sec, tune['time_budget_seconds'])
        assert tune['training_seed_start'] == 51000 and tune['training_runs'] == 10
        rows = read_csv(path)
        assert len(rows) == 40
        for method in ('M3','ILS','GA','ACO'):
            rr = [r for r in rows if r['algorithm'] == method]
            assert sorted(int(r['seed']) for r in rr) == list(range(100,110))
            assert all(same_number(r['reference_wall_budget_s'], sec) for r in rr)
            if method == 'M3':
                assert all(int(r['operation_count']) == BUDGET * 20 for r in rr)
            else:
                assert all(json.loads(r['parameters']) == tune['chosen'][method] for r in rr)
                candidates = [r for r in tune['all'] if r['method'] == method]
                assert len(candidates) == {'ILS':3,'GA':8,'ACO':8}[method]
                assert json.loads(min(candidates,key=lambda r:r['score'])['params']) == tune['chosen'][method]
        print(f'{case}: input fingerprint, calibration, tuning, final seeds and 40 final rows verified')
    astar = parse_astar(RESULTS / 'astar_scaling.csv', hashes)
    for row in read_csv(RESULTS / 'astar_scaling.csv'):
        p = load_problem(row['instance'], DATA)
        assert p.matrix_sha256 == row['distance_matrix_sha256']
        assert same_number(row['gap_pct'], 100*(int(row['best_length'])-p.optimum)/p.optimum)
    compare_tables(stats, FIGURES / 'metaheuristic_summary_mean_SD.csv', ignore=('source_csv',))
    compare_tables(audit, FIGURES / 'walltime_audit_summary.csv')
    compare_tables(astar, FIGURES / 'astar_scaling_checked.csv')
    print(f'PASS: {len(files)} heuristic instances, {len(stats)} algorithm-instance groups, {len(astar)} A* rows, three SI summary tables')


if __name__ == '__main__':
    main()
