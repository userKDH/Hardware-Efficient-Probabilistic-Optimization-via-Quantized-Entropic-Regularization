# CPU benchmark for the traveling salesman problem (TSP)

This repository accompanies the CPU-based comparison of three-level stochastic acceptance (M3) with conventional TSP heuristics. It contains the implementations, experiment configurations, TSPLIB inputs, archived measurements, and supplementary-information (SI) plotting scripts. An independent A* scaling study is included. The archived measurements are the supplied experimental data, not measurements generated during repository cleanup.

## 1. Repository layout

```text
TSP_CPU_Benchmark_clean/
  README.md                       # this guide
  VALIDATION.md                   # cleanup and validation record
  requirements.txt                # runtime and plotting dependencies
  config.json                     # formal benchmark settings
  config_test.json                # synthetic smoke-test settings
  archived_m3_parameters.json     # recorded M3 temperature pairs, by instance and budget
  benchmark.py                    # check, calibrate, tune, final, report
  batch_run.py                    # serial multi-instance driver
  compiled_solvers.py              # single-threaded Numba kernels
  algorithms.py                   # solver adapters and exact A* implementation
  tsp_core.py                     # shared TSPLIB parser and tour validation
  legacy_tsp_loader.py             # historical parser for matrix compatibility checks
  run_astar_scaling.py             # separate exact-search study
  run_m3_only.py                   # optional fixed-step M3 runs (not the CPU comparison)
  test_correctness.py              # synthetic solver tests
  verify_archive.py                # audit the archived results and derived tables
  plot_benchmark_si.py             # SI figures and statistical tables
  plot_results.py                 # optional per-instance gap boxplot
  TSPLIB/
    *.tsp.txt                     # 15 named benchmark inputs and synthetic test8
    benchmark_results/            # original measured results (preserved)
      <instance>/budget_1000000/   # nine heuristic instances
      astar_scaling.csv            # nine exact-search cases
    SI_benchmark_figures/         # original plots, tables, and figure notes
  benchmark_results_reproduced/   # created by new formal runs; not an archive
  benchmark_results_smoke/        # created by smoke tests
  SI_benchmark_figures_reproduced/ # created by the default plotting command
```

IDE settings, Python/Numba caches and pytest caches are not distributed. The optional external LKH executable and the original full M3 grid-search summaries are not included. No source file requires the original author's machine-specific paths for the nine archived cases.

## 2. Installation and immediate verification

Use a 64-bit Python environment. Python 3.12 is recommended for recreating the recorded environment. The archived heuristic runs report Python 3.12.3, NumPy 1.26.4, Numba 0.59.1 and psutil 5.9.0 on Windows 11, with 24 logical CPUs, 16 physical cores and affinity to logical CPU 1. The original plotting-library version was not recorded. For the original numerical software versions, install those versions in a Python 3.12 environment, then install Matplotlib. The broader dependencies below permit newer compatible environments; timing comparisons must be recalibrated on the actual machine.

From the extracted repository root:

```sh
python -m pip install -r requirements.txt
python verify_archive.py
python test_correctness.py
python batch_run.py --config config_test.json --instances test8 --stages check calibrate tune final report
```

`verify_archive.py` audits existing measurements without timed solving. `test_correctness.py` checks 2-opt increments, tour validity, distance-matrix round trips, and A* against exhaustive solutions. The synthetic `test8` run exercises all five stages, including M3, ILS, GA, ACO and A*. Its known optimum is 24; its tiny wall budget is only a functional check, not an experimental result.

## 3. Configuration (`config.json`)

All principal solver settings are in JSON. Paths in a configuration are resolved relative to that configuration file (absolute paths are also accepted). Run commands from the repository root for clarity. `--instance` and `--budget` can override the corresponding settings without editing source code.

| Key | Formal value / meaning |
|---|---|
| `instance` | `bays29`; select one of the nine heuristic instances below |
| `data_dir` | `./TSPLIB` |
| `params_root_dir` | `./old_scan_results`; optional original M3 scan-results tree |
| `archived_m3_params_file` | `./archived_m3_parameters.json`; recovered temperature pairs for the nine formal cases at B=1,000,000 |
| `output_dir` | `./benchmark_results_reproduced`; separate from archived outputs |
| `budget` | 1,000,000 proposed 2-opt moves **per M3 restart**, B |
| `K` | 50 temperature levels; B must be divisible by K (L=B/K=20,000) |
| `m3_restarts` | 20 restarts per benchmark replicate; 20,000,000 attempts in total |
| `m3_params_override` | `null`; optional manual object `{"T0": ..., "T1": ...}`, for explicit experiments only |
| `algorithms` | `["M3", "ILS", "GA", "ACO"]`; optional `Astar` and `LKH` are not part of the archived four-method comparison |
| `calibration_runs` | 10 M3 calibration replicates, seeds 810000–810009 |
| `tune_runs` | 10 runs per baseline candidate, seeds 51000–51009 |
| `final_runs` | 10 independent final replicates per heuristic |
| `run_seeds_start` | 100; final seeds 100–109 |
| `core_id` | 1, historical logical CPU ID; choose a valid logical CPU on the new machine, or `null` to disable affinity pinning (not equivalent to the formal single-core setup) |
| `memory_limit_mb` | 2048 MiB, observed-process soft threshold for time-limited search; not a universal hard memory cap |
| `astar_max_cities` | 100 for the optional Astar method in the main runner; independent scaling has its own CLI limit |
| `lkh_binary` | empty; optional executable path |
| `original_python_file` | `./legacy_tsp_loader.py`; optional legacy distance check (nine formal instances only) |
| `save_tour_files` | `false`; set true to save best tours as NumPy arrays |

Optional keys: `known_optimum` supplies a reference length for a custom instance; `explicit_file` selects a specific input; `steps_per_m3_reference` must be 1 (default). For other instances, disable the legacy parser comparison if its historical instance map does not include the case. All formal reference lengths are in `tsp_core.py`. For the test seeds to remain independent of tuning and calibration, do not change `run_seeds_start` to an overlapping range.

### Source of the M3 temperatures

The parameter selection order is: explicit `m3_params_override`, original grid-search CSV if it exists, then the archived temperature record if configured and available. The original CSV convention is:

```text
old_scan_results/<instance>/gridsearch_outputs_<instance>_budget_<B>/M3/
  M3_<instance>_fine_summary_<B>_+-0.5.csv
```

The first CSV row supplies T0 and T1, with K and L checked against the requested budget. Because the original sweep files were not supplied, `archived_m3_parameters.json` extracts T0, T1, and K from each original `calibration.json`, derives L from B/K, and records the original source path and matrix hash. The fallback verifies the actual input matrix hash. These are the temperatures used in the archived CPU comparison, not reconstructed sweep scores or independent evidence of sweep optimality. No missing scan candidates were invented. Other budgets require their original scan CSVs or explicitly supplied temperatures. T0 > T1 > 0 is required.

## 4. Benchmark protocol

All solvers consume the same contiguous symmetric integer distance matrix. The shared parser supports EUC_2D, ATT, GEO, and explicit FULL_MATRIX/LOWER_DIAG_ROW/UPPER_DIAG_ROW/LOWER_ROW/UPPER_ROW inputs. Its EUC_2D rounding uses TSPLIB's nonnegative half-up convention. The historical parser uses Python `round`; the nine archived heuristic matrices match the historical parser entry by entry. Matrix fingerprints are SHA-256 of the native int64 array bytes, so byte order also matters.

### M3 fixed-work reference

A tour is initialized from a seeded random permutation. Each proposal samples two distinct cut indices and evaluates the 2-opt length change ΔE = E_new − E_old using four edge weights. Adjacent cuts and the wrap-around adjacent pair count as attempts even though they make no change. A geometric schedule T(k) = T0 (T1/T0)^(k/(K−1)) runs for K levels. The CPU M3 implementation accepts with probability 1 for ΔE < −T ln(3), 1/2 for −T ln(3) ≤ ΔE ≤ T ln(3), and 0 for ΔE > T ln(3). Both exact threshold points belong to the middle band in this existing implementation; it consumes an acceptance random variate only in that band. The implementation uses the Numba RNG, not the NumPy Generator stream of the earlier standalone Python code. Same-seed trajectories across those implementations are therefore not guaranteed identical.

Each formal replicate takes the best tour over 20 runs of B=1,000,000 proposals. Restart j uses `(seed + j * 1000003) % (2**31 - 1)`. This CPU multistart study is **not** the paper's separate single-trajectory fixed-iteration comparison. Its M3 reference duration is the median elapsed wall time of 10 independent multistart calibration replicates. M3 completes its fixed work rather than stopping at that median; ILS, GA and ACO use that duration as a time target. Their actual durations are recorded and need not be identical. All final results are best-so-far tours, not convergence time series.

### Time-limited conventional baselines

| Method | Implementation and tuning grid |
|---|---|
| ILS | Randomized first-improvement 2-opt (ΔE < 0); after `stall_factor × n` non-improving attempts, restart from the incumbent with a double-bridge perturbation. Factors 3, 8, 16 (3 candidates). This is ILS-style search, not exhaustive 2-opt local descent. |
| GA | Permutation encoding, tournament selection, order crossover (probability 0.9), inversion mutation and two elites. Population 32/64 × mutation 0.10/0.30 × tournament size 3/5 (8 candidates). Mutation probability is per offspring. No embedded 2-opt local refinement. |
| ACO | MMAS-inspired candidate-list ant construction, global-best pheromone update, bounded pheromone levels, and randomized improving 2-opt on the iteration-best tour. Ants 8/16 × beta 2/4 × rho 0.10/0.30 (8 candidates); alpha=1, candidate list up to 20 neighbors, local attempts per full generation=2n. Preprocessing and colony work are inside the timer. |

All candidates use the same calibrated duration for the instance. Score = 0.5 × median(g) + 0.5 × Q90(g), where g=(best length−reference length)/reference length (ratio, not percentage). The minimum score is selected; ties retain candidate enumeration order. Candidate-level scores and parameters are saved; individual tuning trajectories and raw per-seed tuning results were not saved by the original runner. Final testing uses separate seeds and rotates method order across replicates. Shared seed numbers do not imply identical initial tours or random streams for different algorithm families.

### Hardware and timing controls

The main runner sets common BLAS and Numba thread-count environment variables to 1 before importing numerical libraries. Numba kernels are serial; JIT warmup precedes timed solving. Run the benchmark without concurrent jobs, debugging or profiling, on a stable power/thermal setting, and pin a valid logical CPU. Recalibrate and retune if the machine or settings change. `elapsed_wall_s` is elapsed real time, while `elapsed_process_cpu_s` measures the current Python process and is unavailable for external LKH. ILS checks the deadline after batches of 256 proposals, GA after generations, ACO after ant/colony work, and A* periodically. These are cooperative limits: overshoot is possible. The M3 multistart timer includes its restart handling. The recorded process RSS is sampled or observed RSS, not a strict per-run peak; the memory threshold is not an OS-enforced limit and M3 fixed-work runs do not enforce that threshold. Operation counts have solver-specific meanings and must not be compared as equivalent work.

## 5. Running the formal heuristic comparison

Set `core_id` appropriately. To reproduce one instance with the supplied settings:

```sh
python benchmark.py --config config.json --stage check
python benchmark.py --config config.json --stage calibrate
python benchmark.py --config config.json --stage tune
python benchmark.py --config config.json --stage final
python benchmark.py --config config.json --stage report
```

`final` already calls `report`; the last command can be used separately. `check` warms up the compiled code, verifies 2,000 random 2-opt deltas and optionally compares the legacy matrix. The other stages warm up before timed runs. Run the stages in order; rerun calibration and tuning after changing the budget or timing environment. Do not point a new run at the archive, since files with the same names can be overwritten.

All nine formal instances can be run serially:

```sh
python batch_run.py --config config.json --instances bays29 att48 kroA100 ch150 gr202 gil262 lin318 att532 pcb1173 --stages check calibrate tune final
```

The formal data contain 9 × 4 × 10 = 360 final heuristic rows. The city counts are 29, 48, 100, 150, 202, 262, 318, 532 and 1173. The supplied archive also contains 90 calibration replicates and 171 candidate-level tuning summaries (19 candidates per instance, 10 trials each). Reproducing wall-time experiments on a new machine is not expected to reproduce identical elapsed times or time-limited stochastic solution values.

## 6. Separate A* scaling and optional solvers

A* represents a state by (remaining cities, last city), with city 0 fixed as the origin. Its admissible bound is the minimum spanning tree of the remaining cities plus minimum connecting edges from the current and origin cities (when none remain, the return edge). State-cost dominance and an incumbent nearest-neighbor upper bound prune the search; immutable path records allow valid reconstruction. It reports an optimality proof when the search bound certifies the incumbent, not merely when a reference optimum is reached. The separate archived study uses nine cases and a 60 s time cap, a 2048 MiB soft RSS threshold and maximum size 100. It is not a time-matched M3/ILS/GA/ACO trial.

```sh
python run_astar_scaling.py --config config.json --instances burma14 ulysses16 gr17 ulysses22 gr24 fri26 bays29 att48 kroA100 --seconds 60 --memory-mb 2048 --max-cities 100
```

Output: `<output_dir>/astar_scaling.csv`. Timeouts or observed memory-limit stops return the incumbent if available, with `optimality_proven=False`. A size skip is not an optimization failure or a 100% gap. A* may overshoot limits due to periodic checks. The archived study has five proofs and four timeouts.

`run_m3_only.py` is an auxiliary fixed-work single-trajectory experiment, not the best-of-20 CPU benchmark. For example:

```sh
python run_m3_only.py --config config.json --instance bays29 --budgets 1000000 --runs 100 --seed-start 100
```

It uses one M3 restart per run regardless of `m3_restarts` and writes to `<output_dir>/M3_fixed_steps/<instance>/`. The default list includes budgets with no supplied temperature records; specify only available budgets or supply the missing scan files. The compiled sigmoid, Metropolis and TA kernels are retained as optional implementation references; the main cross-family driver rejects these methods rather than reusing M3 temperatures for them.

LKH is optional and was not used in the supplied final tables. Set `lkh_binary` to an independently installed executable and include `LKH` in `algorithms` if investigating it. A shared explicit distance matrix is exported outside the timer, and the external process is monitored with a watchdog. LKH-specific parameter support, thread usage and tour-file behavior must be verified for the installed version. A timeout without a saved tour is not evidence of inability to find a solution. No third-party LKH executable is included or validated in this cleanup.

## 7. Archived outputs and data dictionary

The files in `TSPLIB/benchmark_results/` and `TSPLIB/SI_benchmark_figures/` are preserved byte for byte. The nine heuristic subdirectories have the following contents:

| File | Meaning |
|---|---|
| `environment.json` | Platform, dependency versions, affinity, hardware counts, workload, input path, reference length and matrix SHA-256. The original runner writes this on each stage, so it is the last saved environment record, not a per-run time series. |
| `calibration.json` | M3 temperatures, restart count, total attempts, calibration seeds, best lengths and measured durations; median duration is the reference. |
| `tuned_baselines.json` | Chosen baseline parameters and candidate-level scores, seeds/count and calibrated time. |
| `tuning_all_candidates.csv` | Candidate method, serialized parameters, score, median, Q90 and number of seeds; gap units are ratios. |
| `final_runs.csv` | One row per heuristic replicate (40 per instance), containing method, seed, budget, elapsed time, reference time, gap, status and diagnostics. |
| `summary.csv` | Per-method median/Q90/minimum gap, wall-time mean and population SD (`ddof=0`), counts and statuses. |
| `final_gap_boxplot.png` | Optional archived boxplot; supplied only for bays29 and att48. |

`final_runs.csv` columns: `instance`, `n_cities`, `algorithm`, `replicate` (zero-based), `seed`, `budget_steps_M3` (per restart), `reference_wall_budget_s`, `elapsed_wall_s`, `elapsed_process_cpu_s`, `observed_process_rss_mb` (MiB), `elapsed_over_reference_pct` (100×(elapsed/reference−1)), `m3_restarts` (blank for other methods), `status`, `proven_optimal`, `best_length`, `best_gap_pct` (100×g), `operation_count`, `parameters`, `matrix_sha256`, `extra`. Parameters/extra are JSON-encoded; M3 temperatures reside in calibration, not in its empty baseline-parameter object. M3 counts proposals, ILS counts proposals, GA counts evaluated individuals, ACO counts constructed tours, A* counts expanded nodes. `proven_optimal` is a certificate flag, not a test of whether a heuristic reached the reference length. Archived best tours were not saved (`save_tour_files=false`).

`astar_scaling.csv` stores instance, city count, matrix fingerprint, time cap, memory soft limit, best incumbent length, reference gap (%), status, proof flag, actual elapsed wall seconds, expanded nodes, observed RSS and JSON diagnostics. The incumbent gap is not a certified lower bound or proof gap. Original records include machine-specific paths for provenance; these are inactive for the supplied portable configurations. Review these paths and the TSPLIB redistribution terms before public release; the supplied archive does not specify a license for code or data.

## 8. Reproduce SI figures without rerunning optimization

```sh
python plot_benchmark_si.py
```

The default reads the **archived** results and writes to `SI_benchmark_figures_reproduced/`. To plot newly measured results instead:

```sh
python plot_benchmark_si.py --root ./benchmark_results_reproduced --out ./SI_new --budget 1000000 --expected-runs 10 --m3-restarts 20
```

A* input defaults to `astar_scaling.csv` under the selected root; use `--astar` for a separate file. A missing A* input skips A* plots. The plotting script checks duplicate/missing instances, number of valid replicates, matrix fingerprints within cases, M3 restart counts, and length/gap consistency. Formal figures require all nine cases; `--allow-partial` is for previews only. `--gap-ymax` controls the upper y-axis limit (default 700%, can clip data); `--audit-threshold` controls the mean time-ratio warning (default 0.10). Use complete valid data with positive runtimes and feasible incumbents for plotting A*; size skips with blank lengths/gaps are not supported by this formal plotting script.

| Output stem | Description |
|---|---|
| `Fig_S_metaheuristics_mean_SD` | Mean best-so-far gap (%) ± **sample** SD (`ddof=1`, n=10); lower error bars truncated at zero only for display. Log city-count axis, small horizontal marker offsets, and split y-axis (0–40% and 40–700% by default). |
| `Fig_S_walltime_audit` | Actual wall-time/reference ratios; mean and variability are shown. |
| `Fig_S_Astar_scaling_runtime_gap` | Time to termination or censoring and incumbent gap; filled circles are proofs, open triangles are incomplete searches; timeout time markers are plotted at the time cap. |
| `Fig_S_Astar_resource_diagnostics` | Expanded nodes and observed process RSS (not an exact peak). |

All four figures are written in PDF, SVG and 450 dpi PNG. Three companion CSV files (`metaheuristic_summary_mean_SD.csv`, `walltime_audit_summary.csv`, `astar_scaling_checked.csv`) and `FIGURE_NOTES.txt` record the numerical summaries and interpretation. `best_gap_pct` is already a percentage; do not multiply it by 100 again. Error bars are descriptive SD, not SEM, confidence intervals or significance tests. Different city counts represent different instances, not repeated samples of one problem. The archive flags mean M3 wall/reference ratios above 1.10 for ch150 and pcb1173; report this deviation rather than claiming exactly equal time.

For a single-case optional boxplot:

```sh
python plot_results.py TSPLIB/benchmark_results/bays29/budget_1000000/final_runs.csv --out ./reproduced_boxplots/bays29.png
```

## 9. Scope of reproducibility

The original solver arithmetic, schedules, proposal mechanisms, seed conventions, timing loops, tuning grids, and output schemas were preserved. Cleanup standardized English comments/messages and portable paths, removed the unused historical solver copy while retaining its parser, and added archive-temperature fallback and stale-tuning checks. The archive audit and functional tests are documented in `VALIDATION.md`. Full historical CPU timings and all formal runs have not been independently regenerated; new CPU measurements must be obtained on the intended platform. The archived results cannot independently establish the full original M3 hyperparameter-search history or per-run tour paths, because those files were not supplied.
