# Sequential 2-opt TSP benchmark

These scripts implement the software benchmark of sigmoid, Metropolis,
threshold accepting (TA), and M-level probability-quantized acceptance for
symmetric travelling salesman problems (TSPs).

## Files

- `TSP_gridsearch.py`: two-stage search for the initial and final annealing
  temperatures (or TA thresholds), with per-run and summary CSVs and plots.
- `TSP_best_run.py`: repeat the optimization with the best parameter pair
  selected by the grid search, using separate test seeds.
- `requirements.txt`: dependency versions used for the refactoring checks.

Both scripts are self-contained and share identical implementations of the
sequential optimization routines. No additional local Python module is required.

## Setup

Python 3.10 or newer is required by the type annotations; the refactoring was
checked under Python 3.13.5, NumPy 2.3.5, pandas 2.2.3 and Matplotlib 3.10.8.
The pinned dependencies describe the validation environment, not necessarily
the environment used for the original paper experiments.

```sh
python -m pip install -r requirements.txt
```

Place the original TSPLIB input files in `data/` next to the scripts. The
input files must use the filenames in `INSTANCE_FILE_MAP`, e.g.
`data/burma14.tsp.txt`. The instance files are not included in this code
package. Alternatively, set `root_path` in both scripts to the directory
holding the inputs and existing results. `Path('/path/to/TSP_other')` is
one possible configuration.

Supported instance identifiers: bays29, att48, kroA100, ch150, gil262, lin318,
gr202, att532, bayg29, swiss42, gr48, ulysses22, burma14. The loader supports
ATT, EUC_2D, GEO, and EXPLICIT matrices in FULL_MATRIX, UPPER_ROW and
LOWER_DIAG_ROW formats. The original distance formulas and reference lengths
are preserved; EUC_2D in particular retains Python's `round` convention
(which differs from half-up rounding at exact half-integers). The reference
lengths have not been independently reverified against TSPLIB in this refactoring.

## Running the benchmark

Edit the user configuration at the beginning of `main()` in each script:

```python
case_name = "burma14"
algo_name = "M3"
```

Allowed algorithm names are `sigmoid`, `TA`, `metropolis`, and `M2`, `M3`,
`M5`, `M9`, `M17`, etc. In general, `M<n>` selects n equally spaced levels
including 0 and 1, for integers n >= 2. The spelling is case-sensitive.
Use the same case, algorithm name, and root path for tuning and final testing.

Run the search before the final testing stage:

```sh
python TSP_gridsearch.py
python TSP_best_run.py
```

The default instance and algorithm remain `burma14` and `sigmoid`, as in the
original scripts. The original active tuning budget list contains 1,000,
3,000, 10,000, 30,000, 100,000 and 300,000 proposal attempts; the final-run
script additionally requests 1,000,000 attempts. To produce that missing
parameter file from scratch, append `20000` to `L_list` in the grid-search
script (K = 50). Alternatively, remove `1000000` from `budgets` in the final
script if only the six smaller budgets are needed. An existing correctly named
fine-summary CSV for the larger budget can also be reused.

## Experimental protocol

- The optimization budget is K * L, where K = 50 temperature stages by
  default and L is the number of attempted sequential 2-opt proposals per
  stage. Adjacent edge cuts, including the wrap-around case, are counted as
  null proposals, as in the original implementation.
- The temperature schedule is T(k) = T0 * alpha**k for k = 0, ..., K-1,
  with alpha = (T1/T0)**(1/(K-1)). For TA, T(k) denotes the threshold.
- The pilot samples 40,000 proposals over ten tours with seed 123, applying
  each proposed move for mixing with probability 0.2. The median positive
  cost change determines the reference energy scale. Target probabilities
  0.45 and 0.001 determine scan centers through the sigmoid inverse relation
  for sigmoid and M-level rules, and the Metropolis inverse relation for
  Metropolis. TA uses the sigmoid-derived scale only as a heuristic.
- Coarse search: ten logarithmically spaced values per temperature,
  spanning +/-4 decades around each center; only T0 > T1 is evaluated.
  Each pair uses 20 training seeds (0-19).
- Fine search: refine the top three coarse pairs on 3 x 3 neighborhoods
  spanning +/-0.5 decades in each coordinate; deduplicate in log space.
  Each candidate is evaluated on 100 validation seeds (1000-1099).
- Rank parameter pairs by score = 0.5 * median(gap) + 0.5 * P90(gap),
  with the mean gap as a secondary sort key. The gap is a fraction,
  `(best_length - best_known) / best_known`, not a percentage.
- Final testing uses the first row of the sorted fine-summary table and
  100 independent test seeds (100-199). By default, each run uses its run
  seed to initialize a separate generator for its starting permutation.
- Every proposal consumes one uniform acceptance variate, even when the
  probability is 0 or 1. This retains paired software RNG streams across
  algorithms; it is not a model of the hardware random-bit consumption.
- M-level acceptance compares H = -delta directly against T times the
  logits of adjacent probability midpoints. A boundary tie goes to the
  lower level. No sigmoid or exponential is evaluated per quantized proposal.

## Output structure

The original directory layout, output filenames and CSV schemas are retained.
For example, with M3, burma14 and 1,000 attempts:

```text
data/
  burma14.tsp.txt
  burma14/
    gridsearch_outputs_burma14_budget_1000/
      M3/
        M3_burma14_coarse_runs_1000_+-4.csv
        M3_burma14_coarse_summary_1000_+-4.csv
        M3_burma14_coarse_heatmap_score_1000_+-4.png
        M3_burma14_fine_runs_1000_+-0.5.csv
        M3_burma14_fine_summary_1000_+-0.5.csv
        M3_burma14_fine_scatter_score_1000_+-0.5.png
    best_run/
      M3_burma14_final_runs_1000.csv
```

The historical filename suffixes assume the default scan spans. If changing
those spans, keep the actual settings documented with the generated data.
The final script recomputes alpha from T0, T1 and K, as in the original.
It checks that K * L matches the requested budget. Existing CSVs with the
original directory and filename conventions remain readable. Outputs with
the same names are overwritten on reruns.

## Refactoring and verification

Removed unused synchronized swap/minibatch code, legacy configuration
wrappers, step-by-step logging, unused quantizer paths and probability-noise
options (zero in the active benchmark), and inactive imports and commented
code. The standalone scripts deliberately retain the shared routines so that
either can run without importing the other. The original numeric operations,
seed handling, proposal budget, ranking criterion and CSV schema are preserved.
The selector now accepts arbitrary integer level counts >= 2 instead of the
original hard-coded M5 branch. The unused pcb1173 reference entry was removed
because it had no corresponding input filename mapping in either original.

Checks performed against both original scripts using synthetic symmetric
matrices and synthetic TSPLIB-format files:

- 432 paired trajectories (86,400 proposals per version), comparing the
  proposal sequence, pre-proposal tour, cost change, acceptance decisions,
  final RNG state, best tour and best length.
- 1,890 field-threshold checks, including each exact threshold and the
  neighboring floating-point values.
- 706 checks of incremental 2-opt cost against the full tour length.
- 12 loader comparisons covering all six supported type/format combinations
  in both scripts.
- Nine algorithm configurations (sigmoid, TA, metropolis, M2, M3, M5, M9,
  M17, M33): coarse/fine scans with the full pilot and reduced optimization
  budgets; 45 CSV outputs identical in content, including final-run CSVs.
- Reduced-budget command-line smoke test of both entry points for M3,
  including automatic fine-summary lookup and final CSV generation from
  a different current working directory.

All these checks passed. The original TSPLIB instance files and published
result tables were not supplied for the refactoring, so the full paper-scale
benchmarks were not rerun and the published numerical results were not
independently verified.
