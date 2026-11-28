# Repository cleanup and verification record

## Changes

- Removed IDE/cache files and consolidated both prior Chinese README files into one English README.
- Translated source comments, help strings and diagnostics. Replaced the historical `ORIGINAL_DO_NOT_EDIT.py` copy (which was imported only for `load_tsp_instance`) with its English parser-only extraction, preserving the historical arithmetic and maps. The former file's unused swap, synchronous annealing, logging, and standalone experiment code is not part of this CPU package. The active Numba annealing, ILS, GA, ACO, A*, and optional LKH search loops are unchanged.
- Removed unused imports/helper and added Matplotlib to requirements. Retained optional M3-only, LKH, and non-M3 compiled acceptance branches; these are not part of the archived four-method comparison.
- Portable configuration paths are relative to the JSON file. Archived outputs and new outputs have separate defaults. The plotting A* input now follows the selected results root unless explicitly overridden. The historical core ID is preserved; users must choose an available logical core on their system.
- Extracted nine actual temperature pairs from calibration metadata into a separate JSON file with provenance, K/L and matrix hash. No original grid-search score or missing data was synthesized. Added validation for missing or stale tuning relative to the calibration time and legacy matrix dimensions. Extended the synthetic smoke-test configuration to exercise ACO as well.
- Preserved every supplied file under TSPLIB byte-for-byte. Original absolute paths in historical records remain for provenance; they are not required at runtime. No license was inferred or assigned.

## Tests performed during cleanup

Validation environment: Linux, Python 3.13.5, NumPy 2.3.5, Numba 0.65.1, psutil 7.2.2, Matplotlib 3.10.8. This differs from the original Windows benchmark environment; these tests verify functionality and archived-data consistency, not equivalence of wall-clock timings.

| Test | Result |
|---|---|
| Python syntax compilation | Passed |
| Nine heuristic distance matrices versus historical loader | Exact element-by-element match |
| Recomputed matrix hashes versus archived heuristic and A* records | All matched |
| Nine archived M3 temperature fallbacks | All matched calibration values |
| Archived calibration medians, seeds, attempts and tuning selections | Verified for all nine cases |
| 360 final heuristic rows | Verified seed sets, groups, matrix hashes, reference time, gap/length consistency and baseline parameters |
| Nine A* rows | Verified hashes and gap/length consistency; five proofs, four timeouts |
| Three archived SI CSV tables | Recomputed and matched (numeric tolerance 1e-10; original source-path strings excluded) |
| Four SI plot families | Regenerated successfully in PDF/SVG/PNG without modifying archive |
| Original correctness suite | Passed: 1,000 random 2-opt delta checks; M3, GA, ILS, matrix export round trips; 15 small A* versus exhaustive optimum checks |
| Five-stage synthetic test8 smoke run | Passed with M3/ILS/GA/ACO (three final replicates each) and one A* run |

The `verify_archive.py` script provides the archived-data consistency checks. The numerical outputs are not evidence of exact equality of original and cleaned timings. The full nine-instance, million-proposal, 20-restart timing experiment was not rerun; neither the optional LKH binary nor the original missing full grid-search tables could be tested. Historical per-run best tours are not available. The published archive must retain these distinctions.
