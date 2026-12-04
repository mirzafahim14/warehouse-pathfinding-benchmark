# Grid pathfinding on synthetic warehouse layouts: a validated benchmark

Code, grids, raw results and analysis for the paper
"Comparative Analysis of Grid-Based Pathfinding on Synthetic Warehouse Layouts: A Validated Benchmark"
(Shaown, Iffat, Abdullah, Barua; AIUB).

## Contents
| File | Purpose |
|---|---|
| `benchmark.ipynb` | Everything: layout generator, six planners (Dijkstra, A*, Greedy, Theta*, Lazy Theta*, JPS), exact validator, gates, benchmark, 90-test statistics, legacy-LOS effect, any-angle reference, profile, optional public-map check |
| `lib_extracted.py` | Geometry + planners extracted from the notebook for the scripts below |
| `extra_analyses.py` | Obstacle-inflation sensitivity, map-structure correlations, subset robustness (needs `results/` from the notebook) |
| `make_figures.py` | Regenerates the three paper figures from `results/` |
| `results/` | Grids (`grids.npz`), per-instance results, Table S1 (`table_S1_all_tests.csv`, `TableS1.tex`), environment record, gate report, SHA-256 manifest |

## Reproduce
1. `pip install -r requirements.txt` (Python 3.13, NumPy 2.5, SciPy 1.18, pandas 3.0).
2. Open `benchmark.ipynb`, set `QUICK = False`, run all cells (about 15 minutes on 2 vCPUs).
3. Public maps: set `RUN_PUBLIC_MAPS = True` (needs internet) or point `PUBLIC_MAP_DIR` to local MovingAI `.map` files.

Seed: `numpy.random.SeedSequence([20261128, n, layout_index])` per layout. Costs, explored nodes and turns are deterministic;
runtimes depend on hardware. The notebook stops if any validation gate fails.

## Citation
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24818645.svg)](https://doi.org/10.5281/zenodo.24818645)

## Replication
`results/replication/` holds a second complete run (separate process, same VM). All costs, explored nodes, scanned cells, turns and
peak allocations are identical to the first run; runtimes were 3-6% lower; the same 83 of 90 tests are significant.

## Public maps
`public_maps_only.ipynb` runs the six planners on four MovingAI warehouse maps (30 pairs each). Results from a Google Colab run are in `results/public_maps/`.
## DOI and Citation

This research software is archived on Zenodo.

**Concept DOI:** https://doi.org/10.5281/zenodo.24818645

**Version 1.0.0 DOI:** https://doi.org/10.5281/zenodo.24818646

Please cite this software when using the benchmark.
