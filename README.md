# GALOD: Genetic Algorithm for Large Orthogonal Designs

Reference implementation of a constraint-preserving genetic algorithm for constructing large uniform-precision OMARS designs, that is, three-level factorial designs whose main effects are mutually orthogonal and orthogonal to all two-factor interaction and quadratic effects.

## Code

`galod.py` is self-contained and depends only on NumPy. Designs use the levels -1, 0 and +1, with m runs, z factors and k reference levels per column.

Design construction

* `spread_zeros`: places the k reference levels of each column, offset column by column so that they are distributed as evenly as possible across the rows
* `random_design`: fills the remaining entries of a zero pattern with a balanced +1/-1 vector

Model and objective

* `model_blocks`: expands a design into main, two-factor interaction and quadratic effect columns, and returns the column indices of each block
* `build_model_matrix`: the same expansion with the intercept prepended, for downstream analysis
* `correlation_matrix`: Pearson correlations of a centred matrix, returning 0 for constant columns
* `correlation_blocks`: signed correlations of the six blocks MM, MI, MQ, II, IQ and QQ, as flat arrays
* `fitness`: weighted sum of the mean squared correlation within each block, lower is better

Genetic operators

* `select_parents`: tournament selection of size 3
* `crossover`: uniform crossover applied column by column
* `mutate`: swaps opposite non-zero entries inside randomly chosen columns

Search

* `genetic_algorithm`: elitist generational loop, returns the best design, its fitness and the fitness history

Reporting

* `summarise_correlations`: mean, minimum and maximum absolute correlation per block
* `print_summary`: prints that summary as a table
* `save_design`: writes the design as integers, a blank line, then the fitness
* `save_correlations`: writes one CSV of signed correlations per block, the input to the violin plots in the paper

## Feasibility

The reference levels are fixed once by `spread_zeros` and are never moved. `random_design` balances the +1 and -1 entries of every column, so each column is orthogonal to the intercept by construction. Crossover transfers whole columns, and `mutate` exchanges a +1 with a -1 inside a single column, so both operators preserve the zero positions and the column balance.

No candidate is therefore ever infeasible, and no repair step is needed. The search explores only the arrangement of +1 and -1 within the fixed zero pattern.

## Quadratic correlations

The quadratic columns are the squares of the design columns, so they depend only on the positions of the reference levels and not on the arrangement of +1 and -1. Those positions are fixed before the search starts and never mutated, which makes the QQ block a constant of the construction rather than a search outcome.

While the zero sets of distinct columns are disjoint, that is while `z * k <= m`, the value is

```
corr(Q_i, Q_j) = -k / (m - k)
```

For m = 96 and k = 6 this is -1/15, so the absolute QQ correlation is 0.0667 in every candidate of every generation. Lowering it requires overlapping the zero patterns, at a cost to the MM, MI and MQ blocks.

## Requirements

```
pip install -r requirements.txt
```

Python 3.9 or newer.

## Run

The arguments below are the settings of Table I of the paper.

```
python galod.py \
  --runs 96 \
  --factors 12 \
  --zeros 6 \
  --pop-size 100 \
  --generations 10000 \
  --p-crossover 0.8 \
  --p-mutation 0.3 \
  --elite-frac 0.1 \
  --col-frac 0.3 \
  --n-swaps 2 \
  --seed 0 \
  --out results/m96_z12_k6
```

The design is written to `results/m96_z12_k6/OMARS_m96_z12_k6.txt` and the mean, minimum and maximum absolute correlation of each block are printed. Add `--save-correlations` to also write the per-block CSVs.

`--col-frac` is the fraction of columns touched by a mutation and `--n-swaps` the number of swapped pairs within each of them. The weights of the fitness function are not exposed on the command line; pass a `weights` dict to `genetic_algorithm` to change them.

The search stops early when the fitness reaches zero. It otherwise runs the full generation budget, which is what the paper reports, unless `--patience` is given, in which case it also stops after that many generations without improvement.

## Library use

```
from galod import genetic_algorithm, fitness, correlation_blocks, summarise_correlations

design, score, history = genetic_algorithm(96, 12, 6, seed=0, log_every=0)

fitness(design)
correlation_blocks(design)["MM"]
summarise_correlations(design)
```

Read a saved design back with `np.loadtxt(path, max_rows=runs)`.

## Runtime

Cost per generation grows with the number of interaction columns, which is quadratic in the number of factors. On a single core, a generation at 96 runs and 12 factors takes about 40 ms, so the full budget of 10000 generations runs in roughly seven minutes. At 96 runs and 8 factors it is about four minutes.

## Reference

J. Lejeune Herman and P. Goos, AI-driven Scaling of Design of Experiments to High-Throughput Automation: A Genetic Algorithm for Large Orthogonal Designs, IEEE International Conference on Artificial Intelligence (CAI), Granada, 2026, pages 199-204, doi:10.1109/CAI68641.2026.11536534.
