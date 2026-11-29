from __future__ import annotations

import argparse
import os

import numpy as np

DEFAULT_WEIGHTS = {"MM": 35, "MI": 25, "MQ": 25, "II": 5, "IQ": 5, "QQ": 5}

BLOCK_NAMES = ("MM", "MI", "MQ", "II", "IQ", "QQ")


def spread_zeros(runs, factors, zeros):
    if zeros > runs:
        raise ValueError("zeros per column cannot exceed the number of runs")

    pattern = np.ones((runs, factors), dtype=int)
    for col in range(factors):
        rows = (np.arange(zeros) + (col * zeros) % runs) % runs
        pattern[rows, col] = 0
    return pattern


def random_design(pattern, rng):
    design = pattern.copy()
    for col in range(design.shape[1]):
        rows = np.flatnonzero(pattern[:, col] == 1)
        if rows.size:
            half = rows.size // 2
            values = np.array([1] * half + [-1] * (rows.size - half))
            rng.shuffle(values)
            design[rows, col] = values
    return design


def model_blocks(design):
    n, k = design.shape
    mains = design.astype(float)
    quads = mains ** 2
    if k > 1:
        inters = np.column_stack([mains[:, i] * mains[:, j]
                                  for i in range(k) for j in range(i + 1, k)])
    else:
        inters = np.empty((n, 0))

    model = np.hstack([mains, inters, quads])
    n_inter = inters.shape[1]
    index = {
        "M": np.arange(k),
        "I": np.arange(k, k + n_inter),
        "Q": np.arange(k + n_inter, k + n_inter + k),
    }
    return model, index


def build_model_matrix(design):
    model, _ = model_blocks(design)
    return np.hstack([np.ones((design.shape[0], 1)), model])


def correlation_matrix(matrix):
    centred = matrix - matrix.mean(axis=0)
    gram = centred.T @ centred
    diag = np.diag(gram)
    denom = np.sqrt(np.outer(diag, diag))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denom == 0, 0.0, gram / denom)
    np.fill_diagonal(corr, 1.0)
    return corr


def correlation_blocks(design):
    model, index = model_blocks(design)
    corr = correlation_matrix(model)

    def within(idx):
        if len(idx) < 2:
            return np.empty(0)
        return corr[np.ix_(idx, idx)][np.triu_indices(len(idx), k=1)]

    def between(a, b):
        if len(a) == 0 or len(b) == 0:
            return np.empty(0)
        return corr[np.ix_(a, b)].ravel()

    mains, inters, quads = index["M"], index["I"], index["Q"]
    return {
        "MM": within(mains),
        "MI": between(mains, inters),
        "MQ": between(mains, quads),
        "II": within(inters),
        "IQ": between(inters, quads),
        "QQ": within(quads),
    }


def fitness(design, weights=None):
    weights = DEFAULT_WEIGHTS if weights is None else weights
    blocks = correlation_blocks(design)
    total = 0.0
    for name in BLOCK_NAMES:
        weight = weights.get(name, 0.0)
        corr = blocks[name]
        if weight > 0 and corr.size:
            total += weight * float(np.mean(corr ** 2))
    return total


def select_parents(population, fitnesses, num_parents, rng, tournament=3):
    size = min(tournament, len(population))
    parents = []
    for _ in range(num_parents):
        contenders = rng.choice(len(population), size=size, replace=False)
        winner = contenders[int(np.argmin(fitnesses[contenders]))]
        parents.append(population[int(winner)])
    return parents


def crossover(parent1, parent2, rng):
    mask = rng.random(parent1.shape[1]) < 0.5
    return np.where(mask[None, :], parent1, parent2)


def mutate(design, rng, col_frac=0.3, n_swaps=2):
    mutant = design.copy()
    n_factors = mutant.shape[1]
    n_cols = max(1, round(col_frac * n_factors))

    for col in rng.choice(n_factors, size=min(n_cols, n_factors), replace=False):
        column = mutant[:, col]
        for _ in range(n_swaps):
            positives = np.flatnonzero(column == 1)
            negatives = np.flatnonzero(column == -1)
            if positives.size == 0 or negatives.size == 0:
                break
            i, j = rng.choice(positives), rng.choice(negatives)
            column[i], column[j] = column[j], column[i]

    return mutant


def genetic_algorithm(runs, factors, zeros, pop_size=100, generations=10000,
                      p_crossover=0.8, p_mutation=0.3, elite_frac=0.1,
                      col_frac=0.3, n_swaps=2, weights=None, seed=None,
                      tol=1e-6, min_delta=1e-6, patience=None, log_every=100):
    rng = np.random.default_rng(seed)
    n_elite = max(1, int(elite_frac * pop_size))

    pattern = spread_zeros(runs, factors, zeros)
    population = [random_design(pattern, rng) for _ in range(pop_size)]
    fitnesses = np.array([fitness(d, weights) for d in population])

    best_idx = int(np.argmin(fitnesses))
    best = population[best_idx].copy()
    best_fitness = float(fitnesses[best_idx])
    history = [best_fitness]
    stagnant = 0

    for generation in range(1, generations + 1):
        parents = select_parents(population, fitnesses, pop_size // 2, rng)

        offspring = []
        while len(offspring) < pop_size:
            i, j = rng.choice(len(parents), size=2, replace=False)
            child = (crossover(parents[i], parents[j], rng)
                     if rng.random() < p_crossover else parents[i].copy())
            if rng.random() < p_mutation:
                child = mutate(child, rng, col_frac=col_frac, n_swaps=n_swaps)
            offspring.append(child)

        elite_idx = np.argsort(fitnesses)[:n_elite]
        population = [population[i] for i in elite_idx] + offspring[:pop_size - n_elite]
        fitnesses = np.array([fitness(d, weights) for d in population])

        generation_best = int(np.argmin(fitnesses))
        if fitnesses[generation_best] < best_fitness - min_delta:
            best_fitness = float(fitnesses[generation_best])
            best = population[generation_best].copy()
            stagnant = 0
        else:
            stagnant += 1

        history.append(best_fitness)

        if log_every and generation % log_every == 0:
            print(f"generation {generation:6d}   best fitness {best_fitness:.6f}")

        if best_fitness <= tol:
            print(f"stopped at generation {generation}: fitness below {tol:g}")
            break
        if patience is not None and stagnant >= patience:
            print(f"stopped at generation {generation}: no improvement in {patience} generations")
            break

    return best, best_fitness, history


def summarise_correlations(design):
    blocks = correlation_blocks(design)
    summary = {}
    present = []

    for name in BLOCK_NAMES:
        corr = np.abs(blocks[name])
        if corr.size == 0:
            continue
        summary[name] = {"mean": float(corr.mean()),
                         "min": float(corr.min()),
                         "max": float(corr.max())}
        present.append(corr)

    if present:
        every = np.concatenate(present)
        summary["overall"] = {"mean": float(every.mean()),
                              "min": float(every.min()),
                              "max": float(every.max())}
    return summary


def print_summary(summary):
    print(f"\n{'block':>8}  {'mean':>9}  {'min':>9}  {'max':>9}")
    for name, stats in summary.items():
        print(f"{name:>8}  {stats['mean']:9.6f}  {stats['min']:9.6f}  {stats['max']:9.6f}")


def save_design(design, best_fitness, path):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w") as handle:
        np.savetxt(handle, design, fmt="%d")
        handle.write(f"\n{best_fitness}\n")
    print(f"design written to {path}")


def save_correlations(design, folder, prefix="corr"):
    os.makedirs(folder, exist_ok=True)
    runs, factors = design.shape
    for name, corr in correlation_blocks(design).items():
        if corr.size == 0:
            continue
        path = os.path.join(folder, f"{prefix}_{name}_m{runs}_z{factors}.csv")
        np.savetxt(path, corr, delimiter=",", fmt="%.6f")
        print(f"correlations written to {path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Construct a large uniform-precision OMARS design.")
    parser.add_argument("--runs", type=int, default=96, help="number of tests (rows)")
    parser.add_argument("--factors", type=int, default=12, help="number of factors (columns)")
    parser.add_argument("--zeros", type=int, default=6, help="reference levels per column")
    parser.add_argument("--pop-size", type=int, default=100)
    parser.add_argument("--generations", type=int, default=10000)
    parser.add_argument("--p-crossover", type=float, default=0.8)
    parser.add_argument("--p-mutation", type=float, default=0.3)
    parser.add_argument("--elite-frac", type=float, default=0.1)
    parser.add_argument("--col-frac", type=float, default=0.3,
                        help="fraction of columns touched by a mutation")
    parser.add_argument("--n-swaps", type=int, default=2,
                        help="swapped pairs per mutated column")
    parser.add_argument("--patience", type=int, default=None,
                        help="stop after N generations without improvement")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", default="designs", help="output folder")
    parser.add_argument("--save-correlations", action="store_true",
                        help="also write per-block correlation CSVs")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    best, best_fitness, _ = genetic_algorithm(
        args.runs, args.factors, args.zeros,
        pop_size=args.pop_size, generations=args.generations,
        p_crossover=args.p_crossover, p_mutation=args.p_mutation,
        elite_frac=args.elite_frac, col_frac=args.col_frac,
        n_swaps=args.n_swaps, patience=args.patience, seed=args.seed,
        log_every=0 if args.quiet else 100)

    name = f"OMARS_m{args.runs}_z{args.factors}_k{args.zeros}.txt"
    save_design(best, best_fitness, os.path.join(args.out, name))

    print(f"\nfinal fitness {best_fitness:.6f}")
    print_summary(summarise_correlations(best))

    if args.save_correlations:
        save_correlations(best, os.path.join(args.out, "correlations"))


if __name__ == "__main__":
    main()
