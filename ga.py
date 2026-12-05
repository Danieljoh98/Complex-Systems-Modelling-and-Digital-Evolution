"""Genetic algorithm that splits a fixed vaccine budget between age groups.

Chromosome: six non-negative genes, one per age group, that sum to 1. Gene g
is the share of the budget given to age group g (Section 4.3).

Fitness: mean final epidemic size (as a fraction of N) over several
simulation runs. Lower is better. Every candidate in a generation is
evaluated on the same seeds, so candidates are compared on identical
networks, initial infections and transmission draws. Each generation uses
new seeds, so the GA cannot overfit to a few lucky runs.

Operators: tournament selection, blend crossover, Gaussian mutation and
elitism. The initial population contains a pro-rata strategy (doses in
proportion to group size, which is what random vaccination gives on
average), an equal split and random shares.

After the last generation, the final population is re-evaluated on a
separate validation set of seeds, and the best candidate there is saved.
Seeds 0-899 are used for training, 900-999 for validation. The final
comparison in run_experiment.py uses seeds from 10000 and up, which the GA
never sees.

Usage:
    python ga.py                      # defaults below, N = 5000
    python ga.py --n 2000 --workers 4 # smaller and parallel
    python ga.py --seed 1 --out results/ga_seed1   # repeat with another GA seed
"""

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import model

POP_SIZE = 20
GENERATIONS = 30
MIN_RUNS_PER_EVAL = 10        # seeds per generation (shared by all candidates)
VALIDATION_RUNS = 100
VALIDATION_FIRST_SEED = 900
TOURNAMENT_SIZE = 3
ELITE = 2
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.3       # chance that each gene is mutated
MUTATION_SD = 0.05

MATRICES = {
    "baseline": model.CONTACT_MATRIX,
    "sd": model.CONTACT_MATRIX_SD,
}

def normalise(shares):
    shares = np.clip(shares, 0, None)
    total = shares.sum()
    return shares / total if total > 0 else np.full(len(shares), 1 / len(shares))


def initial_population(pop_size, sizes, rng):
    pro_rata = sizes / sizes.sum()
    equal = np.full(len(sizes), 1 / len(sizes))
    population = [pro_rata, equal]
    while len(population) < pop_size:
        population.append(rng.dirichlet(np.ones(len(sizes))))
    return np.array(population[:pop_size])


def evaluate_on_seed(task):
    """Final size of every candidate on one seed (one shared scenario)."""
    seed, population, n, budget, p_inf, contact_matrix = task
    scenario = model.Scenario(seed, n=n, contact_matrix=contact_matrix)
    return [model.run_strategy(scenario, candidate, budget, p_inf)["final_size"]
            for candidate in population]


def evaluate(population, seeds, n, budget, p_inf, contact_matrix, executor=None):
    """Mean final size (fraction of n) per candidate, and the raw results."""
    tasks = [(seed, population, n, budget, p_inf, contact_matrix) for seed in seeds]
    if executor is None:
        rows = [evaluate_on_seed(task) for task in tasks]
    else:
        rows = list(executor.map(evaluate_on_seed, tasks))
    sizes = np.array(rows, dtype=float) / n        # shape: seeds x candidates
    return sizes.mean(axis=0), sizes


def tournament(fitness, rng, k=TOURNAMENT_SIZE):
    contestants = rng.choice(len(fitness), size=k, replace=False)
    return contestants[np.argmin(fitness[contestants])]


def crossover(parent_a, parent_b, rng):
    if rng.random() > CROSSOVER_RATE:
        return parent_a.copy()
    weight = rng.random()
    return weight * parent_a + (1 - weight) * parent_b   # still sums to 1


def mutate(child, rng):
    mask = rng.random(len(child)) < MUTATION_RATE
    child = child + mask * rng.normal(0, MUTATION_SD, len(child))
    return normalise(child)


def next_generation(population, fitness, rng):
    order = np.argsort(fitness)
    children = [population[i].copy() for i in order[:ELITE]]
    while len(children) < len(population):
        a = population[tournament(fitness, rng)]
        b = population[tournament(fitness, rng)]
        children.append(mutate(crossover(a, b, rng), rng))
    return np.array(children)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=model.N)
    parser.add_argument("--pop-size", type=int, default=POP_SIZE)
    parser.add_argument("--generations", type=int, default=GENERATIONS)
    parser.add_argument("--validation-runs", type=int, default=VALIDATION_RUNS)
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for the GA operators (not the epidemics)")
    parser.add_argument("--workers", type=int, default=2,
                    help="parallel processes (default: 2)")
    parser.add_argument("--runs-per-eval", type=int, default=None,
                        help="seeds per generation (default: minimum 10, else same as --workers)")
    parser.add_argument("--r0", type=float, default=model.R0, help="target basic reproduction number used to calibrate p_inf (default: %(default)s)",)
    parser.add_argument("--matrix",choices=["baseline", "sd"], default="baseline", help="contact matrix regime to optimize on: baseline or sd (default: %(default)s)",)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    if args.runs_per_eval is None:
        if args.workers < 10:
            args.runs_per_eval = MIN_RUNS_PER_EVAL
        else:
            args.runs_per_eval = args.workers

    if args.generations * args.runs_per_eval > VALIDATION_FIRST_SEED:
        parser.error("training seeds would overlap the validation seeds; "
                     "lower --generations or --runs-per-eval")
    return args


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    sizes = model.group_sizes(args.n)
    budget = model.budget_doses(args.n)
    

    contact_matrix, p_inf, baseline_r0, effective_r0 = model.adjust_baseline_reproduction(sizes, args.matrix, r0=args.r0)

    print(f"N={args.n}, budget={budget}, p_inf={p_inf:.4f}, "
          f"population={args.pop_size}, generations={args.generations}, "
          f"runs per evaluation={args.runs_per_eval}, contact matrix: {args.matrix}, R0: {effective_r0:g} (baseline R0: {baseline_r0:g})")

    executor = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    population = initial_population(args.pop_size, sizes, rng)
    history = []
    start = time.time()
    try:
        for generation in range(args.generations):
            seeds = range(generation * args.runs_per_eval,
                          (generation + 1) * args.runs_per_eval)
            fitness, _ = evaluate(population, seeds, args.n, budget, p_inf, contact_matrix,
                                  executor)
            best = int(np.argmin(fitness))
            history.append([generation, fitness[best], fitness.mean(),
                            *population[best]])
            shares = " ".join(f"{s:.2f}" for s in population[best])
            print(f"gen {generation:3d}: best {fitness[best]:.4f}  "
                  f"mean {fitness.mean():.4f}  shares [{shares}]  "
                  f"({time.time() - start:.0f}s)")
            if generation < args.generations - 1:
                population = next_generation(population, fitness, rng)

        # Pick the final strategy on seeds the GA has not trained on.
        validation_seeds = range(VALIDATION_FIRST_SEED,
                                 VALIDATION_FIRST_SEED + args.validation_runs)
        val_fitness, val_sizes = evaluate(population, validation_seeds,
                                          args.n, budget, p_inf, contact_matrix, executor)
    finally:
        if executor is not None:
            executor.shutdown()

    best = int(np.argmin(val_fitness))
    best_allocation = population[best]
    print("\nBest strategy on validation seeds:")
    for label, share in zip(model.AGE_LABELS, best_allocation):
        print(f"  {label:>6}: {share:6.1%} of the budget")
    print(f"  mean final size {val_fitness[best]:.4f} "
          f"(sd {val_sizes[:, best].std(ddof=1):.4f})")

    #define output names:
    suffix = f"_{args.matrix}_r0_{baseline_r0}"

    history_file = os.path.join(args.out,f"ga_history{suffix}.csv")
    val_file = os.path.join(args.out, f"validation{suffix}.csv")
    alloc_file = os.path.join(args.out, f"best_allocation{suffix}.json")

    with open(history_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["generation", "best_fitness", "mean_fitness",
                         *[f"share_{label}" for label in model.AGE_LABELS]])
        writer.writerows(history)

    with open(val_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate", "mean_final_size_fraction",
                         *[f"share_{label}" for label in model.AGE_LABELS]])
        for i in np.argsort(val_fitness):
            writer.writerow([int(i), val_fitness[i], *population[i]])

    with open(alloc_file, "w") as f:
        json.dump({
            "age_labels": list(model.AGE_LABELS),
            "allocation": [float(x) for x in best_allocation],
            "validation_mean_final_size_fraction": float(val_fitness[best]),
            "n": args.n, "budget": budget,
            "matrix": args.matrix,
            "p_inf": p_inf,
            "p_rec": model.P_REC, 
            "baseline_r0": baseline_r0,
            "calibrated_r0": effective_r0,
            "pop_size": args.pop_size, 
            "generations": args.generations,
            "runs_per_eval": args.runs_per_eval,
            "validation_runs": args.validation_runs, "ga_seed": args.seed,
        }, f, indent=2)
    print(f"\nSaved to {history_file}, {val_file}, {alloc_file}. Total time {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
