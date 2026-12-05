"""Paired Monte Carlo comparison of random and GA-based vaccination.

For every evaluation seed, the same network, the same initially infected
people and the same transmission draws are used for all strategies
(Section 5.2). The evaluation seeds start at 10000, so they never overlap
with the seeds the GA trained on (0-999).

Strategies:
    none    no vaccination (reference only, shows the size of the epidemic)
    random  baseline: the budget is given to random people (Section 4.2)
    ga      the best allocation found by ga.py (Section 4.3)

Usage:
    python run_experiment.py                                   # 500 seeds
    python run_experiment.py --allocation results/best_allocation.json --workers 4
"""

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import model

FIRST_SEED = 10_000
RUNS = 500
CURVE_RUNS = 50      # store daily I(t) for the first runs, for a curve figure


def run_seed(args):
    seed, n, budget, p_inf, allocation, strategies, keep_curve = args
    scenario = model.Scenario(seed, n=n)
    rows, curves = [], {}

    for name in strategies:
        if name == "ga":
            strategy = allocation
        elif name == "equal":
            strategy = np.full(len(model.AGE_LABELS), 1 / len(model.AGE_LABELS)) # strategy based on equal share among the number of population groups
        elif name == "pro-rata":
            strategy = scenario.sizes / scenario.sizes.sum() #Strategy based on number of vaccines distributed based on the population share among the age groups
        else:
            strategy = name
        out = model.run_strategy(scenario, strategy, budget, p_inf,
                                 record_curve=keep_curve)
        rows.append([seed, name, out["final_size"], out["peak"], out["days"],
                     *out["infected_by_age"]])
        if keep_curve:
            curves[name] = out["curve"][:, model.I]
    return rows, curves


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--allocation", default="results/best_allocation.json",
                        help="JSON file written by ga.py")
    parser.add_argument("--n", type=int, default=None,
                        help="population size (default: the N used by the GA)")
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--first-seed", type=int, default=FIRST_SEED)
    parser.add_argument("--no-reference", action="store_true",
                        help="skip the no-vaccination reference runs")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    if args.first_seed < 1000:
        parser.error("evaluation seeds must not overlap the GA seeds (0-999)")
    return args


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(args.allocation) as f:
        ga = json.load(f)
    allocation = np.array(ga["allocation"])
    n = args.n or ga["n"]
    sizes = model.group_sizes(n)
    budget = model.budget_doses(n)
    p_inf = model.calibrate_p_inf(sizes)
    base_strategies = ["random", "equal", "pro-rata", "ga"]
    strategies = base_strategies if args.no_reference else ["none"] + base_strategies
    #strategies = ["random", "ga"] if args.no_reference else ["none", "random", "ga"]
    print(f"N={n}, budget={budget}, p_inf={p_inf:.4f}, runs={args.runs}, "
          f"seeds {args.first_seed}-{args.first_seed + args.runs - 1}")
    print("GA allocation: " + ", ".join(
        f"{label} {share:.1%}" for label, share in zip(model.AGE_LABELS, allocation)))

    tasks = [(args.first_seed + i, n, budget, p_inf, allocation, strategies,
              i < CURVE_RUNS) for i in range(args.runs)]
    start = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as executor:
            results = list(executor.map(run_seed, tasks, chunksize=4))
    else:
        results = []
        for i, task in enumerate(tasks):
            results.append(run_seed(task))
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{args.runs} seeds ({time.time() - start:.0f}s)")

    path = os.path.join(args.out, "experiment.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "strategy", "final_size", "peak", "days",
                         *[f"infected_{label}" for label in model.AGE_LABELS]])
        for rows, _ in results:
            writer.writerows(rows)

    # Daily number of infected for the first runs, padded with zeros.
    curves = {name: [c[name] for _, c in results if c] for name in strategies}
    length = max(len(c) for name in strategies for c in curves[name])
    padded = {name: np.array([np.pad(c, (0, length - len(c))) for c in curves[name]])
              for name in strategies}
    np.savez(os.path.join(args.out, "curves.npz"), **padded)

    with open(os.path.join(args.out, "experiment_settings.json"), "w") as f:
        json.dump({"n": n, "budget": budget, "p_inf": p_inf, "p_rec": model.P_REC,
                   "r0": model.R0, "runs": args.runs, "first_seed": args.first_seed,
                   "allocation": allocation.tolist(),
                   "group_sizes": sizes.tolist(),
                   "initial_infected": max(1, round(model.INITIAL_INFECTED_FRACTION * n))},
                  f, indent=2)

    final = {name: np.array([row[2] for rows, _ in results for row in rows
                             if row[1] == name]) for name in strategies}
    print(f"\nDone in {time.time() - start:.0f}s. Mean final size:")
    for name in strategies:
        print(f"  {name:>6}: {final[name].mean():8.1f}  (sd {final[name].std(ddof=1):.1f})")
    print(f"Saved {path}, curves.npz and experiment_settings.json")


if __name__ == "__main__":
    main()
