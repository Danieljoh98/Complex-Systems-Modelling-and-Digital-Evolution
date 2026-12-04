"""Compare GA runs with different random seeds.

The GA is stochastic, so the assignment asks for repeated runs and the
variation between them. Run ga.py and run_experiment.py with --seed 1,
--seed 2, ... into separate folders, then run this script. All runs use the
same evaluation seeds, so the random baseline is identical in every folder
and only the GA strategy differs.

Writes (into --out, default results/):
    ga_runs_comparison.csv       allocation and outcome for each GA run
    ga_runs_table.tex            LaTeX table for the Results section
    figures/fig_ga_runs.*        allocation per age group for each GA run

Usage:
    python compare_ga_runs.py                                   # finds results* folders
    python compare_ga_runs.py results results_seed1 results_seed2
"""

import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import model

# Categorical order: blue is the random baseline in every figure, the GA runs
# take the next slots (orange, aqua, yellow, ...).
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
           "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"


def load_run(folder):
    with open(os.path.join(folder, "best_allocation.json")) as f:
        ga = json.load(f)
    final = {"random": {}, "ga": {}}
    with open(os.path.join(folder, "experiment.csv")) as f:
        for row in csv.DictReader(f):
            if row["strategy"] in final:
                final[row["strategy"]][int(row["seed"])] = int(row["final_size"])
    seeds = sorted(final["ga"])
    random_sizes = np.array([final["random"][s] for s in seeds])
    ga_sizes = np.array([final["ga"][s] for s in seeds])
    n = ga["n"]
    diff = random_sizes - ga_sizes
    half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
    return {
        "folder": folder,
        "ga_seed": ga.get("ga_seed", "?"),
        "allocation": np.array(ga["allocation"]),
        "n": n,
        "seeds": seeds,
        "random_mean": random_sizes.mean() / n * 100,
        "ga_mean": ga_sizes.mean() / n * 100,
        "ga_sd": ga_sizes.std(ddof=1) / n * 100,
        "e_rel": (1 - ga_sizes.mean() / random_sizes.mean()) * 100,
        "diff_mean": diff.mean() / n * 100,
        "diff_low": (diff.mean() - half) / n * 100,
        "diff_high": (diff.mean() + half) / n * 100,
        "ga_better": np.mean(diff > 0) * 100,
        "random_sizes": random_sizes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="*",
                        help="result folders (default: every results* folder with a GA run)")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    folders = args.folders or sorted(
        f for f in glob.glob("results*")
        if os.path.exists(os.path.join(f, "best_allocation.json"))
        and os.path.exists(os.path.join(f, "experiment.csv")))
    if len(folders) < 2:
        parser.error("need at least two result folders; run ga.py and "
                     "run_experiment.py with --seed 1 --out results_seed1 first")
    runs = sorted((load_run(f) for f in folders), key=lambda r: r["ga_seed"])

    first = runs[0]
    for run in runs[1:]:
        if run["seeds"] != first["seeds"] or run["n"] != first["n"]:
            print(f"WARNING: {run['folder']} uses other evaluation seeds or another N "
                  f"than {first['folder']}; the runs are not directly comparable.")
        elif not np.array_equal(run["random_sizes"], first["random_sizes"]):
            print(f"WARNING: the random baseline in {run['folder']} differs from "
                  f"{first['folder']} (different model settings?).")

    labels = model.AGE_LABELS
    print(f"{'GA seed':>7} | " + " ".join(f"{a:>6}" for a in labels)
          + " | GA final size | E_rel  | GA better")
    for run in runs:
        print(f"{run['ga_seed']:>7} | " + " ".join(f"{s:6.1%}" for s in run["allocation"])
              + f" | {run['ga_mean']:5.1f}% ± {run['ga_sd']:.1f} | {run['e_rel']:5.1f}% | "
              f"{run['ga_better']:.0f}%")
    allocations = np.array([r["allocation"] for r in runs])
    e_rel = np.array([r["e_rel"] for r in runs])
    print(f"{'mean':>7} | " + " ".join(f"{s:6.1%}" for s in allocations.mean(axis=0))
          + f" | E_rel {e_rel.mean():.1f}% (sd {e_rel.std(ddof=1):.1f}) over {len(runs)} GA runs")
    print(f"Random baseline (same in all runs): {first['random_mean']:.1f}% infected")

    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)
    with open(os.path.join(args.out, "ga_runs_comparison.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ga_seed", "folder", *[f"share_{a}" for a in labels],
                         "ga_final_size_pct", "ga_final_size_sd_pct",
                         "random_final_size_pct", "e_rel_pct",
                         "paired_diff_pp", "ci_low_pp", "ci_high_pp", "ga_better_pct"])
        for r in runs:
            writer.writerow([r["ga_seed"], r["folder"], *np.round(r["allocation"], 4),
                             round(r["ga_mean"], 2), round(r["ga_sd"], 2),
                             round(r["random_mean"], 2), round(r["e_rel"], 2),
                             round(r["diff_mean"], 2), round(r["diff_low"], 2),
                             round(r["diff_high"], 2), round(r["ga_better"], 1)])

    header = " & ".join(a.replace("-", "--") for a in labels)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Vaccine allocation (\% of the budget per age group) and outcome for "
        + f"{len(runs)} independent GA runs, each evaluated on the same "
        + f"{len(first['seeds'])} paired simulation runs. Random immunization gives "
        + f"{first['random_mean']:.1f}\\% infected.}}",
        r"\label{tab:ga-runs}",
        r"\begin{tabular}{l" + "r" * len(labels) + "rr}",
        r"\toprule",
        f"GA seed & {header} & Infected (\\%) & $E_\\text{{rel}}$ (\\%) \\\\",
        r"\midrule",
    ]
    for r in runs:
        shares = " & ".join(f"{s * 100:.1f}" for s in r["allocation"])
        lines.append(f"{r['ga_seed']} & {shares} & {r['ga_mean']:.1f} & {r['e_rel']:.1f} \\\\")
    lines += [r"\midrule",
              "Mean & " + " & ".join(f"{s * 100:.1f}" for s in allocations.mean(axis=0))
              + f" & {np.mean([r['ga_mean'] for r in runs]):.1f} & {e_rel.mean():.1f} \\\\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(args.out, "ga_runs_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # Figure: allocation per age group, random (population share) + each GA run
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": TEXT_SECONDARY,
                         "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
                         "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e6",
                         "axes.axisbelow": True})
    sizes = model.group_sizes(first["n"])
    series = [("Random (population share)", sizes / sizes.sum())] + \
             [(f"GA seed {r['ga_seed']}", r["allocation"]) for r in runs]
    x = np.arange(len(labels))
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    for k, (name, values) in enumerate(series):
        ax.bar(x - 0.4 + width * (k + 0.5), np.asarray(values) * 100, width * 0.92,
               color=COLOURS[k % len(COLOURS)], label=name)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Age group (years)")
    ax.set_ylabel("Share of vaccine budget (%)")
    ax.set_ylim(0, max(np.max(v) for _, v in series) * 100 * 1.12)
    ax.set_title(f"Vaccine allocation in {len(runs)} independent GA runs",
                 loc="left", fontweight="bold", fontsize=9)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, "figures", f"fig_ga_runs.{ext}"), dpi=200,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"\nWrote ga_runs_comparison.csv, ga_runs_table.tex and "
          f"figures/fig_ga_runs.* in {args.out}/")


if __name__ == "__main__":
    main()
