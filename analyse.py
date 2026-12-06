"""Tables and figures for the Results section.

Reads the files written by ga.py and run_experiment.py and produces:

    results/summary.txt            all numbers, human readable
    results/summary_table.tex      LaTeX table (booktabs) for Section 6
    results/infected_by_age.csv    mean number infected per age group
    results/figures/*.pdf/.png     figures (PDF for LaTeX, PNG for a quick look)

Usage:
    python analyse.py               # reads and writes in results/
    python analyse.py --scenario sd_r0_4.5
"""

import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import model

NAMES = {"none": "None", "random": "Random", "pro-rata": "Pro-rata",
"equal": "Equal", "ga": "GA"}
COLOURS = {"none": "#9c9c9c", "random": "#257de0", "pro-rata": "#ee7fac", "equal": "#2ecc71", "ga": "#f47230"}
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": TEXT_SECONDARY,
    "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 200,
})

def find_file(folder, prefix, tag, ext):
    """Path of a result file for one scenario, e.g. ga_history_baseline_r0_1.65.csv.

    ga.py writes R0 as 8.0 and run_experiment.py as 8, so both spellings are tried.
    """
    matrix, r0 = tag.split("_r0_")
    for r in (r0, f"{float(r0):g}", str(float(r0))):
        path = os.path.join(folder, f"{prefix}_{matrix}_r0_{r}.{ext}")
        if os.path.exists(path):
            return path
    return None

def load_experiment(path):
    data = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            data.setdefault(row["strategy"], []).append(row)
    out = {}
    for name, rows in data.items():
        rows.sort(key=lambda r: int(r["seed"]))
        out[name] = {
            "seed": np.array([int(r["seed"]) for r in rows]),
            "final_size": np.array([int(r["final_size"]) for r in rows]),
            "peak": np.array([int(r["peak"]) for r in rows]),
            "days": np.array([int(r["days"]) for r in rows]),
            "by_age": np.array([[int(r[f"infected_{a}"]) for a in model.AGE_LABELS]
                                for r in rows]),
        }
    return out


def paired_stats(random_values, ga_values):
    """Mean paired difference (random - GA) with a 95% CI and Wilcoxon test."""
    diff = random_values - ga_values
    mean = diff.mean()
    half_width = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
    if np.all(diff == 0):
        p_value = 1.0
    else:
        p_value = stats.wilcoxon(random_values, ga_values).pvalue
    return {"mean": mean, "ci_low": mean - half_width, "ci_high": mean + half_width,
            "sd": diff.std(ddof=1), "p_wilcoxon": p_value,
            "share_ga_better": np.mean(diff > 0), "share_equal": np.mean(diff == 0)}


def save(fig, folder, name):
    fig.savefig(os.path.join(folder, name + ".pdf"))
    fig.savefig(os.path.join(folder, name + ".png"))
    plt.close(fig)


def figure_outcomes(exp, strategies, n, folder):
    """Boxplots of final epidemic size and peak prevalence (% of N)."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6))
    for ax, key, title in [(axes[0], "final_size", "Final epidemic size"),
                           (axes[1], "peak", "Peak prevalence")]:
        values = [exp[s][key] / n * 100 for s in strategies]
        box = ax.boxplot(values, widths=0.5, patch_artist=True, showfliers=True,
                         medianprops={"color": TEXT, "linewidth": 1.5},
                         whiskerprops={"color": TEXT_SECONDARY},
                         capprops={"color": TEXT_SECONDARY},
                         flierprops={"marker": "o", "markersize": 3,
                                     "markerfacecolor": TEXT_SECONDARY,
                                     "markeredgecolor": "none", "alpha": 0.5})
        for patch, s in zip(box["boxes"], strategies):
            patch.set_facecolor(COLOURS[s])
            patch.set_edgecolor("white")
            patch.set_linewidth(2)
        ax.set_xticks(range(1, len(strategies) + 1),
                      [NAMES[s] for s in strategies])
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel("% of population")
        ax.set_ylim(0, max(np.max(v) for v in values) * 1.2)
        for i, v in enumerate(values, start=1):
            ax.annotate(f"{np.mean(v):.1f}%", (i, np.max(v)), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=7.5, color=TEXT)
    fig.tight_layout()
    save(fig, folder, "fig_outcomes")


def figure_allocation(allocation, sizes, folder):
    """GA share of the budget per age group vs the random (pro-rata) share."""
    pro_rata = sizes / sizes.sum()
    x = np.arange(len(model.AGE_LABELS))
    width = 0.38
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    ax.bar(x - width / 2 - 0.01, pro_rata * 100, width, color=COLOURS["random"],
           label="Random (expected share = population share)")
    ax.bar(x + width / 2 + 0.01, np.asarray(allocation) * 100, width,
           color=COLOURS["ga"], label="GA allocation")
    for xi, v in zip(x, np.asarray(allocation) * 100):
        ax.annotate(f"{v:.0f}%", (xi + width / 2 + 0.01, v), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.5, color=TEXT)
    ax.set_xticks(x, model.AGE_LABELS)
    ax.set_ylim(0, max(np.max(allocation), np.max(pro_rata)) * 100 * 1.15)
    ax.set_xlabel("Age group (years)")
    ax.set_ylabel("Share of vaccine budget (%)")
    ax.set_title("Vaccine allocation per age group", loc="left", fontweight="bold")
    ax.legend(loc="upper right")
    fig.tight_layout()
    save(fig, folder, "fig_allocation")


def figure_convergence(history_path, folder):
    """Best and mean fitness per generation."""
    with open(history_path) as f:
        rows = list(csv.DictReader(f))
    gen = np.array([int(r["generation"]) for r in rows])
    best = np.array([float(r["best_fitness"]) for r in rows]) * 100
    mean = np.array([float(r["mean_fitness"]) for r in rows]) * 100
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    ax.plot(gen, mean, color=COLOURS["random"], linewidth=2, label="Population mean")
    ax.plot(gen, best, color=COLOURS["ga"], linewidth=2, label="Best candidate")
    for y, label in [(mean[-1], "Population mean"), (best[-1], "Best candidate")]:
        ax.annotate(label, (gen[-1], y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=TEXT)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Mean final size (% of N)")
    ax.set_title("GA convergence (fitness on each generation's seeds)",
                 loc="left", fontweight="bold")
    ax.set_xlim(gen[0], gen[-1] + max(3, len(gen) * 0.25))
    ax.set_xticks(range(0, gen[-1] + 1, 10))
    ax.legend(loc="upper right")
    fig.tight_layout()
    save(fig, folder, "fig_convergence")


def figure_curves(curves_path, strategies, n, folder):
    """Mean number of infected per day over the first runs."""
    curves = np.load(curves_path)
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    for s in strategies:
        mean_curve = curves[s].mean(axis=0) / n * 100
        days = np.arange(len(mean_curve))
        ax.plot(days, mean_curve, color=COLOURS[s], linewidth=2, label=NAMES[s])
        peak_day = int(np.argmax(mean_curve))
        ax.annotate(NAMES[s], (peak_day, mean_curve[peak_day]), xytext=(4, 4),
                    textcoords="offset points", fontsize=7.5, color=TEXT)
    ax.set_xlabel("Day")
    ax.set_ylabel("Infected (% of N)")
    ax.set_title(f"Mean epidemic curve (first {curves[strategies[0]].shape[0]} runs)",
                 loc="left", fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right")
    fig.tight_layout()
    save(fig, folder, "fig_curves")


def figure_paired_difference(exp, n, folder):
    """Per-seed difference in final size, random minus GA."""
    diff = (exp["random"]["final_size"] - exp["ga"]["final_size"]) / n * 100
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    ax.hist(diff, bins=30, color=COLOURS["ga"], edgecolor="white", linewidth=1)
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.annotate("GA better →", (0, 1), xycoords=("data", "axes fraction"),
                xytext=(6, -10), textcoords="offset points", fontsize=7.5,
                color=TEXT_SECONDARY)
    ax.set_xlabel("Final size, random minus GA (percentage points of N)")
    ax.set_ylabel("Number of seeds")
    ax.set_title("Paired difference per seed", loc="left", fontweight="bold")
    fig.tight_layout()
    save(fig, folder, "fig_paired_difference")


def latex_table(exp, strategies, n, e_rel, paired):
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Epidemic outcomes over " + str(len(exp["random"]["final_size"]))
        + r" paired simulation runs (mean $\pm$ standard deviation, \% of the population).}",
        r"\label{tab:results}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Strategy & Final epidemic size $R_\infty$ & Peak prevalence $I_{\max}$ \\",
        r"\midrule",
    ]
    for s in strategies:
        f = exp[s]["final_size"] / n * 100
        p = exp[s]["peak"] / n * 100
        lines.append(f"{NAMES[s]} & {f.mean():.1f} $\\pm$ {f.std(ddof=1):.1f} & "
                     f"{p.mean():.1f} $\\pm$ {p.std(ddof=1):.1f} \\\\")
    lines += [
        r"\midrule",
        f"\\multicolumn{{3}}{{l}}{{Relative effectiveness $E_\\text{{rel}}$ = {e_rel:.1f}\\%; "
        f"paired difference (random $-$ GA) = {paired['mean'] / n * 100:.1f} pp "
        f"[95\\% CI {paired['ci_low'] / n * 100:.1f}, {paired['ci_high'] / n * 100:.1f}]}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results")
    parser.add_argument("--scenario", default="baseline_r0_1.65")
    args = parser.parse_args()
    folder = args.results
    tag = args.scenario
    figures = os.path.join(folder, "figures")
    os.makedirs(figures, exist_ok=True)

    with open(find_file(folder, "experiment_settings", tag, "json")) as f:
        settings = json.load(f)
    n = settings["n"]
    sizes = np.array(settings["group_sizes"])
    exp = load_experiment(find_file(folder, "experiment", tag, "csv"))
    strategies = list(exp)
    assert (exp["random"]["seed"] == exp["ga"]["seed"]).all(), "runs are not paired"

    mean_random = exp["random"]["final_size"].mean()
    mean_ga = exp["ga"]["final_size"].mean()
    e_rel = (1 - mean_ga / mean_random) * 100
    paired_final = paired_stats(exp["random"]["final_size"], exp["ga"]["final_size"])
    paired_peak = paired_stats(exp["random"]["peak"], exp["ga"]["peak"])

    lines = [f"N = {n}, budget = {settings['budget']} doses, "
             f"initial infected = {settings['initial_infected']}, "
             f"p_inf = {settings['p_inf']:.4f}, p_rec = {settings['p_rec']:.3f}, "
             f"R0 = {settings['r0']:.2f}, runs = {settings['runs']} "
             f"(seeds {settings['first_seed']}-{settings['first_seed'] + settings['runs'] - 1})",
             "GA allocation: " + ", ".join(
                 f"{a} {s:.1%}" for a, s in zip(model.AGE_LABELS, settings["allocation"])),
             ""]
    for s in strategies:
        f_, p_ = exp[s]["final_size"], exp[s]["peak"]
        lines.append(f"{NAMES[s]:>15}: final size {f_.mean():7.1f} ({f_.mean() / n:.1%}) "
                     f"sd {f_.std(ddof=1):6.1f} median {np.median(f_):6.0f} | "
                     f"peak {p_.mean():6.1f} ({p_.mean() / n:.1%}) sd {p_.std(ddof=1):5.1f} | "
                     f"days {exp[s]['days'].mean():5.1f}")
    lines += ["",
              f"Relative effectiveness E_rel (Eq. 5): {e_rel:.2f}%"]
    for label, ps in [("final size", paired_final), ("peak", paired_peak)]:
        lines.append(
            f"Paired difference in {label} (random - GA): mean {ps['mean']:.1f} "
            f"[95% CI {ps['ci_low']:.1f}, {ps['ci_high']:.1f}], sd {ps['sd']:.1f}, "
            f"Wilcoxon p = {ps['p_wilcoxon']:.2g}, GA better in "
            f"{ps['share_ga_better']:.0%} of seeds (equal in {ps['share_equal']:.0%})")
    summary = "\n".join(lines)
    print(summary)
    with open(os.path.join(folder, "summary.txt"), "w") as f:
        f.write(summary + "\n")
    with open(os.path.join(folder, "summary_table.tex"), "w") as f:
        f.write(latex_table(exp, strategies, n, e_rel, paired_final) + "\n")

    with open(os.path.join(folder, "infected_by_age.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["strategy", *model.AGE_LABELS])
        writer.writerow(["group_size", *sizes])
        for s in strategies:
            writer.writerow([s, *np.round(exp[s]["by_age"].mean(axis=0), 1)])

    figure_outcomes(exp, strategies, n, figures)
    figure_allocation(settings["allocation"], sizes, figures)
    history = find_file(folder, "ga_history", tag, "csv")
    if history:
        figure_convergence(history, figures)
    curves = find_file(folder, "curves", tag, "npz")
    if curves:
        figure_curves(curves, strategies, n, figures)
    figure_paired_difference(exp, n, figures)
    print(f"\nWrote summary.txt, summary_table.tex, infected_by_age.csv and "
          f"figures/ in {folder}/")


if __name__ == "__main__":
    main()
