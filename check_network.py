"""Check that the generated networks reproduce the contact matrix.

Section 4.2.2 says that the average number of contacts within and between
age groups is compared with the adjusted contact matrix (Eq. 1). This script
does that comparison. It builds several networks, counts for every pair of
age groups how many contacts a person in group a has with group b, and
compares the average with the adjusted matrix C~ that the network is built
from.

Writes:
    results/network_check.csv            target and realised value for all 36 cells
    results/network_check_table.tex      LaTeX table: contacts per age group
    results/figures/fig_network_check.*  realised vs target for all 36 cells

Usage:
    python check_network.py                # N = 5000, 20 networks
    python check_network.py --networks 50
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import model

FIRST_SEED = 20_000          # separate from the GA and experiment seeds
WITHIN = "#f47230"
BETWEEN = "#257de0"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"


def realised_contacts(scenario):
    """Mean contacts of one person in group a with group b in one network."""
    groups = len(scenario.sizes)
    a = scenario.age_groups[scenario.edges[:, 0]]
    b = scenario.age_groups[scenario.edges[:, 1]]
    counts = np.zeros((groups, groups))
    np.add.at(counts, (a, b), 1)   # every edge is counted from both ends,
    np.add.at(counts, (b, a), 1)   # so a within-group edge adds 2 to the diagonal
    return counts / scenario.sizes[:, None]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=model.N)
    parser.add_argument("--networks", type=int, default=20)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    figures = os.path.join(args.out, "figures")
    os.makedirs(figures, exist_ok=True)

    sizes = model.group_sizes(args.n)
    target = model.mean_contacts_between_groups(sizes)       # C~ from Eq. (1)
    realised = np.array([realised_contacts(model.Scenario(FIRST_SEED + i, n=args.n))
                         for i in range(args.networks)])
    mean = realised.mean(axis=0)
    sd = realised.std(axis=0, ddof=1)

    labels = model.AGE_LABELS
    with open(os.path.join(args.out, "network_check.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["from_group", "to_group", "target", "realised_mean", "realised_sd"])
        for i, a in enumerate(labels):
            for j, b in enumerate(labels):
                writer.writerow([a, b, round(target[i, j], 4), round(mean[i, j], 4),
                                 round(sd[i, j], 4)])

    # Contacts per person in each age group (row sums)
    target_total = target.sum(axis=1)
    realised_total = realised.sum(axis=2)            # networks x groups
    data_total = model.CONTACT_MATRIX.sum(axis=1)    # survey row sums, before adjustment

    print(f"N = {args.n}, {args.networks} networks")
    print(f"{'Age':>6} {'survey':>8} {'adjusted':>9} {'network':>14}")
    for i, a in enumerate(labels):
        print(f"{a:>6} {data_total[i]:8.2f} {target_total[i]:9.2f} "
              f"{realised_total[:, i].mean():8.2f} ± {realised_total[:, i].std(ddof=1):.2f}")
    abs_diff = np.abs(mean - target)
    big = target >= 1
    print(f"\nLargest absolute difference over the 36 cells: {abs_diff.max():.3f} contacts")
    print(f"Largest relative difference for cells with at least 1 contact: "
          f"{(abs_diff[big] / target[big]).max():.1%}")

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Mean daily contacts per person in each age group: survey values (row sums of Figure~1a), "
        r"adjusted reciprocal values (row sums of $\tilde{C}$, Eq.~1) and the generated networks "
        f"(mean $\\pm$ standard deviation over {args.networks} networks, "
        f"$N = {args.n:,}$).}}".replace(f"{args.n:,}", f"{args.n:,}".replace(",", "{,}")),
        r"\label{tab:network-check}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Age group & Survey & Adjusted & Network \\",
        r"\midrule",
    ]
    for i, a in enumerate(labels):
        lines.append(f"{a.replace('-', '--')} & {data_total[i]:.2f} & {target_total[i]:.2f} & "
                     f"{realised_total[:, i].mean():.2f} $\\pm$ {realised_total[:, i].std(ddof=1):.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(args.out, "network_check_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # Figure: realised vs target for all 36 cells
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": TEXT_SECONDARY,
                         "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY})
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    limit = max(target.max(), mean.max()) * 1.08
    ax.plot([0, limit], [0, limit], color=TEXT_SECONDARY, linewidth=1,
            linestyle="--", zorder=1)
    off = ~np.eye(len(labels), dtype=bool)
    ax.scatter(target[off], mean[off], s=28, color=BETWEEN, edgecolor="white",
               linewidth=1, label="Between age groups", zorder=2)
    ax.scatter(np.diag(target), np.diag(mean), s=28, color=WITHIN, edgecolor="white",
               linewidth=1, label="Within an age group", zorder=3)
    top = np.argmax(np.diag(target))
    ax.annotate(f"{labels[top]} with {labels[top]}", (target[top, top], mean[top, top]),
                xytext=(-6, 4), textcoords="offset points", ha="right",
                fontsize=7.5, color=TEXT)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel(r"Target contacts, adjusted matrix $\tilde{C}$")
    ax.set_ylabel("Contacts in generated networks")
    ax.set_title("Network vs contact matrix", loc="left", fontweight="bold", fontsize=9)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(figures, f"fig_network_check.{ext}"), dpi=200,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"\nWrote network_check.csv, network_check_table.tex and "
          f"figures/fig_network_check.* in {args.out}/")


if __name__ == "__main__":
    main()
