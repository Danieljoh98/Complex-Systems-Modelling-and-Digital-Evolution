# Running the experiment

The experiment compares random vaccination (baseline) with a vaccine
allocation across age groups found by a genetic algorithm (GA), on an
age-structured contact network built from Norwegian contact data.

## Files

| File | What it does |
|---|---|
| `model.py` | Population, network, both vaccination strategies, SIRV simulation. Run it alone for a quick self-check. |
| `ga.py` | Genetic algorithm. Writes `results/best_allocation_<scenario>.json`, `ga_history_<scenario>.csv`, `validation_<scenario>.csv`. |
| `run_experiment.py` | Paired comparison on 5000 new seeds. Writes `results/experiment_<scenario>.csv` and `curves_<scenario>.npz`. |
| `analyse.py` | Numbers, LaTeX table and figures for the Results section. |
| `check_network.py` | Checks that the generated networks reproduce the contact matrix (Section 4.2.2). |
| `graphs.ipynb` | Figure 2 in the report (GA allocation and final size for all scenarios). |
| `net-epidemics-age.py` | PyCX GUI version for looking at one outbreak (optional). |

`<scenario>` is `<matrix>_r0_<R0>`, for example `baseline_r0_1.65` or `sd_r0_4.5`.

## Install and run

```bash
pip install -r requirements.txt
python model.py                      # self-check: contacts per age group, one run per strategy
python ga.py --r0 1.65 --matrix baseline --pop-size 160 --generations 80 --runs-per-eval 48 --validation-runs 500 --workers 4
python run_experiment.py --allocation results/best_allocation_baseline_r0_1.65.json --runs 5000 --workers 4
python analyse.py --scenario baseline_r0_1.65   # tables and figures in results/
```

Repeat with `--matrix baseline` or `--matrix sd` and `--r0 1.33`, `1.65`, `4.5`, `8.0` or `14.5`.
The sd runs at R0 = 1.33, 1.65, 4.5 and 14.5 used `--runs-per-eval 72`.
`--workers` sets the number of CPU cores. Use 1 if parallel runs cause problems.

## Cross-evaluation

The GA strategy for R0 = 1.65 is tested at R0 = 4.5, 8 and 14.5, and the strategy
for R0 = 8 at R0 = 1.33, for both matrices. Results are in `results/cross/`.

```bash
python run_experiment.py --allocation results/best_allocation_baseline_r0_1.65.json --r0 4.5 --runs 5000 --out results/cross
python analyse.py --results results/cross --scenario baseline_r0_4.5
```

## Network check (Section 4.2.2)

```bash
python check_network.py              # about 10 s
```

Builds 20 networks with the baseline matrix and compares the mean number of contacts
between every pair of age groups with the adjusted contact matrix (Eq. 1). Writes
`results/network_check.csv`, `results/network_check_table.tex` (contacts per
age group: survey, adjusted, network) and `results/figures/fig_network_check.pdf`.

## Parameters (top of `model.py`)

| Parameter | Value | Source / report section |
|---|---|---|
| Population size `N` | 5000 | Backhausz et al. (2022); 5.1.1 |
| Initially infected | 0.6% of N (30) | Patel et al. (2005); 5.1.2 |
| Order | Initially infected are drawn first and never vaccinated | 5.1.2 |
| Time step | 1 day | 5.1.6 |
| Recovery probability `P_REC` | 1/4.1 per day | Patel et al. (2005); 5.1.4 |
| `R0` | 1.65, `p_inf` is calibrated to it (also 1.33, 4.5, 8 and 14.5 with `--r0`) | Biggerstaff et al. (2014); 5.1.3 |
| Budget | 10% of N (500 doses), 100% efficacy | 5.1.5 |
| Contacts | 2017 baseline matrix, or social distancing matrix with `--matrix sd` | Veneti et al. (2024); Figure 1a, 1b |
| Population shares | Statistics Norway 2026 (table 10211) | 4.1 |

`p_inf` is recalculated automatically from `R0`, so after changing the
population shares just run the four commands again.

## GA settings

160 candidates, 80 generations, 48 runs per evaluation (72 for sd at R0 = 1.33, 1.65,
4.5 and 14.5), tournament size 3, arithmetic crossover (rate 0.9), Gaussian mutation
(rate 0.3 per gene, sd 0.05), 2 elites. The initial population contains a pro-rata
strategy, an equal split and random shares. Each generation uses new seeds; all
candidates in a generation share them. The final population is re-evaluated on 500
validation seeds and the best one is saved. These settings are given on the command
line; the defaults in `ga.py` are smaller. The GA was run once per scenario.

## Seeds

| Seeds | Used for |
|---|---|
| 0-3839 | GA training (48 per generation; 0-5759 with 72) |
| 8000-8499 | GA validation (picking the final strategy) |
| 10000-14999 | Final comparison and cross-evaluation (never seen by the GA) |

Each seed is split into four independent random streams (network, initial
infections, vaccination, transmission). Strategies run on the same seed
share the network, the initially infected people and the transmission
draws, so the comparison is paired.

## Built on

The simulation logic builds on PyCX (Sayama, 2013). `pycxsimulator.py` is from
PyCX and is covered by `LICENSE`. Added in this project: the age-structured network
from contact data, age-based vaccination, the GA, the paired experiment and the
analysis.
