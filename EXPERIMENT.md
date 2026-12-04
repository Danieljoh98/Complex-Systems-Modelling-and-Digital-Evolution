# Running the experiment

The experiment compares random vaccination (baseline) with a vaccine
allocation across age groups found by a genetic algorithm (GA), on an
age-structured contact network built from Norwegian contact data.

## Files

| File | What it does |
|---|---|
| `model.py` | Population, network, both vaccination strategies, SIRV simulation. Run it alone for a quick self-check. |
| `ga.py` | Genetic algorithm. Writes `results/best_allocation.json`, `ga_history.csv`, `validation.csv`. |
| `run_experiment.py` | Paired comparison on 500 new seeds. Writes `results/experiment.csv` and `curves.npz`. |
| `analyse.py` | Numbers, LaTeX table and figures for the Results section. |
| `check_network.py` | Checks that the generated networks reproduce the contact matrix (Section 4.2.2). |
| `compare_ga_runs.py` | Compares GA runs with different seeds, to show that the result is stable. |
| `net-epidemics-age.py` | PyCX GUI version for looking at one outbreak (optional). |

## Install and run (about 3-5 minutes in total)

```bash
pip install -r requirements.txt
python model.py                      # self-check: contacts per age group, one run per strategy
python ga.py --workers 4             # about 2 min
python run_experiment.py --workers 4 # about 1 min
python analyse.py                    # tables and figures in results/
```

`--workers` sets the number of CPU cores. Use 1 if parallel runs cause problems.

## Network check (Section 4.2.2)

```bash
python check_network.py              # about 10 s
```

Builds 20 networks and compares the mean number of contacts between every
pair of age groups with the adjusted contact matrix (Eq. 1). Writes
`results/network_check.csv`, `results/network_check_table.tex` (contacts per
age group: survey, adjusted, network) and `results/figures/fig_network_check.pdf`.

## Repeated GA runs

The GA is stochastic, so run it with a few different seeds. Each run is
evaluated on the same 500 seeds, so the random baseline is identical in
every folder.

```bash
python ga.py --seed 1 --workers 4 --out results_seed1
python run_experiment.py --allocation results_seed1/best_allocation.json --workers 4 --out results_seed1
python ga.py --seed 2 --workers 4 --out results_seed2
python run_experiment.py --allocation results_seed2/best_allocation.json --workers 4 --out results_seed2
python compare_ga_runs.py            # finds results, results_seed1, results_seed2
```

Writes `results/ga_runs_comparison.csv`, `results/ga_runs_table.tex` (allocation
and E_rel per GA run) and `results/figures/fig_ga_runs.pdf`.

## Parameters (top of `model.py`)

| Parameter | Value | Source / report section |
|---|---|---|
| Population size `N` | 5000 | Backhausz et al. (2022); 5.1.1 |
| Initially infected | 0.6% of N (30) | Patel et al. (2005); 5.1.2 |
| Order | Initially infected are drawn first and never vaccinated | 5.1.2 |
| Time step | 1 day | 5.1.6 |
| Recovery probability `P_REC` | 1/4.1 per day | Patel et al. (2005); 5.1.4 |
| `R0` | 1.65, `p_inf` is calibrated to it | Biggerstaff et al. (2014); 5.1.3 |
| Budget | 10% of N (500 doses), 100% efficacy | 5.1.5 |
| Contacts | 2017 baseline matrix | Veneti et al. (2024); Figure 1a |
| **Population shares** | **PLACEHOLDER - replace with SSB numbers for all of Norway** | 4.1 |

`p_inf` is recalculated automatically from `R0`, so after changing the
population shares just run the four commands again.

## GA settings (top of `ga.py`)

20 candidates, 30 generations, 10 runs per evaluation, tournament size 3,
blend crossover (rate 0.9), Gaussian mutation (rate 0.3 per gene, sd 0.05),
2 elites. The initial population contains a pro-rata strategy and an equal
split. Each generation uses new seeds; all candidates in a generation share
them. The final population is re-evaluated on 100 validation seeds and the
best one is saved.

## Seeds

| Seeds | Used for |
|---|---|
| 0-899 | GA training (10 per generation) |
| 900-999 | GA validation (picking the final strategy) |
| 10000-10499 | Final comparison (never seen by the GA) |

Each seed is split into four independent random streams (network, initial
infections, vaccination, transmission). Strategies run on the same seed
share the network, the initially infected people and the transmission
draws, so the comparison is paired.

## Built on

The simulation logic started from `net-epidemics.py`, which builds on PyCX
(Sayama, 2013). Added in this project: the age-structured network from
contact data, age-based vaccination, the GA, the paired experiment and the
analysis.
