"""Network SIRV model with six age groups.

This module holds everything the experiments share: the population, the
age-structured contact network, the two vaccination strategies (random and
age-based) and the epidemic simulation itself.

Model summary
-------------
* Each person is a node with one of six age groups.
* Edges are fixed contacts. Two people are connected with a probability that
  depends only on their two age groups (a stochastic block model, i.e. an
  Erdos-Renyi graph within and between each pair of age groups). The
  probabilities are chosen so that the expected number of contacts between
  groups matches the 2017 baseline contact matrix (Veneti et al., 2024).
* Time steps are days. Each day, a susceptible person with k infected
  neighbours becomes infected with probability 1 - (1 - p_inf)^k, and each
  infected person recovers with probability p_rec. All updates use the
  states at the start of the day (synchronous update).
* Vaccinated people are fully protected for the whole outbreak. There is no
  reinfection, so the outbreak ends when nobody is infected.

Pairing (common random numbers)
-------------------------------
Every simulation run is identified by an integer seed. The seed is split into
four independent random streams: network, initial infections, vaccination
and transmission. Two strategies run with the same seed therefore share the
same network, the same initially infected people and the same random draws
for transmission, so differences in outcome come from the strategy.
"""

import numpy as np
import networkx as nx
from scipy import sparse

# ---------------------------------------------------------------------------
# Data and default parameters
# ---------------------------------------------------------------------------

AGE_LABELS = ("0-4", "5-17", "18-29", "30-49", "50-69", "70+")

# PLACEHOLDER: replace with the population shares for all of Norway from
# Michael's table (SSB). The six values must sum to 1.
POPULATION_SHARES = np.array([0.049, 0.1467, 0.1492, 0.2699, 0.246, 0.1391])

# Mean daily contacts, 2017 pre-pandemic baseline (Veneti et al., 2024),
# Figure 1a in the report. Row = age group of the person, column = age group
# of the contact.
CONTACT_MATRIX = np.array([
    [5.0, 2.2, 1.6, 3.9, 1.0, 0.3],
    [0.8, 11.9, 1.2, 6.0, 0.8, 0.2],
    [0.6, 1.2, 6.8, 3.7, 1.7, 0.3],
    [0.8, 3.5, 2.1, 6.3, 2.7, 0.6],
    [0.2, 0.5, 1.2, 3.2, 3.5, 0.8],
    [0.1, 0.3, 0.4, 1.5, 1.6, 1.5],
])

CONTACT_MATRIX_SD = np.array([
    [1.43, 0.67, 0.20, 0.62, 0.22, 0.08],
    [0.20, 3.40, 0.43, 0.97, 0.42, 0.23],
    [0.08, 0.40, 1.52, 1.00, 0.83, 0.20],
    [0.12, 0.53, 0.57, 1.38, 0.77, 0.25],
    [0.08, 0.27, 0.53, 0.90, 1.28, 0.32],
    [0.00, 0.28, 0.27, 0.52, 0.62, 0.97],
])

N = 5000                         # population size (Section 5.1.1)
INITIAL_INFECTED_FRACTION = 0.006  # 0.6% as in Patel et al. (2005) (5.1.2)
INFECTIOUS_PERIOD_DAYS = 4.1     # Patel et al. (2005) (5.1.4)
P_REC = 1 / INFECTIOUS_PERIOD_DAYS
R0 = 1.65                        # 1957 pandemic median, Biggerstaff et al. (2014)
BUDGET_FRACTION = 0.10           # vaccine doses as a share of N (5.1.5)

S, I, R, V = 0, 1, 2, 3          # susceptible, infected, recovered, vaccinated


# ---------------------------------------------------------------------------
# Population and network
# ---------------------------------------------------------------------------

def group_sizes(n=N, shares=POPULATION_SHARES):
    """Number of people in each age group (rounded so they sum to n)."""
    shares = np.asarray(shares, dtype=float)
    shares = shares / shares.sum()
    raw = shares * n
    sizes = np.floor(raw).astype(int)
    leftover = n - sizes.sum()
    sizes[np.argsort(-(raw - sizes))[:leftover]] += 1
    return sizes


def mean_contacts_between_groups(sizes, contact_matrix=CONTACT_MATRIX):
    """Expected contacts of one person in group a with group b.

    Survey matrices are not exactly reciprocal (the contacts children report
    with adults do not match those adults report with children). A network
    must be reciprocal, so the total number of contacts between two groups is
    averaged over both directions.
    """
    totals = contact_matrix * sizes[:, None]
    totals = (totals + totals.T) / 2
    contacts = totals / sizes[:, None]
    np.fill_diagonal(contacts, np.diag(contact_matrix))
    return contacts


def edge_probabilities(sizes, contact_matrix=CONTACT_MATRIX):
    """Probability that two people in groups a and b are connected."""
    contacts = mean_contacts_between_groups(sizes, contact_matrix)
    probabilities = contacts / sizes[None, :]
    # Within a group, a person can connect to the other (size - 1) members.
    np.fill_diagonal(probabilities, np.diag(contact_matrix) / (sizes - 1))
    return np.minimum(probabilities, 1.0)


def calibrate_p_inf(sizes, r0=R0, p_rec=P_REC, contact_matrix=CONTACT_MATRIX):
    """Daily infection probability per contact that gives the target R0.

    In this network an infected person in group a has on average
    contacts[a, b] contacts in group b, so R0 is the largest eigenvalue of the
    contact matrix times the chance T that an infected person infects a given
    contact before recovering. With daily steps,
    T = p_inf / (1 - (1 - p_inf) * (1 - p_rec)), which is solved for p_inf.
    """
    contacts = mean_contacts_between_groups(sizes, contact_matrix)
    spectral_radius = max(abs(np.linalg.eigvals(contacts)))
    transmissibility = r0 / spectral_radius
    return transmissibility * p_rec / (1 - transmissibility * (1 - p_rec))

def compute_r0(sizes, p_inf, contact_matrix, p_rec=P_REC):
    """_summary_

    Args:
        sizes (_type_): _description_
        p_inf (_type_): _description_
        contact_matrix (_type_): _description_
        p_rec (_type_, optional): _description_. Defaults to P_REC.

    Returns:
        _type_: _description_
    """
    contacts = mean_contacts_between_groups(sizes, contact_matrix)
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(contacts))))
    transmissibility = p_inf / (p_inf + p_rec - p_inf * p_rec)
    return transmissibility * spectral_radius

def adjust_baseline_reproduction(sizes, matrix_name, r0=None, p_rec=P_REC):
    """Calibrate baseline infection probability from a baseline R0 and adjust the
    effective reproduction number when evaluating under social distancing (SD). 
    This uses the inverse of calibrate_p_inf 

    Args:
        sizes (np.ndarray): Population counts per age group.
        matrix_name (str): Contact regime name, either "baseline" or "sd".
        r0 (float, optional): Target baseline basic reproduction number. Defaults to
            None, in which case R0 is used.
        p_rec (float, optional): Daily recovery probability. Defaults to P_REC.

    Raises:
        ValueError: If matrix_name is not "baseline" or "sd".

    Returns:
        tuple[np.ndarray, float, float, float]: (contact_matrix, p_inf,
            baseline_r0, effective_r0), where p_inf is calibrated on the
            baseline matrix at baseline_r0 and effective_r0 equals
            baseline_r0 for "baseline" or the computed R0 for "sd".
    """
    baseline_r0 = R0 if r0 is None else float(r0)
    p_inf = calibrate_p_inf(sizes, r0=baseline_r0, p_rec=p_rec, contact_matrix=CONTACT_MATRIX)
    if matrix_name == "baseline":
        contact_matrix = CONTACT_MATRIX
        effective_r0 = baseline_r0
    elif matrix_name == "sd":
        contact_matrix = CONTACT_MATRIX_SD
        effective_r0 = compute_r0(sizes, p_inf, contact_matrix, p_rec=p_rec)
    else:
        raise ValueError(f"Unknown matrix: {matrix_name}")
    return contact_matrix, p_inf, baseline_r0, effective_r0


def build_network(sizes, probabilities, rng):
    """Age-structured random network. Returns age groups and edge list."""
    graph = nx.stochastic_block_model(
        sizes.tolist(), probabilities.tolist(),
        seed=int(rng.integers(2**31)),
    )
    age_groups = np.repeat(np.arange(len(sizes)), sizes)
    edges = np.array(graph.edges(), dtype=np.int64).reshape(-1, 2)
    return age_groups, edges


def adjacency_matrix(n, edges):
    """Sparse symmetric adjacency matrix, used to count infected neighbours."""
    data = np.ones(2 * len(edges), dtype=np.float32)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, n))


# ---------------------------------------------------------------------------
# One simulation setting ("scenario") per seed
# ---------------------------------------------------------------------------

class Scenario:
    """Everything that must be identical for both strategies in one run."""

    def __init__(self, seed, n=N, shares=POPULATION_SHARES,
                 contact_matrix=CONTACT_MATRIX,
                 initial_infected_fraction=INITIAL_INFECTED_FRACTION):
        self.seed = seed
        self.n = n
        net_seq, init_seq, self.vacc_seq, self.sim_seq = \
            np.random.SeedSequence(seed).spawn(4)

        self.sizes = group_sizes(n, shares)
        probabilities = edge_probabilities(self.sizes, contact_matrix)
        self.age_groups, self.edges = build_network(
            self.sizes, probabilities, np.random.default_rng(net_seq))
        self.adjacency = adjacency_matrix(n, self.edges)

        # Initial infections are drawn before vaccination and are never
        # vaccinated, so every strategy starts from the same infected people.
        n_infected = max(1, round(initial_infected_fraction * n))
        self.initial_infected = np.random.default_rng(init_seq).choice(
            n, size=n_infected, replace=False)

    def vaccination_rng(self):
        """Fresh copy of the vaccination stream (same draws every time)."""
        return np.random.default_rng(self.vacc_seq)

    def transmission_rng(self):
        """Fresh copy of the transmission stream (same draws every time)."""
        return np.random.default_rng(self.sim_seq)


# ---------------------------------------------------------------------------
# Vaccination strategies
# ---------------------------------------------------------------------------

def budget_doses(n=N, budget_fraction=BUDGET_FRACTION):
    """_summary_

    Args:
        n (_type_, optional): _description_. Defaults to N.
        budget_fraction (_type_, optional): _description_. Defaults to BUDGET_FRACTION.

    Returns:
        _type_: _description_
    """
    return int(round(budget_fraction * n))


def random_vaccination(scenario, budget):
    """Baseline: vaccinate random people, ignoring age (Section 4.2)."""
    eligible = np.setdiff1d(np.arange(scenario.n), scenario.initial_infected)
    return scenario.vaccination_rng().choice(eligible, size=budget,
                                             replace=False)


def allocation_to_doses(allocation, capacity, budget):
    """Turn budget shares per age group into whole doses per age group.

    A group never gets more doses than it has eligible people. Doses that do
    not fit are moved to the other groups in proportion to their shares.
    """
    shares = np.clip(np.asarray(allocation, dtype=float), 0, None)
    capacity = np.asarray(capacity, dtype=int)
    if budget > capacity.sum():
        raise ValueError("Budget is larger than the number of eligible people")
    doses = np.zeros(len(shares), dtype=int)
    remaining = budget
    while remaining > 0:
        open_groups = capacity - doses > 0
        weights = shares * open_groups
        if weights.sum() == 0:
            weights = open_groups.astype(float)
        weights = weights / weights.sum()
        raw = remaining * weights
        add = np.floor(raw).astype(int)
        extra = remaining - add.sum()
        add[np.argsort(-(raw - add))[:extra]] += 1
        doses += np.minimum(add, capacity - doses)
        remaining = budget - doses.sum()
    return doses


def age_based_vaccination(scenario, allocation, budget):
    """Proposed strategy: split the budget between age groups (Section 4.3).

    `allocation` holds six non-negative shares that sum to 1. Within an age
    group, the people who are vaccinated are chosen at random.
    """
    rng = scenario.vaccination_rng()
    eligible = np.ones(scenario.n, dtype=bool)
    eligible[scenario.initial_infected] = False
    members = [np.flatnonzero((scenario.age_groups == g) & eligible)
               for g in range(len(scenario.sizes))]
    capacity = np.array([len(m) for m in members])
    doses = allocation_to_doses(allocation, capacity, budget)
    chosen = [rng.choice(m, size=d, replace=False)
              for m, d in zip(members, doses) if d > 0]
    return np.concatenate(chosen) if chosen else np.array([], dtype=int)


# ---------------------------------------------------------------------------
# Epidemic simulation
# ---------------------------------------------------------------------------

def simulate(scenario, vaccinated, p_inf, p_rec=P_REC, max_days=10_000,
             record_curve=False):
    """Run one outbreak until nobody is infected.

    Returns final epidemic size R(T) (Eq. 2, includes the initially infected),
    peak prevalence I_max (Eq. 3), the number of days, the number infected in
    each age group and, if requested, the daily S/I/R/V counts.
    """
    n = scenario.n
    rng = scenario.transmission_rng()
    states = np.full(n, S, dtype=np.int8)
    states[vaccinated] = V
    states[scenario.initial_infected] = I

    infected = states == I
    peak = int(infected.sum())
    curve = [np.bincount(states, minlength=4)] if record_curve else None
    day = 0
    while infected.any() and day < max_days:
        # Draw both random arrays every day for all people, so the stream
        # stays aligned between strategies (person i on day t always gets the
        # same random numbers).
        infection_draws = rng.random(n)
        recovery_draws = rng.random(n)
        infected_neighbours = scenario.adjacency @ infected.astype(np.float32)
        p_infection = 1 - (1 - p_inf) ** infected_neighbours
        new_infections = (states == S) & (infection_draws < p_infection)
        recoveries = infected & (recovery_draws < p_rec)
        states[new_infections] = I
        states[recoveries] = R
        infected = states == I
        peak = max(peak, int(infected.sum()))
        day += 1
        if record_curve:
            curve.append(np.bincount(states, minlength=4))

    ever_infected = (states == R) | (states == I)
    result = {
        "final_size": int(ever_infected.sum()),
        "peak": peak,
        "days": day,
        "infected_by_age": np.bincount(scenario.age_groups[ever_infected],
                                       minlength=len(scenario.sizes)),
    }
    if record_curve:
        result["curve"] = np.array(curve)
    return result


def run_strategy(scenario, strategy, budget, p_inf, p_rec=P_REC,
                 record_curve=False):
    """Run one strategy on one scenario.

    `strategy` is "none", "random" or an array of six budget shares.
    """
    if isinstance(strategy, str) and strategy == "none":
        vaccinated = np.array([], dtype=int)
    elif isinstance(strategy, str) and strategy == "random":
        vaccinated = random_vaccination(scenario, budget)
    else:
        vaccinated = age_based_vaccination(scenario, strategy, budget)
    return simulate(scenario, vaccinated, p_inf, p_rec,
                    record_curve=record_curve)


if __name__ == "__main__":
    # Quick self-check: print the setup and one run of each strategy.
    sizes = group_sizes()
    p_inf = calibrate_p_inf(sizes)
    budget = budget_doses()
    print(f"N={N}, budget={budget} doses, initial infected="
          f"{round(INITIAL_INFECTED_FRACTION * N)}, p_rec={P_REC:.3f}, "
          f"p_inf={p_inf:.4f} (R0={R0})")
    scenario = Scenario(seed=0)
    degree = np.bincount(scenario.edges.ravel(), minlength=N)
    for g, label in enumerate(AGE_LABELS):
        members = scenario.age_groups == g
        print(f"  {label:>6}: {members.sum():5d} people, mean contacts "
              f"{degree[members].mean():5.2f} (data {CONTACT_MATRIX[g].sum():.2f})")
    pro_rata = sizes / sizes.sum()
    for name, strategy in [("none", "none"), ("random", "random"),
                           ("pro-rata", pro_rata)]:
        out = run_strategy(scenario, strategy, budget, p_inf)
        print(f"  {name:>8}: final size {out['final_size']}, "
              f"peak {out['peak']}, days {out['days']}")