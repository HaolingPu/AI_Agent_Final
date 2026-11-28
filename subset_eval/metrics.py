"""How well a subset ranks the test agents, and how much the full benchmark wobbles on its own."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

NOISE_CEILING_PERCENTILES = (2.5, 97.5)
# note (Wilson Zheng): scores equal in exact arithmetic can come out 1e-16 apart depending on summation order (Linux and macOS differ), and a sort, tau-b or a bootstrap gap reads that as an order; plain and weighted means differ by at least 1 / (k x lcm of trial counts), about 1e-7, so rounding to 12 decimals makes ties the same on every machine, and gp-IRT values closer than 1e-12 count as ties.
SCORE_DECIMALS = 12


@dataclass(kw_only=True)
class SubsetScore:
    kendall_tau: float
    top_k_overlap: float


@dataclass(kw_only=True)
class NoiseCeiling:
    """Central 95 % range of Kendall tau between bootstrap rankings and the full ranking."""

    kendall_tau_low: float
    kendall_tau_high: float


def rank_agreement(full_solve_rate: np.ndarray, subset_solve_rate: np.ndarray) -> float:
    """Kendall tau-b, which handles the ties a small subset produces."""
    kendall_tau = kendalltau(
        np.round(full_solve_rate, SCORE_DECIMALS),
        np.round(subset_solve_rate, SCORE_DECIMALS),
    ).statistic
    # note (Haoling Pu): a subset that gives every agent the same score carries no ranking information, so it counts as 0 instead of NaN.
    if np.isnan(kendall_tau):
        return 0.0
    else:
        return float(kendall_tau)


def score_subset(
    test_outcomes: pd.DataFrame, estimated_solve_rate: pd.Series, *, top_k: int
) -> SubsetScore:
    """Compare the test agents' ranking by a subset's estimate with their ranking on all tasks.

    The estimate is the plain subset mean for most methods, or a weighted / gp-IRT estimate for tinyBenchmarks.
    """
    if top_k > len(test_outcomes):
        raise ValueError(f"top_k {top_k} exceeds the {len(test_outcomes)} test agents")
    else:
        pass
    full_solve_rate = test_outcomes.mean(axis=1).round(SCORE_DECIMALS)
    subset_solve_rate = estimated_solve_rate.loc[test_outcomes.index].round(
        SCORE_DECIMALS
    )
    # note (Haoling Pu): keep="all" keeps every agent tied at the k-th score, so the overlap does not depend on row order.
    top_full_agent_ids = set(full_solve_rate.nlargest(top_k, keep="all").index)
    top_subset_agent_ids = set(subset_solve_rate.nlargest(top_k, keep="all").index)
    top_k_overlap = len(top_full_agent_ids & top_subset_agent_ids) / max(
        len(top_full_agent_ids), len(top_subset_agent_ids)
    )
    return SubsetScore(
        kendall_tau=rank_agreement(
            full_solve_rate.to_numpy(), subset_solve_rate.to_numpy()
        ),
        top_k_overlap=top_k_overlap,
    )


def noise_ceiling(
    test_outcomes: pd.DataFrame,
    *,
    num_bootstrap: int,
    random_generator: np.random.Generator,
) -> NoiseCeiling:
    """Resample all tasks with replacement and re-rank: a subset is good enough inside this range."""
    outcome_values = test_outcomes.to_numpy()
    full_solve_rate = outcome_values.mean(axis=1)
    num_tasks = outcome_values.shape[1]
    resampled_task_indices = random_generator.integers(
        0, num_tasks, size=(num_bootstrap, num_tasks)
    )
    kendall_taus = [
        rank_agreement(full_solve_rate, outcome_values[:, task_indices].mean(axis=1))
        for task_indices in resampled_task_indices
    ]
    kendall_tau_low, kendall_tau_high = np.percentile(
        kendall_taus, NOISE_CEILING_PERCENTILES
    )
    return NoiseCeiling(
        kendall_tau_low=float(kendall_tau_low), kendall_tau_high=float(kendall_tau_high)
    )


def separable_pairs(bootstrap_solve_rate: np.ndarray) -> np.ndarray:
    """For agents ordered best first (rows) with paired bootstrap solve rates (columns), whether each pair stays ordered.

    Pairs follow np.triu_indices(num_agents, k=1): a better agent i against every worse agent j.
    A pair is separable when the lower end of the 95 % bootstrap interval of rate_i - rate_j is above 0: a per-pair test, not adjusted for the number of pairs.
    """
    better_rank, worse_rank = np.triu_indices(len(bootstrap_solve_rate), k=1)
    return (
        np.percentile(
            np.round(
                bootstrap_solve_rate[better_rank] - bootstrap_solve_rate[worse_rank],
                SCORE_DECIMALS,
            ),
            NOISE_CEILING_PERCENTILES[0],
            axis=1,
        )
        > 0
    )
