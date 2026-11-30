"""The grid of subset sizes and the definition of an enough size, shared by run_subset_size.py, its no-shift control and their summaries."""

import numpy as np
import pandas as pd

# note (Haoling Pu): one grid for every benchmark, fixed before any rehearsal or new size was run, but after the core loop's results at 3-4 sizes per benchmark; it holds every core-loop size, and sizes at or above the task count are skipped.
SUBSET_SIZES = (
    5,
    10,
    15,
    20,
    25,
    30,
    40,
    50,
    60,
    75,
    100,
    125,
    150,
    200,
    250,
    300,
    400,
    500,
    650,
    800,
    1000,
    1250,
    1500,
)


def smallest_sufficient_size(
    mean_tau_by_size: pd.Series, *, target_tau: float, num_tasks: int
) -> int:
    """Smallest size whose mean tau, and that of every larger size, reaches the target; num_tasks if none does."""
    sizes = mean_tau_by_size.index.to_numpy()
    sizes_below_target = sizes[mean_tau_by_size.to_numpy() < target_tau]
    if len(sizes_below_target) == 0:
        return int(sizes[0])
    elif sizes_below_target[-1] == sizes[-1]:
        return num_tasks
    else:
        return int(sizes[sizes > sizes_below_target[-1]][0])


def rehearsal_outcome(
    rehearsal_tau: pd.Series,
    test_tau: pd.Series,
    *,
    target_tau: float,
    num_tasks: int,
) -> dict[str, float]:
    """Compare a rehearsal's size with the size needed on the test agents; both series hold the mean tau by subset size.

    tau_drop is how far tau falls from the rehearsal to the test agents at the rehearsed size; it is NaN when the rehearsal asks for the
    full benchmark, where tau is 1 by definition.
    """
    rehearsed_size = smallest_sufficient_size(
        rehearsal_tau, target_tau=target_tau, num_tasks=num_tasks
    )
    needed_size = smallest_sufficient_size(
        test_tau, target_tau=target_tau, num_tasks=num_tasks
    )
    if rehearsed_size == num_tasks:
        tau_drop = np.nan
    else:
        tau_drop = rehearsal_tau.loc[rehearsed_size] - test_tau.loc[rehearsed_size]
    return {
        "rehearsed_size": rehearsed_size,
        "needed_size": needed_size,
        "is_too_few": rehearsed_size < needed_size,
        "is_too_many": rehearsed_size > needed_size,
        "is_full_benchmark": rehearsed_size == num_tasks,
        "tau_drop": tau_drop,
    }
