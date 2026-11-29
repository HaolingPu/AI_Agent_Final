"""Expiry alarm for a frozen subset: which of its tasks no longer tell new agents apart, and a repair that swaps them out.

It reads only the new agents' results on the subset itself, which is what a team has without rerunning the full benchmark.
A task is dead for these agents when their mean solve rate on it is at least USED_UP_SOLVE_SHARE ("used up") or exactly 0 ("out of
reach"): it adds about the same to every new agent's score, so it no longer helps rank them. Refreshing a subset needs the new
agents' results on every task; the repair needs none, because the replacements are drawn at random from the tasks outside the subset.
"""

import numpy as np
import pandas as pd

from subset_eval.methods import SelectionMethod
from subset_eval.metrics import SCORE_DECIMALS

USED_UP_SOLVE_SHARE = 0.9
# note (Haoling Pu): a swapped-in task needs a weight, so the repair is for the methods that weigh their tasks equally, not the anchor methods.
EQUAL_WEIGHT_METHODS: tuple[SelectionMethod, ...] = (
    "random",
    "stratified",
    "pass_rate_band",
    "irt_max_information",
    "irt_frontier",
)


def task_status(new_agent_outcomes: pd.DataFrame) -> pd.DataFrame:
    """One row per subset task: the new agents' mean solve rate on it and its status.

    new_agent_outcomes: new agents x subset tasks, solve rates (fractional with several trials).
    """
    # note (Haoling Pu): rounded so a mean of exactly 0.9 or 0 is not split by float error.
    solve_share = new_agent_outcomes.mean(axis=0).round(SCORE_DECIMALS)
    status = np.select(
        [solve_share >= USED_UP_SOLVE_SHARE, solve_share == 0],
        ["used_up", "out_of_reach"],
        default="informative",
    )
    return pd.DataFrame(
        {"new_agent_solve_share": solve_share, "status": status},
        index=new_agent_outcomes.columns,
    )


def repair_subset(
    subset_task_ids: list[str],
    dead_task_ids: list[str],
    all_task_ids: pd.Index,
    *,
    random_generator: np.random.Generator,
) -> list[str]:
    """The subset with every dead task swapped for one drawn uniformly, without replacement, from the tasks outside the subset."""
    outside_task_ids = all_task_ids.difference(subset_task_ids)
    replacement_task_ids = random_generator.choice(
        outside_task_ids.to_numpy(), size=len(dead_task_ids), replace=False
    ).tolist()
    dead_task_id_set = set(dead_task_ids)
    return [
        task_id for task_id in subset_task_ids if task_id not in dead_task_id_set
    ] + replacement_task_ids
