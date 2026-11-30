"""Pilot, then aim: run a few pilot tasks on the new agents, estimate how strong they are as a group, aim the other tasks there.

irt_max_information assumes the new agents are like the selection agents and irt_frontier assumes they are stronger. Here a pilot
measures it. Every new agent still runs the same k tasks (the pilot tasks count) and is ranked by its plain mean, so unlike in
adaptive testing no task parameter is needed to put the agents on one scale. Two-stage tests are an old idea in educational testing.

rank_hedged is both the source of the pilot tasks (its first tasks) and a baseline without a pilot (its first k tasks). After the
pilot tasks, the method also picks tasks by a different rule than rank_hedged, so beating that baseline does not show that the pilot
helps. The same method with no pilot agents (estimate_group_ability on a table with no rows) keeps the pilot tasks and the rule
and drops only the pilot results, so the gap to it is what the pilot results add.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from scipy.stats import norm

from subset_eval.irt import ABILITY_PRIOR_SD, IrtParameters
from subset_eval.metrics import SCORE_DECIMALS
from subset_eval.select import select_irt_frontier, select_irt_max_information

# note (Haoling Pu): the group's mean ability can be anywhere from one prior SD below the selection agents' mean to one above the best selection agent (irt_frontier's upper end); every (mean, SD) pair starts equally likely. Fixed before any result was seen.
GROUP_MEAN_MARGIN = ABILITY_PRIOR_SD
GROUP_MEAN_GRID_POINTS = 41
GROUP_SD_GRID = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5]) * ABILITY_PRIOR_SD
# note (Haoling Pu): the grid of single agents' abilities reaches 4 of the largest group SDs past the group means, with 5 steps per smallest group SD.
ABILITY_GRID_REACH_IN_SDS = 4.0
ABILITY_GRID_STEPS_PER_SMALLEST_SD = 5


@dataclass(kw_only=True)
class GroupAbility:
    """What the pilot says about the new agents' abilities: a weight for each ability on a grid, summing to 1."""

    ability: np.ndarray
    weight: np.ndarray


def rank_hedged(
    irt_parameters: IrtParameters, *, random_generator: np.random.Generator
) -> list[str]:
    """Every task, taking turns between irt_max_information's ranking (first) and irt_frontier's, skipping tasks already taken."""
    num_tasks = len(irt_parameters.difficulty)
    max_information_ranking = iter(
        select_irt_max_information(
            irt_parameters, subset_size=num_tasks, random_generator=random_generator
        )
    )
    frontier_ranking = iter(
        select_irt_frontier(
            irt_parameters, subset_size=num_tasks, random_generator=random_generator
        )
    )
    # note (Haoling Pu): a dict keeps the order the tasks were taken in. A ranking only moves past tasks already taken, so it never runs out early.
    taken_task_ids: dict[str, None] = {}
    for turn in range(num_tasks):
        if turn % 2 == 0:
            ranking = max_information_ranking
        else:
            ranking = frontier_ranking
        next_task_id = next(
            task_id for task_id in ranking if task_id not in taken_task_ids
        )
        taken_task_ids[next_task_id] = None
    return list(taken_task_ids)


def estimate_group_ability(
    irt_parameters: IrtParameters, pilot_outcomes: pd.DataFrame
) -> GroupAbility:
    """The new agents' ability distribution, from the pilot agents' results (rows) on the pilot tasks (columns) only.

    The group's abilities are normal with an unknown mean and SD. Each (mean, SD) pair on the grid is weighted by how likely it makes
    the pilot results, with the task parameters fixed at the selection agents' fit, and the returned distribution averages the pairs'
    normals with those weights. An unclear pilot leaves many pairs likely, which spreads the aim on its own, and a table with no rows
    leaves every pair equally likely. A fractional solve rate (several trials) counts as one fractional observation, as in fit_irt.
    """
    group_mean_grid = np.linspace(
        irt_parameters.ability.mean() - GROUP_MEAN_MARGIN,
        irt_parameters.ability.max() + GROUP_MEAN_MARGIN,
        GROUP_MEAN_GRID_POINTS,
    )
    ability_reach = ABILITY_GRID_REACH_IN_SDS * GROUP_SD_GRID.max()
    ability_grid = np.arange(
        group_mean_grid[0] - ability_reach,
        group_mean_grid[-1] + ability_reach,
        GROUP_SD_GRID.min() / ABILITY_GRID_STEPS_PER_SMALLEST_SD,
    )
    difficulty = irt_parameters.difficulty.loc[pilot_outcomes.columns].to_numpy()
    discrimination = irt_parameters.discrimination.loc[
        pilot_outcomes.columns
    ].to_numpy()
    solve_rate = pilot_outcomes.to_numpy(dtype=float)

    # note (Haoling Pu): shapes are logit (ability, task), log_likelihood (pilot agent, ability), log_group_density (group mean, group SD, ability) and log_evidence (group mean, group SD).
    logit = discrimination[None, :] * (ability_grid[:, None] - difficulty[None, :])
    log_likelihood = solve_rate @ logit.T - np.logaddexp(0.0, logit).sum(axis=1)
    log_group_density = norm.logpdf(
        ability_grid[None, None, :],
        loc=group_mean_grid[:, None, None],
        scale=GROUP_SD_GRID[None, :, None],
    )
    log_group_density -= logsumexp(log_group_density, axis=2, keepdims=True)
    log_evidence = logsumexp(
        log_group_density[:, :, None, :] + log_likelihood[None, None, :, :], axis=3
    ).sum(axis=2)
    pair_weight = np.exp(log_evidence - logsumexp(log_evidence))
    return GroupAbility(
        ability=ability_grid,
        weight=np.einsum("ms,msa->a", pair_weight, np.exp(log_group_density)),
    )


def select_aimed_at_group(
    irt_parameters: IrtParameters,
    group_ability: GroupAbility,
    *,
    pilot_task_ids: list[str],
    subset_size: int,
    random_generator: np.random.Generator,
) -> list[str]:
    """The pilot tasks plus the tasks with the most Fisher information averaged over the group's abilities, subset_size in all."""
    num_tasks = len(irt_parameters.difficulty)
    if not len(pilot_task_ids) <= subset_size <= num_tasks:
        raise ValueError(
            f"subset_size {subset_size} must be between the {len(pilot_task_ids)} pilot tasks and the {num_tasks} tasks"
        )
    else:
        pass
    discrimination = irt_parameters.discrimination.to_numpy()
    solve_probability = expit(
        discrimination[None, :]
        * (
            group_ability.ability[:, None]
            - irt_parameters.difficulty.to_numpy()[None, :]
        )
    )
    information = group_ability.weight @ (
        discrimination[None, :] ** 2 * solve_probability * (1.0 - solve_probability)
    )
    # note (Haoling Pu): a random draw breaks ties in rounded information, as in subset_eval/select.py.
    ranked_tasks = (
        pd.DataFrame(
            {
                "information": information.round(SCORE_DECIMALS),
                "tie_break_draw": random_generator.random(num_tasks),
            },
            index=irt_parameters.difficulty.index,
        )
        .drop(index=pilot_task_ids)
        .sort_values(["information", "tie_break_draw"], ascending=[False, True])
    )
    num_aimed_tasks = subset_size - len(pilot_task_ids)
    return pilot_task_ids + ranked_tasks.index[:num_aimed_tasks].tolist()
