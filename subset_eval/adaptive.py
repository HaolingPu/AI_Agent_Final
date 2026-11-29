"""Computerized adaptive testing (CAT), the approach of Fluid Benchmarking (arXiv 2509.11106) and Agent Psychometrics (arXiv 2604.00594).

Unlike a fixed subset, every test agent gets its own tasks: one at a time, the unused task with the most Fisher information at the
agent's current ability estimate, then a new MAP ability estimate from every result so far. The task parameters come from a 2PL fit
on the selection agents. Agents are ranked by their ability estimate, since their tasks differ and a plain mean would not compare.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit

from subset_eval.irt import ABILITY_PRIOR_SD, IrtParameters
from subset_eval.metrics import SCORE_DECIMALS

# note (Haoling Pu): damped Newton on the ability posterior; one prior SD per step keeps a run of all-solved tasks from overshooting.
NEWTON_MAX_STEP = ABILITY_PRIOR_SD
NEWTON_TOLERANCE = 1e-10
NEWTON_MAX_ITERATIONS = 200


@dataclass(kw_only=True)
class AdaptiveTestResult:
    # note (Haoling Pu): one entry per checkpoint (number of tasks given so far), so every budget is a prefix of the same test.
    ability_by_num_tasks: dict[int, pd.Series]
    # note (Haoling Pu): each agent's mean solve rate on the tasks it was given; near 0.5 means the test is aimed at it.
    solve_rate_on_administered_by_num_tasks: dict[int, pd.Series]
    # note (Haoling Pu): in the order the tasks were given.
    administered_task_ids: dict[str, list[str]]


def run_adaptive_test(
    irt_parameters: IrtParameters,
    test_outcomes: pd.DataFrame,
    *,
    checkpoints: list[int],
    prior_mean: float,
    random_generator: np.random.Generator,
) -> AdaptiveTestResult:
    """Give every test agent max(checkpoints) tasks adaptively and record its ability after each checkpoint; the first task is the most informative at prior_mean.

    The ability prior is the fit's Gaussian (ABILITY_PRIOR_SD) centred at prior_mean. test_outcomes holds solve rates (fractional
    with several trials), read only for the tasks an agent is given. Equal information is broken by one random task order shared by every agent.
    """
    num_steps = max(checkpoints)
    if num_steps > test_outcomes.shape[1]:
        raise ValueError(
            f"{num_steps} tasks per agent exceeds the {test_outcomes.shape[1]} tasks"
        )
    else:
        pass
    difficulty = irt_parameters.difficulty.loc[test_outcomes.columns].to_numpy()
    discrimination = irt_parameters.discrimination.loc[test_outcomes.columns].to_numpy()
    solve_rate = test_outcomes.to_numpy(dtype=float)
    num_agents, num_tasks = solve_rate.shape
    agent_rows = np.arange(num_agents)
    tie_break_order = random_generator.permutation(num_tasks)
    is_administered = np.zeros((num_agents, num_tasks), dtype=bool)
    administered_order = np.zeros((num_agents, num_steps), dtype=int)
    ability = np.full(num_agents, prior_mean)
    ability_by_num_tasks = {}
    solve_rate_on_administered_by_num_tasks = {}
    for step in range(num_steps):
        solve_probability = expit(
            discrimination[None, :] * (ability[:, None] - difficulty[None, :])
        )
        information = (
            discrimination[None, :] ** 2 * solve_probability * (1.0 - solve_probability)
        ).round(SCORE_DECIMALS)
        information[is_administered] = -1.0
        # note (Haoling Pu): argmax keeps the first maximum, so reading the tasks in a random order breaks ties at random.
        next_task = tie_break_order[np.argmax(information[:, tie_break_order], axis=1)]
        is_administered[agent_rows, next_task] = True
        administered_order[:, step] = next_task
        ability = map_ability(
            difficulty=difficulty,
            discrimination=discrimination,
            solve_rate=solve_rate,
            is_administered=is_administered,
            prior_mean=prior_mean,
            start_ability=ability,
        )
        num_tasks_given = step + 1
        if num_tasks_given in checkpoints:
            ability_by_num_tasks[num_tasks_given] = pd.Series(
                ability, index=test_outcomes.index
            )
            solve_rate_on_administered_by_num_tasks[num_tasks_given] = pd.Series(
                np.where(is_administered, solve_rate, 0.0).sum(axis=1)
                / num_tasks_given,
                index=test_outcomes.index,
            )
        else:
            pass
    task_ids = test_outcomes.columns.to_numpy()
    return AdaptiveTestResult(
        ability_by_num_tasks=ability_by_num_tasks,
        solve_rate_on_administered_by_num_tasks=solve_rate_on_administered_by_num_tasks,
        administered_task_ids={
            agent_id: task_ids[administered_order[row]].tolist()
            for row, agent_id in enumerate(test_outcomes.index)
        },
    )


def map_ability(
    *,
    difficulty: np.ndarray,
    discrimination: np.ndarray,
    solve_rate: np.ndarray,
    is_administered: np.ndarray,
    prior_mean: float,
    start_ability: np.ndarray,
) -> np.ndarray:
    """MAP ability of every agent from its administered tasks only, task parameters fixed; the log posterior is concave in ability."""
    ability = start_ability.copy()
    for _ in range(NEWTON_MAX_ITERATIONS):
        solve_probability = expit(
            discrimination[None, :] * (ability[:, None] - difficulty[None, :])
        )
        gradient = (
            np.where(
                is_administered,
                discrimination[None, :] * (solve_rate - solve_probability),
                0.0,
            ).sum(axis=1)
            - (ability - prior_mean) / ABILITY_PRIOR_SD**2
        )
        curvature = (
            np.where(
                is_administered,
                discrimination[None, :] ** 2
                * solve_probability
                * (1.0 - solve_probability),
                0.0,
            ).sum(axis=1)
            + 1.0 / ABILITY_PRIOR_SD**2
        )
        step = np.clip(gradient / curvature, -NEWTON_MAX_STEP, NEWTON_MAX_STEP)
        ability = ability + step
        if np.abs(step).max() <= NEWTON_TOLERANCE:
            return ability
        else:
            pass
    raise RuntimeError(
        f"ability estimate did not converge in {NEWTON_MAX_ITERATIONS} Newton steps"
    )
