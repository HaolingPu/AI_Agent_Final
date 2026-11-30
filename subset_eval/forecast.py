"""Predict how well an exam plan will rank agents that have not been run yet, from older agents' results.

Two predictors: a simulation of the whole exam (2PL tasks, an ability trend over time, run luck), and a noise formula without task
selection, in the spirit of a generalizability-theory decision study, as a baseline.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from subset_eval.exam import score_plans, split_exam_and_key
from subset_eval.irt import IrtParameters

# note (Haoling Pu): a share of exactly 1 would make every rerun identical and the beta distribution degenerate.
MAX_PERSISTENT_SHARE = 0.95
# note (Haoling Pu): keeps both beta parameters above 0 when a solve probability underflows to 0 or rounds to 1.
MIN_SOLVE_PROBABILITY = 1e-6


@dataclass(kw_only=True)
class AbilityTrend:
    """A straight line of ability against submission day, and the agents' scatter around it."""

    mean_day: float
    mean_ability: float
    slope_per_day: float
    residual_sd: float


@dataclass(kw_only=True)
class ScoreVariance:
    """Variance of one run's outcome: between agents, agent-by-task, and run luck. With one run per task, agent_by_task includes the luck."""

    agent: float
    agent_by_task: float
    run: float


def fit_ability_trend(ability: np.ndarray, submit_day: np.ndarray) -> AbilityTrend:
    """Least-squares line; the residual SD uses n - 2 degrees of freedom."""
    centred_day = submit_day - submit_day.mean()
    slope_per_day = (centred_day @ ability) / (centred_day @ centred_day)
    residual = ability - ability.mean() - slope_per_day * centred_day
    return AbilityTrend(
        mean_day=float(submit_day.mean()),
        mean_ability=float(ability.mean()),
        slope_per_day=float(slope_per_day),
        residual_sd=float(np.sqrt(residual @ residual / (len(ability) - 2))),
    )


def estimate_persistent_share(
    trial_outcomes: np.ndarray, solve_probability: np.ndarray
) -> float:
    """Share of an outcome's variance around its 2PL solve probability that stays the same when the agent reruns the task.

    Two runs of one cell agree more than the 2PL says when the agent is steadily good or bad at that task. The mean product of two
    runs' residuals, divided by P(1 - P) (both summed over cells with at least 2 runs), estimates that share; the rest is run luck.
    """
    num_trials = (~np.isnan(trial_outcomes)).sum(axis=2)
    num_resolved = np.nansum(trial_outcomes, axis=2)
    is_repeated = num_trials >= 2
    num_trials = num_trials[is_repeated]
    num_resolved = num_resolved[is_repeated]
    probability = solve_probability[is_repeated]
    sum_of_squares = (
        num_resolved * (1.0 - probability) ** 2
        + (num_trials - num_resolved) * probability**2
    )
    mean_pair_product = (
        (num_resolved - num_trials * probability) ** 2 - sum_of_squares
    ) / (num_trials * (num_trials - 1))
    persistent_share = (
        mean_pair_product.sum() / (probability * (1.0 - probability)).sum()
    )
    return float(np.clip(persistent_share, 0.0, MAX_PERSISTENT_SHARE))


def simulate_trials(
    irt_parameters: IrtParameters,
    *,
    ability: np.ndarray,
    persistent_share: float,
    is_missing_trial: np.ndarray,
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Draw agents x tasks x runs outcomes; is_missing_trial marks the runs a cell does not have, which come out as NaN.

    A cell's own solve probability is beta distributed around its 2PL probability, with persistent_share as the correlation between
    two runs. With one run per task this changes nothing, so the share is then 0.
    """
    solve_probability = expit(
        irt_parameters.discrimination.to_numpy()[None, :]
        * (ability[:, None] - irt_parameters.difficulty.to_numpy()[None, :])
    )
    if persistent_share == 0.0:
        cell_solve_probability = solve_probability
    else:
        clipped_probability = np.clip(
            solve_probability, MIN_SOLVE_PROBABILITY, 1.0 - MIN_SOLVE_PROBABILITY
        )
        concentration = (1.0 - persistent_share) / persistent_share
        cell_solve_probability = random_generator.beta(
            clipped_probability * concentration,
            (1.0 - clipped_probability) * concentration,
        )
    trial_outcomes = (
        random_generator.random(is_missing_trial.shape)
        < cell_solve_probability[:, :, None]
    ).astype(float)
    trial_outcomes[is_missing_trial] = np.nan
    return trial_outcomes


def forecast_plan_taus(
    irt_parameters: IrtParameters,
    *,
    ability_trend: AbilityTrend,
    new_agent_days: np.ndarray,
    persistent_share: float,
    num_trials_by_task: np.ndarray,
    task_positions_by_subset: dict[tuple[str, int], np.ndarray],
    num_worlds: int,
    random_generator: np.random.Generator,
) -> dict[tuple[str, int, int], float]:
    """Mean tau of every plan over num_worlds simulated exams of the new agents.

    Of the new agents it reads only how many there are and their days. num_trials_by_task is the number of runs every simulated agent
    has of each task, and must come from the old agents. Simulated runs need no shuffle: a cell's runs are independent given its own
    solve probability. They are scored by the same code as real ones.
    """
    max_num_trials = num_trials_by_task.max()
    is_missing_trial = np.broadcast_to(
        np.arange(max_num_trials)[None, None, :] >= num_trials_by_task[None, :, None],
        (len(new_agent_days), len(num_trials_by_task), max_num_trials),
    )
    expected_ability = ability_trend.mean_ability + ability_trend.slope_per_day * (
        new_agent_days - ability_trend.mean_day
    )
    taus_by_world = []
    for _ in range(num_worlds):
        exam_draw = split_exam_and_key(
            simulate_trials(
                irt_parameters,
                ability=random_generator.normal(
                    expected_ability, ability_trend.residual_sd
                ),
                persistent_share=persistent_share,
                is_missing_trial=is_missing_trial,
                random_generator=random_generator,
            )
        )
        taus_by_world.append(
            score_plans(
                exam_draw.exam_by_num_trials,
                exam_draw.answer_key,
                task_positions_by_subset,
            )
        )
    return {
        plan: float(np.mean([world_taus[plan] for world_taus in taus_by_world]))
        for plan in taus_by_world[0]
    }


def estimate_score_variance(trial_outcomes: np.ndarray) -> ScoreVariance:
    """Two-way analysis of variance of the cell means, with run luck taken from the runs inside each cell; negative estimates become 0."""
    num_trials = (~np.isnan(trial_outcomes)).sum(axis=2)
    cell_solve_rate = np.nansum(trial_outcomes, axis=2) / num_trials
    num_agents, num_tasks = cell_solve_rate.shape
    agent_solve_rate = cell_solve_rate.mean(axis=1)
    residual = (
        cell_solve_rate
        - agent_solve_rate[:, None]
        - cell_solve_rate.mean(axis=0)[None, :]
        + cell_solve_rate.mean()
    )
    agent_mean_square = num_tasks * agent_solve_rate.var(ddof=1)
    residual_mean_square = (residual**2).sum() / ((num_agents - 1) * (num_tasks - 1))
    if trial_outcomes.shape[2] == 1:
        run_variance = 0.0
    else:
        is_repeated = num_trials >= 2
        run_variance = float(
            (
                cell_solve_rate[is_repeated]
                * (1.0 - cell_solve_rate[is_repeated])
                * num_trials[is_repeated]
                / (num_trials[is_repeated] - 1)
            ).mean()
        )
    return ScoreVariance(
        agent=max(float(agent_mean_square - residual_mean_square) / num_tasks, 0.0),
        agent_by_task=max(
            float(residual_mean_square - run_variance * (1.0 / num_trials).mean()), 0.0
        ),
        run=run_variance,
    )


def noise_formula_tau(
    score_variance: ScoreVariance,
    *,
    subset_size: int,
    num_exam_trials: int,
    num_tasks: int,
    mean_inverse_key_trials: float,
) -> float:
    """Expected tau of a random subset against an answer key on every task, if both scores were normal: 2 / pi x arcsin(correlation).

    The subset is part of the key's tasks, so the two scores share the agents' effects and 1 / num_tasks of the agent-by-task variance.
    With one run per task the run is shared too; its luck is then inside agent_by_task, so the same formula holds.
    """
    shared_variance = score_variance.agent + score_variance.agent_by_task / num_tasks
    key_variance = (
        shared_variance + score_variance.run * mean_inverse_key_trials / num_tasks
    )
    exam_variance = (
        score_variance.agent
        + score_variance.agent_by_task / subset_size
        + score_variance.run / (subset_size * num_exam_trials)
    )
    correlation = shared_variance / np.sqrt(key_variance * exam_variance)
    return float(2.0 / np.pi * np.arcsin(min(correlation, 1.0)))
