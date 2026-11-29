from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

from subset_eval.adaptive import map_ability, run_adaptive_test
from subset_eval.data import outcome_matrix
from subset_eval.irt import ABILITY_PRIOR_SD, fit_irt
from subset_eval.toy import make_toy_benchmark


@pytest.mark.parametrize(
    "case",
    [
        "mixed_tasks",
        "steep_tasks_at_one_difficulty",
        "steep_tasks_all_failed_below_the_prior",
    ],
)
def test_map_ability_matches_a_direct_optimizer(case: str) -> None:
    random_generator = np.random.default_rng(0)
    if case == "mixed_tasks":
        difficulty = random_generator.normal(0.0, 1.5, size=30)
        discrimination = random_generator.lognormal(0.0, 0.4, size=30)
        solve_rate = random_generator.random((4, 30)).round(1)
        is_administered = random_generator.random((4, 30)) < 0.5
        prior_mean = 0.5
    elif case == "steep_tasks_at_one_difficulty":
        # note (Haoling Pu): very discriminating tasks at one difficulty, like MMLU's max-information subsets; Newton with a step capped at one prior SD jumps between two abilities forever here.
        difficulty = random_generator.normal(0.5, 0.05, size=25)
        discrimination = random_generator.uniform(6.0, 8.0, size=25)
        solve_rate = (random_generator.random((6, 25)) < 0.7).astype(float)
        is_administered = np.ones(solve_rate.shape, dtype=bool)
        prior_mean = 0.0
    else:
        # note (Haoling Pu): an MMLU test model that failed every task of a steep max-information subset; Newton that only stays inside the bracket jumps from the prior mean to where the likelihood is flat, then exactly back.
        difficulty = np.full(25, -0.8)
        discrimination = np.full(25, 7.0)
        solve_rate = np.zeros((1, 25))
        is_administered = np.ones(solve_rate.shape, dtype=bool)
        prior_mean = -0.16
    num_agents = solve_rate.shape[0]
    ability = map_ability(
        difficulty=difficulty,
        discrimination=discrimination,
        solve_rate=solve_rate,
        is_administered=is_administered,
        prior_mean=prior_mean,
        start_ability=np.full(num_agents, prior_mean),
    )
    for row in range(num_agents):
        administered = is_administered[row]

        def _negative_log_posterior(candidate_ability: float) -> float:
            logit = discrimination[administered] * (
                candidate_ability - difficulty[administered]
            )
            return float(
                np.sum(np.logaddexp(0.0, logit) - solve_rate[row, administered] * logit)
                + 0.5 * (candidate_ability - prior_mean) ** 2 / ABILITY_PRIOR_SD**2
            )

        expected = minimize_scalar(
            _negative_log_posterior,
            bounds=(-10.0, 10.0),
            method="bounded",
            options={"xatol": 1e-10},
        ).x
        assert ability[row] == pytest.approx(expected, abs=1e-6)


def test_adaptive_test_on_toy_data_ranks_by_ability_and_aims_at_each_agent() -> None:
    outcomes = outcome_matrix(make_toy_benchmark(seed=0))
    irt_parameters = fit_irt(outcomes)
    result = run_adaptive_test(
        irt_parameters,
        outcomes,
        checkpoints=[10, 40],
        prior_mean=0.0,
        random_generator=np.random.default_rng(0),
    )
    assert (
        spearmanr(result.ability_by_num_tasks[40], irt_parameters.ability).statistic
        > 0.9
    )
    # note (Haoling Pu): each task is aimed at the agent's current estimate, so it solves about half of them, whatever its level.
    assert result.solve_rate_on_administered_by_num_tasks[40].mean() == pytest.approx(
        0.5, abs=0.1
    )
    for task_ids in result.administered_task_ids.values():
        assert len(set(task_ids)) == 40


def test_aiming_higher_starts_above_the_prior_and_gives_harder_tasks() -> None:
    outcomes = outcome_matrix(make_toy_benchmark(seed=0))
    irt_parameters = fit_irt(outcomes)
    aimed_test = run_adaptive_test(
        irt_parameters,
        outcomes,
        checkpoints=[40],
        prior_mean=0.0,
        aim_above_estimate=ABILITY_PRIOR_SD,
        random_generator=np.random.default_rng(0),
    )
    standard_test = run_adaptive_test(
        irt_parameters,
        outcomes,
        checkpoints=[40],
        prior_mean=0.0,
        random_generator=np.random.default_rng(0),
    )
    # note (Haoling Pu): on the toy data's own fit, tasks aimed one SD above the estimate are solved well under half the time.
    assert (
        aimed_test.solve_rate_on_administered_by_num_tasks[40].mean()
        < standard_test.solve_rate_on_administered_by_num_tasks[40].mean() - 0.1
    )
    # note (Haoling Pu): the aim moves only which task comes next; the reported ability is still the MAP under the unshifted prior on the tasks given.
    is_administered = np.array(
        [
            outcomes.columns.isin(aimed_test.administered_task_ids[agent_id])
            for agent_id in outcomes.index
        ]
    )
    expected_ability = map_ability(
        difficulty=irt_parameters.difficulty.loc[outcomes.columns].to_numpy(),
        discrimination=irt_parameters.discrimination.loc[outcomes.columns].to_numpy(),
        solve_rate=outcomes.to_numpy(dtype=float),
        is_administered=is_administered,
        prior_mean=0.0,
        start_ability=np.zeros(len(outcomes)),
    )
    assert np.allclose(
        aimed_test.ability_by_num_tasks[40].to_numpy(), expected_ability, atol=1e-8
    )

    grid_parameters = replace(
        irt_parameters,
        difficulty=pd.Series(
            np.linspace(-3.0, 3.0, len(irt_parameters.difficulty)),
            index=irt_parameters.difficulty.index,
        ),
        discrimination=pd.Series(1.0, index=irt_parameters.discrimination.index),
    )
    first_task_test = run_adaptive_test(
        grid_parameters,
        outcomes,
        checkpoints=[1],
        prior_mean=0.0,
        aim_above_estimate=ABILITY_PRIOR_SD,
        random_generator=np.random.default_rng(0),
    )
    # note (Haoling Pu): with equal discrimination the most informative task is the one whose difficulty is nearest the aimed ability.
    assert (
        first_task_test.administered_task_ids[outcomes.index[0]][0]
        == (grid_parameters.difficulty - ABILITY_PRIOR_SD).abs().idxmin()
    )


def test_a_shorter_budget_is_a_prefix_of_the_longer_test() -> None:
    outcomes = outcome_matrix(make_toy_benchmark(num_agents=30, num_tasks=80, seed=2))
    irt_parameters = fit_irt(outcomes)
    long_test = run_adaptive_test(
        irt_parameters,
        outcomes,
        checkpoints=[5, 20],
        prior_mean=0.0,
        random_generator=np.random.default_rng(3),
    )
    short_test = run_adaptive_test(
        irt_parameters,
        outcomes,
        checkpoints=[5],
        prior_mean=0.0,
        random_generator=np.random.default_rng(3),
    )
    assert np.allclose(
        long_test.ability_by_num_tasks[5], short_test.ability_by_num_tasks[5]
    )
    for agent_id, task_ids in short_test.administered_task_ids.items():
        assert long_test.administered_task_ids[agent_id][:5] == task_ids


def test_results_on_tasks_an_agent_was_not_given_change_nothing() -> None:
    outcomes = outcome_matrix(make_toy_benchmark(num_agents=30, num_tasks=80, seed=4))
    irt_parameters = fit_irt(outcomes)
    original = run_adaptive_test(
        irt_parameters,
        outcomes,
        checkpoints=[15],
        prior_mean=0.0,
        random_generator=np.random.default_rng(5),
    )
    flipped_outcomes = outcomes.copy()
    for agent_id, task_ids in original.administered_task_ids.items():
        not_given = flipped_outcomes.columns.difference(task_ids)
        flipped_outcomes.loc[agent_id, not_given] = (
            1.0 - flipped_outcomes.loc[agent_id, not_given]
        )
    flipped = run_adaptive_test(
        irt_parameters,
        flipped_outcomes,
        checkpoints=[15],
        prior_mean=0.0,
        random_generator=np.random.default_rng(5),
    )
    assert flipped.administered_task_ids == original.administered_task_ids
    assert np.array_equal(
        flipped.ability_by_num_tasks[15], original.ability_by_num_tasks[15]
    )


def test_adaptive_test_breaks_equal_information_by_the_random_order() -> None:
    outcomes = outcome_matrix(make_toy_benchmark(num_agents=10, num_tasks=50, seed=1))
    irt_parameters = fit_irt(outcomes)
    irt_parameters.difficulty[:] = 0.0
    irt_parameters.discrimination[:] = 1.0
    first_task_ids = {
        run_adaptive_test(
            irt_parameters,
            outcomes,
            checkpoints=[1],
            prior_mean=0.0,
            random_generator=np.random.default_rng(seed),
        ).administered_task_ids[outcomes.index[0]][0]
        for seed in range(10)
    }
    assert len(first_task_ids) > 1
