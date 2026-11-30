import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import norm

from subset_eval.data import outcome_matrix
from subset_eval.irt import IrtParameters, fit_irt
from subset_eval.pilot import (
    GROUP_SD_GRID,
    GroupAbility,
    estimate_group_ability,
    rank_hedged,
    select_aimed_at_group,
)
from subset_eval.select import select_irt_frontier, select_irt_max_information
from subset_eval.split import split_weak_to_strong
from subset_eval.subset_size import rehearsal_outcome
from subset_eval.toy import make_toy_benchmark


def test_rank_hedged_takes_turns_and_holds_every_task_once() -> None:
    irt_parameters = fit_irt(outcome_matrix(make_toy_benchmark(seed=0)))
    num_tasks = len(irt_parameters.difficulty)
    hedged_ranking = rank_hedged(
        irt_parameters, random_generator=np.random.default_rng(0)
    )
    assert sorted(hedged_ranking) == sorted(irt_parameters.difficulty.index)

    random_generator = np.random.default_rng(0)
    remaining_by_method = [
        select_method(
            irt_parameters, subset_size=num_tasks, random_generator=random_generator
        )
        for select_method in (select_irt_max_information, select_irt_frontier)
    ]
    for turn, task_id in enumerate(hedged_ranking):
        assert task_id == remaining_by_method[turn % 2][0]
        for remaining_task_ids in remaining_by_method:
            remaining_task_ids.remove(task_id)


@pytest.mark.parametrize("group_mean", [-0.5, 0.8, 2.3])
@pytest.mark.parametrize("group_sd", [0.3, 1.0])
def test_group_ability_recovers_a_known_level(
    group_mean: float, group_sd: float
) -> None:
    # note (Haoling Pu): the true task parameters are given, so only the group estimate is tested; the selection agents' abilities set the range of group means (about -1 to 3 here).
    task_ids = [f"task-{index}" for index in range(26)]
    estimated_means = []
    estimated_sds = []
    for seed in range(20):
        random_generator = np.random.default_rng(seed)
        irt_parameters = IrtParameters(
            ability=pd.Series(np.linspace(-2.0, 2.0, 50)),
            difficulty=pd.Series(np.linspace(-1.5, 3.0, 26), index=task_ids),
            discrimination=pd.Series(1.5, index=task_ids),
        )
        ability = random_generator.normal(group_mean, group_sd, size=50)
        solve_probability = expit(
            1.5 * (ability[:, None] - irt_parameters.difficulty.to_numpy()[None, :])
        )
        pilot_outcomes = pd.DataFrame(
            (random_generator.random((50, 26)) < solve_probability).astype(float),
            columns=task_ids,
        )
        group_ability = estimate_group_ability(irt_parameters, pilot_outcomes)
        assert group_ability.weight.sum() == pytest.approx(1.0)
        estimated_mean = group_ability.weight @ group_ability.ability
        estimated_means.append(estimated_mean)
        estimated_sds.append(
            np.sqrt(
                group_ability.weight @ (group_ability.ability - estimated_mean) ** 2
            )
        )
    assert np.mean(estimated_means) == pytest.approx(group_mean, abs=0.1)
    assert np.mean(estimated_sds) == pytest.approx(group_sd, abs=0.15)


def test_group_ability_matches_numerical_integration_for_fractional_solve_rates() -> (
    None
):
    irt_parameters = IrtParameters(
        ability=pd.Series([-1.0, 0.0, 1.0]),
        difficulty=pd.Series([-0.5, 1.2], index=["easy", "hard"]),
        discrimination=pd.Series([1.3, 2.1], index=["easy", "hard"]),
    )
    pilot_outcomes = pd.DataFrame({"easy": [0.8, 1.0], "hard": [0.2, 0.6]})

    def _likelihood(ability: float, agent: int) -> float:
        solve_probability = expit(
            irt_parameters.discrimination * (ability - irt_parameters.difficulty)
        )
        solve_rate = pilot_outcomes.iloc[agent]
        return float(
            np.prod(
                solve_probability**solve_rate
                * (1.0 - solve_probability) ** (1.0 - solve_rate)
            )
        )

    evidence = []
    group_means = []
    group_variances = []
    # note (Haoling Pu): the selection agents' mean ability is 0 and the best is 1, so the group means run from -1 to 2.
    for group_mean in np.linspace(-1.0, 2.0, 5):
        for group_sd in GROUP_SD_GRID:
            evidence.append(
                np.prod(
                    [
                        quad(
                            lambda ability: (
                                norm.pdf(ability, group_mean, group_sd)
                                * _likelihood(ability, agent)
                            ),
                            group_mean - 8 * group_sd,
                            group_mean + 8 * group_sd,
                        )[0]
                        for agent in range(2)
                    ]
                )
            )
            group_means.append(group_mean)
            group_variances.append(group_sd**2)
    pair_weight = np.array(evidence) / np.sum(evidence)
    expected_mean = pair_weight @ np.array(group_means)
    expected_second_moment = pair_weight @ (
        np.array(group_variances) + np.array(group_means) ** 2
    )

    with pytest.MonkeyPatch.context() as monkeypatch:
        # note (Haoling Pu): 5 group means instead of 41 keep the numerical integration quick; everything else is the real code.
        monkeypatch.setattr("subset_eval.pilot.GROUP_MEAN_GRID_POINTS", 5)
        group_ability = estimate_group_ability(irt_parameters, pilot_outcomes)
    assert group_ability.weight @ group_ability.ability == pytest.approx(
        expected_mean, abs=1e-3
    )
    assert group_ability.weight @ group_ability.ability**2 == pytest.approx(
        expected_second_moment, abs=1e-2
    )


def test_fewer_pilot_agents_spread_the_estimate() -> None:
    random_generator = np.random.default_rng(0)
    task_ids = [f"task-{index}" for index in range(6)]
    irt_parameters = IrtParameters(
        ability=pd.Series(np.linspace(-2.0, 2.0, 50)),
        difficulty=pd.Series(np.linspace(-1.0, 2.0, 6), index=task_ids),
        discrimination=pd.Series(1.5, index=task_ids),
    )
    solve_probability = expit(1.5 * (0.5 - irt_parameters.difficulty.to_numpy()))
    pilot_outcomes = pd.DataFrame(
        (random_generator.random((60, 6)) < solve_probability).astype(float),
        columns=task_ids,
    )
    spreads = []
    for num_pilot_agents in (0, 3, 60):
        group_ability = estimate_group_ability(
            irt_parameters, pilot_outcomes.iloc[:num_pilot_agents]
        )
        estimated_mean = group_ability.weight @ group_ability.ability
        spreads.append(
            np.sqrt(
                group_ability.weight @ (group_ability.ability - estimated_mean) ** 2
            )
        )
        if num_pilot_agents == 0:
            # note (Haoling Pu): with no pilot agents every group mean from -1 (one prior SD below the selection mean, 0) to 3 (one above the best, 2) stays equally likely.
            assert estimated_mean == pytest.approx(1.0, abs=0.03)
        else:
            pass
    assert spreads[0] > spreads[1] > spreads[2]


def test_level_fitted_on_weak_agents_is_higher_for_stronger_agents() -> None:
    outcomes = outcome_matrix(make_toy_benchmark(seed=0))
    agent_split = split_weak_to_strong(outcomes.mean(axis=1), selection_fraction=0.7)
    irt_parameters = fit_irt(outcomes.loc[agent_split.selection_agent_ids])
    pilot_task_ids = rank_hedged(
        irt_parameters, random_generator=np.random.default_rng(0)
    )[:14]
    strong_group = estimate_group_ability(
        irt_parameters, outcomes.loc[agent_split.test_agent_ids, pilot_task_ids]
    )
    weak_group = estimate_group_ability(
        irt_parameters, outcomes.loc[agent_split.selection_agent_ids, pilot_task_ids]
    )
    strong_mean = strong_group.weight @ strong_group.ability
    weak_mean = weak_group.weight @ weak_group.ability
    assert weak_mean == pytest.approx(irt_parameters.ability.mean(), abs=0.25)
    assert strong_mean > irt_parameters.ability.max() - 0.5
    assert strong_mean > weak_mean + 1.0

    subset_task_ids = select_aimed_at_group(
        irt_parameters,
        strong_group,
        pilot_task_ids=pilot_task_ids,
        subset_size=50,
        random_generator=np.random.default_rng(0),
    )
    assert subset_task_ids[:14] == pilot_task_ids
    assert len(set(subset_task_ids)) == 50
    weak_subset_task_ids = select_aimed_at_group(
        irt_parameters,
        weak_group,
        pilot_task_ids=pilot_task_ids,
        subset_size=50,
        random_generator=np.random.default_rng(0),
    )
    assert (
        irt_parameters.difficulty[subset_task_ids[14:]].mean()
        > irt_parameters.difficulty[weak_subset_task_ids[14:]].mean() + 0.5
    )


def test_information_is_averaged_over_the_group_not_taken_at_its_mean() -> None:
    # note (Haoling Pu): half the group is at -2 and half at 2. The middle task is the most informative at the mean, 0, but each end task is worth more on average over the two abilities.
    irt_parameters = IrtParameters(
        ability=pd.Series([0.0]),
        difficulty=pd.Series(
            [0.0, -2.0, 2.0, 0.0], index=["middle", "low", "high", "pilot"]
        ),
        discrimination=pd.Series(
            [3.0, 2.0, 1.9, 1.0], index=["middle", "low", "high", "pilot"]
        ),
    )
    group_ability = GroupAbility(
        ability=np.array([-2.0, 2.0]), weight=np.array([0.5, 0.5])
    )
    subset_task_ids = select_aimed_at_group(
        irt_parameters,
        group_ability,
        pilot_task_ids=["pilot"],
        subset_size=3,
        random_generator=np.random.default_rng(0),
    )
    assert subset_task_ids == ["pilot", "low", "high"]
    with pytest.raises(ValueError, match="subset_size"):
        select_aimed_at_group(
            irt_parameters,
            group_ability,
            pilot_task_ids=["pilot"],
            subset_size=5,
            random_generator=np.random.default_rng(0),
        )


def test_float_noise_in_information_does_not_break_a_tie() -> None:
    # note (Haoling Pu): the discriminations differ by 1e-14, so rounded information ties and the random draw must decide.
    task_ids = [f"task-{index}" for index in range(6)]
    irt_parameters = IrtParameters(
        ability=pd.Series([0.0]),
        difficulty=pd.Series(0.0, index=task_ids),
        discrimination=pd.Series(1.0 + 1e-14 * np.arange(6), index=task_ids),
    )
    group_ability = GroupAbility(ability=np.array([0.0]), weight=np.array([1.0]))
    chosen_task_ids = {
        select_aimed_at_group(
            irt_parameters,
            group_ability,
            pilot_task_ids=[],
            subset_size=1,
            random_generator=np.random.default_rng(seed),
        )[0]
        for seed in range(40)
    }
    assert len(chosen_task_ids) >= 4


def test_rehearsal_outcome_compares_the_rehearsed_and_the_needed_size() -> None:
    sizes = [10, 20, 40]
    too_few = rehearsal_outcome(
        pd.Series([0.7, 0.85, 0.9], index=sizes),
        pd.Series([0.6, 0.75, 0.8], index=sizes),
        target_tau=0.8,
        num_tasks=66,
    )
    assert (too_few["rehearsed_size"], too_few["needed_size"]) == (20, 40)
    assert too_few["is_too_few"] and not too_few["is_too_many"]
    assert too_few["tau_drop"] == pytest.approx(0.1)

    # note (Haoling Pu): a size only counts when every larger one reaches the target too, so the rehearsal needs 40 here, not 10.
    too_many = rehearsal_outcome(
        pd.Series([0.85, 0.75, 0.9], index=sizes),
        pd.Series([0.8, 0.85, 0.9], index=sizes),
        target_tau=0.8,
        num_tasks=66,
    )
    assert (too_many["rehearsed_size"], too_many["needed_size"]) == (40, 10)
    assert too_many["is_too_many"] and not too_many["is_too_few"]

    full_benchmark = rehearsal_outcome(
        pd.Series([0.5, 0.6, 0.7], index=sizes),
        pd.Series([0.5, 0.6, 0.7], index=sizes),
        target_tau=0.8,
        num_tasks=66,
    )
    assert full_benchmark["rehearsed_size"] == full_benchmark["needed_size"] == 66
    assert full_benchmark["is_full_benchmark"]
    assert not full_benchmark["is_too_few"] and not full_benchmark["is_too_many"]
    assert np.isnan(full_benchmark["tau_drop"])
