from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from subset_eval.data import BenchmarkData, outcome_matrix
from subset_eval.exam import (
    EVERY_TASK,
    complete_cost_shares,
    keep_repeated_cells,
    require_complete_results,
    score_plans,
    shuffle_trials,
    split_exam_and_key,
    trial_array,
)
from subset_eval.forecast import (
    AbilityTrend,
    ScoreVariance,
    estimate_persistent_share,
    estimate_score_variance,
    fit_ability_trend,
    forecast_plan_taus,
    noise_formula_tau,
    simulate_trials,
)
from subset_eval.irt import IrtParameters, fit_irt
from subset_eval.plan_choice import (
    choose_cheapest_plan,
    family_means,
    judge_reliability,
    overprediction_margin,
)
from subset_eval.select import select_random
from subset_eval.subset_size import SUBSET_SIZES


def make_benchmark(
    num_trials: list[list[int]], *, cost_usd: list[float | None] | None = None
) -> BenchmarkData:
    """Agents x tasks run counts; run r of a cell is solved when r is even, and cost_usd is one value per agent for all its runs."""
    num_agents, num_tasks = len(num_trials), len(num_trials[0])
    agent_ids = [f"agent-{index}" for index in range(num_agents)]
    task_ids = [f"task-{index}" for index in range(num_tasks)]
    runs = pd.DataFrame(
        [
            {
                "agent_id": agent_ids[agent],
                "task_id": task_ids[task],
                "trial": trial,
                "resolved": int(trial % 2 == 0),
                "cost_usd": np.nan
                if cost_usd is None or cost_usd[agent] is None
                else cost_usd[agent] * (task + 1),
                "total_tokens": np.nan,
            }
            for agent in range(num_agents)
            for task in range(num_tasks)
            for trial in range(num_trials[agent][task])
        ]
    )
    agents = pd.DataFrame(
        {
            "agent_id": agent_ids,
            "scaffold": "scaffold",
            "model": "model",
            "model_org": "org",
            "open_weight": False,
            "submit_date": pd.Timestamp("2026-01-01"),
            "model_release_date": pd.Timestamp("2026-01-01"),
        }
    )
    tasks = pd.DataFrame({"task_id": task_ids, "category": "category"})
    return BenchmarkData(name="made_up", agents=agents, tasks=tasks, runs=runs)


def test_keep_repeated_cells_drops_short_agents_first_then_short_tasks() -> None:
    # note (Haoling Pu): agent 0 is short on 2 of 20 tasks (10 %, kept, so both tasks go); agent 1 is short on 3 (15 %, dropped), so its short tasks stay.
    num_trials = [[3] * 20 for _ in range(3)]
    num_trials[0][4] = 2
    num_trials[0][5] = 1
    for short_task in (7, 8, 9):
        num_trials[1][short_task] = 1
    kept = keep_repeated_cells(make_benchmark(num_trials))
    assert kept.agents["agent_id"].tolist() == ["agent-0", "agent-2"]
    assert kept.tasks["task_id"].tolist() == [
        f"task-{index}" for index in range(20) if index not in (4, 5)
    ]
    assert outcome_matrix(kept).shape == trial_array(kept).shape[:2] == (2, 18)


def test_trial_array_matches_the_outcome_matrix() -> None:
    benchmark = make_benchmark([[3, 5, 4], [6, 3, 3]])
    trial_outcomes = trial_array(benchmark)
    assert trial_outcomes.shape == (2, 3, 6)
    assert (~np.isnan(trial_outcomes)).sum(axis=2).tolist() == [[3, 5, 4], [6, 3, 3]]
    assert np.nanmean(trial_outcomes, axis=2) == pytest.approx(
        outcome_matrix(benchmark).to_numpy()
    )


def test_trial_array_follows_the_tables_when_the_ids_are_not_sorted() -> None:
    # note (Haoling Pu): Terminal-Bench 4.1 and Multi-SWE-bench list their agents in an unsorted order.
    benchmark = make_benchmark([[3, 5, 4], [6, 3, 7]])
    reversed_benchmark = replace(
        benchmark, agents=benchmark.agents.iloc[::-1], tasks=benchmark.tasks.iloc[::-1]
    )
    trial_outcomes = trial_array(reversed_benchmark)
    assert (~np.isnan(trial_outcomes)).sum(axis=2).tolist() == [[7, 3, 6], [4, 5, 3]]
    assert np.nanmean(trial_outcomes, axis=2) == pytest.approx(
        outcome_matrix(reversed_benchmark).to_numpy()
    )


def test_shuffle_puts_every_run_first_equally_often() -> None:
    # note (Haoling Pu): the values are run numbers, so the first value says which run came first; cells have 4 runs, one has 5.
    run_numbers = np.full((40, 50, 5), np.nan)
    run_numbers[:, :, :4] = np.arange(4.0)
    run_numbers[0, 0, 4] = 4.0
    shuffled = shuffle_trials(run_numbers, random_generator=np.random.default_rng(0))
    assert (np.isnan(shuffled) == np.isnan(run_numbers)).all()
    assert (np.sort(shuffled[1:, :, :4], axis=2) == np.arange(4.0)).all()
    first_run_share = np.bincount(shuffled[1:, :, 0].astype(int).ravel()) / 1950
    assert first_run_share == pytest.approx([0.25] * 4, abs=0.04)


def test_shuffle_does_not_depend_on_how_many_runs_other_agents_have() -> None:
    run_numbers = np.full((6, 10, 4), np.nan)
    run_numbers[:, :, :3] = np.arange(3.0)
    with_unused_slots = np.concatenate(
        [run_numbers, np.full((6, 10, 5), np.nan)], axis=2
    )
    assert np.array_equal(
        shuffle_trials(run_numbers, random_generator=np.random.default_rng(0)),
        shuffle_trials(with_unused_slots, random_generator=np.random.default_rng(0)),
    )


def test_exam_and_separate_key_use_every_run_exactly_once() -> None:
    trial_outcomes = trial_array(make_benchmark([[3, 5, 4], [6, 3, 7]]))
    num_trials = (~np.isnan(trial_outcomes)).sum(axis=2)
    for seed in range(20):
        shuffled = shuffle_trials(
            trial_outcomes, random_generator=np.random.default_rng(seed)
        )
        assert (np.isnan(shuffled) == np.isnan(trial_outcomes)).all()
        exam_draw = split_exam_and_key(shuffled)
        assert sorted(exam_draw.exam_by_num_trials) == [1, 2]
        assert exam_draw.exam_by_num_trials[1] == pytest.approx(shuffled[:, :, 0])
        num_resolved = exam_draw.exam_by_num_trials[2] * 2 + exam_draw.answer_key * (
            num_trials - 2
        )
        assert num_resolved == pytest.approx(np.nansum(trial_outcomes, axis=2))
        # note (Haoling Pu): cell (0, 0) has 3 runs, so each key holds 1: the shared key the exam's first run, the separate key the third.
        assert exam_draw.shared_key[0, 0] == shuffled[0, 0, 0]
        assert exam_draw.answer_key[0, 0] == shuffled[0, 0, 2]
        # note (Haoling Pu): cell (1, 2) has 7 runs, so the shared key is the first 5 and the separate key the last 5.
        assert exam_draw.shared_key[1, 2] == pytest.approx(shuffled[1, 2, :5].mean())
        assert exam_draw.answer_key[1, 2] == pytest.approx(shuffled[1, 2, 2:7].mean())


def test_one_run_exam_is_its_own_key_and_short_cells_are_refused() -> None:
    exam_draw = split_exam_and_key(trial_array(make_benchmark([[1, 1], [1, 1]])))
    assert sorted(exam_draw.exam_by_num_trials) == [1]
    assert (exam_draw.exam_by_num_trials[1] == exam_draw.answer_key).all()
    with pytest.raises(ValueError, match="every cell needs 3 runs"):
        split_exam_and_key(trial_array(make_benchmark([[2, 3], [3, 3]])))


def test_cost_shares_need_a_known_cost_on_every_run_and_a_positive_total() -> None:
    benchmark = make_benchmark([[3, 3]] * 3, cost_usd=[2.0, None, 0.0])
    cost_shares = complete_cost_shares(benchmark, ["agent-0", "agent-1", "agent-2"])
    assert cost_shares.index.tolist() == ["agent-0"]
    assert cost_shares.loc["agent-0"].tolist() == pytest.approx([1 / 3, 2 / 3])
    benchmark.runs.loc[0, "cost_usd"] = np.nan
    assert complete_cost_shares(benchmark, ["agent-0"]).empty


def test_ability_trend_recovers_a_known_line() -> None:
    random_generator = np.random.default_rng(0)
    submit_day = random_generator.uniform(0.0, 700.0, size=4000)
    ability = -1.0 + 0.002 * submit_day + random_generator.normal(0.0, 0.6, size=4000)
    trend = fit_ability_trend(ability, submit_day)
    assert trend.slope_per_day == pytest.approx(0.002, abs=0.0002)
    assert trend.mean_ability - trend.slope_per_day * trend.mean_day == pytest.approx(
        -1.0, abs=0.06
    )
    assert trend.residual_sd == pytest.approx(0.6, abs=0.03)


@pytest.mark.parametrize("persistent_share", [0.0, 0.2, 0.6])
def test_persistent_share_is_recovered_from_simulated_runs(
    persistent_share: float,
) -> None:
    random_generator = np.random.default_rng(1)
    irt_parameters = IrtParameters(
        ability=pd.Series([0.0]),
        difficulty=pd.Series(random_generator.normal(0.0, 1.0, size=100)),
        discrimination=pd.Series(random_generator.uniform(0.5, 2.0, size=100)),
    )
    ability = random_generator.normal(0.0, 1.0, size=200)
    # note (Haoling Pu): cells have 1 to 5 runs; the single-run cells must be ignored.
    num_trials = random_generator.integers(1, 6, size=(200, 100))
    is_missing_trial = np.arange(5)[None, None, :] >= num_trials[:, :, None]
    trial_outcomes = simulate_trials(
        irt_parameters,
        ability=ability,
        persistent_share=persistent_share,
        is_missing_trial=is_missing_trial,
        random_generator=random_generator,
    )
    assert (np.isnan(trial_outcomes) == is_missing_trial).all()
    solve_probability = expit(
        irt_parameters.discrimination.to_numpy()
        * (ability[:, None] - irt_parameters.difficulty.to_numpy())
    )
    assert np.nanmean(trial_outcomes) == pytest.approx(
        solve_probability.mean(), abs=0.01
    )
    assert estimate_persistent_share(
        trial_outcomes, solve_probability
    ) == pytest.approx(persistent_share, abs=0.02)


def test_score_variance_recovers_known_components() -> None:
    random_generator = np.random.default_rng(2)
    agent_effect = random_generator.normal(0.0, 0.1, size=(400, 1))
    task_effect = random_generator.normal(0.0, 0.1, size=(1, 300))
    interaction = random_generator.normal(0.0, 0.15, size=(400, 300))
    solve_probability = 0.5 + agent_effect + task_effect + interaction
    solve_probability = solve_probability.clip(0.0, 1.0)
    trial_outcomes = (
        random_generator.random((400, 300, 4)) < solve_probability[:, :, None]
    ).astype(float)
    trial_outcomes[:, :150, 3] = np.nan
    score_variance = estimate_score_variance(trial_outcomes)
    assert score_variance.agent == pytest.approx(0.01, abs=0.002)
    assert score_variance.agent_by_task == pytest.approx(0.0225, abs=0.002)
    assert score_variance.run == pytest.approx(
        (solve_probability * (1.0 - solve_probability)).mean(), abs=0.002
    )
    one_run_variance = estimate_score_variance(trial_outcomes[:, :, :1])
    assert one_run_variance.run == 0.0
    assert one_run_variance.agent_by_task == pytest.approx(
        score_variance.agent_by_task + score_variance.run, abs=0.004
    )


def test_noise_formula_matches_simulated_random_subsets() -> None:
    num_tasks, subset_size, num_exam_trials, num_key_trials = 60, 15, 2, 3
    score_variance = ScoreVariance(agent=0.01, agent_by_task=0.04, run=0.15)
    random_generator = np.random.default_rng(3)
    taus = []
    for _ in range(300):
        agent_effect = random_generator.normal(0.0, 0.1, size=(40, 1))
        interaction = random_generator.normal(0.0, 0.2, size=(40, num_tasks))
        cell_effect = agent_effect + interaction
        exam = cell_effect + random_generator.normal(
            0.0, np.sqrt(0.15 / num_exam_trials), size=cell_effect.shape
        )
        key = cell_effect + random_generator.normal(
            0.0, np.sqrt(0.15 / num_key_trials), size=cell_effect.shape
        )
        taus.append(
            score_plans(
                {num_exam_trials: exam},
                key,
                {("random", subset_size): np.arange(subset_size)},
            )[("random", subset_size, num_exam_trials)]
        )
    formula_tau = noise_formula_tau(
        score_variance,
        subset_size=subset_size,
        num_exam_trials=num_exam_trials,
        num_tasks=num_tasks,
        mean_inverse_key_trials=1.0 / num_key_trials,
    )
    assert formula_tau == pytest.approx(np.mean(taus), abs=0.02)
    # note (Haoling Pu): with one run per task the full exam is the key, so tau is 1.
    assert noise_formula_tau(
        ScoreVariance(agent=0.01, agent_by_task=0.2, run=0.0),
        subset_size=num_tasks,
        num_exam_trials=1,
        num_tasks=num_tasks,
        mean_inverse_key_trials=1.0,
    ) == pytest.approx(1.0)


@pytest.mark.parametrize(("max_num_trials", "persistent_share"), [(1, 0.0), (5, 0.3)])
def test_forecast_matches_later_agents_when_the_world_is_known(
    max_num_trials: int, persistent_share: float
) -> None:
    # note (Haoling Pu): the known-answer test of the whole predictor. Old agents follow a line of ability and new agents continue it.
    # note (Haoling Pu): with the true parameters the forecast must be unbiased. With estimated ones it is slightly optimistic for random subsets (+0.029 and +0.017 for 10 and 40 tasks with one run, 300 made-up worlds), so 0.03 is allowed.
    allowed_bias_by_source = {"true": 0.0, "estimated": 0.03}
    subset_sizes = (10, 40)
    num_worlds_tested = 60
    task_ids = pd.Index([f"task-{index}" for index in range(80)])
    true_trend = AbilityTrend(
        mean_day=0.0, mean_ability=-0.8, slope_per_day=0.002, residual_sd=0.6
    )
    errors_by_source_and_size: dict[tuple[str, int], list[float]] = {
        (source, subset_size): []
        for source in allowed_bias_by_source
        for subset_size in subset_sizes
    }
    for seed in range(num_worlds_tested):
        random_generator = np.random.default_rng(seed)
        true_parameters = IrtParameters(
            ability=pd.Series([0.0]),
            difficulty=pd.Series(
                random_generator.normal(0.5, 1.2, size=80), index=task_ids
            ),
            discrimination=pd.Series(
                random_generator.lognormal(0.0, 0.4, size=80), index=task_ids
            ),
        )
        old_days = random_generator.uniform(0.0, 500.0, size=60)
        new_days = random_generator.uniform(500.0, 700.0, size=25)
        trial_outcomes_by_group = {}
        for group, days in (("old", old_days), ("new", new_days)):
            trial_outcomes_by_group[group] = simulate_trials(
                true_parameters,
                ability=random_generator.normal(
                    true_trend.mean_ability + true_trend.slope_per_day * days,
                    true_trend.residual_sd,
                ),
                persistent_share=persistent_share,
                is_missing_trial=np.zeros((len(days), 80, max_num_trials), dtype=bool),
                random_generator=random_generator,
            )
        estimated_parameters = fit_irt(
            pd.DataFrame(trial_outcomes_by_group["old"].mean(axis=2), columns=task_ids)
        )
        if max_num_trials == 1:
            estimated_share = 0.0
        else:
            estimated_share = estimate_persistent_share(
                trial_outcomes_by_group["old"],
                expit(
                    estimated_parameters.discrimination.to_numpy()[None, :]
                    * (
                        estimated_parameters.ability.to_numpy()[:, None]
                        - estimated_parameters.difficulty.to_numpy()[None, :]
                    )
                ),
            )
        world_by_source = {
            "true": (true_parameters, true_trend, persistent_share),
            "estimated": (
                estimated_parameters,
                fit_ability_trend(estimated_parameters.ability.to_numpy(), old_days),
                estimated_share,
            ),
        }
        task_positions_by_subset = {
            ("random", subset_size): task_ids.get_indexer(
                select_random(
                    task_ids, subset_size=subset_size, random_generator=random_generator
                )
            )
            for subset_size in subset_sizes
        }
        exam_draw = split_exam_and_key(
            shuffle_trials(
                trial_outcomes_by_group["new"], random_generator=random_generator
            )
        )
        observed_tau_by_plan = score_plans(
            exam_draw.exam_by_num_trials, exam_draw.answer_key, task_positions_by_subset
        )
        for source, (parameters, trend, share) in world_by_source.items():
            forecast_tau_by_plan = forecast_plan_taus(
                parameters,
                ability_trend=trend,
                new_agent_days=new_days,
                persistent_share=share,
                num_trials_by_task=np.full(80, max_num_trials),
                task_positions_by_subset=task_positions_by_subset,
                num_worlds=10,
                random_generator=random_generator,
            )
            for subset_size in subset_sizes:
                plan = ("random", subset_size, 1)
                errors_by_source_and_size[(source, subset_size)].append(
                    forecast_tau_by_plan[plan] - observed_tau_by_plan[plan]
                )
    for (source, _), errors in errors_by_source_and_size.items():
        standard_error = np.std(errors, ddof=1) / np.sqrt(num_worlds_tested)
        assert abs(np.mean(errors)) < (
            allowed_bias_by_source[source] + 3.0 * standard_error
        )


def forecast_taus(
    *,
    slope_per_day: float = 0.0,
    residual_sd: float = 0.6,
    persistent_share: float = 0.0,
    num_trials_by_task: np.ndarray,
    first_day: float = 0.0,
    num_worlds: int = 100,
    random_generator: np.random.Generator | None = None,
) -> dict[tuple[str, int, int], float]:
    """Forecast 25 new agents on days spread over 1,000 days, for 40 tasks and every task of 80."""
    if random_generator is None:
        world_generator = np.random.default_rng(1)
    else:
        world_generator = random_generator
    return forecast_plan_taus(
        IrtParameters(
            ability=pd.Series([0.0]),
            difficulty=pd.Series(np.random.default_rng(0).normal(0.0, 1.2, size=80)),
            discrimination=pd.Series(np.ones(80)),
        ),
        ability_trend=AbilityTrend(
            mean_day=first_day + 500.0,
            mean_ability=0.0,
            slope_per_day=slope_per_day,
            residual_sd=residual_sd,
        ),
        new_agent_days=first_day + np.linspace(0.0, 1000.0, 25),
        persistent_share=persistent_share,
        num_trials_by_task=num_trials_by_task,
        task_positions_by_subset={
            ("random", 40): np.arange(40),
            (EVERY_TASK, 80): np.arange(80),
        },
        num_worlds=num_worlds,
        random_generator=world_generator,
    )


def test_forecast_uses_the_trend_and_only_differences_between_days() -> None:
    # note (Haoling Pu): the agents barely scatter around the line, so only the trend over 1,000 days can spread them out.
    one_run = np.ones(80, dtype=int)
    plan = ("random", 40, 1)
    with_trend = forecast_taus(
        slope_per_day=0.004, residual_sd=0.05, num_trials_by_task=one_run
    )
    without_trend = forecast_taus(residual_sd=0.05, num_trials_by_task=one_run)
    assert with_trend[plan] > without_trend[plan] + 0.2
    later_days = forecast_taus(
        slope_per_day=0.004,
        residual_sd=0.05,
        num_trials_by_task=one_run,
        first_day=10_000.0,
    )
    assert later_days[plan] == pytest.approx(with_trend[plan])


def test_forecast_passes_the_persistent_share_to_the_simulated_runs() -> None:
    # note (Haoling Pu): a steady agent-by-task result is in the exam and the key, so it makes one run of every task agree more.
    five_runs = np.full(80, 5)
    plan = (EVERY_TASK, 80, 1)
    all_luck = forecast_taus(num_trials_by_task=five_runs)
    mostly_steady = forecast_taus(persistent_share=0.6, num_trials_by_task=five_runs)
    assert mostly_steady[plan] > all_luck[plan] + 0.05


def test_forecast_uses_each_task_s_number_of_runs() -> None:
    # note (Haoling Pu): the key has the runs after the first two, so more runs make a better key and a higher tau.
    plan = (EVERY_TASK, 80, 2)
    half_three_half_eight = np.where(np.arange(80) < 40, 3, 8)
    three, mixed, eight = (
        forecast_taus(num_trials_by_task=num_trials_by_task, num_worlds=400)[plan]
        for num_trials_by_task in (
            np.full(80, 3),
            half_three_half_eight,
            np.full(80, 8),
        )
    )
    assert three + 0.01 < mixed < eight - 0.01


def test_forecast_is_the_mean_over_the_simulated_worlds() -> None:
    three_runs = np.full(80, 3)
    random_generator = np.random.default_rng(2)
    taus_by_world = [
        forecast_taus(
            num_trials_by_task=three_runs,
            num_worlds=1,
            random_generator=random_generator,
        )
        for _ in range(5)
    ]
    forecast = forecast_taus(
        num_trials_by_task=three_runs,
        num_worlds=5,
        random_generator=np.random.default_rng(2),
    )
    for plan, forecast_tau in forecast.items():
        assert forecast_tau == pytest.approx(
            np.mean([world_taus[plan] for world_taus in taus_by_world])
        )


def test_incomplete_or_mixed_results_are_refused() -> None:
    plans = [
        (method, subset_size, num_exam_trials)
        for method, subset_size in (
            *(
                (method, subset_size)
                for method in ("random", "irt_frontier")
                for subset_size in SUBSET_SIZES
                if subset_size < 12
            ),
            (EVERY_TASK, 12),
        )
        for num_exam_trials in (1, 2)
    ]
    expected_draws = pd.MultiIndex.from_product(
        [("date", "random"), range(3)], names=["split", "repeat"]
    )
    results = pd.DataFrame(
        [(*draw, *plan, 12) for draw in expected_draws for plan in plans],
        columns=[
            "split",
            "repeat",
            "method",
            "subset_size",
            "num_exam_trials",
            "num_tasks",
        ],
    )

    def _check(changed_results: pd.DataFrame) -> None:
        require_complete_results(
            changed_results,
            expected_draws=expected_draws,
            methods=("random", "irt_frontier"),
            max_exam_trials=2,
        )

    _check(results.sample(frac=1.0, random_state=0))
    for changed_results in (
        results[results["repeat"] < 2],
        results.iloc[1:],
        pd.concat([results.iloc[1:], results.iloc[[1]]]),
        pd.concat([results, results.iloc[[0]].assign(repeat=3)]),
        results.replace({"method": {"irt_frontier": "irt_max_information"}}),
        results.assign(num_tasks=[12] * (len(results) - 1) + [13]),
    ):
        with pytest.raises(ValueError, match="incomplete or mixed results"):
            _check(changed_results)


def make_plans() -> pd.DataFrame:
    """Two families of the same size: A has one benchmark with 4 plans, B has two benchmarks with 2 plans each."""
    return pd.DataFrame(
        [
            ("A", "a", 0.7, 0.80, 0.80),
            ("A", "a", 0.7, 0.82, 0.80),
            ("A", "a", 0.7, 0.90, 0.80),
            ("A", "a", 0.7, 0.95, 0.80),
            ("B", "b1", 0.7, 0.70, 0.80),
            ("B", "b1", 0.7, 0.75, 0.80),
            ("B", "b2", 0.7, 0.60, 0.80),
            ("B", "b2", 0.7, np.nan, 0.80),
        ],
        columns=[
            "family",
            "benchmark",
            "cutoff",
            "forecast_tau",
            "observed_tau",
        ],
    )


def test_margin_weighs_families_equally_and_is_never_negative() -> None:
    # note (Haoling Pu): family B (half of the weight) never overpredicts, and each plan of A has weight 1/8, so 0.8 falls on A's third plan (0.10).
    plans = make_plans()
    assert overprediction_margin(
        plans, prediction_column="forecast_tau"
    ) == pytest.approx(0.10)
    assert (
        overprediction_margin(
            plans[plans["family"] == "B"], prediction_column="forecast_tau"
        )
        == 0.0
    )


def test_margin_matches_a_brute_force_weighted_quantile() -> None:
    # note (Haoling Pu): families, benchmarks, scenarios and plans all come in different numbers, so every level's weight matters.
    num_plans_by_scenario = {
        ("A", "a", 0.5): 1,
        ("A", "a", 0.6): 2,
        ("A", "a", 0.7): 9,
        ("B", "b1", 0.7): 4,
        ("B", "b2", 0.5): 1,
        ("B", "b2", 0.7): 6,
        ("C", "c1", 0.5): 2,
        ("C", "c2", 0.5): 3,
        ("C", "c3", 0.5): 1,
        ("C", "c3", 0.6): 5,
    }
    num_scenarios_by_benchmark = {"a": 3, "b1": 1, "b2": 2, "c1": 1, "c2": 1, "c3": 2}
    num_benchmarks_by_family = {"A": 1, "B": 2, "C": 3}
    margins = set()
    for seed in range(50):
        random_generator = np.random.default_rng(seed)
        rows = []
        weight_by_overprediction = {}
        for (
            family,
            benchmark,
            cutoff,
        ), num_plans in num_plans_by_scenario.items():
            for _ in range(num_plans):
                overprediction = round(float(random_generator.normal(0.05, 0.1)), 6)
                weight_by_overprediction[overprediction] = 1.0 / (
                    num_plans
                    * num_scenarios_by_benchmark[benchmark]
                    * num_benchmarks_by_family[family]
                )
                rows.append((family, benchmark, cutoff, 0.8 + overprediction, 0.8))
        smallest_enough = min(
            candidate
            for candidate in weight_by_overprediction
            if sum(
                weight
                for overprediction, weight in weight_by_overprediction.items()
                if overprediction <= candidate
            )
            / sum(weight_by_overprediction.values())
            >= 0.8 - 1e-9
        )
        plans = pd.DataFrame(
            rows,
            columns=["family", "benchmark", "cutoff", "forecast_tau", "observed_tau"],
        ).sample(frac=1.0, random_state=seed)
        margin = overprediction_margin(plans, prediction_column="forecast_tau")
        assert margin == pytest.approx(max(smallest_enough, 0.0))
        margins.add(margin)
    assert len(margins) > 40


def make_scenario_plans() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("random", 10, 1, 0.83, 0.10),
            ("random", 20, 1, 0.78, 0.20),
            ("random", 40, 1, 0.90, 0.40),
            ("irt_frontier", 10, 1, 0.75, 0.15),
            ("irt_frontier", 20, 1, 0.85, 0.25),
            ("irt_frontier", 40, 1, 0.88, 0.40),
            (EVERY_TASK, 80, 1, 0.95, 0.50),
            ("random", 20, 2, np.nan, 0.05),
        ],
        columns=[
            "method",
            "subset_size",
            "num_exam_trials",
            "forecast_tau",
            "planned_cost",
        ],
    )


def test_cheapest_plan_respects_the_margin_the_larger_sizes_and_missing_predictions() -> (
    None
):
    scenario_plans = make_scenario_plans()

    def _choice(
        *, margin: float, target_tau: float, needs_larger_sizes: bool
    ) -> tuple[str, int] | None:
        chosen_plan = choose_cheapest_plan(
            scenario_plans,
            prediction_column="forecast_tau",
            margin=margin,
            target_tau=target_tau,
            needs_larger_sizes=needs_larger_sizes,
        )
        if chosen_plan is None:
            return None
        else:
            return chosen_plan["method"], chosen_plan["subset_size"]

    assert _choice(margin=0.0, target_tau=0.8, needs_larger_sizes=False) == (
        "random",
        10,
    )
    # note (Haoling Pu): 0.83 - 0.03 is just below 0.8 in floating point, so without rounding random 10 would be left out.
    assert _choice(margin=0.03, target_tau=0.8, needs_larger_sizes=False) == (
        "random",
        10,
    )
    # note (Haoling Pu): random's size 10 does not count, because its size 20 misses the target.
    assert _choice(margin=0.0, target_tau=0.8, needs_larger_sizes=True) == (
        "irt_frontier",
        20,
    )
    # note (Haoling Pu): 0.88 - 0.08 is exactly the target, so irt_frontier 40 counts; random 40 costs the same and predicts more.
    assert _choice(margin=0.08, target_tau=0.8, needs_larger_sizes=True) == (
        "random",
        40,
    )
    assert _choice(margin=0.12, target_tau=0.8, needs_larger_sizes=True) == (
        EVERY_TASK,
        80,
    )
    assert _choice(margin=0.2, target_tau=0.8, needs_larger_sizes=False) is None
    # note (Haoling Pu): when every task misses the target, no smaller size can count.
    scenario_plans.loc[scenario_plans["method"] == EVERY_TASK, "forecast_tau"] = 0.7
    assert _choice(margin=0.0, target_tau=0.8, needs_larger_sizes=True) is None


def make_choices(chosen_tau: list[float]) -> pd.DataFrame:
    """Four families: A has two benchmarks with 3 scenarios each, B, C and D one with 3 each."""
    scenarios = [
        (family, benchmark, cutoff)
        for family, benchmark in (
            ("A", "a1"),
            ("A", "a2"),
            ("B", "b"),
            ("C", "c"),
            ("D", "d"),
        )
        for cutoff in (0.5, 0.6, 0.7)
    ]
    choices = pd.DataFrame(scenarios, columns=["family", "benchmark", "cutoff"])
    return choices.assign(chosen_tau=chosen_tau)


def test_reliability_needs_all_three_conditions() -> None:
    all_hits = [0.8] * 15
    reliability = judge_reliability(make_choices(all_hits), target_tau=0.8)
    assert reliability.is_reliable
    assert reliability.hit_rate == 1.0
    assert reliability.worst_shortfall == 0.0

    # note (Haoling Pu): one miss in B (2 of 3 hits there) keeps the mean above 80 % and B at exactly 2/3.
    one_miss = [0.8] * 15
    one_miss[6] = 0.76
    reliability = judge_reliability(make_choices(one_miss), target_tau=0.8)
    assert reliability.is_reliable
    assert reliability.hit_rate_by_family["B"] == pytest.approx(2 / 3)
    assert reliability.hit_rate == pytest.approx(11 / 12)

    # note (Haoling Pu): 0.75 is exactly 0.05 short, which still passes; 0.74 does not.
    for missed_tau, is_reliable in ((0.75, True), (0.74, False)):
        one_miss[6] = missed_tau
        assert (
            judge_reliability(make_choices(one_miss), target_tau=0.8).is_reliable
            is is_reliable
        )

    two_misses_in_b = [0.8] * 15
    two_misses_in_b[6] = two_misses_in_b[7] = 0.79
    assert not judge_reliability(
        make_choices(two_misses_in_b), target_tau=0.8
    ).is_reliable

    # note (Haoling Pu): one miss in each of B, C and D gives (1 + 3 x 2/3) / 4 = 75 %.
    three_misses = [0.8] * 15
    three_misses[6] = three_misses[9] = three_misses[12] = 0.79
    assert not judge_reliability(make_choices(three_misses), target_tau=0.8).is_reliable


def test_family_means_weigh_benchmarks_then_families() -> None:
    rows = pd.DataFrame(
        {
            "family": ["A", "A", "A", "B"],
            "benchmark": ["a1", "a1", "a2", "b"],
            "cost": [0.2, 0.4, 0.5, 1.0],
        }
    )
    assert family_means(rows, "cost").to_dict() == pytest.approx({"A": 0.4, "B": 1.0})
