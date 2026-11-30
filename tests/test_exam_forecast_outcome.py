"""The judging script on hand-made plan tables: which outcome it reaches, and that no family's results reach its own choices."""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from subset_eval.exam import EVERY_TASK, SPLIT_CUTOFFS
from subset_eval.subset_size import SUBSET_SIZES

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))

import summarize_exam_forecast
from summarize_exam_forecast import FixedRule, fixed_plan

NUM_TASKS = 100
SUBSET_TAU = {
    5: 0.50,
    10: 0.55,
    15: 0.58,
    20: 0.60,
    25: 0.65,
    30: 0.68,
    40: 0.70,
    50: 0.75,
    60: 0.78,
    75: 0.86,
}
GOOD_METHOD_BONUS = 0.2
# note (Haoling Pu): the better method differs between the families, so a method learned on the other three is always the wrong one.
GOOD_METHOD_BY_FAMILY = {
    "SWE-bench": "irt_frontier",
    "Terminal-Bench": "irt_frontier",
    "METR": "irt_max_information",
    "Multi-SWE-bench": "irt_max_information",
}


def make_tables(
    *,
    good_method_by_family: dict[str, str],
    runs_full_exam_families: tuple[str, ...] = (),
    unreachable_families: tuple[str, ...] = (),
    overpredicted_families: tuple[str, ...] = (),
) -> dict[str, pd.DataFrame]:
    """One repeat per split; the forecast is exact, the rehearsal is right only for random subsets and the full exam.

    In runs_full_exam_families only the full exam reaches 0.8, and its forecast is just below, so the tool raises an alarm there.
    """
    tables = {}
    for (
        benchmark_name,
        family,
    ) in summarize_exam_forecast.FAMILY_BY_BENCHMARK.items():
        if benchmark_name in summarize_exam_forecast.ONE_RUN_BENCHMARK_NAMES:
            max_exam_trials = 1
        else:
            max_exam_trials = 2
        rows = []
        for method, subset_size in (
            *(
                (method, subset_size)
                for method in summarize_exam_forecast.METHODS
                for subset_size in SUBSET_SIZES
                if subset_size < NUM_TASKS
            ),
            (EVERY_TASK, NUM_TASKS),
        ):
            for num_exam_trials in range(1, max_exam_trials + 1):
                is_full_exam = (
                    method == EVERY_TASK and num_exam_trials == max_exam_trials
                )
                if family in runs_full_exam_families:
                    if is_full_exam:
                        observed_tau = 0.81
                    else:
                        observed_tau = 0.4 + 0.3 * subset_size / NUM_TASKS
                    forecast_tau = observed_tau - 0.02
                else:
                    if is_full_exam:
                        observed_tau = 0.95
                    elif method == EVERY_TASK:
                        observed_tau = 0.90
                    elif method == good_method_by_family[family]:
                        observed_tau = min(
                            SUBSET_TAU[subset_size] + GOOD_METHOD_BONUS, 0.95
                        )
                    else:
                        observed_tau = SUBSET_TAU[subset_size]
                    if family in unreachable_families:
                        observed_tau -= 0.2
                    else:
                        pass
                    if family in overpredicted_families:
                        forecast_tau = min(observed_tau + 0.3, 1.0)
                    else:
                        forecast_tau = observed_tau
                if method == "random" or is_full_exam:
                    rehearsal_tau = observed_tau
                else:
                    rehearsal_tau = observed_tau - 0.2
                if method in ("random", EVERY_TASK):
                    formula_tau = rehearsal_tau
                else:
                    formula_tau = np.nan
                cost = subset_size / NUM_TASKS * num_exam_trials / max_exam_trials
                for split_kind, cutoff in SPLIT_CUTOFFS:
                    rows.append(
                        {
                            "split": split_kind,
                            "cutoff": cutoff,
                            "repeat": 0,
                            "num_worlds": 1,
                            "method": method,
                            "subset_size": subset_size,
                            "num_exam_trials": num_exam_trials,
                            "num_tasks": NUM_TASKS,
                            "num_old_agents": 20,
                            "num_new_agents": 10,
                            "num_old_costed_agents": 0,
                            "num_new_costed_agents": 0,
                            "cost_unit": "runs",
                            "planned_cost": cost,
                            "realized_cost": cost,
                            "observed_tau": observed_tau,
                            "forecast_tau": forecast_tau,
                            "rehearsal_tau": rehearsal_tau,
                            "formula_tau": formula_tau,
                        }
                    )
        tables[benchmark_name] = pd.DataFrame(rows)
    return tables


@pytest.fixture
def judge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """Write the tables and the run_subset_size.py results that match them, then return the outcome line and choices.csv."""
    caplog.set_level(logging.INFO)
    # note (Haoling Pu): only 0.8 is judged; leaving out the two shown targets makes these tests three times faster.
    monkeypatch.setattr(summarize_exam_forecast, "SHOWN_TARGET_TAUS", (0.8,))

    def _judge(tables: dict[str, pd.DataFrame]) -> tuple[str, pd.DataFrame]:
        for directory in ("exam_forecast", "subset_size"):
            (tmp_path / directory).mkdir(exist_ok=True)
        for benchmark_name, table in tables.items():
            table.to_csv(
                tmp_path / "exam_forecast" / f"{benchmark_name}.csv", index=False
            )
            last_cutoff = table[
                (table["cutoff"] == 0.7) & (table["method"] != EVERY_TASK)
            ]
            rehearsal = last_cutoff[last_cutoff["split"] == "date"]
            pd.concat(
                [
                    last_cutoff.assign(
                        stage="test", kendall_tau=last_cutoff["observed_tau"]
                    ),
                    rehearsal.assign(
                        stage="rehearsal", kendall_tau=rehearsal["rehearsal_tau"]
                    ),
                ]
            )[
                ["split", "stage", "repeat", "method", "subset_size", "kendall_tau"]
            ].to_csv(tmp_path / "subset_size" / f"{benchmark_name}.csv", index=False)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "summarize_exam_forecast.py",
                "--results-dir",
                str(tmp_path),
                "--num-repeats",
                "1",
                "--num-worlds",
                "1",
            ],
        )
        caplog.clear()
        summarize_exam_forecast.main()
        outcome = next(
            message.removeprefix("OUTCOME: ")
            for message in caplog.messages
            if message.startswith("OUTCOME: ")
        )
        return outcome, pd.read_csv(tmp_path / "exam_forecast" / "choices.csv")

    return _judge


def test_cheaper_and_better_everywhere_is_strong(
    judge, caplog: pytest.LogCaptureFixture
) -> None:
    outcome, choices = judge(make_tables(good_method_by_family=GOOD_METHOD_BY_FAMILY))
    assert outcome.endswith("strong for these four families")
    learned_method_by_family = {
        "METR": "irt_frontier",
        "Multi-SWE-bench": "irt_frontier",
        "SWE-bench": "irt_max_information",
        "Terminal-Bench": "irt_max_information",
    }
    assert (
        f"fixed method learned for each family: {learned_method_by_family}"
        in caplog.messages
    )
    tool_choices = choices[
        (choices["approach"] == "tool") & (choices["target_tau"] == 0.8)
    ]
    assert (tool_choices["subset_size"] == 20).all()
    assert (tool_choices["num_exam_trials"] == 1).all()


def test_always_running_the_full_exam_where_the_key_is_separate_is_not_strong(
    judge,
) -> None:
    # note (Haoling Pu): rules 1, 2 and 3 pass on the savings of the one-run families alone, which have no separate answer key.
    outcome, choices = judge(
        make_tables(
            good_method_by_family=GOOD_METHOD_BY_FAMILY,
            runs_full_exam_families=("Terminal-Bench", "METR"),
        )
    )
    assert outcome == (
        "rules 1, 2 and 3 pass, but the separate-key families do not agree: not strong"
    )
    tool_choices = choices[
        (choices["approach"] == "tool")
        & (choices["target_tau"] == 0.8)
        & choices["family"].isin(("Terminal-Bench", "METR"))
        & (choices["benchmark"] != "metr_1_1")
    ]
    assert tool_choices["is_alarm"].all()


def test_a_cheaper_choice_that_misses_the_target_does_not_make_it_strong(
    judge,
) -> None:
    # note (Haoling Pu): METR runs the full exam at two cutoffs and picks a cheaper plan that misses by 0.03 at the third, so rule 1 still passes.
    tables = make_tables(
        good_method_by_family=GOOD_METHOD_BY_FAMILY, runs_full_exam_families=("METR",)
    )
    metr = tables["metr_1_0"]
    is_cheap_plan = (
        (metr["cutoff"] == 0.7)
        & (metr["split"] == "date")
        & (metr["method"] == "random")
        & (metr["subset_size"] == 60)
        & (metr["num_exam_trials"] == 1)
    )
    metr.loc[is_cheap_plan, "forecast_tau"] = 0.85
    metr.loc[is_cheap_plan, "observed_tau"] = 0.77
    outcome, choices = judge(tables)
    assert outcome == (
        "rules 1, 2 and 3 pass, but the separate-key families do not agree: not strong"
    )
    metr_choices = choices[
        (choices["approach"] == "tool") & (choices["benchmark"] == "metr_1_0")
    ]
    assert metr_choices["realized_cost"].tolist() == [1.0, 1.0, 0.3]


def test_costing_more_than_a_reliable_baseline_on_the_separate_keys_is_not_strong(
    judge, monkeypatch: pytest.MonkeyPatch
) -> None:
    # note (Haoling Pu): learned_fixed is the cheapest reliable baseline overall (0.56) and costs more than the tool on these two families (0.375 against 0.3).
    # note (Haoling Pu): every task once costs more overall (0.60) but less than the tool on these two families (0.2), so the tool is not strong.
    choose_plans = summarize_exam_forecast.choose_plans

    def _choose_plans_with_changed_costs(
        held_out_plans: pd.DataFrame, other_plans: pd.DataFrame, *, target_tau: float
    ) -> pd.DataFrame:
        choices = choose_plans(held_out_plans, other_plans, target_tau=target_tau)
        has_separate_key = choices["family"].isin(
            summarize_exam_forecast.SEPARATE_KEY_FAMILIES
        )
        for approach, realized_cost in (("tool", 0.3), ("every_task_once", 0.2)):
            choices.loc[
                has_separate_key & (choices["approach"] == approach), "realized_cost"
            ] = realized_cost
        return choices

    monkeypatch.setattr(
        summarize_exam_forecast, "choose_plans", _choose_plans_with_changed_costs
    )
    outcome, _ = judge(make_tables(good_method_by_family=GOOD_METHOD_BY_FAMILY))
    assert outcome == (
        "rules 1, 2 and 3 pass, but the separate-key families do not agree: not strong"
    )


@pytest.mark.parametrize(
    ("threshold_name", "impossible_value", "expected_outcome"),
    [
        ("MIN_GAIN_OVER_RANDOM", 1.0, "only rules 1 and 2 pass"),
        ("MIN_GAIN_OVER_FIXED", 1.0, "only rules 1 and 2 pass"),
        ("MAX_COST_RATIO", 0.0, "only rules 1 and 3 pass"),
    ],
)
def test_each_rule_is_needed_for_strong(
    judge,
    monkeypatch: pytest.MonkeyPatch,
    threshold_name: str,
    impossible_value: float,
    expected_outcome: str,
) -> None:
    monkeypatch.setattr(summarize_exam_forecast, threshold_name, impossible_value)
    outcome, _ = judge(make_tables(good_method_by_family=GOOD_METHOD_BY_FAMILY))
    assert outcome.startswith(expected_outcome)


def test_tool_no_better_than_a_learned_fixed_plan_only_passes_rule_1(judge) -> None:
    outcome, _ = judge(
        make_tables(
            good_method_by_family=dict.fromkeys(GOOD_METHOD_BY_FAMILY, "irt_frontier")
        )
    )
    assert outcome == "only rule 1 passes: reliable, but not enough cheaper"


def test_missing_the_target_in_one_family_fails_rule_1(judge) -> None:
    # note (Haoling Pu): METR is overpredicted by 0.3, and its margin comes from families without any error, so it picks too small a plan.
    outcome, _ = judge(
        make_tables(
            good_method_by_family=GOOD_METHOD_BY_FAMILY,
            overpredicted_families=("METR",),
        )
    )
    assert outcome == "rule 1 fails: the experiment did not succeed"


def test_a_scenario_the_full_exam_cannot_reach_is_not_judged(judge) -> None:
    # note (Haoling Pu): at METR's last cutoff the full exam only reaches 0.65, which would be a miss of 0.15 if it counted.
    tables = make_tables(good_method_by_family=GOOD_METHOD_BY_FAMILY)
    is_last_cutoff = (tables["metr_1_0"]["cutoff"] == 0.7) & (
        tables["metr_1_0"]["split"] == "date"
    )
    tables["metr_1_0"].loc[
        is_last_cutoff,
        ["observed_tau", "forecast_tau", "rehearsal_tau", "formula_tau"],
    ] -= 0.3
    outcome, choices = judge(tables)
    assert outcome.endswith("strong for these four families")
    last_metr_choice = choices[
        (choices["approach"] == "tool")
        & (choices["benchmark"] == "metr_1_0")
        & (choices["cutoff"] == 0.7)
    ].iloc[0]
    assert last_metr_choice["is_alarm"]
    assert last_metr_choice["full_tau"] == pytest.approx(0.65)
    assert not last_metr_choice["is_reachable"]


def test_no_conclusion_when_the_full_exam_cannot_rank_metr(judge) -> None:
    outcome, _ = judge(
        make_tables(
            good_method_by_family=GOOD_METHOD_BY_FAMILY,
            unreachable_families=("METR",),
        )
    )
    assert outcome == "no conclusion: too few families can be judged"


def test_a_family_s_results_do_not_reach_its_own_choices(judge) -> None:
    tables = make_tables(
        good_method_by_family=GOOD_METHOD_BY_FAMILY, overpredicted_families=("METR",)
    )
    decided_columns = [
        "target_tau",
        "approach",
        "benchmark",
        "cutoff",
        "method",
        "subset_size",
        "num_exam_trials",
        "is_alarm",
        "margin",
        "planned_cost",
    ]
    _, choices = judge(tables)
    random_generator = np.random.default_rng(0)
    for (
        benchmark_name,
        family,
    ) in summarize_exam_forecast.FAMILY_BY_BENCHMARK.items():
        if family == "METR":
            tables[benchmark_name] = tables[benchmark_name].assign(
                observed_tau=random_generator.random(len(tables[benchmark_name])),
                realized_cost=random_generator.random(len(tables[benchmark_name])),
            )
        else:
            pass
    _, changed_choices = judge(tables)
    is_metr = choices["family"] == "METR"
    pd.testing.assert_frame_equal(
        choices.loc[is_metr, decided_columns],
        changed_choices.loc[is_metr, decided_columns],
    )
    # note (Haoling Pu): the other families do learn from METR, so this test would notice a result that never reaches anything.
    assert not choices.loc[~is_metr, "margin"].equals(
        changed_choices.loc[~is_metr, "margin"]
    )


def test_incomplete_results_stop_the_script(judge) -> None:
    tables = make_tables(good_method_by_family=GOOD_METHOD_BY_FAMILY)
    tables["metr_1_0"] = tables["metr_1_0"].iloc[1:]
    with pytest.raises(ValueError, match="incomplete or mixed results"):
        judge(tables)
    tables = make_tables(good_method_by_family=GOOD_METHOD_BY_FAMILY)
    tables["metr_1_0"].loc[0, "num_worlds"] = 2
    with pytest.raises(ValueError, match="not every row has 1 simulated worlds"):
        judge(tables)


def test_a_difference_from_run_subset_size_stops_the_script(
    judge, monkeypatch: pytest.MonkeyPatch
) -> None:
    tables = make_tables(good_method_by_family=GOOD_METHOD_BY_FAMILY)
    read_csv = pd.read_csv

    def _read_changed_subset_size(path: Path) -> pd.DataFrame:
        results = read_csv(path)
        if path.parent.name == "subset_size":
            results.loc[0, "kendall_tau"] += 0.01
        else:
            pass
        return results

    monkeypatch.setattr(pd, "read_csv", _read_changed_subset_size)
    with pytest.raises(ValueError, match="taus differ from run_subset_size.py's"):
        judge(tables)


def test_fixed_plan_rounds_to_the_grid_on_either_side() -> None:
    scenario_plans = pd.DataFrame(
        [
            (method, subset_size, num_exam_trials)
            for method, subset_size in (
                ("random", 40),
                ("random", 50),
                ("random", 75),
                ("irt_frontier", 40),
                (EVERY_TASK, 89),
            )
            for num_exam_trials in (1, 2)
        ],
        columns=["method", "subset_size", "num_exam_trials"],
    ).assign(num_tasks=89)

    def _size(share: float, *, rounds_up: bool) -> tuple[int, int]:
        plan = fixed_plan(
            scenario_plans,
            FixedRule(
                method="random", share=share, uses_all_runs=True, rounds_up=rounds_up
            ),
        )
        return plan["subset_size"], plan["num_exam_trials"]

    assert _size(0.5, rounds_up=True) == (50, 2)
    assert _size(0.5, rounds_up=False) == (40, 2)
    assert _size(0.9, rounds_up=True) == (89, 2)
    assert _size(1.0, rounds_up=False) == (89, 2)
    # note (Haoling Pu): nothing on this grid is at or below 10 % of 89 tasks, so it gets the smallest size.
    assert _size(0.1, rounds_up=False) == (40, 2)
    assert _size(50 / 89, rounds_up=True) == (50, 2)
    assert _size(50 / 89, rounds_up=False) == (50, 2)
