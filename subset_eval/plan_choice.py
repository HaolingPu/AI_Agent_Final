"""Turn predicted taus into a choice of exam plan, and judge the choices; the rules are in experiments/summarize_exam_forecast.py.

A scenario is one benchmark at one date cutoff. Every mean weighs the families equally, then the benchmarks of a family, then the
scenarios of a benchmark, because scenarios of one benchmark share agents and benchmarks of one family share tasks or agents.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from subset_eval.exam import EVERY_TASK
from subset_eval.metrics import SCORE_DECIMALS

MARGIN_QUANTILE = 0.8
MIN_HIT_RATE = 0.8
MIN_FAMILY_HIT_RATE = 2.0 / 3.0
MAX_SHORTFALL = 0.05


@dataclass(kw_only=True)
class Reliability:
    hit_rate: float
    hit_rate_by_family: pd.Series
    worst_shortfall: float
    is_reliable: bool


def family_means(rows: pd.DataFrame, column: str) -> pd.Series:
    """Mean of a column per family: over the scenarios of each benchmark, then over the family's benchmarks."""
    return rows.groupby(["family", "benchmark"])[column].mean().groupby("family").mean()


def overprediction_margin(plans: pd.DataFrame, *, prediction_column: str) -> float:
    """How far to lower a predicted tau: the MARGIN_QUANTILE point of predicted minus observed tau, at least 0.

    It is the smallest value that at least that share of the weight is at or below. Families weigh the same, then the benchmarks of a
    family, the scenarios of a benchmark and the plans of a scenario. Plans without this prediction are left out.
    """
    predicted_plans = plans.dropna(subset=[prediction_column])
    scenario_columns = ["family", "benchmark", "cutoff"]
    num_plans = predicted_plans.groupby(scenario_columns)[prediction_column].transform(
        "size"
    )
    num_scenarios = predicted_plans.groupby(["family", "benchmark"])[
        "cutoff"
    ].transform("nunique")
    num_benchmarks = predicted_plans.groupby("family")["benchmark"].transform("nunique")
    weight = 1.0 / (num_plans * num_scenarios * num_benchmarks)
    overprediction = (
        predicted_plans[prediction_column] - predicted_plans["observed_tau"]
    ).round(SCORE_DECIMALS)
    order = np.argsort(overprediction.to_numpy(), kind="stable")
    cumulative_share = (weight.to_numpy()[order].cumsum() / weight.sum()).round(
        SCORE_DECIMALS
    )
    margin = overprediction.to_numpy()[order][
        np.argmax(cumulative_share >= MARGIN_QUANTILE)
    ]
    return max(float(margin), 0.0)


def choose_cheapest_plan(
    scenario_plans: pd.DataFrame,
    *,
    prediction_column: str,
    margin: float,
    target_tau: float,
    needs_larger_sizes: bool,
) -> pd.Series | None:
    """The cheapest plan whose predicted tau minus the margin reaches the target, or None when no plan does.

    Equal planned costs go to the higher prediction, then to the first row. With needs_larger_sizes, every larger size of the same
    method and number of runs, including every task, must reach the target too: the rehearsal's definition of enough in
    subset_eval/subset_size.py.
    """
    predicted_plans = scenario_plans.dropna(subset=[prediction_column])
    reaches_target = (predicted_plans[prediction_column] - margin).round(
        SCORE_DECIMALS
    ) >= target_tau
    if needs_larger_sizes:
        is_accepted = pd.Series(False, index=predicted_plans.index)
        for (method, num_exam_trials), series_plans in predicted_plans[
            predicted_plans["method"] != EVERY_TASK
        ].groupby(["method", "num_exam_trials"]):
            every_task_plan = predicted_plans[
                (predicted_plans["method"] == EVERY_TASK)
                & (predicted_plans["num_exam_trials"] == num_exam_trials)
            ]
            largest_first = pd.concat([series_plans, every_task_plan]).sort_values(
                "subset_size", ascending=False
            )
            is_accepted.loc[largest_first.index] |= reaches_target.loc[
                largest_first.index
            ].cummin()
    else:
        is_accepted = reaches_target
    accepted_plans = predicted_plans[is_accepted]
    if accepted_plans.empty:
        return None
    else:
        return accepted_plans.sort_values(
            ["planned_cost", prediction_column],
            ascending=[True, False],
            kind="stable",
        ).iloc[0]


def judge_reliability(choices: pd.DataFrame, *, target_tau: float) -> Reliability:
    """Rule 1 for one approach's choices (one row per scenario with chosen_tau), on the scenarios the caller kept as reachable."""
    shortfall = (target_tau - choices["chosen_tau"]).round(SCORE_DECIMALS)
    hit_rate_by_family = family_means(
        choices.assign(is_hit=(shortfall <= 0.0).astype(float)), "is_hit"
    ).round(SCORE_DECIMALS)
    hit_rate = round(float(hit_rate_by_family.mean()), SCORE_DECIMALS)
    worst_shortfall = max(float(shortfall.max()), 0.0)
    return Reliability(
        hit_rate=hit_rate,
        hit_rate_by_family=hit_rate_by_family,
        worst_shortfall=worst_shortfall,
        is_reliable=bool(
            hit_rate >= MIN_HIT_RATE
            and hit_rate_by_family.min() >= round(MIN_FAMILY_HIT_RATE, SCORE_DECIMALS)
            and worst_shortfall <= MAX_SHORTFALL
        ),
    )
