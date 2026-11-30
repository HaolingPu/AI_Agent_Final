"""Judge run_exam_forecast.py by rules fixed before any forecast, rehearsal at a new cutoff or separate-key result was seen.

The question: can a prediction made before new agents are run choose an exam plan that ranks them well enough, for less, and with a
better selection method? Many other results on these benchmarks had been seen (subset sizes, methods, costs, aging), and the cutoffs
and data thresholds were set after counting agents, runs and costs, but before any ranking result on them. This is not a test on
fresh data.

Data. Six benchmarks in four families, each at three date cutoffs (about 50, 60 and 70 % of the agents are old): 18 scenarios. They
overlap, so they are not 18 independent tests. Every mean weighs the families equally, then the benchmarks of a family, then the
scenarios of a benchmark. A scenario needs at least MIN_OLD_AGENTS old and MIN_NEW_AGENTS new agents; METR 1.1 does not have them and
is only shown on its own. Every tau and cost of a plan is its mean over the 20 repeats. On SWE-bench Verified, SWE-bench Lite and
Multi-SWE-bench the answer key shares its runs with the subset (one run per task), and the forecast simulates the same sharing;
those three are weaker evidence. The target is tau TARGET_TAU (90 of 100 pairs in the right order when there are no ties); 0.7 and
0.9 are shown but never judged.

The tool. From the plans whose forecast minus a safety margin reaches the target, it takes the one with the lowest planned cost
(ties: higher forecast). When no plan does, it raises an alarm and runs the full exam (every task with every exam run). The margin is
the 80 % point of forecast minus observed tau over the plans of the other three families, at least 0; the family being tested is
never used.

Baselines.
- full_exam.
- every_task_once: every task, 1 run.
- half_random and half_frontier, with 1 run (once) or every exam run (all_runs): the first size on the grid with at least half of the
  tasks. Both run counts are included so that the cheapest reliable baseline is as strong as possible.
- under_half_random and under_half_frontier, also with both run counts: the last size on the grid with at most half of the tasks.
  On 89, 66, 140 and 1632 tasks the first size above half is 50, 40, 75 and 1000, so 20 % below that cost is less than 20 % below
  the cost of exactly half.
- learned_fixed: one method, share of the tasks (FIXED_SHARES, rounded up to the grid) and run count, the same in every scenario: the
  cheapest candidate that passes rule 1 on the other three families (ties: higher mean tau there), or the full exam when none does.
  It has no safety margin, so the cheapest candidate that just passes elsewhere can easily fail on the held-out family.
- learned_fixed_both_roundings: the same, but each share can also be rounded down to the grid (or to the smallest size when the grid
  has nothing at or below it). It is a separate baseline because a cheaper learned plan can also turn out less reliable.
- rehearsal: the rehearsal's taus with their own margin, learned the same way. As in the earlier rehearsal, a size counts as enough
  only when every larger size of the same method and run count also reaches the target.
- rehearsal_any_size: the same without the condition on larger sizes. Only the rehearsal has that condition, and it can only raise
  or keep its planned cost.
- noise_formula: the formula's taus with their own margin. It assumes random tasks, so it can only choose random subsets or every task.
Like the tool, the last three raise an alarm and run the full exam when no plan reaches the target.

Rules 1 and 2 use only the scenarios the full exam can reach (its observed tau is at least the target). This is decided afterwards
and is the same for every approach; the other scenarios appear in the alarm table. A choice is a hit when its observed tau is at
least the target, so running the full exam is always a hit in these scenarios. A family can be judged when it has at least one of them.

1. Reliable: over the judged families, the mean hit rate is at least 80 %, every family's is at least 2/3, and no choice is more than
   0.05 below the target.
2. Cheaper: the tool's mean realized cost is at least 20 % below that of the cheapest baseline that passes rule 1. full_exam always
   passes. Costs are shares of the full exam: dollars where enough old agents have complete costs, the number of runs otherwise, so a
   result on a benchmark counted in runs is about runs, not money. This rule is checked only when the tool passes rule 1.
3. Chooses the method: over all 18 scenarios and planned budgets of 10, 25 and 50 % of the full exam, the plan with the highest
   forecast (ties: lower planned cost) has a mean observed tau at least 0.02 above random and at least 0.01 above the best fixed method
   learned on the other three families. A fixed method runs every task once and takes its largest size within the budget, every
   task included; if none fits, it still gets its smallest size, which can only help the baseline. The best fixed method has the
   highest mean tau on the other families, a tie going to the first of METHODS.

Outcomes, with at least three judged families including Terminal-Bench and METR:
- Rules 1, 2 and 3 pass: "strong", but only for these four families and only when the two families with a separate answer key agree:
  each has a hit rate of at least 2/3 and at least one choice that costs less than the full exam and is a hit, and the tool's mean
  cost over the two is no higher than that of any baseline that passes rule 1. Otherwise the three rules pass, but the result is not
  strong. How often the tool saves anything in each family is printed whatever the outcome.
- Only 1 and 2: it helps decide how much to run, but it is not shown to choose a better method.
- Only 1 and 3: it is reliable and chooses a better method, but it does not cut the cost enough. This outcome was missing when the rules
  were approved and was added before any result was seen.
- Only 1: it is reliable, but it does not cut the cost enough.
- 1 fails: the experiment did not succeed.
With fewer than three judged families, or without Terminal-Bench or METR, there is no conclusion.

What this test is not. It tests whether margins and learned baselines transfer between benchmarks, not a decision someone could have
made at the cutoff date: they come from the other families' results, some of which are newer than the cutoff (SWE-bench Lite's
cutoffs come before Terminal-Bench 4.1's results, for example). On made-up worlds the forecast is clearly more optimistic for
irt_max_information than for random subsets (not clearly for irt_frontier; the numbers are in run_exam_forecast.py), and one margin
cannot correct that, so the tool can lean towards irt_max_information when it compares methods. Of the new agents, the forecast and
the formula use only their number and dates, but which agents and tasks are kept depends on every agent's run counts (never on an
outcome).

Exploratory, never part of the outcome: alarms against what the full exam reaches, for Terminal-Bench and METR 1.0 (whether a benchmark
can still rank agents at that time, not when it will stop), the targets 0.7 and 0.9, METR 1.1, and the prediction errors
on the date, random and weak-to-strong splits. When to refresh a subset is a separate step that this script does not cover.

The script stops when a result file does not have every split, cutoff, repeat and plan exactly once, with 20 repeats and 10
simulated worlds per repeat (these two counts are options only so that the script can be run on made-up data). It also stops when a
one-run benchmark's taus differ from run_subset_size.py's for the same split, repeat, method and size (date, random and
weak-to-strong test stages and the date rehearsal, all at the 0.7 cutoff).

Added after an independent review of this script and before any real result: the under_half baselines,
learned_fixed_both_roundings, rehearsal_any_size, the saving that "strong" needs in each of the two families (without it, a tool that
always ran the full exam there could be called strong), and its cost check against every reliable baseline instead of rule 2's alone.
The first three only add opponents and the last two only add conditions to "strong", so none can make a success easier.
After seeing the results, no threshold changes. A bug fix reruns everything and is reported with its reason.
"""

import argparse
import itertools
import logging
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from subset_eval.exam import (
    EVERY_TASK,
    MAX_EXAM_TRIALS,
    SPLIT_CUTOFFS,
    require_complete_results,
)
from subset_eval.metrics import SCORE_DECIMALS
from subset_eval.plan_choice import (
    MIN_FAMILY_HIT_RATE,
    choose_cheapest_plan,
    family_means,
    judge_reliability,
    overprediction_margin,
)

logger = logging.getLogger(__name__)

FAMILY_BY_BENCHMARK = {
    "swe_bench_verified": "SWE-bench",
    "swe_bench_lite": "SWE-bench",
    "terminal_bench": "Terminal-Bench",
    "terminal_bench_4_1_highest_effort": "Terminal-Bench",
    "metr_1_0": "METR",
    "metr_1_1": "METR",
    "multi_swe_bench": "Multi-SWE-bench",
}
SEPARATE_BENCHMARK_NAME = "metr_1_1"
ONE_RUN_BENCHMARK_NAMES = ("swe_bench_verified", "swe_bench_lite", "multi_swe_bench")
SEPARATE_KEY_FAMILIES = ("Terminal-Bench", "METR")
METHODS = ("random", "irt_max_information", "irt_frontier")
MIN_OLD_AGENTS = 15
MIN_NEW_AGENTS = 9
MIN_JUDGED_FAMILIES = 3
TARGET_TAU = 0.8
SHOWN_TARGET_TAUS = (TARGET_TAU, 0.7, 0.9)
MAX_COST_RATIO = 0.8
BUDGETS = (0.10, 0.25, 0.50)
MIN_GAIN_OVER_RANDOM = 0.02
MIN_GAIN_OVER_FIXED = 0.01
FIXED_SHARES = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)
HALF_SHARE = 0.5
PREDICTION_COLUMN_BY_APPROACH = {
    "tool": "forecast_tau",
    "rehearsal": "rehearsal_tau",
    "rehearsal_any_size": "rehearsal_tau",
    "noise_formula": "formula_tau",
}
SCENARIO_COLUMNS = ["family", "benchmark", "cutoff"]


@dataclass(kw_only=True, frozen=True)
class FixedRule:
    """A plan that needs no prediction: one method, share of the tasks (rounded to the size grid) and run count for every scenario."""

    method: str
    share: float
    uses_all_runs: bool
    rounds_up: bool


FULL_EXAM = FixedRule(method=EVERY_TASK, share=1.0, uses_all_runs=True, rounds_up=True)


def fixed_plan(scenario_plans: pd.DataFrame, fixed_rule: FixedRule) -> pd.Series:
    """The method's first size with at least this share of the tasks, or with rounds_up off its last size with at most this share.

    Every task counts as the largest size. When no size is at or below the share, it is the smallest one.
    """
    if fixed_rule.uses_all_runs:
        num_exam_trials = scenario_plans["num_exam_trials"].max()
    else:
        num_exam_trials = 1
    method_plans = scenario_plans[
        (scenario_plans["num_exam_trials"] == num_exam_trials)
        & scenario_plans["method"].isin((fixed_rule.method, EVERY_TASK))
    ].sort_values("subset_size")
    # note (Haoling Pu): rounded, so floating-point error cannot skip a size that is exactly this share of the tasks.
    num_tasks_wanted = (fixed_rule.share * method_plans["num_tasks"]).round(
        SCORE_DECIMALS
    )
    if fixed_rule.rounds_up:
        return method_plans[method_plans["subset_size"] >= num_tasks_wanted].iloc[0]
    elif (method_plans["subset_size"] <= num_tasks_wanted).any():
        return method_plans[method_plans["subset_size"] <= num_tasks_wanted].iloc[-1]
    else:
        return method_plans.iloc[0]


def reliable_fixed_rules(
    other_plans: pd.DataFrame, *, target_tau: float
) -> list[FixedRule]:
    """Every fixed rule that passes rule 1 on the other families, cheapest first (ties: higher mean tau there, then the order below)."""
    plans_by_reachable_scenario = {
        scenario: scenario_plans
        for scenario, scenario_plans in other_plans.groupby(SCENARIO_COLUMNS)
        if fixed_plan(scenario_plans, FULL_EXAM)["observed_tau"] >= target_tau
    }
    if not plans_by_reachable_scenario:
        return []
    else:
        reliable_rules = []
        for method, share, uses_all_runs, rounds_up in itertools.product(
            METHODS, FIXED_SHARES, (False, True), (True, False)
        ):
            fixed_rule = FixedRule(
                method=method,
                share=share,
                uses_all_runs=uses_all_runs,
                rounds_up=rounds_up,
            )
            rows = []
            for scenario, scenario_plans in plans_by_reachable_scenario.items():
                chosen_plan = fixed_plan(scenario_plans, fixed_rule)
                rows.append(
                    {
                        **dict(zip(SCENARIO_COLUMNS, scenario)),
                        "chosen_tau": chosen_plan["observed_tau"],
                        "realized_cost": chosen_plan["realized_cost"],
                    }
                )
            choices = pd.DataFrame(rows)
            if judge_reliability(choices, target_tau=target_tau).is_reliable:
                cost = round(
                    float(family_means(choices, "realized_cost").mean()),
                    SCORE_DECIMALS,
                )
                mean_tau = round(
                    float(family_means(choices, "chosen_tau").mean()), SCORE_DECIMALS
                )
                reliable_rules.append((cost, -mean_tau, fixed_rule))
            else:
                pass
        # note (Haoling Pu): the sort is stable, so rules that tie on both numbers stay in the order they were tried.
        return [rule for _, _, rule in sorted(reliable_rules, key=lambda row: row[:2])]


def choose_plans(
    held_out_plans: pd.DataFrame, other_plans: pd.DataFrame, *, target_tau: float
) -> pd.DataFrame:
    """Every approach's choice in every held-out scenario; what is learned comes only from the other families."""
    margin_by_approach = {
        approach: overprediction_margin(
            other_plans, prediction_column=prediction_column
        )
        for approach, prediction_column in PREDICTION_COLUMN_BY_APPROACH.items()
    }
    reliable_rules = reliable_fixed_rules(other_plans, target_tau=target_tau)
    fixed_rule_by_approach = {
        "full_exam": FULL_EXAM,
        "every_task_once": replace(FULL_EXAM, uses_all_runs=False),
        "learned_fixed": next(
            (rule for rule in reliable_rules if rule.rounds_up), FULL_EXAM
        ),
        "learned_fixed_both_roundings": next(iter(reliable_rules), FULL_EXAM),
    }
    for size_name, rounds_up in (("half", True), ("under_half", False)):
        for method_name, method in (("random", "random"), ("frontier", "irt_frontier")):
            for run_name, uses_all_runs in (("once", False), ("all_runs", True)):
                fixed_rule_by_approach[f"{size_name}_{method_name}_{run_name}"] = (
                    FixedRule(
                        method=method,
                        share=HALF_SHARE,
                        uses_all_runs=uses_all_runs,
                        rounds_up=rounds_up,
                    )
                )
    rows = []
    for scenario, scenario_plans in held_out_plans.groupby(SCENARIO_COLUMNS):
        full_exam = fixed_plan(scenario_plans, FULL_EXAM)
        chosen_plan_by_approach = {
            approach: fixed_plan(scenario_plans, fixed_rule)
            for approach, fixed_rule in fixed_rule_by_approach.items()
        }
        for approach, prediction_column in PREDICTION_COLUMN_BY_APPROACH.items():
            chosen_plan_by_approach[approach] = choose_cheapest_plan(
                scenario_plans,
                prediction_column=prediction_column,
                margin=margin_by_approach[approach],
                target_tau=target_tau,
                needs_larger_sizes=approach == "rehearsal",
            )
        for approach, chosen_plan in chosen_plan_by_approach.items():
            if chosen_plan is None:
                plan_to_run = full_exam
            else:
                plan_to_run = chosen_plan
            if approach in PREDICTION_COLUMN_BY_APPROACH:
                predicted_tau = plan_to_run[PREDICTION_COLUMN_BY_APPROACH[approach]]
                margin = margin_by_approach[approach]
            else:
                predicted_tau = np.nan
                margin = np.nan
            rows.append(
                {
                    **dict(zip(SCENARIO_COLUMNS, scenario)),
                    "target_tau": target_tau,
                    "approach": approach,
                    "method": plan_to_run["method"],
                    "subset_size": plan_to_run["subset_size"],
                    "num_exam_trials": plan_to_run["num_exam_trials"],
                    "num_tasks": plan_to_run["num_tasks"],
                    "is_alarm": chosen_plan is None,
                    "predicted_tau": predicted_tau,
                    "margin": margin,
                    "chosen_tau": plan_to_run["observed_tau"],
                    "full_tau": full_exam["observed_tau"],
                    "planned_cost": plan_to_run["planned_cost"],
                    "realized_cost": plan_to_run["realized_cost"],
                    "cost_unit": plan_to_run["cost_unit"],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--num-repeats", type=int, default=20)
    parser.add_argument("--num-worlds", type=int, default=10)
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    forecast_dir = cli_arguments.results_dir / "exam_forecast"

    plans_by_benchmark = {}
    error_rows = []
    for benchmark_name, family in FAMILY_BY_BENCHMARK.items():
        results = pd.read_csv(forecast_dir / f"{benchmark_name}.csv")
        if benchmark_name in ONE_RUN_BENCHMARK_NAMES:
            max_exam_trials = 1
        else:
            max_exam_trials = MAX_EXAM_TRIALS
        require_complete_results(
            results,
            expected_draws=pd.MultiIndex.from_tuples(
                [
                    (split_kind, cutoff, repeat)
                    for split_kind, cutoff in SPLIT_CUTOFFS
                    for repeat in range(cli_arguments.num_repeats)
                ],
                names=["split", "cutoff", "repeat"],
            ),
            methods=METHODS,
            max_exam_trials=max_exam_trials,
        )
        if not (results["num_worlds"] == cli_arguments.num_worlds).all():
            raise ValueError(
                f"{benchmark_name}: not every row has {cli_arguments.num_worlds} simulated worlds"
            )
        else:
            pass
        if benchmark_name in ONE_RUN_BENCHMARK_NAMES:
            subset_size_results = pd.read_csv(
                cli_arguments.results_dir / "subset_size" / f"{benchmark_name}.csv"
            )
            last_cutoff = results[
                (results["cutoff"] == 0.7) & (results["method"] != EVERY_TASK)
            ]
            for stage, tau_column in (
                ("test", "observed_tau"),
                ("rehearsal", "rehearsal_tau"),
            ):
                stage_results = subset_size_results[
                    subset_size_results["stage"] == stage
                ]
                if stage == "rehearsal":
                    stage_results = stage_results[stage_results["split"] == "date"]
                    forecast_results = last_cutoff[last_cutoff["split"] == "date"]
                else:
                    forecast_results = last_cutoff
                shared_rows = stage_results.merge(
                    forecast_results,
                    on=["split", "repeat", "method", "subset_size"],
                    validate="one_to_one",
                )
                if (
                    len(shared_rows) != len(stage_results)
                    or len(shared_rows) != len(forecast_results)
                    or not (
                        shared_rows["kendall_tau"].round(SCORE_DECIMALS)
                        == shared_rows[tau_column].round(SCORE_DECIMALS)
                    ).all()
                ):
                    raise ValueError(
                        f"{benchmark_name}: the {stage} taus differ from run_subset_size.py's"
                    )
                else:
                    logger.info(
                        f"{benchmark_name}: {len(shared_rows)} {stage} taus equal run_subset_size.py's"
                    )
        else:
            pass

        mean_columns = [
            "num_old_agents",
            "num_new_agents",
            "num_old_costed_agents",
            "num_new_costed_agents",
            "planned_cost",
            "realized_cost",
            "observed_tau",
            "forecast_tau",
            "rehearsal_tau",
            "formula_tau",
        ]
        plan_columns = [
            "split",
            "cutoff",
            "method",
            "subset_size",
            "num_exam_trials",
            "num_tasks",
        ]
        # note (Haoling Pu): rounded, so a mean that equals a target, a budget or another plan's cost exactly is not read as just below or above it.
        all_plans = (
            results.groupby(plan_columns, sort=False)
            .agg({**dict.fromkeys(mean_columns, "mean"), "cost_unit": "first"})
            .round(SCORE_DECIMALS)
            .reset_index()
        )
        all_plans.insert(0, "benchmark", benchmark_name)
        all_plans.insert(0, "family", family)
        for (split_kind, cutoff), split_plans in all_plans.groupby(["split", "cutoff"]):
            for prediction_column in dict.fromkeys(
                PREDICTION_COLUMN_BY_APPROACH.values()
            ):
                error = (
                    split_plans[prediction_column] - split_plans["observed_tau"]
                ).dropna()
                if error.empty:
                    pass
                else:
                    error_rows.append(
                        {
                            "benchmark": benchmark_name,
                            "split": split_kind,
                            "cutoff": cutoff,
                            "prediction": prediction_column,
                            "num_plans": len(error),
                            "mean_error": error.mean(),
                            "mean_absolute_error": error.abs().mean(),
                        }
                    )
        date_plans = all_plans[all_plans["split"] == "date"].reset_index(drop=True)
        has_enough_agents = (date_plans["num_old_agents"] >= MIN_OLD_AGENTS) & (
            date_plans["num_new_agents"] >= MIN_NEW_AGENTS
        )
        if benchmark_name == SEPARATE_BENCHMARK_NAME:
            pass
        elif not has_enough_agents.all() or date_plans["cutoff"].nunique() != 3:
            raise ValueError(
                f"{benchmark_name}: needs 3 cutoffs, each with {MIN_OLD_AGENTS} old and {MIN_NEW_AGENTS} new agents"
            )
        else:
            pass
        plans_by_benchmark[benchmark_name] = date_plans

    plans = pd.concat(
        [
            benchmark_plans
            for benchmark_name, benchmark_plans in plans_by_benchmark.items()
            if benchmark_name != SEPARATE_BENCHMARK_NAME
        ],
        ignore_index=True,
    )
    families = sorted(plans["family"].unique())
    logger.info("\nScenarios (old / new agents, agents with complete costs, cost unit)")
    logger.info(
        pd.concat(plans_by_benchmark.values())
        .groupby([*SCENARIO_COLUMNS, "cost_unit"])[
            [
                "num_old_agents",
                "num_new_agents",
                "num_old_costed_agents",
                "num_new_costed_agents",
                "num_tasks",
            ]
        ]
        .first()
        .to_string()
    )

    choice_tables = []
    for target_tau in SHOWN_TARGET_TAUS:
        for family in families:
            choice_tables.append(
                choose_plans(
                    plans[plans["family"] == family],
                    plans[plans["family"] != family],
                    target_tau=target_tau,
                )
            )
        choice_tables.append(
            choose_plans(
                plans_by_benchmark[SEPARATE_BENCHMARK_NAME],
                plans[plans["family"] != FAMILY_BY_BENCHMARK[SEPARATE_BENCHMARK_NAME]],
                target_tau=target_tau,
            )
        )
    all_choices = pd.concat(choice_tables, ignore_index=True)
    all_choices["is_reachable"] = all_choices["full_tau"] >= all_choices["target_tau"]
    main_choices = all_choices[all_choices["benchmark"] != SEPARATE_BENCHMARK_NAME]

    approach_rows = []
    reliability_by_approach = {}
    mean_cost_by_approach = {}
    for target_tau in SHOWN_TARGET_TAUS:
        target_choices = main_choices[
            (main_choices["target_tau"] == target_tau) & main_choices["is_reachable"]
        ]
        for approach, approach_choices in target_choices.groupby(
            "approach", sort=False
        ):
            reliability = judge_reliability(approach_choices, target_tau=target_tau)
            mean_cost = round(
                float(family_means(approach_choices, "realized_cost").mean()),
                SCORE_DECIMALS,
            )
            approach_rows.append(
                {
                    "target_tau": target_tau,
                    "approach": approach,
                    "num_scenarios": len(approach_choices),
                    "hit_rate": reliability.hit_rate,
                    **{
                        f"hit_rate {family}": hit_rate
                        for family, hit_rate in reliability.hit_rate_by_family.items()
                    },
                    "worst_shortfall": reliability.worst_shortfall,
                    "passes_rule_1": reliability.is_reliable,
                    "mean_cost": mean_cost,
                }
            )
            if target_tau == TARGET_TAU:
                reliability_by_approach[approach] = reliability
                mean_cost_by_approach[approach] = mean_cost
            else:
                pass

    budget_rows = []
    for (family, benchmark_name, cutoff), scenario_plans in plans.groupby(
        SCENARIO_COLUMNS
    ):
        for budget in BUDGETS:
            tool_plan = (
                scenario_plans[scenario_plans["planned_cost"] <= budget]
                .sort_values(
                    ["forecast_tau", "planned_cost"],
                    ascending=[False, True],
                    kind="stable",
                )
                .iloc[0]
            )
            chosen_plan_by_approach = {"tool": tool_plan}
            for method in METHODS:
                method_plans = scenario_plans[
                    (scenario_plans["num_exam_trials"] == 1)
                    & scenario_plans["method"].isin((method, EVERY_TASK))
                ].sort_values("subset_size")
                affordable_plans = method_plans[method_plans["planned_cost"] <= budget]
                if affordable_plans.empty:
                    chosen_plan_by_approach[method] = method_plans.iloc[0]
                else:
                    chosen_plan_by_approach[method] = affordable_plans.iloc[-1]
            for approach, chosen_plan in chosen_plan_by_approach.items():
                budget_rows.append(
                    {
                        "family": family,
                        "benchmark": benchmark_name,
                        "cutoff": cutoff,
                        "budget": budget,
                        "approach": approach,
                        "method": chosen_plan["method"],
                        "subset_size": chosen_plan["subset_size"],
                        "num_exam_trials": chosen_plan["num_exam_trials"],
                        "planned_cost": chosen_plan["planned_cost"],
                        "observed_tau": chosen_plan["observed_tau"],
                    }
                )
    budget_choices = pd.DataFrame(budget_rows)
    family_tau_by_approach = {
        approach: family_means(approach_choices, "observed_tau")
        for approach, approach_choices in budget_choices.groupby("approach")
    }
    learned_method_by_family = {}
    learned_tau_by_family = {}
    for family in families:
        mean_tau_elsewhere = {
            method: round(
                float(family_tau_by_approach[method].drop(family).mean()),
                SCORE_DECIMALS,
            )
            for method in METHODS
        }
        learned_method_by_family[family] = max(METHODS, key=mean_tau_elsewhere.get)
        learned_tau_by_family[family] = family_tau_by_approach[
            learned_method_by_family[family]
        ][family]
    tool_tau = family_tau_by_approach["tool"].mean()
    gain_over_random = round(
        float(tool_tau - family_tau_by_approach["random"].mean()), SCORE_DECIMALS
    )
    gain_over_fixed = round(
        float(tool_tau - pd.Series(learned_tau_by_family).mean()), SCORE_DECIMALS
    )

    all_choices.to_csv(forecast_dir / "choices.csv", index=False)
    approaches = pd.DataFrame(approach_rows)
    approaches.to_csv(forecast_dir / "approaches.csv", index=False)
    budget_choices.to_csv(forecast_dir / "budget_choices.csv", index=False)
    prediction_errors = pd.DataFrame(error_rows)
    prediction_errors.to_csv(forecast_dir / "prediction_errors.csv", index=False)

    logger.info(
        "\nRules 1 and 2: every approach on the scenarios the full exam reaches"
    )
    logger.info(approaches.round(3).to_string(index=False))
    logger.info(f"\nEvery choice of the tool at tau {TARGET_TAU}:")
    logger.info(
        main_choices[
            (main_choices["approach"] == "tool")
            & (main_choices["target_tau"] == TARGET_TAU)
        ]
        .drop(columns=["target_tau", "approach"])
        .round(3)
        .to_string(index=False)
    )

    logger.info("\nRule 3: mean observed tau over the budgets, per family")
    logger.info(
        pd.DataFrame(
            {
                **family_tau_by_approach,
                "learned fixed": pd.Series(learned_tau_by_family),
            }
        )
        .round(3)
        .to_string()
    )
    logger.info(f"fixed method learned for each family: {learned_method_by_family}")
    logger.info("tool's tau minus each method's, by budget (equal family weights):")
    logger.info(
        pd.DataFrame(
            {
                budget: {
                    method: family_means(
                        budget_plans[budget_plans["approach"] == "tool"],
                        "observed_tau",
                    ).mean()
                    - family_means(
                        budget_plans[budget_plans["approach"] == method],
                        "observed_tau",
                    ).mean()
                    for method in METHODS
                }
                for budget, budget_plans in budget_choices.groupby("budget")
            }
        )
        .round(3)
        .to_string()
    )

    tool_choices = main_choices[
        (main_choices["approach"] == "tool")
        & (main_choices["target_tau"] == TARGET_TAU)
        & main_choices["is_reachable"]
    ]
    # note (Haoling Pu): costs are shares of the full exam, so below 1 is cheaper; a cheaper choice that misses the target saves nothing.
    is_cheaper = tool_choices["realized_cost"] < 1.0
    tool_savings = (
        tool_choices.assign(
            is_cheaper=is_cheaper,
            is_cheaper_hit=is_cheaper & (tool_choices["chosen_tau"] >= TARGET_TAU),
        )
        .groupby("family")
        .agg(
            num_scenarios=("is_alarm", "size"),
            num_alarms=("is_alarm", "sum"),
            num_cheaper=("is_cheaper", "sum"),
            num_cheaper_hits=("is_cheaper_hit", "sum"),
        )
    )
    logger.info(
        "\nHow often the tool saves anything, on the scenarios the full exam reaches:"
    )
    logger.info(tool_savings.to_string())

    judged_families = sorted(
        main_choices.loc[
            (main_choices["target_tau"] == TARGET_TAU) & main_choices["is_reachable"],
            "family",
        ].unique()
    )
    passes_rule_3 = (
        gain_over_random >= MIN_GAIN_OVER_RANDOM
        and gain_over_fixed >= MIN_GAIN_OVER_FIXED
    )
    logger.info(f"\nJudged families: {judged_families}")
    if len(judged_families) < MIN_JUDGED_FAMILIES or not set(
        SEPARATE_KEY_FAMILIES
    ) <= set(judged_families):
        outcome = "no conclusion: too few families can be judged"
    elif not reliability_by_approach["tool"].is_reliable:
        outcome = "rule 1 fails: the experiment did not succeed"
    else:
        reliable_baselines = [
            approach
            for approach, reliability in reliability_by_approach.items()
            if approach != "tool" and reliability.is_reliable
        ]
        cheapest_baseline = min(reliable_baselines, key=mean_cost_by_approach.get)
        cost_ratio = round(
            mean_cost_by_approach["tool"] / mean_cost_by_approach[cheapest_baseline],
            SCORE_DECIMALS,
        )
        passes_rule_2 = cost_ratio <= MAX_COST_RATIO
        separate_key_choices = main_choices[
            (main_choices["target_tau"] == TARGET_TAU)
            & main_choices["is_reachable"]
            & main_choices["family"].isin(SEPARATE_KEY_FAMILIES)
        ]
        separate_key_cost_by_approach = {
            approach: round(
                float(
                    family_means(
                        separate_key_choices[
                            separate_key_choices["approach"] == approach
                        ],
                        "realized_cost",
                    ).mean()
                ),
                SCORE_DECIMALS,
            )
            for approach in ("tool", *reliable_baselines)
        }
        cheapest_separate_key_baseline = min(
            reliable_baselines, key=separate_key_cost_by_approach.get
        )
        separate_key_agrees = (
            reliability_by_approach["tool"]
            .hit_rate_by_family[list(SEPARATE_KEY_FAMILIES)]
            .min()
            >= round(MIN_FAMILY_HIT_RATE, SCORE_DECIMALS)
            and tool_savings.loc[list(SEPARATE_KEY_FAMILIES), "num_cheaper_hits"].min()
            >= 1
            and separate_key_cost_by_approach["tool"]
            <= separate_key_cost_by_approach[cheapest_separate_key_baseline]
        )
        logger.info(
            f"Rule 2: tool {mean_cost_by_approach['tool']:.3f}, cheapest reliable baseline {cheapest_baseline} "
            f"{mean_cost_by_approach[cheapest_baseline]:.3f}, ratio {cost_ratio:.4f} (at most {MAX_COST_RATIO}): {passes_rule_2}"
        )
        logger.info(
            f"Families with a separate answer key: tool cost {separate_key_cost_by_approach['tool']:.3f}, cheapest reliable baseline "
            f"{cheapest_separate_key_baseline} {separate_key_cost_by_approach[cheapest_separate_key_baseline]:.3f}, agree: {separate_key_agrees}"
        )
        if passes_rule_2 and passes_rule_3 and separate_key_agrees:
            outcome = "rules 1, 2 and 3 pass, and the separate-key families agree: strong for these four families"
        elif passes_rule_2 and passes_rule_3:
            outcome = "rules 1, 2 and 3 pass, but the separate-key families do not agree: not strong"
        elif passes_rule_2:
            outcome = "only rules 1 and 2 pass: it helps decide how much to run, not which method"
        elif passes_rule_3:
            outcome = "only rules 1 and 3 pass: reliable and better at choosing the method, but not enough cheaper"
        else:
            outcome = "only rule 1 passes: reliable, but not enough cheaper"
    logger.info(
        f"Rule 3: gain over random {gain_over_random:+.4f} (at least {MIN_GAIN_OVER_RANDOM}), "
        f"over the learned fixed method {gain_over_fixed:+.4f} (at least {MIN_GAIN_OVER_FIXED}): {passes_rule_3}"
    )
    logger.info(f"OUTCOME: {outcome}")

    logger.info(
        "\nExploratory: alarms on the families with a separate answer key (the full exam cannot reach the target)"
    )
    alarm_choices = main_choices[
        main_choices["family"].isin(SEPARATE_KEY_FAMILIES)
        & main_choices["approach"].isin(list(PREDICTION_COLUMN_BY_APPROACH))
    ]
    alarm_table = alarm_choices.assign(
        correct_alarm=alarm_choices["is_alarm"] & ~alarm_choices["is_reachable"],
        false_alarm=alarm_choices["is_alarm"] & alarm_choices["is_reachable"],
        missed=~alarm_choices["is_alarm"] & ~alarm_choices["is_reachable"],
    )
    logger.info(
        alarm_table.groupby(["approach", "target_tau"], sort=False)
        .agg(
            num_scenarios=("is_alarm", "size"),
            num_unreachable=("is_reachable", lambda reachable: (~reachable).sum()),
            correct_alarm=("correct_alarm", "sum"),
            false_alarm=("false_alarm", "sum"),
            missed=("missed", "sum"),
        )
        .to_string()
    )

    logger.info(
        f"\nSeparate: METR 1.1 (too few agents to judge), tau {TARGET_TAU}, margins from the other three families"
    )
    logger.info(
        all_choices[
            (all_choices["benchmark"] == SEPARATE_BENCHMARK_NAME)
            & (all_choices["target_tau"] == TARGET_TAU)
        ]
        .drop(columns=["target_tau", "family", "benchmark"])
        .round(3)
        .to_string(index=False)
    )
    logger.info("\nPrediction minus observed tau, over the plans of a scenario")
    logger.info(
        prediction_errors.pivot_table(
            index=["benchmark", "split", "cutoff"],
            columns="prediction",
            values=["mean_error", "mean_absolute_error"],
        )
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
