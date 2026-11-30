"""Pre-exam prediction: from older agents only, predict how well every exam plan will rank the agents that come after them.

A plan is a selection method (random, irt_max_information, irt_frontier), a subset size from SUBSET_SIZES or every task, and 1 run per
task (or 2 where runs are repeated). For each plan this script writes, per repeat:

- observed_tau: what the plan scores on the real test agents. Where runs are repeated, the exam uses a cell's first 1 or 2 runs in a
  random order and the answer key its other runs (subset_eval.exam), so no run is in both, and agents and tasks short of runs are
  left out. With one run per task the key is the full benchmark, which includes the subset's runs.
- forecast_tau: the prediction. One bootstrap of the selection agents chooses the subset and another, drawn separately, gives the
  simulated world its 2PL tasks, its straight line of ability against submission day with the agents' scatter around it, and
  (with repeated runs) the share of outcome variance that stays the same on a rerun. New agents' abilities are drawn around that line
  on their own days, then their exam and answer key are drawn and scored by the code that scores the real ones, sharing runs
  wherever those do. 20 repeats x 10 worlds = 200 simulated exams. Of the new agents only their number and days are used: every
  simulated agent has as many runs of a task as the old agents' median, rounded down. Which agents and tasks are kept still depends
  on every agent's run counts, but never on an outcome.
  On made-up worlds where the model is right, we found no clear bias with the true parameters. With parameters estimated from old
  agents the forecast is too high: with one run per task and sizes 10 / 20 / 40 (standard errors 0.003-0.009), 60 old
  agents and 80 tasks give +0.035 / +0.027 / +0.019 (random), +0.059 / +0.046 / +0.029 (irt_max_information) and
  +0.046 / +0.032 / +0.021 (irt_frontier); 20 old agents and 300 tasks give +0.050 / +0.042 / +0.039, +0.077 / +0.056 / +0.040 and
  +0.046 / +0.058 / +0.041 (500 worlds). Averaged over the sizes, irt_max_information is clearly more optimistic than random
  (by 0.018 +- 0.003 and 0.014 +- 0.006); for irt_frontier the extra is not clear (0.006 +- 0.004 and 0.005 +- 0.006). So the tool
  can lean towards irt_max_information when it compares methods. One safety margin is used for all methods, so it handles the
  average optimism but not a difference between methods.
- rehearsal_tau (date split only): the selection agents are split by date again by the same rule as run_subset_size.py, and their
  newest part is ranked as if it were the new agents, with the same exam and answer key.
- formula_tau (random subsets and every task only): a noise formula from the selection agents' variance components, without task
  selection or a change of agents.

Costs are shares of the full exam (every task, every exam run). A scenario uses dollars when at least MIN_OLD_COSTED_AGENTS selection
agents have a known cost on every run, and the number of runs otherwise. planned_cost uses the selection agents' median task shares;
realized_cost uses the test agents' when at least MIN_NEW_COSTED_AGENTS of them have complete costs, and the planned shares otherwise.

The date split is the test: cutoffs at the 0.5, 0.6 and 0.7 quantiles of the agents' dates. The random and weak-to-strong splits (0.7)
are only there to find problems: on the weak-to-strong split the dates do not say how strong the test agents are.
The splits, selection bootstraps and subsets use the random streams of run_subset_size.py, so a one-run benchmark's 0.7 rows must
reproduce its taus. The rules are in summarize_exam_forecast.py.
"""

import argparse
import logging
from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd
from scipy.special import expit

from subset_eval.data import outcome_matrix
from subset_eval.exam import (
    EVERY_TASK,
    SPLIT_CUTOFFS,
    complete_cost_shares,
    keep_repeated_cells,
    score_plans,
    shuffle_trials,
    split_exam_and_key,
    trial_array,
)
from subset_eval.forecast import (
    estimate_persistent_share,
    estimate_score_variance,
    fit_ability_trend,
    forecast_plan_taus,
    noise_formula_tau,
)
from subset_eval.irt import IrtParameters, fit_irt
from subset_eval.loaders import BenchmarkName, load_benchmark
from subset_eval.seeding import purpose_generator
from subset_eval.select import (
    select_irt_frontier,
    select_irt_max_information,
    select_random,
)
from subset_eval.split import split_by_date, split_random, split_weak_to_strong
from subset_eval.subset_size import SUBSET_SIZES

logger = logging.getLogger(__name__)

REHEARSAL_FRACTION = 0.7
MIN_OLD_COSTED_AGENTS = 10
MIN_NEW_COSTED_AGENTS = 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-repeats", type=int, default=20)
    parser.add_argument("--num-worlds", type=int, default=10)
    parser.add_argument("--benchmark", choices=get_args(BenchmarkName), required=True)
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/exam_forecast")
    )
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    benchmark = load_benchmark(
        cli_arguments.benchmark,
        raw_data_dir=cli_arguments.raw_data_dir,
        seed=cli_arguments.seed,
    )
    if benchmark.runs.duplicated(["agent_id", "task_id"]).any():
        benchmark = keep_repeated_cells(benchmark)
    else:
        pass
    outcomes = outcome_matrix(benchmark)
    trial_outcomes = trial_array(benchmark)
    num_tasks = outcomes.shape[1]
    has_repeated_runs = trial_outcomes.shape[2] > 1
    submit_date = benchmark.agents.set_index("agent_id")["submit_date"]
    submit_day = (submit_date - submit_date.min()).dt.days.astype(float)
    logger.info(
        f"{benchmark.name}: {outcomes.shape[0]} agents x {num_tasks} tasks, repeated runs: {has_repeated_runs}"
    )

    rows = []
    for split_kind, selection_fraction in SPLIT_CUTOFFS:
        cutoff_date = benchmark.agents["submit_date"].quantile(selection_fraction)
        for repeat in range(cli_arguments.num_repeats):

            def _purpose_generator(purpose: str) -> np.random.Generator:
                return purpose_generator(
                    seed=cli_arguments.seed, repeat=repeat, purpose=purpose
                )

            def _bootstrap_agents(agent_ids: list[str], purpose: str) -> list[str]:
                return (
                    _purpose_generator(purpose)
                    .choice(agent_ids, size=len(agent_ids), replace=True)
                    .tolist()
                )

            def _subset_positions(
                irt_parameters: IrtParameters, *, purpose_prefix: str
            ) -> dict[tuple[str, int], np.ndarray]:
                task_positions = {}
                for subset_size in SUBSET_SIZES:
                    if subset_size < num_tasks:
                        subset_task_ids_by_method = {
                            "random": select_random(
                                outcomes.columns,
                                subset_size=subset_size,
                                random_generator=_purpose_generator(
                                    f"{purpose_prefix}random_subsets/{subset_size}"
                                ),
                            ),
                            "irt_max_information": select_irt_max_information(
                                irt_parameters,
                                subset_size=subset_size,
                                random_generator=_purpose_generator(
                                    f"{purpose_prefix}selection/{split_kind}/irt_max_information/{subset_size}"
                                ),
                            ),
                            "irt_frontier": select_irt_frontier(
                                irt_parameters,
                                subset_size=subset_size,
                                random_generator=_purpose_generator(
                                    f"{purpose_prefix}selection/{split_kind}/irt_frontier/{subset_size}"
                                ),
                            ),
                        }
                        for (
                            method,
                            subset_task_ids,
                        ) in subset_task_ids_by_method.items():
                            task_positions[(method, subset_size)] = (
                                outcomes.columns.get_indexer(subset_task_ids)
                            )
                    else:
                        pass
                task_positions[(EVERY_TASK, num_tasks)] = np.arange(num_tasks)
                return task_positions

            if split_kind == "random":
                agent_split = split_random(
                    benchmark.agents,
                    selection_fraction=selection_fraction,
                    random_generator=_purpose_generator("random_split"),
                )
                # note (Haoling Pu): as in the core loop, each repeat's random split already varies the selection agents.
                selection_agent_ids = agent_split.selection_agent_ids
            elif split_kind == "date":
                agent_split = split_by_date(benchmark.agents, cutoff_date=cutoff_date)
                selection_agent_ids = _bootstrap_agents(
                    agent_split.selection_agent_ids, "date_selection_bootstrap"
                )
            else:
                agent_split = split_weak_to_strong(
                    outcomes.mean(axis=1), selection_fraction=selection_fraction
                )
                selection_agent_ids = _bootstrap_agents(
                    agent_split.selection_agent_ids,
                    "weak_to_strong_selection_bootstrap",
                )
            old_positions = outcomes.index.get_indexer(agent_split.selection_agent_ids)
            new_positions = outcomes.index.get_indexer(agent_split.test_agent_ids)
            task_positions_by_subset = _subset_positions(
                fit_irt(outcomes.loc[selection_agent_ids]), purpose_prefix=""
            )

            exam_draw = split_exam_and_key(
                shuffle_trials(
                    trial_outcomes[new_positions],
                    random_generator=_purpose_generator(f"exam_trials/{split_kind}"),
                )
            )
            observed_tau_by_plan = score_plans(
                exam_draw.exam_by_num_trials,
                exam_draw.answer_key,
                task_positions_by_subset,
            )

            world_agent_ids = _bootstrap_agents(
                agent_split.selection_agent_ids, f"forecast_world/{split_kind}"
            )
            world_parameters = fit_irt(outcomes.loc[world_agent_ids])
            if has_repeated_runs:
                persistent_share = estimate_persistent_share(
                    trial_outcomes[outcomes.index.get_indexer(world_agent_ids)],
                    expit(
                        world_parameters.discrimination.to_numpy()[None, :]
                        * (
                            world_parameters.ability.to_numpy()[:, None]
                            - world_parameters.difficulty.to_numpy()[None, :]
                        )
                    ),
                )
            else:
                persistent_share = 0.0
            ability_trend = fit_ability_trend(
                world_parameters.ability.to_numpy(),
                submit_day.loc[world_agent_ids].to_numpy(),
            )
            num_exam_trials_available = max(exam_draw.exam_by_num_trials)
            if has_repeated_runs:
                # note (Haoling Pu): the old agents' run counts, because the new agents' are only known after they have run.
                num_trials_by_task = np.floor(
                    np.median(
                        (~np.isnan(trial_outcomes[old_positions])).sum(axis=2), axis=0
                    )
                ).astype(int)
                mean_inverse_key_trials = float(
                    (1.0 / (num_trials_by_task - num_exam_trials_available)).mean()
                )
            else:
                num_trials_by_task = np.ones(num_tasks, dtype=int)
                mean_inverse_key_trials = 1.0
            forecast_tau_by_plan = forecast_plan_taus(
                world_parameters,
                ability_trend=ability_trend,
                new_agent_days=submit_day.loc[agent_split.test_agent_ids].to_numpy(),
                persistent_share=persistent_share,
                num_trials_by_task=num_trials_by_task,
                task_positions_by_subset=task_positions_by_subset,
                num_worlds=cli_arguments.num_worlds,
                random_generator=_purpose_generator(f"forecast_draws/{split_kind}"),
            )

            if split_kind == "date":
                old_agents = benchmark.agents[
                    benchmark.agents["agent_id"].isin(agent_split.selection_agent_ids)
                ]
                rehearsal_split = split_by_date(
                    old_agents,
                    cutoff_date=old_agents["submit_date"].quantile(REHEARSAL_FRACTION),
                )
                rehearsal_draw = split_exam_and_key(
                    shuffle_trials(
                        trial_outcomes[
                            outcomes.index.get_indexer(rehearsal_split.test_agent_ids)
                        ],
                        random_generator=_purpose_generator("rehearsal/exam_trials"),
                    )
                )
                rehearsal_tau_by_plan = score_plans(
                    rehearsal_draw.exam_by_num_trials,
                    rehearsal_draw.answer_key,
                    _subset_positions(
                        fit_irt(
                            outcomes.loc[
                                _bootstrap_agents(
                                    rehearsal_split.selection_agent_ids,
                                    "rehearsal/date_selection_bootstrap",
                                )
                            ]
                        ),
                        purpose_prefix="rehearsal/",
                    ),
                )
            else:
                rehearsal_tau_by_plan = {plan: np.nan for plan in observed_tau_by_plan}

            score_variance = estimate_score_variance(trial_outcomes[old_positions])
            old_cost_shares = complete_cost_shares(
                benchmark, agent_split.selection_agent_ids
            )
            new_cost_shares = complete_cost_shares(
                benchmark, agent_split.test_agent_ids
            )
            if len(old_cost_shares) >= MIN_OLD_COSTED_AGENTS:
                cost_unit = "dollars"
                planned_task_share = old_cost_shares.median(axis=0)
                planned_task_share = planned_task_share / planned_task_share.sum()
                if len(new_cost_shares) >= MIN_NEW_COSTED_AGENTS:
                    realized_task_share = new_cost_shares.median(axis=0)
                    realized_task_share = (
                        realized_task_share / realized_task_share.sum()
                    )
                else:
                    realized_task_share = planned_task_share
            else:
                cost_unit = "runs"
                planned_task_share = pd.Series(1.0 / num_tasks, index=outcomes.columns)
                realized_task_share = planned_task_share

            for plan, observed_tau in observed_tau_by_plan.items():
                method, subset_size, num_exam_trials = plan
                task_positions = task_positions_by_subset[(method, subset_size)]
                run_share = num_exam_trials / num_exam_trials_available
                if method in ("random", EVERY_TASK):
                    formula_tau = noise_formula_tau(
                        score_variance,
                        subset_size=subset_size,
                        num_exam_trials=num_exam_trials,
                        num_tasks=num_tasks,
                        mean_inverse_key_trials=mean_inverse_key_trials,
                    )
                else:
                    formula_tau = np.nan
                rows.append(
                    {
                        "split": split_kind,
                        "cutoff": selection_fraction,
                        "repeat": repeat,
                        "num_worlds": cli_arguments.num_worlds,
                        "method": method,
                        "subset_size": subset_size,
                        "num_exam_trials": num_exam_trials,
                        "num_exam_trials_available": num_exam_trials_available,
                        "num_tasks": num_tasks,
                        "num_old_agents": len(old_positions),
                        "num_new_agents": len(new_positions),
                        "num_old_costed_agents": len(old_cost_shares),
                        "num_new_costed_agents": len(new_cost_shares),
                        "cost_unit": cost_unit,
                        "planned_cost": planned_task_share.iloc[task_positions].sum()
                        * run_share,
                        "realized_cost": realized_task_share.iloc[task_positions].sum()
                        * run_share,
                        "persistent_share": persistent_share,
                        "ability_slope_per_year": ability_trend.slope_per_day * 365.25,
                        "ability_residual_sd": ability_trend.residual_sd,
                        "observed_tau": observed_tau,
                        "forecast_tau": forecast_tau_by_plan[plan],
                        "rehearsal_tau": rehearsal_tau_by_plan[plan],
                        "formula_tau": formula_tau,
                    }
                )
        logger.info(
            f"{split_kind} split, cutoff {selection_fraction}: done, "
            f"{len(old_positions)} old and {len(new_positions)} new agents, cost in {cost_unit}"
        )
    results = pd.DataFrame(rows)
    output_path = cli_arguments.output_dir / f"{cli_arguments.benchmark}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    logger.info(f"wrote {len(results)} rows to {output_path}")


if __name__ == "__main__":
    main()
