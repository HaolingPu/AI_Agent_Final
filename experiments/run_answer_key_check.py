"""Does it matter that a subset's own runs are also in the ranking it is scored against?

Every earlier result scores a subset against the test agents' mean over all tasks and all runs, so the subset's runs are in that
answer key too. Where runs are repeated, this script gives each cell's runs a random order and compares two answer keys for the same
exam (1 or 2 runs per task): the separate key holds only the runs no exam can use, and the shared key holds the same number of runs per
cell, taken from the front of the order, so it includes the exam's run (and its second run in cells with at least 4 runs). The two keys
therefore differ only in which runs they hold, not in how many.

This does not measure how far the published taus are off (see summarize_answer_key_check.py).
Only the four benchmarks with repeated runs can be checked; agents and tasks without enough runs are left out
(subset_eval.exam.keep_repeated_cells). The splits, selection-agent bootstraps, random streams and subset sizes are run_core_loop.py's
and run_subset_size.py's. The weak-to-strong split is still made from all runs, so it shares runs with both keys.
The reading rules are in summarize_answer_key_check.py.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from subset_eval.data import outcome_matrix
from subset_eval.exam import (
    EVERY_TASK,
    complete_cost_shares,
    keep_repeated_cells,
    score_plans,
    shuffle_trials,
    split_exam_and_key,
    trial_array,
)
from subset_eval.irt import fit_irt
from subset_eval.loaders import load_benchmark
from subset_eval.seeding import purpose_generator
from subset_eval.select import (
    select_irt_frontier,
    select_irt_max_information,
    select_random,
)
from subset_eval.split import split_by_date, split_random, split_weak_to_strong
from subset_eval.subset_size import SUBSET_SIZES

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-repeats", type=int, default=20)
    parser.add_argument("--selection-fraction", type=float, default=0.7)
    parser.add_argument(
        "--benchmark",
        choices=(
            "terminal_bench",
            "terminal_bench_4_1_highest_effort",
            "metr_1_0",
            "metr_1_1",
        ),
        required=True,
    )
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/answer_key_check")
    )
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    benchmark = keep_repeated_cells(
        load_benchmark(
            cli_arguments.benchmark,
            raw_data_dir=cli_arguments.raw_data_dir,
            seed=cli_arguments.seed,
        )
    )
    outcomes = outcome_matrix(benchmark)
    trial_outcomes = trial_array(benchmark)
    num_tasks = outcomes.shape[1]
    logger.info(f"{benchmark.name}: {outcomes.shape[0]} agents x {num_tasks} tasks")
    cutoff_date = benchmark.agents["submit_date"].quantile(
        cli_arguments.selection_fraction
    )
    cost_shares = complete_cost_shares(benchmark, outcomes.index.tolist())
    if cost_shares.empty:
        task_cost_share = pd.Series(np.nan, index=outcomes.columns)
    else:
        task_cost_share = cost_shares.median(axis=0)
        task_cost_share = task_cost_share / task_cost_share.sum()

    rows = []
    for repeat in range(cli_arguments.num_repeats):

        def _purpose_generator(purpose: str) -> np.random.Generator:
            return purpose_generator(
                seed=cli_arguments.seed, repeat=repeat, purpose=purpose
            )

        for split_kind in ("random", "date", "weak_to_strong"):
            if split_kind == "random":
                agent_split = split_random(
                    benchmark.agents,
                    selection_fraction=cli_arguments.selection_fraction,
                    random_generator=_purpose_generator("random_split"),
                )
                selection_agent_ids = agent_split.selection_agent_ids
            else:
                if split_kind == "date":
                    agent_split = split_by_date(
                        benchmark.agents, cutoff_date=cutoff_date
                    )
                else:
                    agent_split = split_weak_to_strong(
                        outcomes.mean(axis=1),
                        selection_fraction=cli_arguments.selection_fraction,
                    )
                selection_agent_ids = (
                    _purpose_generator(f"{split_kind}_selection_bootstrap")
                    .choice(
                        agent_split.selection_agent_ids,
                        size=len(agent_split.selection_agent_ids),
                        replace=True,
                    )
                    .tolist()
                )
            irt_parameters = fit_irt(outcomes.loc[selection_agent_ids])
            task_positions_by_subset = {
                (EVERY_TASK, num_tasks): np.arange(num_tasks),
            }
            for subset_size in SUBSET_SIZES:
                if subset_size < num_tasks:
                    subset_task_ids_by_method = {
                        "random": select_random(
                            outcomes.columns,
                            subset_size=subset_size,
                            random_generator=_purpose_generator(
                                f"random_subsets/{subset_size}"
                            ),
                        ),
                        "irt_max_information": select_irt_max_information(
                            irt_parameters,
                            subset_size=subset_size,
                            random_generator=_purpose_generator(
                                f"selection/{split_kind}/irt_max_information/{subset_size}"
                            ),
                        ),
                        "irt_frontier": select_irt_frontier(
                            irt_parameters,
                            subset_size=subset_size,
                            random_generator=_purpose_generator(
                                f"selection/{split_kind}/irt_frontier/{subset_size}"
                            ),
                        ),
                    }
                    for (
                        selection_method,
                        subset_task_ids,
                    ) in subset_task_ids_by_method.items():
                        task_positions_by_subset[(selection_method, subset_size)] = (
                            outcomes.columns.get_indexer(subset_task_ids)
                        )
                else:
                    pass
            exam_draw = split_exam_and_key(
                shuffle_trials(
                    trial_outcomes[
                        outcomes.index.get_indexer(agent_split.test_agent_ids)
                    ],
                    random_generator=_purpose_generator(f"exam_trials/{split_kind}"),
                )
            )
            tau_by_plan_and_key = {
                "separate": score_plans(
                    exam_draw.exam_by_num_trials,
                    exam_draw.answer_key,
                    task_positions_by_subset,
                ),
                "shared": score_plans(
                    exam_draw.exam_by_num_trials,
                    exam_draw.shared_key,
                    task_positions_by_subset,
                ),
            }
            for answer_key, tau_by_plan in tau_by_plan_and_key.items():
                for (
                    selection_method,
                    subset_size,
                    num_exam_trials,
                ), kendall_tau in tau_by_plan.items():
                    task_positions = task_positions_by_subset[
                        (selection_method, subset_size)
                    ]
                    rows.append(
                        {
                            "split": split_kind,
                            "repeat": repeat,
                            "answer_key": answer_key,
                            "method": selection_method,
                            "subset_size": subset_size,
                            "num_exam_trials": num_exam_trials,
                            "num_tasks": num_tasks,
                            "num_test_agents": len(agent_split.test_agent_ids),
                            "num_costed_agents": len(cost_shares),
                            "run_share": subset_size * num_exam_trials / num_tasks,
                            "dollar_share": task_cost_share.iloc[task_positions].sum(
                                min_count=1
                            )
                            * num_exam_trials,
                            "kendall_tau": kendall_tau,
                        }
                    )
    results = pd.DataFrame(rows)
    output_path = cli_arguments.output_dir / f"{cli_arguments.benchmark}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    logger.info(f"wrote {len(results)} rows to {output_path}")


if __name__ == "__main__":
    main()
