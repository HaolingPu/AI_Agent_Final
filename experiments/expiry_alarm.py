"""Expiry alarm for one frozen subset: which of its tasks the agents since the cutoff no longer tell apart, and a repaired subset.

The subset is chosen by --method from the agents before --cutoff-date (one fit on them, no bootstrap). The new agents are those
submitted from the cutoff up to, not including, --as-of-date; only their results on the subset's tasks are read. Prints every dead
task with the selection agents' and the new agents' solve rate on it, and writes the repaired subset (each dead task swapped for a
random task outside the subset) to --output-path, one task id per line. experiments/run_alarm_backtest.py measures what the repair buys.
"""

import argparse
import logging
from pathlib import Path
from typing import get_args

import pandas as pd

from subset_eval.alarm import EQUAL_WEIGHT_METHODS, repair_subset, task_status
from subset_eval.data import outcome_matrix
from subset_eval.loaders import BenchmarkName, load_benchmark
from subset_eval.methods import fit_selection_group, select_task_weights
from subset_eval.seeding import purpose_generator

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=get_args(BenchmarkName), required=True)
    parser.add_argument("--method", choices=EQUAL_WEIGHT_METHODS, required=True)
    parser.add_argument("--subset-size", type=int, required=True)
    parser.add_argument("--cutoff-date", type=pd.Timestamp, required=True)
    parser.add_argument("--as-of-date", type=pd.Timestamp, required=True)
    parser.add_argument("--min-new-agents", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-path", type=Path, required=True)
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    benchmark = load_benchmark(
        cli_arguments.benchmark,
        raw_data_dir=cli_arguments.raw_data_dir,
        seed=cli_arguments.seed,
    )
    outcomes = outcome_matrix(benchmark)
    submit_date = benchmark.agents.set_index("agent_id")["submit_date"]
    selection_outcomes = outcomes.loc[
        submit_date.index[submit_date < cli_arguments.cutoff_date]
    ]
    new_agent_ids = submit_date.index[
        (submit_date >= cli_arguments.cutoff_date)
        & (submit_date < cli_arguments.as_of_date)
    ]
    # note (Haoling Pu): with one trial per task, a mean over one or two new agents is 0 or 1 on most tasks, so nearly every task would look dead.
    if len(selection_outcomes) == 0:
        raise ValueError(
            f"no agent submitted before {cli_arguments.cutoff_date:%Y-%m-%d} to choose the subset from"
        )
    elif len(new_agent_ids) < cli_arguments.min_new_agents:
        raise ValueError(
            f"{len(new_agent_ids)} agents submitted from {cli_arguments.cutoff_date:%Y-%m-%d} to "
            f"{cli_arguments.as_of_date:%Y-%m-%d}, fewer than --min-new-agents {cli_arguments.min_new_agents}"
        )
    else:
        pass
    selection_group_fit = fit_selection_group(
        selection_outcomes,
        random_generator=purpose_generator(
            seed=cli_arguments.seed, repeat=0, purpose="expiry_alarm_fit"
        ),
    )
    subset_task_ids = select_task_weights(
        cli_arguments.method,
        selection_group_fit,
        subset_size=cli_arguments.subset_size,
        random_generator=purpose_generator(
            seed=cli_arguments.seed,
            repeat=0,
            purpose=f"expiry_alarm_selection/{cli_arguments.method}/{cli_arguments.subset_size}",
        ),
    ).index.tolist()
    subset_task_status = task_status(outcomes.loc[new_agent_ids, subset_task_ids])
    dead_task_ids = subset_task_status.index[
        subset_task_status["status"] != "informative"
    ].tolist()
    repaired_task_ids = repair_subset(
        subset_task_ids,
        dead_task_ids,
        outcomes.columns,
        random_generator=purpose_generator(
            seed=cli_arguments.seed, repeat=0, purpose="expiry_alarm_repair"
        ),
    )

    dead_tasks = (
        subset_task_status.loc[dead_task_ids]
        .assign(
            selection_agent_solve_share=selection_outcomes[dead_task_ids].mean(axis=0)
        )
        .sort_values(
            ["status", "new_agent_solve_share", "selection_agent_solve_share"],
            ascending=[True, False, False],
        )
    )
    pd.set_option("display.width", 250)
    logger.info(
        f"{cli_arguments.benchmark}, {cli_arguments.method} k = {cli_arguments.subset_size}, chosen from "
        f"{len(selection_outcomes)} agents before {cli_arguments.cutoff_date:%Y-%m-%d}; {len(new_agent_ids)} new agents up to "
        f"{cli_arguments.as_of_date:%Y-%m-%d}: {(subset_task_status['status'] == 'used_up').sum()} tasks used up, "
        f"{(subset_task_status['status'] == 'out_of_reach').sum()} out of reach, {len(dead_task_ids) / cli_arguments.subset_size:.0%} of the subset dead"
    )
    if len(dead_tasks) > 0:
        logger.info(
            dead_tasks[
                ["status", "selection_agent_solve_share", "new_agent_solve_share"]
            ]
            .round(3)
            .to_string()
        )
    else:
        logger.info("no dead task: the subset still tells these agents apart")
    cli_arguments.output_path.parent.mkdir(parents=True, exist_ok=True)
    cli_arguments.output_path.write_text("\n".join(repaired_task_ids) + "\n")
    logger.info(
        f"wrote the repaired subset ({len(dead_task_ids)} tasks swapped) to {cli_arguments.output_path}"
    )


if __name__ == "__main__":
    main()
