"""Backtest of the expiry alarm (subset_eval/alarm.py) on every run_decay.py run: flag a frozen subset's dead tasks, swap them, compare.

For each run, repeat, equal-weight method, subset size and later window, the frozen subset is rebuilt exactly as run_decay.py
built it (same purposes, checked against the run's frozen tau). The agents submitted after the cutoff and before the day the
window's subset is refreshed are the "new agents": the alarm reads only their results on the frozen subset's tasks and flags each
task as used up, out of reach or informative. These subsets are then scored on the window's agents, next to the run's own numbers:
- repaired: every dead task swapped for a random task outside the subset (subset_eval/alarm.py's repair_subset);
- sham: as many tasks as the alarm flags, but picked at random from the subset, swapped for the very same replacement tasks.
  Any swap makes a chosen subset more like a random one, so repaired minus sham is what the alarm's choice of tasks adds;
- dropped: the dead tasks removed and not replaced, which separates removing dead tasks from adding new ones;
- refreshed (from the run): the subset chosen again from every agent before the window, which needs those agents' full results;
- random (from the run): the run's random subset of the same size (every selection date gives the same one).
A window is left out when fewer than --min-new-agents agents came between the cutoff and its refresh day, since a mean over a few
agents decides nothing. The anchor methods weigh their tasks unequally, so a swapped task has no weight; they are left out.
By default the alarm reads every agent since the cutoff, a pool that grows window by window and takes in older, weaker agents, which
dilutes the dead share as the subset ages. --new-agent-pool-size N reads only the N most recent of them before the refresh day, so
every window's alarm reads a pool of the same size (not of the same time span: 10 agents can cover two weeks or four months); a
window still needs --min-new-agents agents, and windows with fewer than N are left out. Same-day agents at the boundary are kept in the
loader's order. num_new_agents is the number the alarm read (N with the option). experiments/summarize_refresh_trigger.py asks
whether that dead share says when to refresh.
"""

import argparse
import itertools
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from subset_eval.alarm import EQUAL_WEIGHT_METHODS, repair_subset, task_status
from subset_eval.data import outcome_matrix
from subset_eval.decay import DECAY_RUNS, window_start_month
from subset_eval.loaders import load_benchmark
from subset_eval.methods import fit_selection_group, select_task_weights
from subset_eval.metrics import SCORE_DECIMALS, score_subset
from subset_eval.seeding import purpose_generator

logger = logging.getLogger(__name__)

FROZEN_TAU_TOLERANCE = 1e-9
FIXES = ("repaired", "sham", "dropped", "refreshed", "random")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-new-agents", type=int, default=5)
    parser.add_argument(
        "--new-agent-pool-size",
        type=int,
        default=0,
        help="0: the alarm reads every agent since the cutoff; N > 0: only the N most recent before the window's refresh day",
    )
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/alarm_backtest")
    )
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    backtest_rows = []
    for results_dir, benchmark_name, cutoff, window_months, family in DECAY_RUNS:
        decay_results = pd.read_csv(Path(results_dir) / f"{benchmark_name}_decay.csv")
        # note (Haoling Pu): the run's frozen, refreshed and random tau, looked up by (repeat, method, subset size, window).
        decay_tau = decay_results.set_index(
            ["repeat", "method", "subset_size", "window_start_month"]
        )[["frozen_kendall_tau", "refreshed_kendall_tau"]]
        benchmark = load_benchmark(
            benchmark_name,
            raw_data_dir=cli_arguments.raw_data_dir,
            seed=cli_arguments.seed,
        )
        outcomes = outcome_matrix(benchmark)
        submit_date = benchmark.agents.set_index("agent_id")["submit_date"]
        cutoff_date = pd.Timestamp(cutoff)
        start_month_by_agent = window_start_month(
            submit_date, cutoff_date=cutoff_date, window_months=window_months
        )
        selection_agent_ids = submit_date.index[submit_date < cutoff_date].tolist()
        # note (Haoling Pu): per later window, the agents the alarm reads (from the cutoff to the refresh day, or the N latest of them) and the window's agents it is scored on.
        alarm_agent_ids_by_window = {}
        window_outcomes_by_window = {}
        for start_month in sorted(
            int(start_month)
            for start_month in decay_results["window_start_month"].unique()
            if start_month > 0
        ):
            refresh_date = (cutoff_date.to_period("M") + start_month).start_time
            # note (Haoling Pu): oldest first, so the last N are the N most recent; a stable sort keeps same-day agents in the loader's order.
            new_agent_ids = (
                submit_date[(submit_date >= cutoff_date) & (submit_date < refresh_date)]
                .sort_values(kind="stable")
                .index
            )
            num_agents_needed = max(
                cli_arguments.min_new_agents, cli_arguments.new_agent_pool_size
            )
            if cli_arguments.new_agent_pool_size > 0:
                alarm_agent_ids = new_agent_ids[-cli_arguments.new_agent_pool_size :]
            else:
                alarm_agent_ids = new_agent_ids
            if len(new_agent_ids) < num_agents_needed:
                logger.info(
                    f"{results_dir}: skip window at month {start_month}, {len(new_agent_ids)} new agents < {num_agents_needed}"
                )
            else:
                alarm_agent_ids_by_window[start_month] = alarm_agent_ids
                window_outcomes_by_window[start_month] = outcomes.loc[
                    start_month_by_agent.index[start_month_by_agent == start_month]
                ]
        for repeat in sorted(decay_results["repeat"].unique()):
            # note (Haoling Pu): the same purposes as run_decay.py, so the frozen subsets are the run's own.
            bootstrap_selection_agent_ids = (
                purpose_generator(
                    seed=cli_arguments.seed,
                    repeat=repeat,
                    purpose=f"decay_selection_bootstrap/{cutoff_date:%Y-%m-%d}",
                )
                .choice(
                    selection_agent_ids, size=len(selection_agent_ids), replace=True
                )
                .tolist()
            )
            selection_group_fit = fit_selection_group(
                outcomes.loc[bootstrap_selection_agent_ids],
                random_generator=purpose_generator(
                    seed=cli_arguments.seed,
                    repeat=repeat,
                    purpose=f"decay_fit/{cutoff_date:%Y-%m-%d}",
                ),
            )
            for selection_method, subset_size in itertools.product(
                EQUAL_WEIGHT_METHODS, sorted(decay_results["subset_size"].unique())
            ):
                task_weights = select_task_weights(
                    selection_method,
                    selection_group_fit,
                    subset_size=subset_size,
                    random_generator=purpose_generator(
                        seed=cli_arguments.seed,
                        repeat=repeat,
                        purpose=f"decay_selection/{selection_method}/{subset_size}",
                    ),
                )
                subset_task_ids = task_weights.index.tolist()
                for start_month, window_outcomes in window_outcomes_by_window.items():
                    alarm_agent_ids = alarm_agent_ids_by_window[start_month]
                    run_tau = decay_tau.loc[
                        (repeat, selection_method, subset_size, start_month)
                    ]
                    frozen_tau = score_subset(
                        window_outcomes,
                        (window_outcomes[subset_task_ids] @ task_weights).round(
                            SCORE_DECIMALS
                        ),
                        top_k=1,
                    ).kendall_tau
                    if (
                        abs(frozen_tau - run_tau["frozen_kendall_tau"])
                        > FROZEN_TAU_TOLERANCE
                    ):
                        raise ValueError(
                            f"{results_dir} repeat {repeat} {selection_method} {subset_size} month {start_month}: "
                            f"frozen tau {frozen_tau} here, {run_tau['frozen_kendall_tau']} in the run"
                        )
                    else:
                        pass
                    subset_task_status = task_status(
                        outcomes.loc[alarm_agent_ids, subset_task_ids]
                    )
                    dead_task_ids = subset_task_status.index[
                        subset_task_status["status"] != "informative"
                    ].tolist()
                    sham_removed_task_ids = (
                        purpose_generator(
                            seed=cli_arguments.seed,
                            repeat=repeat,
                            purpose=f"alarm_sham/{results_dir}/{selection_method}/{subset_size}/{start_month}",
                        )
                        .choice(subset_task_ids, size=len(dead_task_ids), replace=False)
                        .tolist()
                    )
                    # note (Haoling Pu): the replacements depend only on the outside tasks and their number, so one purpose gives the repair and the sham the same ones and their difference is only which tasks leave.
                    replacement_purpose = f"alarm_repair/{results_dir}/{selection_method}/{subset_size}/{start_month}"
                    dead_task_id_set = set(dead_task_ids)
                    task_ids_by_fix = {
                        "repaired": repair_subset(
                            subset_task_ids,
                            dead_task_ids,
                            outcomes.columns,
                            random_generator=purpose_generator(
                                seed=cli_arguments.seed,
                                repeat=repeat,
                                purpose=replacement_purpose,
                            ),
                        ),
                        "sham": repair_subset(
                            subset_task_ids,
                            sham_removed_task_ids,
                            outcomes.columns,
                            random_generator=purpose_generator(
                                seed=cli_arguments.seed,
                                repeat=repeat,
                                purpose=replacement_purpose,
                            ),
                        ),
                        "dropped": [
                            task_id
                            for task_id in subset_task_ids
                            if task_id not in dead_task_id_set
                        ],
                    }
                    backtest_row = {
                        "run": results_dir,
                        "benchmark": benchmark_name,
                        "family": family,
                        "repeat": repeat,
                        "method": selection_method,
                        "subset_size": subset_size,
                        "window_start_month": start_month,
                        "num_new_agents": len(alarm_agent_ids),
                        "num_test_agents": len(window_outcomes),
                        "num_used_up": int(
                            (subset_task_status["status"] == "used_up").sum()
                        ),
                        "num_out_of_reach": int(
                            (subset_task_status["status"] == "out_of_reach").sum()
                        ),
                        "dead_share": len(dead_task_ids) / subset_size,
                        "frozen_tau": frozen_tau,
                        "refreshed_tau": run_tau["refreshed_kendall_tau"],
                        "random_tau": decay_tau.loc[
                            (repeat, "random", subset_size, start_month),
                            "frozen_kendall_tau",
                        ],
                    }
                    for fix, fix_task_ids in task_ids_by_fix.items():
                        # note (Haoling Pu): a subset whose every task is dead has nothing left to drop to.
                        if len(fix_task_ids) > 0:
                            backtest_row[f"{fix}_tau"] = score_subset(
                                window_outcomes,
                                window_outcomes[fix_task_ids]
                                .mean(axis=1)
                                .round(SCORE_DECIMALS),
                                top_k=1,
                            ).kendall_tau
                        else:
                            backtest_row[f"{fix}_tau"] = np.nan
                    backtest_rows.append(backtest_row)
            logger.info(f"{results_dir}: repeat {repeat} done")
    backtest = pd.DataFrame(backtest_rows)
    for fix in FIXES:
        backtest[f"{fix}_gain"] = backtest[f"{fix}_tau"] - backtest["frozen_tau"]
    backtest["repaired_minus_sham"] = backtest["repaired_tau"] - backtest["sham_tau"]
    cli_arguments.output_dir.mkdir(parents=True, exist_ok=True)
    backtest.to_csv(cli_arguments.output_dir / "alarm_backtest.csv", index=False)

    # note (Haoling Pu): every row weighs the same, so runs with 4 subset sizes count 4/3 as much as runs with 3, and SWE-bench Verified (14 of 20 windows, overlapping agents) dominates.
    summary_columns = (
        ["dead_share"] + [f"{fix}_gain" for fix in FIXES] + ["repaired_minus_sham"]
    )
    by_method = backtest.groupby("method")[summary_columns].mean()
    mean_by_run = backtest.groupby(["method", "run"])[
        ["repaired_gain", "repaired_minus_sham"]
    ].mean()
    by_method["runs_repaired_gain_above_0"] = (
        (mean_by_run["repaired_gain"] > 0).groupby("method").sum()
    )
    by_method["runs_repaired_minus_sham_above_0"] = (
        (mean_by_run["repaired_minus_sham"] > 0).groupby("method").sum()
    )
    by_family = (
        backtest.groupby(["method", "family"])[
            ["repaired_gain", "repaired_minus_sham", "refreshed_gain"]
        ]
        .mean()
        .unstack("family")
    )
    pd.set_option("display.width", 250)
    logger.info(
        f"{len(backtest)} rows from {backtest['run'].nunique()} runs; mean over windows, repeats and subset sizes "
        f"(gain = tau minus the frozen subset's tau on the window's agents; dropped is undefined in "
        f"{backtest['dropped_tau'].isna().sum()} rows where every task is dead):\n"
        f"{by_method.round(3).to_string()}"
    )
    logger.info(f"by benchmark family:\n{by_family.round(3).to_string()}")


if __name__ == "__main__":
    main()
