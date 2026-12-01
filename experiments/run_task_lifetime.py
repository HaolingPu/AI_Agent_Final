"""How many more months does a single task stay useful? Every task, and the tasks of frozen subsets, checked once a month.

This is the remaining life after a cutoff, not the life since the task was made. A cutoff is the end of a month. Subsets are chosen
from every agent submitted until then, with the random streams of run_decay.py. Repeat r freezes the same subset as run_decay.py's
and run_task_lifecycle.py's repeat r as long as no agent was submitted on the cutoff day, which those scripts count as new and this
one as old (SWE-bench Verified has none on the four default cutoff days).

Check m (m = 0, 1, ...) is made m months after the cutoff with the agents submitted in the next --window-months calendar months. So
check 0 uses the agents of months 1-3, its result is known only when they end, and neighbouring checks share agents. "Today" is the
window of the same length that ends at the cutoff. A task's states at a check are defined in subset_eval/lifetime.py. They are worked
out once per follow-up (12 and 6 checks) from its own checks only, so cutoffs with the same follow-up can be compared. Checks stop
at --last-check-month. On SWE-bench Verified the windows that start in 2026-01 and 2026-02 hold only the 11 agents of 2026-02-17, the
next four hold none, and those from 2026-07 on hold one agent. A follow-up that does not fit before that month is left out.

Task sets, each averaged over its tasks at every check. useful_today and today_solve_rate follow the main variant's today in all
four real variants, so a real variant never changes which tasks are compared:
- every_task;
- useful_today: the tasks that are neither used up nor out of reach today;
- today_solve_rate: every task, grouped by today's solve rate;
- subset: each method's frozen subset, whatever its tasks' state today.

The four real variants, each changing one thing from main:
- main: every agent in the window; a task is used up at a solve rate of at least 0.9;
- stronger_half: only the stronger half of each window's agents (by the solve rate on every task), because one batch with many weak
  agents can bring a used-up task back;
- threshold_0.8 and threshold_0.95: another threshold for used up.
One reference, shuffled_months, for the main variant only. For each follow-up, the submit months of every agent from today's window
to that follow-up's last window are shuffled, --num-repeats times, so the windows keep their sizes but no trend is left. Today comes
from the shuffled months, so useful_today is another set of tasks, and only every_task and useful_today are followed. Shuffling single
agents breaks up batches of similar agents, so it may understate what chance does when agents come in batches.

Writes one row per (cutoff, variant, follow-up, task set, repeat, check). experiments/summarize_task_lifetime.py reads it.
"""

import argparse
import logging
from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd

from subset_eval.alarm import EQUAL_WEIGHT_METHODS, USED_UP_SOLVE_SHARE
from subset_eval.data import outcome_matrix
from subset_eval.lifetime import AgentGroup, task_states, window_agent_ids
from subset_eval.loaders import BenchmarkName, load_benchmark
from subset_eval.methods import fit_selection_group, select_task_weights
from subset_eval.metrics import SCORE_DECIMALS
from subset_eval.seeding import purpose_generator

logger = logging.getLogger(__name__)

VARIANTS: tuple[tuple[str, AgentGroup, float], ...] = (
    ("main", "every_agent", USED_UP_SOLVE_SHARE),
    ("stronger_half", "stronger_half", USED_UP_SOLVE_SHARE),
    ("threshold_0.8", "every_agent", 0.8),
    ("threshold_0.95", "every_agent", 0.95),
)
# note (Haoling Pu): a task nobody solves today gets its own group, so the first band leaves 0 out; the labels sort in this order.
TODAY_SOLVE_RATE_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 0.9, np.inf)
TODAY_SOLVE_RATE_LABELS = (
    "0-20 % without 0",
    "20-40 %",
    "40-60 %",
    "60-80 %",
    "80-90 %",
    "90 % or more",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=get_args(BenchmarkName), default="toy")
    parser.add_argument(
        "--cutoff-months",
        nargs="+",
        default=["2024-09", "2024-12", "2025-03", "2025-06"],
    )
    parser.add_argument("--follow-ups", type=int, nargs="+", default=[12, 6])
    parser.add_argument("--last-check-month", default="2025-12")
    parser.add_argument("--window-months", type=int, default=3)
    # note (Haoling Pu): for the whole window; the stronger half of it can be smaller.
    parser.add_argument("--min-window-agents", type=int, default=8)
    parser.add_argument("--subset-sizes", type=int, nargs="+", default=[25, 100])
    parser.add_argument("--num-repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    benchmark = load_benchmark(
        cli_arguments.benchmark,
        raw_data_dir=cli_arguments.raw_data_dir,
        seed=cli_arguments.seed,
    )
    outcomes = outcome_matrix(benchmark)
    full_solve_rate = outcomes.mean(axis=1).round(SCORE_DECIMALS)
    submit_month = benchmark.agents.set_index("agent_id")["submit_date"].dt.to_period(
        "M"
    )
    last_check_month = pd.Period(cli_arguments.last_check_month, freq="M")
    rows = []

    def _solve_share_by_window(
        agent_submit_month: pd.Series,
        *,
        agent_group: AgentGroup,
        start_months: list[pd.Period],
    ) -> tuple[pd.DataFrame, list[int]]:
        agent_ids_by_window = {
            start_month: window_agent_ids(
                agent_submit_month,
                full_solve_rate,
                start_month=start_month,
                window_months=cli_arguments.window_months,
                agent_group=agent_group,
            )
            for start_month in start_months
        }
        solve_share = pd.DataFrame(
            {
                start_month: outcomes.loc[agent_ids].mean(axis=0)
                for start_month, agent_ids in agent_ids_by_window.items()
            }
        ).round(SCORE_DECIMALS)
        return solve_share, [
            len(agent_ids) for agent_ids in agent_ids_by_window.values()
        ]

    def _append_rows(
        solve_share: pd.DataFrame,
        num_window_agents: list[int],
        task_sets: dict[tuple[str, str, int, int], pd.Index],
        *,
        used_up_solve_share: float,
        cutoff_month: pd.Period,
        variant: str,
    ) -> None:
        # note (Haoling Pu): one follow-up; column 0 is today's window, the rest are its checks. A task set's key is (task set, group, subset size or -1, repeat or -1).
        num_checks = solve_share.shape[1] - 1
        states = task_states(
            solve_share.iloc[:, 1:], used_up_solve_share=used_up_solve_share
        )
        for (task_set, group, subset_size, repeat), task_ids in task_sets.items():
            state_share = pd.DataFrame(
                {
                    f"{state}_share": is_in_state.loc[task_ids].mean(axis=0)
                    for state, is_in_state in states.items()
                }
            )
            rows.append(
                state_share.assign(
                    cutoff_month=str(cutoff_month),
                    variant=variant,
                    num_checks=num_checks,
                    task_set=task_set,
                    group=group,
                    subset_size=subset_size,
                    repeat=repeat,
                    num_tasks=len(task_ids),
                    check=range(num_checks),
                    check_month=[str(month) for month in state_share.index],
                    num_window_agents=num_window_agents[1:],
                )
            )

    # note (Haoling Pu): every window is counted before the first fit, so a window that is too small stops the run at once.
    start_months_by_cutoff = {}
    for cutoff_month in pd.PeriodIndex(cli_arguments.cutoff_months, freq="M"):
        num_checks = min(
            max(cli_arguments.follow_ups), (last_check_month - cutoff_month).n
        )
        start_months = [
            cutoff_month - cli_arguments.window_months + 1,
            *pd.period_range(cutoff_month + 1, periods=num_checks, freq="M"),
        ]
        _, num_window_agents = _solve_share_by_window(
            submit_month, agent_group="every_agent", start_months=start_months
        )
        if min(num_window_agents) < cli_arguments.min_window_agents:
            raise ValueError(
                f"cutoff {cutoff_month}: a window has fewer than --min-window-agents {cli_arguments.min_window_agents} "
                f"agents: {num_window_agents}"
            )
        else:
            logger.info(
                f"cutoff {cutoff_month}: {(submit_month <= cutoff_month).sum()} selection agents; agents today and per "
                f"check {num_window_agents}"
            )
            start_months_by_cutoff[cutoff_month] = start_months

    for cutoff_month, start_months in start_months_by_cutoff.items():
        today_month = start_months[0]
        main_solve_share, _ = _solve_share_by_window(
            submit_month, agent_group="every_agent", start_months=start_months
        )
        today_solve_rate = main_solve_share[today_month]
        is_useful_today = task_states(
            main_solve_share[[today_month]], used_up_solve_share=USED_UP_SOLVE_SHARE
        )["useful"][today_month]
        today_solve_rate_label = (
            pd.cut(
                today_solve_rate,
                bins=list(TODAY_SOLVE_RATE_EDGES),
                right=False,
                labels=list(TODAY_SOLVE_RATE_LABELS),
            )
            .astype(str)
            .where(today_solve_rate > 0, "0 %")
        )
        task_sets = {
            ("every_task", "all", -1, -1): outcomes.columns,
            ("useful_today", "all", -1, -1): is_useful_today.index[is_useful_today],
        }
        for label, task_ids in today_solve_rate_label.groupby(
            today_solve_rate_label
        ).groups.items():
            task_sets["today_solve_rate", label, -1, -1] = task_ids

        # note (Haoling Pu): the purpose strings carry the cutoff's last day, as in run_decay.py (2024-12-31).
        cutoff_day = f"{cutoff_month.end_time:%Y-%m-%d}"
        selection_agent_ids = submit_month.index[submit_month <= cutoff_month].tolist()
        for repeat in range(cli_arguments.num_repeats):
            bootstrap_selection_agent_ids = (
                purpose_generator(
                    seed=cli_arguments.seed,
                    repeat=repeat,
                    purpose=f"decay_selection_bootstrap/{cutoff_day}",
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
                    purpose=f"decay_fit/{cutoff_day}",
                ),
            )
            for selection_method in EQUAL_WEIGHT_METHODS:
                for subset_size in cli_arguments.subset_sizes:
                    task_sets["subset", selection_method, subset_size, repeat] = (
                        select_task_weights(
                            selection_method,
                            selection_group_fit,
                            subset_size=subset_size,
                            random_generator=purpose_generator(
                                seed=cli_arguments.seed,
                                repeat=repeat,
                                purpose=f"decay_selection/{selection_method}/{subset_size}",
                            ),
                        ).index
                    )
            logger.info(f"cutoff {cutoff_month}: repeat {repeat} done")

        for num_checks in [
            follow_up
            for follow_up in cli_arguments.follow_ups
            if follow_up < len(start_months)
        ]:
            followed_start_months = start_months[: num_checks + 1]
            for variant, agent_group, used_up_solve_share in VARIANTS:
                solve_share, num_window_agents = _solve_share_by_window(
                    submit_month,
                    agent_group=agent_group,
                    start_months=followed_start_months,
                )
                _append_rows(
                    solve_share,
                    num_window_agents,
                    task_sets,
                    used_up_solve_share=used_up_solve_share,
                    cutoff_month=cutoff_month,
                    variant=variant,
                )

            is_followed = (submit_month >= today_month) & (
                submit_month < followed_start_months[-1] + cli_arguments.window_months
            )
            for repeat in range(cli_arguments.num_repeats):
                shuffled_month = submit_month.copy()
                shuffled_month[is_followed] = submit_month[is_followed].array[
                    purpose_generator(
                        seed=cli_arguments.seed,
                        repeat=repeat,
                        purpose=f"task_lifetime_shuffle/{cutoff_day}/{num_checks}",
                    ).permutation(int(is_followed.sum()))
                ]
                solve_share, num_window_agents = _solve_share_by_window(
                    shuffled_month,
                    agent_group="every_agent",
                    start_months=followed_start_months,
                )
                is_useful_shuffled_today = task_states(
                    solve_share[[today_month]],
                    used_up_solve_share=USED_UP_SOLVE_SHARE,
                )["useful"][today_month]
                _append_rows(
                    solve_share,
                    num_window_agents,
                    {
                        ("every_task", "all", -1, repeat): outcomes.columns,
                        (
                            "useful_today",
                            "all",
                            -1,
                            repeat,
                        ): is_useful_shuffled_today.index[is_useful_shuffled_today],
                    },
                    used_up_solve_share=USED_UP_SOLVE_SHARE,
                    cutoff_month=cutoff_month,
                    variant="shuffled_months",
                )

    results = pd.concat(rows, ignore_index=True)
    output_path = (
        cli_arguments.output_dir / "task_lifetime" / f"{cli_arguments.benchmark}.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    logger.info(f"wrote {len(results)} rows to {output_path}")


if __name__ == "__main__":
    main()
