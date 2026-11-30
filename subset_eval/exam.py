"""Exam runs and answer keys: keep the runs a subset is scored on out of the ranking it is scored against, where runs are repeated."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from subset_eval.data import BenchmarkData
from subset_eval.metrics import rank_agreement
from subset_eval.subset_size import SUBSET_SIZES

# note (Haoling Pu): an exam uses at most 2 runs of a task, so 3 runs leave at least one for the answer key.
MAX_EXAM_TRIALS = 2
MIN_TRIALS_PER_CELL = MAX_EXAM_TRIALS + 1
MAX_SHORT_TASK_SHARE = 0.10
# note (Haoling Pu): the name of the plan that uses every task, which is the same for every selection method.
EVERY_TASK = "every_task"
# note (Haoling Pu): the pre-exam prediction's splits and shares of old agents, shared by run_exam_forecast.py and its summary.
SPLIT_CUTOFFS = (
    ("date", 0.5),
    ("date", 0.6),
    ("date", 0.7),
    ("random", 0.7),
    ("weak_to_strong", 0.7),
)


@dataclass(kw_only=True)
class ExamDraw:
    """One exam and its answer keys; every array is agents x tasks and holds solve rates.

    With repeated runs, answer_key holds the runs no exam can use and shared_key the same number of runs per cell, taken from the
    front, where the exam runs are. With one run per task the exam, answer_key and shared_key are that run.
    """

    exam_by_num_trials: dict[int, np.ndarray]
    answer_key: np.ndarray
    shared_key: np.ndarray


def keep_repeated_cells(benchmark: BenchmarkData) -> BenchmarkData:
    """Keep agents and tasks whose every (agent, task) cell has MIN_TRIALS_PER_CELL runs.

    Agents short of runs on more than MAX_SHORT_TASK_SHARE of the tasks go first, then every task a remaining agent is short on.
    Only run counts are read, never outcomes.
    """
    num_trials = (
        benchmark.runs.groupby(["agent_id", "task_id"]).size().unstack(fill_value=0)
    )
    short_task_share = (num_trials < MIN_TRIALS_PER_CELL).mean(axis=1)
    kept_num_trials = num_trials[short_task_share <= MAX_SHORT_TASK_SHARE]
    kept_task_ids = kept_num_trials.columns[
        (kept_num_trials >= MIN_TRIALS_PER_CELL).all(axis=0)
    ]
    agents = benchmark.agents
    tasks = benchmark.tasks
    runs = benchmark.runs
    return BenchmarkData(
        name=benchmark.name,
        agents=agents[agents["agent_id"].isin(kept_num_trials.index)],
        tasks=tasks[tasks["task_id"].isin(kept_task_ids)],
        runs=runs[
            runs["agent_id"].isin(kept_num_trials.index)
            & runs["task_id"].isin(kept_task_ids)
        ],
    )


def trial_array(benchmark: BenchmarkData) -> np.ndarray:
    """Agents x tasks x runs array of outcomes, in the order of the agents and tasks tables; NaN past a cell's last run."""
    runs = benchmark.runs
    trial_position = runs.groupby(["agent_id", "task_id"]).cumcount().to_numpy()
    trial_outcomes = np.full(
        (len(benchmark.agents), len(benchmark.tasks), trial_position.max() + 1), np.nan
    )
    trial_outcomes[
        pd.Index(benchmark.agents["agent_id"]).get_indexer(runs["agent_id"]),
        pd.Index(benchmark.tasks["task_id"]).get_indexer(runs["task_id"]),
        trial_position,
    ] = runs["resolved"]
    return trial_outcomes


def shuffle_trials(
    trial_outcomes: np.ndarray, *, random_generator: np.random.Generator
) -> np.ndarray:
    """Put each cell's runs in a random order; the NaN padding stays at the end.

    Run slots that no given agent uses are dropped first, so the order never depends on how many runs other agents have.
    """
    max_num_trials = (~np.isnan(trial_outcomes)).sum(axis=2).max()
    used_trial_outcomes = trial_outcomes[:, :, :max_num_trials]
    sort_key = random_generator.random(used_trial_outcomes.shape)
    sort_key[np.isnan(used_trial_outcomes)] = np.inf
    return np.take_along_axis(used_trial_outcomes, np.argsort(sort_key, axis=2), axis=2)


def split_exam_and_key(shuffled_trial_outcomes: np.ndarray) -> ExamDraw:
    """Give each cell's first MAX_EXAM_TRIALS runs to the exams and the rest to the answer key; with one run both use it."""
    max_num_trials = shuffled_trial_outcomes.shape[2]
    if max_num_trials == 1:
        single_run = shuffled_trial_outcomes[:, :, 0]
        return ExamDraw(
            exam_by_num_trials={1: single_run},
            answer_key=single_run,
            shared_key=single_run,
        )
    else:
        num_trials = (~np.isnan(shuffled_trial_outcomes)).sum(axis=2)
        if num_trials.min() < MIN_TRIALS_PER_CELL:
            raise ValueError(
                f"every cell needs {MIN_TRIALS_PER_CELL} runs, the shortest has {num_trials.min()}"
            )
        else:
            num_key_trials = num_trials - MAX_EXAM_TRIALS
            is_shared = (
                np.arange(max_num_trials)[None, None, :] < num_key_trials[:, :, None]
            )
            return ExamDraw(
                exam_by_num_trials={
                    num_exam_trials: shuffled_trial_outcomes[
                        :, :, :num_exam_trials
                    ].mean(axis=2)
                    for num_exam_trials in range(1, MAX_EXAM_TRIALS + 1)
                },
                answer_key=np.nansum(
                    shuffled_trial_outcomes[:, :, MAX_EXAM_TRIALS:], axis=2
                )
                / num_key_trials,
                shared_key=np.where(is_shared, shuffled_trial_outcomes, 0.0).sum(axis=2)
                / num_key_trials,
            )


def score_plans(
    exam_by_num_trials: dict[int, np.ndarray],
    answer_key: np.ndarray,
    task_positions_by_subset: dict[tuple[str, int], np.ndarray],
) -> dict[tuple[str, int, int], float]:
    """Kendall tau of every plan (selection method, subset size, exam runs per task) against the answer key's ranking on every task."""
    key_solve_rate = answer_key.mean(axis=1)
    return {
        (selection_method, subset_size, num_exam_trials): rank_agreement(
            key_solve_rate, exam_outcomes[:, task_positions].mean(axis=1)
        )
        for (
            selection_method,
            subset_size,
        ), task_positions in task_positions_by_subset.items()
        for num_exam_trials, exam_outcomes in exam_by_num_trials.items()
    }


def complete_cost_shares(
    benchmark: BenchmarkData, agent_ids: list[str]
) -> pd.DataFrame:
    """Each task's share of an agent's cost (one mean-cost run per task), for agents with a known cost on every run and a positive total.

    Rows are agents and columns are tasks. Shares, not dollars, so expensive agents do not set the profile.
    """
    runs = benchmark.runs[benchmark.runs["agent_id"].isin(agent_ids)]
    cost_by_agent = runs.groupby("agent_id")["cost_usd"]
    is_complete = (cost_by_agent.count() == cost_by_agent.size()) & (
        cost_by_agent.sum() > 0.0
    )
    agent_task_cost_usd = (
        runs[runs["agent_id"].isin(is_complete.index[is_complete])]
        .pivot_table(
            index="agent_id", columns="task_id", values="cost_usd", aggfunc="mean"
        )
        .reindex(columns=benchmark.tasks["task_id"])
    )
    return agent_task_cost_usd.div(agent_task_cost_usd.sum(axis=1), axis=0)


def require_complete_results(
    results: pd.DataFrame,
    *,
    expected_draws: pd.MultiIndex,
    methods: tuple[str, ...],
    max_exam_trials: int,
) -> None:
    """Stop unless every expected draw has every plan of the size grid exactly once, and no other row is there.

    A draw is one combination of the columns that expected_draws' levels name, such as a split and a repeat.
    """
    num_tasks = int(results["num_tasks"].iloc[0])
    subsets = [
        (method, subset_size)
        for method in methods
        for subset_size in SUBSET_SIZES
        if subset_size < num_tasks
    ]
    expected_rows = pd.MultiIndex.from_tuples(
        [
            (*draw, method, subset_size, num_exam_trials)
            for draw in expected_draws
            for method, subset_size in (*subsets, (EVERY_TASK, num_tasks))
            for num_exam_trials in range(1, max_exam_trials + 1)
        ],
        names=[*expected_draws.names, "method", "subset_size", "num_exam_trials"],
    )
    found_rows = pd.MultiIndex.from_frame(results[expected_rows.names])
    if (
        results["num_tasks"].nunique() != 1
        or len(found_rows) != len(expected_rows)
        or not found_rows.is_unique
        or not found_rows.isin(expected_rows).all()
    ):
        raise ValueError(
            f"incomplete or mixed results: {len(found_rows)} rows, expected {len(expected_rows)} different ones"
        )
    else:
        pass
