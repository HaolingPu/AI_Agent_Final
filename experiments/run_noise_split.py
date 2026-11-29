"""Run-to-run luck against task sampling: how much each adds to the uncertainty of the gap between two agents, and how many top-k pairs
the full benchmark separates with fewer runs per task. Only for benchmarks with several runs per (agent, task).

1. Variance split, per pair of agents. The gap is the mean over T tasks of d_t = m_At - m_Bt (m = an agent's solve rate on a task).
   Its sampling variance over tasks, var(d_t) / T with ddof=1, already contains run luck; the run-luck part is
   sum_t (s2_At / n_At + s2_Bt / n_Bt) / T^2, from each cell's sample variance s2 over its n runs, and the rest is task sampling
   (an unbiased split). The run-luck share is also given for one run per task (s2 instead of s2 / n), the setting of one-run leaderboards.
   Agents with no task run at least twice show no run luck at all, so they are left out of the split (and logged).
2. Separable top-k pairs against runs per task. The top k agents of the full data are fixed; for each run count r, every cell keeps
   its first r runs in one random order per draw (all of them if it has fewer), so the counts are nested across r. A pair counts as
   separable as in run_saturation.py: the 95 % task-bootstrap interval of the gap is above 0, with one task bootstrap per draw shared
   by every r. So the count is how many of the full data's top-k pairs r runs confirm. The largest r always keeps every run, which is
   run_saturation.py's setting. Repeated over --num-draws draws.
"""

import argparse
import itertools
import logging
from pathlib import Path
from typing import get_args

import pandas as pd

from subset_eval.loaders import BenchmarkName, load_benchmark
from subset_eval.metrics import SCORE_DECIMALS, separable_pairs
from subset_eval.seeding import purpose_generator

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-draws", type=int, default=20)
    parser.add_argument("--num-bootstrap", type=int, default=1000)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--run-counts",
        type=int,
        nargs="+",
        required=True,
        help="runs kept per task; a row keeping every run is always added",
    )
    parser.add_argument("--benchmark", choices=get_args(BenchmarkName), required=True)
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    benchmark = load_benchmark(
        cli_arguments.benchmark,
        raw_data_dir=cli_arguments.raw_data_dir,
        seed=cli_arguments.seed,
    )
    runs = benchmark.runs[["agent_id", "task_id", "resolved"]]
    cell_runs = runs.groupby(["agent_id", "task_id"])["resolved"]
    cell_solve_rate = cell_runs.mean().unstack()
    cell_num_runs = cell_runs.count().unstack()
    # note (Haoling Pu): a cell with one run has no sample variance, so it adds no run luck; a few such cells barely move a pair's share.
    cell_variance = cell_runs.var(ddof=1).unstack().fillna(0.0)
    max_runs_per_cell = int(cell_num_runs.to_numpy().max())
    if max_runs_per_cell < 2:
        raise ValueError(f"{benchmark.name} has one run per task; nothing to split")
    else:
        pass
    num_tasks = cell_solve_rate.shape[1]
    agent_ids_best_first = (
        cell_solve_rate.mean(axis=1)
        .round(SCORE_DECIMALS)
        .sort_values(ascending=False, kind="stable")
        .index
    )
    top_agent_ids = agent_ids_best_first[: cli_arguments.top_k]
    has_repeated_runs = (cell_num_runs >= 2).any(axis=1)
    agent_ids_without_repeats = has_repeated_runs.index[~has_repeated_runs].tolist()
    logger.info(
        f"{benchmark.name}: left out of the variance split (no task run twice): {agent_ids_without_repeats}"
    )

    pair_rows = []
    for group_name, group_agent_ids in (
        ("top", top_agent_ids),
        ("all", agent_ids_best_first),
    ):
        split_agent_ids = [
            agent_id
            for agent_id in group_agent_ids
            if agent_id not in agent_ids_without_repeats
        ]
        for better_agent_id, worse_agent_id in itertools.combinations(
            split_agent_ids, 2
        ):
            task_gap = (
                cell_solve_rate.loc[better_agent_id]
                - cell_solve_rate.loc[worse_agent_id]
            )
            total_variance = task_gap.var(ddof=1) / num_tasks
            run_variance = (
                cell_variance.loc[better_agent_id] / cell_num_runs.loc[better_agent_id]
                + cell_variance.loc[worse_agent_id] / cell_num_runs.loc[worse_agent_id]
            ).sum() / num_tasks**2
            one_run_variance = (
                cell_variance.loc[better_agent_id] + cell_variance.loc[worse_agent_id]
            ).sum() / num_tasks**2
            # note (Haoling Pu): clipped at 0 when run luck explains the whole variance (one METR pair per report).
            task_variance = max(total_variance - run_variance, 0.0)
            pair_rows.append(
                {
                    "group": group_name,
                    "better_agent_id": better_agent_id,
                    "worse_agent_id": worse_agent_id,
                    "mean_gap": round(task_gap.mean(), SCORE_DECIMALS),
                    "task_variance": task_variance,
                    "run_variance": run_variance,
                    "run_share": run_variance / (task_variance + run_variance),
                    "one_run_share": one_run_variance
                    / (task_variance + one_run_variance),
                }
            )
    pairs = pd.DataFrame(pair_rows)

    run_counts = sorted(set(cli_arguments.run_counts) | {max_runs_per_cell})
    separable_rows = []
    for draw in range(cli_arguments.num_draws):
        # note (Haoling Pu): one run order and one task bootstrap per draw, shared by every run count, so the counts are paired across r.
        ordered_runs = runs.assign(
            draw_order=purpose_generator(
                seed=cli_arguments.seed, repeat=draw, purpose="run_order"
            ).random(len(runs))
        ).sort_values("draw_order", kind="stable")
        resampled_task_indices = purpose_generator(
            seed=cli_arguments.seed, repeat=draw, purpose="task_bootstrap"
        ).integers(0, num_tasks, size=(cli_arguments.num_bootstrap, num_tasks))
        for num_runs in run_counts:
            top_cell_solve_rate = (
                ordered_runs.groupby(["agent_id", "task_id"])
                .head(num_runs)
                .groupby(["agent_id", "task_id"])["resolved"]
                .mean()
                .unstack()
                .loc[top_agent_ids, cell_solve_rate.columns]
                .to_numpy()
            )
            is_separable = separable_pairs(
                top_cell_solve_rate[:, resampled_task_indices].mean(axis=2)
            )
            separable_rows.append(
                {
                    "num_runs": num_runs,
                    "keeps_every_run": num_runs == max_runs_per_cell,
                    "draw": draw,
                    "num_separable_pairs": int(is_separable.sum()),
                    "num_pairs": len(is_separable),
                }
            )
    separable = pd.DataFrame(separable_rows)

    cli_arguments.output_dir.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(
        cli_arguments.output_dir / f"{benchmark.name}_noise_split_pairs.csv",
        index=False,
    )
    separable.to_csv(
        cli_arguments.output_dir / f"{benchmark.name}_noise_split_separable.csv",
        index=False,
    )
    logger.info(
        f"median runs per cell {cell_num_runs.stack().median():.0f}, at most {max_runs_per_cell}; "
        "run-luck share of the gap variance, median over pairs (one run per task in brackets):"
    )
    for group_name, group_pairs in pairs.groupby("group"):
        logger.info(
            f"  {group_name}: {group_pairs['run_share'].median():.2f} "
            f"({group_pairs['one_run_share'].median():.2f}) over {len(group_pairs)} pairs"
        )
    logger.info(
        f"separable top-{cli_arguments.top_k} pairs by runs kept per task, mean [min, max] over {cli_arguments.num_draws} draws "
        f"({max_runs_per_cell} = every run):"
    )
    for num_runs, run_count_rows in separable.groupby("num_runs"):
        logger.info(
            f"  {num_runs}: {run_count_rows['num_separable_pairs'].mean():.1f} "
            f"[{run_count_rows['num_separable_pairs'].min()}, {run_count_rows['num_separable_pairs'].max()}]"
        )


if __name__ == "__main__":
    main()
