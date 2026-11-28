"""X3: model vs scaffold on a full grid (Multi-SWE-bench: 3 scaffolds x 12 models, every pair run).

Part 1, the grid: each agent's solve rate as a (model, scaffold) table; the share of its variance due to the model, the scaffold and
their interaction (two-way, one value per cell); and Kendall tau between the model rankings under each pair of scaffolds.
Part 2, transfer: select k tasks from one scaffold's agents (the source), then rank the models run under another scaffold (the target)
by those tasks (Kendall tau only: top-k overlap means little with 12 agents), scored against the target agents' full-benchmark ranking.
The source agents are bootstrapped per repeat, as on the date split of run_core_loop.py, so each method has a spread.
Methods are read against plain random on the same (source, target, k, repeat), and against random_solved (random among tasks some
source agent solved), which separates "drop never-solved tasks" from what IRT adds.
The targets are the same 12 models under another scaffold, not newer or stronger ones, so this is not a test of irt_frontier's aim.
The variance shares are plain sums of squares, not adjusted for degrees of freedom (model 11, scaffold 2, interaction 22),
and with one run per cell the interaction also holds sampling noise.
"""

import argparse
import logging
from itertools import combinations
from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from subset_eval.data import outcome_matrix
from subset_eval.loaders import BenchmarkName, load_benchmark
from subset_eval.irt import fit_irt
from subset_eval.metrics import noise_ceiling, rank_agreement
from subset_eval.seeding import purpose_generator
from subset_eval.select import (
    select_irt_frontier,
    select_irt_max_information,
    select_random,
    select_stratified,
)

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-repeats", type=int, default=20)
    parser.add_argument("--num-bootstrap", type=int, default=200)
    parser.add_argument("--subset-sizes", type=int, nargs="+", default=[25, 50, 100])
    parser.add_argument(
        "--benchmark", choices=get_args(BenchmarkName), default="multi_swe_bench"
    )
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    benchmark = load_benchmark(
        cli_arguments.benchmark,
        raw_data_dir=cli_arguments.raw_data_dir,
        seed=cli_arguments.seed,
    )
    outcomes = outcome_matrix(benchmark)
    agents = benchmark.agents.set_index("agent_id").loc[outcomes.index]
    solve_rate_grid = (
        agents[["model", "scaffold"]]
        .assign(solve_rate=outcomes.mean(axis=1))
        .pivot(index="model", columns="scaffold", values="solve_rate")
    )
    # note (Haoling Pu): the variance split and the transfer need every model under every scaffold, once.
    if solve_rate_grid.isna().any().any():
        raise ValueError(
            f"{benchmark.name} is not a full (model, scaffold) grid with one agent per cell"
        )
    else:
        pass

    grand_mean = solve_rate_grid.to_numpy().mean()
    num_models, num_scaffolds = solve_rate_grid.shape
    total_sum_of_squares = ((solve_rate_grid - grand_mean) ** 2).to_numpy().sum()
    model_sum_of_squares = (
        num_scaffolds * ((solve_rate_grid.mean(axis=1) - grand_mean) ** 2).sum()
    )
    scaffold_sum_of_squares = (
        num_models * ((solve_rate_grid.mean(axis=0) - grand_mean) ** 2).sum()
    )
    grid_rows = [
        {
            "statistic": "variance share",
            "part": part,
            "value": sum_of_squares / total_sum_of_squares,
        }
        for part, sum_of_squares in (
            ("model", model_sum_of_squares),
            ("scaffold", scaffold_sum_of_squares),
            (
                "interaction",
                total_sum_of_squares - model_sum_of_squares - scaffold_sum_of_squares,
            ),
        )
    ]
    grid_rows += [
        {
            "statistic": "model-ranking kendall tau",
            "part": f"{first_scaffold} vs {second_scaffold}",
            "value": kendalltau(
                solve_rate_grid[first_scaffold], solve_rate_grid[second_scaffold]
            ).statistic,
        }
        for first_scaffold, second_scaffold in combinations(solve_rate_grid.columns, 2)
    ]
    grid_summary = pd.DataFrame(grid_rows)
    logger.info(
        f"solve rate (%) by model and scaffold:\n{(solve_rate_grid * 100).round(1)}"
    )
    logger.info(f"\n{grid_summary.round(3).to_string(index=False)}")

    agent_ids_by_scaffold = {
        scaffold: agents.index[agents["scaffold"] == scaffold].tolist()
        for scaffold in solve_rate_grid.columns
    }
    transfer_rows = []
    for repeat in range(cli_arguments.num_repeats):

        def _purpose_generator(purpose: str) -> np.random.Generator:
            return purpose_generator(
                seed=cli_arguments.seed, repeat=repeat, purpose=purpose
            )

        for source_scaffold in solve_rate_grid.columns:
            source_outcomes = outcomes.loc[
                _purpose_generator(f"source_bootstrap/{source_scaffold}")
                .choice(
                    agent_ids_by_scaffold[source_scaffold],
                    size=len(agent_ids_by_scaffold[source_scaffold]),
                    replace=True,
                )
                .tolist()
            ]
            irt_parameters = fit_irt(source_outcomes)
            solved_task_ids = source_outcomes.columns[source_outcomes.max(axis=0) > 0]
            for subset_size in cli_arguments.subset_sizes:
                # note (Haoling Pu): random subsets ignore the source, so every source draws the same ones (a paired comparison).
                # random_solved draws only from tasks some source agent solved: the IRT methods can only rank those, so it separates that effect from IRT's own.
                subset_task_ids_by_method = {
                    "random": select_random(
                        outcomes.columns,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"random_subsets/{subset_size}"
                        ),
                    ),
                    "random_solved": select_random(
                        solved_task_ids,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"selection/{source_scaffold}/random_solved/{subset_size}"
                        ),
                    ),
                    "stratified": select_stratified(
                        source_outcomes,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"selection/{source_scaffold}/stratified/{subset_size}"
                        ),
                    ),
                    "irt_max_information": select_irt_max_information(
                        irt_parameters,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"selection/{source_scaffold}/irt_max_information/{subset_size}"
                        ),
                    ),
                    "irt_frontier": select_irt_frontier(
                        irt_parameters,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"selection/{source_scaffold}/irt_frontier/{subset_size}"
                        ),
                    ),
                }
                for target_scaffold in solve_rate_grid.columns.drop(source_scaffold):
                    target_outcomes = outcomes.loc[
                        agent_ids_by_scaffold[target_scaffold]
                    ]
                    for (
                        selection_method,
                        subset_task_ids,
                    ) in subset_task_ids_by_method.items():
                        transfer_rows.append(
                            {
                                "source_scaffold": source_scaffold,
                                "target_scaffold": target_scaffold,
                                "repeat": repeat,
                                "method": selection_method,
                                "subset_size": subset_size,
                                # note (Haoling Pu): every method here weighs its tasks equally, so the estimate is the plain subset mean (rounded so equal counts tie).
                                "kendall_tau": rank_agreement(
                                    target_outcomes.mean(axis=1).to_numpy(),
                                    target_outcomes[subset_task_ids]
                                    .mean(axis=1)
                                    .round(12)
                                    .to_numpy(),
                                ),
                            }
                        )
        logger.info(f"repeat {repeat} done")

    # note (Haoling Pu): the target's noise ceiling does not depend on the source or the repeat, so it is computed once per target.
    ceiling_by_target = {
        target_scaffold: noise_ceiling(
            outcomes.loc[agent_ids_by_scaffold[target_scaffold]],
            num_bootstrap=cli_arguments.num_bootstrap,
            random_generator=purpose_generator(
                seed=cli_arguments.seed, repeat=0, purpose=f"ceiling/{target_scaffold}"
            ),
        )
        for target_scaffold in solve_rate_grid.columns
    }
    transfer_results = pd.DataFrame(transfer_rows)
    transfer_results["ceiling_low"] = transfer_results["target_scaffold"].map(
        {
            scaffold: ceiling.kendall_tau_low
            for scaffold, ceiling in ceiling_by_target.items()
        }
    )
    transfer_results["ceiling_high"] = transfer_results["target_scaffold"].map(
        {
            scaffold: ceiling.kendall_tau_high
            for scaffold, ceiling in ceiling_by_target.items()
        }
    )
    mean_tau = transfer_results.pivot_table(
        index="subset_size", columns="method", values="kendall_tau"
    )
    logger.info(
        f"mean tau over {num_scaffolds * (num_scaffolds - 1)} (source, target) pairs and {cli_arguments.num_repeats} repeats:\n{mean_tau.round(3).to_string()}"
    )
    logger.info(
        f"minus random:\n{mean_tau.sub(mean_tau['random'], axis=0).round(3).to_string()}"
    )
    logger.info(
        f"noise ceiling (2.5 %) by target: { {scaffold: round(ceiling.kendall_tau_low, 3) for scaffold, ceiling in ceiling_by_target.items()} }"
    )

    cli_arguments.output_dir.mkdir(parents=True, exist_ok=True)
    solve_rate_grid.to_csv(
        cli_arguments.output_dir / f"{benchmark.name}_model_by_scaffold.csv"
    )
    grid_summary.to_csv(
        cli_arguments.output_dir / f"{benchmark.name}_model_vs_scaffold_grid.csv",
        index=False,
    )
    transfer_results.to_csv(
        cli_arguments.output_dir / f"{benchmark.name}_scaffold_transfer.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
