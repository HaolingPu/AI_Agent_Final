"""How easy each method's tasks are for stronger agents: the test agents' mean solve rate on the core loop's weak→strong subsets.

It rebuilds the random, irt_max_information and irt_frontier subsets of run_core_loop.py from the same seeds (bootstrap of the
selection agents, IRT fit, tie-break draws) and stops if any rebuilt Kendall tau differs from the core loop CSV, so the solve rates
belong to exactly the subsets behind FINDINGS §3. One CSV row per repeat and method.
"""

import argparse
import logging
from pathlib import Path
from typing import get_args

import pandas as pd

from subset_eval.data import outcome_matrix
from subset_eval.irt import fit_irt
from subset_eval.loaders import BenchmarkName, load_benchmark
from subset_eval.metrics import SCORE_DECIMALS, rank_agreement
from subset_eval.seeding import purpose_generator
from subset_eval.select import (
    select_irt_frontier,
    select_irt_max_information,
    select_random,
)
from subset_eval.split import split_weak_to_strong

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark", choices=get_args(BenchmarkName), default="swe_bench_verified"
    )
    parser.add_argument("--subset-size", type=int, default=50)
    parser.add_argument("--selection-fraction", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    benchmark = load_benchmark(
        cli_arguments.benchmark,
        raw_data_dir=cli_arguments.raw_data_dir,
        seed=cli_arguments.seed,
    )
    outcomes = outcome_matrix(benchmark)
    agent_split = split_weak_to_strong(
        outcomes.mean(axis=1), selection_fraction=cli_arguments.selection_fraction
    )
    test_outcomes = outcomes.loc[agent_split.test_agent_ids]
    full_solve_rate = test_outcomes.mean(axis=1).round(SCORE_DECIMALS)
    core_loop = pd.read_csv(
        cli_arguments.results_dir / f"{cli_arguments.benchmark}_core_loop.csv"
    )
    core_loop_tau = core_loop[
        (core_loop["split"] == "weak_to_strong")
        & (core_loop["subset_size"] == cli_arguments.subset_size)
    ].set_index(["repeat", "method"])["kendall_tau"]

    rows = []
    for repeat in sorted(core_loop["repeat"].unique()):
        bootstrapped_agent_ids = (
            purpose_generator(
                seed=cli_arguments.seed,
                repeat=repeat,
                purpose="weak_to_strong_selection_bootstrap",
            )
            .choice(
                agent_split.selection_agent_ids,
                size=len(agent_split.selection_agent_ids),
                replace=True,
            )
            .tolist()
        )
        irt_parameters = fit_irt(outcomes.loc[bootstrapped_agent_ids])
        subset_by_method = {
            "random": select_random(
                outcomes.columns,
                subset_size=cli_arguments.subset_size,
                random_generator=purpose_generator(
                    seed=cli_arguments.seed,
                    repeat=repeat,
                    purpose=f"random_subsets/{cli_arguments.subset_size}",
                ),
            ),
            "irt_max_information": select_irt_max_information(
                irt_parameters,
                subset_size=cli_arguments.subset_size,
                random_generator=purpose_generator(
                    seed=cli_arguments.seed,
                    repeat=repeat,
                    purpose=f"selection/weak_to_strong/irt_max_information/{cli_arguments.subset_size}",
                ),
            ),
            "irt_frontier": select_irt_frontier(
                irt_parameters,
                subset_size=cli_arguments.subset_size,
                random_generator=purpose_generator(
                    seed=cli_arguments.seed,
                    repeat=repeat,
                    purpose=f"selection/weak_to_strong/irt_frontier/{cli_arguments.subset_size}",
                ),
            ),
        }
        for selection_method, task_ids in subset_by_method.items():
            subset_solve_rate = (
                test_outcomes[task_ids].mean(axis=1).round(SCORE_DECIMALS)
            )
            kendall_tau = rank_agreement(
                full_solve_rate.to_numpy(), subset_solve_rate.to_numpy()
            )
            expected_tau = core_loop_tau.loc[(repeat, selection_method)]
            if abs(kendall_tau - expected_tau) > 1e-9:
                raise ValueError(
                    f"repeat {repeat} {selection_method}: rebuilt tau {kendall_tau}, core loop {expected_tau}"
                )
            else:
                rows.append(
                    {
                        "repeat": repeat,
                        "method": selection_method,
                        "subset_size": cli_arguments.subset_size,
                        "test_solve_rate": subset_solve_rate.mean(),
                        "kendall_tau": kendall_tau,
                    }
                )
    test_solve_rate = pd.DataFrame(rows)
    output_path = (
        cli_arguments.results_dir / f"{cli_arguments.benchmark}_test_solve_rate.csv"
    )
    test_solve_rate.to_csv(output_path, index=False)
    summary = test_solve_rate.groupby("method")["test_solve_rate"].agg(
        ["mean", "min", "max"]
    )
    logger.info(
        f"{cli_arguments.benchmark}, k = {cli_arguments.subset_size}, all {len(rows)} taus match the core loop\n"
        f"{summary.round(3)}\nwrote {output_path}"
    )


if __name__ == "__main__":
    main()
