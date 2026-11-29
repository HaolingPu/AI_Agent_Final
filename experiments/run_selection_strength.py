"""Does task selection fail when the selection agents are too weak? The idea behind the Multi-SWE-bench counterexample, on one benchmark at a time.

The test group is fixed: the weak-to-strong split of run_core_loop.py at the same --selection-fraction (default 0.7, so the strongest 30 %).
The selection pool (everyone else) is cut into equal-size bands of --band-fraction of all agents, from the strongest end down, so the
pool's strongest agents are always in a band; a leftover smaller than a band at the weak end is not used. Band 0 is the weakest band.
Each band in turn is the selection group (bootstrapped per repeat, as on the weak-to-strong split), so only its strength changes.
Every method is scored on the same test agents and read against plain random on the same repeat; random subsets ignore the band,
so they are the same tasks for every band (and the same as run_core_loop.py's for the same seed and k).

Per band it also records how much the selection agents can see: their mean solve rate, the share of all tasks at least one of
them solved, and how easy each method's subset is for the test agents (their mean solve rate on it).
"""

import argparse
import logging
from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd

from subset_eval.data import outcome_matrix
from subset_eval.irt import fit_irt
from subset_eval.loaders import BenchmarkName, load_benchmark
from subset_eval.metrics import score_subset
from subset_eval.seeding import purpose_generator
from subset_eval.select import (
    select_irt_frontier,
    select_irt_max_information,
    select_random,
    select_stratified,
)
from subset_eval.split import split_weak_to_strong

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-repeats", type=int, default=20)
    parser.add_argument("--subset-sizes", type=int, nargs="+", default=[25, 50, 100])
    parser.add_argument("--selection-fraction", type=float, default=0.7)
    parser.add_argument("--band-fraction", type=float, default=0.1)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--benchmark", choices=get_args(BenchmarkName), default="swe_bench_verified"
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
    agent_split = split_weak_to_strong(
        outcomes.mean(axis=1), selection_fraction=cli_arguments.selection_fraction
    )
    # note (Haoling Pu): split_weak_to_strong lists the selection agents weakest first.
    pool_agent_ids = agent_split.selection_agent_ids
    num_pool_agents = len(pool_agent_ids)
    band_size = round(cli_arguments.band_fraction * len(outcomes))
    test_outcomes = outcomes.loc[agent_split.test_agent_ids]
    if band_size < 2 or band_size > num_pool_agents:
        raise ValueError(
            f"a band of {band_size} agents does not fit a selection pool of {num_pool_agents}"
        )
    else:
        pass
    # note (Haoling Pu): bands never overlap and are cut from the strong end, where the threshold sits; sorted so band 0 is the weakest.
    band_starts = sorted(range(num_pool_agents - band_size, -1, -band_size))
    logger.info(
        f"{benchmark.name}: {len(test_outcomes)} test agents (mean solve {test_outcomes.to_numpy().mean():.3f}), "
        f"{len(band_starts)} bands of {band_size} agents"
    )

    rows = []
    for repeat in range(cli_arguments.num_repeats):

        def _purpose_generator(purpose: str) -> np.random.Generator:
            return purpose_generator(
                seed=cli_arguments.seed, repeat=repeat, purpose=purpose
            )

        for band_index, band_start in enumerate(band_starts):
            band_agent_ids = pool_agent_ids[band_start : band_start + band_size]
            selection_outcomes = outcomes.loc[
                _purpose_generator(f"band_{band_index}/selection_bootstrap")
                .choice(band_agent_ids, size=band_size, replace=True)
                .tolist()
            ]
            irt_parameters = fit_irt(selection_outcomes)
            band_summary = {
                "repeat": repeat,
                "band": band_index,
                "band_size": band_size,
                "band_mean_solve_rate": outcomes.loc[band_agent_ids].to_numpy().mean(),
                # note (Haoling Pu): irt_frontier aims just above the strongest selection agent, so the band's strongest member is recorded too.
                "band_best_solve_rate": outcomes.loc[band_agent_ids[-1]].mean(),
                "selection_mean_solve_rate": selection_outcomes.to_numpy().mean(),
                "share_tasks_selection_solved": (
                    selection_outcomes.max(axis=0) > 0
                ).mean(),
                "test_mean_solve_rate": test_outcomes.to_numpy().mean(),
                "num_test_agents": len(test_outcomes),
            }
            for subset_size in cli_arguments.subset_sizes:
                # note (Haoling Pu): random subsets ignore the band, so every band is compared with the same random tasks.
                subset_task_ids_by_method = {
                    "random": select_random(
                        outcomes.columns,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"random_subsets/{subset_size}"
                        ),
                    ),
                    "stratified": select_stratified(
                        selection_outcomes,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"selection/band_{band_index}/stratified/{subset_size}"
                        ),
                    ),
                    "irt_max_information": select_irt_max_information(
                        irt_parameters,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"selection/band_{band_index}/irt_max_information/{subset_size}"
                        ),
                    ),
                    "irt_frontier": select_irt_frontier(
                        irt_parameters,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"selection/band_{band_index}/irt_frontier/{subset_size}"
                        ),
                    ),
                }
                for (
                    selection_method,
                    subset_task_ids,
                ) in subset_task_ids_by_method.items():
                    subset_outcomes = test_outcomes[subset_task_ids]
                    subset_score = score_subset(
                        test_outcomes,
                        subset_outcomes.mean(axis=1),
                        top_k=cli_arguments.top_k,
                    )
                    rows.append(
                        band_summary
                        | {
                            "method": selection_method,
                            "subset_size": subset_size,
                            "kendall_tau": subset_score.kendall_tau,
                            "top_k_overlap": subset_score.top_k_overlap,
                            "test_mean_solve_rate_on_subset": subset_outcomes.to_numpy().mean(),
                        }
                    )
        logger.info(f"repeat {repeat} done")

    results = pd.DataFrame(rows)
    output_path = cli_arguments.output_dir / f"{benchmark.name}_selection_strength.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    kendall_tau_table = results.pivot_table(
        index=["band", "subset_size", "repeat"], columns="method", values="kendall_tau"
    )
    gap_to_random = (
        kendall_tau_table.drop(columns="random")
        .sub(kendall_tau_table["random"], axis=0)
        .groupby(["band", "subset_size"])
        .mean()
    )
    band_strength = results.groupby("band")[
        ["band_mean_solve_rate", "band_best_solve_rate", "share_tasks_selection_solved"]
    ].mean()
    logger.info(
        f"method minus random, mean over {cli_arguments.num_repeats} repeats:\n"
        f"{gap_to_random.join(band_strength, on='band').round(3).to_string()}"
    )
    logger.info(f"wrote {len(results)} rows to {output_path}")


if __name__ == "__main__":
    main()
