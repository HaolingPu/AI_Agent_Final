"""The adaptive-testing table of FINDINGS §3 from run_adaptive_testing.py's CSVs.

Per split: every method's mean minus plain random, first per (benchmark, subset size) cell over the paired repeats, then over the
cells. Then, per split, the number of cells where adaptive testing (prior at the selection mean) is significantly better or worse
than a fixed subset scored the same way (MAP ability), irt_frontier's (X1) and irt_max_information's: the 95 % bootstrap interval
of the per-repeat difference is above or below 0. The benchmarks' subset sizes differ (3 or 4 per benchmark), so a benchmark with 4
counts a third more in the mean. A missing (repeat, method) row stops the summary instead of shrinking a mean.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from subset_eval.intervals import bootstrap_mean_interval

logger = logging.getLogger(__name__)

MAP_SCORED_SUBSETS = ("irt_frontier_map", "irt_max_information_map")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=[
            "swe_bench_verified",
            "swe_bench_lite",
            "terminal_bench",
            "terminal_bench_4_1_highest_effort",
            "metr_1_0",
            "metr_1_1",
            "multi_swe_bench",
        ],
    )
    parser.add_argument(
        "--results-dir", type=Path, default=Path("results/adaptive_testing")
    )
    parser.add_argument("--seed", type=int, default=0)
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    adaptive_testing_rows = pd.concat(
        [
            pd.read_csv(
                cli_arguments.results_dir / f"{benchmark_name}_adaptive_testing.csv"
            ).assign(benchmark=benchmark_name)
            for benchmark_name in cli_arguments.benchmarks
        ]
    )
    # note (Haoling Pu): pivot, not pivot_table, so a duplicated row raises instead of being averaged.
    kendall_tau_table = adaptive_testing_rows.pivot(
        index=["benchmark", "split", "subset_size", "repeat"],
        columns="method",
        values="kendall_tau",
    )
    if kendall_tau_table.isna().any().any():
        raise ValueError(
            f"missing results for {kendall_tau_table.columns[kendall_tau_table.isna().any()].tolist()}"
        )
    else:
        pass
    minus_random_by_cell = (
        kendall_tau_table.sub(kendall_tau_table["random"], axis=0)
        .drop(columns="random")
        .groupby(level=["benchmark", "split", "subset_size"])
        .mean()
    )
    significance_rows = []
    for (
        benchmark_name,
        split_kind,
        subset_size,
    ), cell_tau in kendall_tau_table.groupby(
        level=["benchmark", "split", "subset_size"]
    ):
        for map_scored_subset in MAP_SCORED_SUBSETS:
            interval_low, interval_high = bootstrap_mean_interval(
                cell_tau["adaptive"] - cell_tau[map_scored_subset],
                seed=cli_arguments.seed,
                purpose=f"{benchmark_name}/{split_kind}/{subset_size}/adaptive_minus_{map_scored_subset}",
            )
            significance_rows.append(
                {
                    "split": split_kind,
                    "reference": map_scored_subset,
                    "adaptive_better": interval_low > 0,
                    "adaptive_worse": interval_high < 0,
                }
            )
    significance_counts = (
        pd.DataFrame(significance_rows)
        .groupby(["split", "reference"])
        .agg(
            cells_adaptive_better=("adaptive_better", "sum"),
            cells_adaptive_worse=("adaptive_worse", "sum"),
            num_cells=("adaptive_better", "size"),
        )
    )
    pd.set_option("display.width", 250)
    logger.info(
        f"{len(cli_arguments.benchmarks)} benchmarks, {len(minus_random_by_cell)} (benchmark, split, k) cells; "
        f"mean minus random per split:\n"
        f"{minus_random_by_cell.groupby(level='split').mean().T.round(3).to_string()}"
    )
    logger.info(
        f"adaptive testing vs a fixed subset scored by MAP ability, cells with the 95 % interval above / below 0:\n"
        f"{significance_counts.to_string()}"
    )


if __name__ == "__main__":
    main()
