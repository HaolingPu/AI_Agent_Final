"""Rank the poster's seven selection methods by their mean Kendall tau over the seven benchmarks, per split.

Reads the CSVs of run_core_loop.py (fixed subsets) and run_adaptive_testing.py (adaptive testing), runs no new experiment.

- Cells: the 23 (benchmark, subset size) pairs of run_core_loop.py, the same on every split, with 20 repeats each. A missing row or
  tau, or a core-loop row outside these cells, stops the script. The adaptive-testing files also have SWE-bench Lite at 200 tasks,
  which is left out. The methods that are in both files must have exactly the same taus.
- Averages: the main one is over the subset sizes of a benchmark, then over the benchmarks, so every benchmark counts the same. Two
  checks: without METR 1.1 (5 test agents), and over the 23 cells (a benchmark with 4 sizes counts a third more than one with 3).
  FINDINGS §3's adaptive-testing table averages 24 cells, so its numbers differ a little.
- A method with several versions (anchor points and adaptive testing, 4 each) is shown by the version with the highest main average
  over the date and the weak-to-strong split. That reads the test results, so it favours these two methods on those two splits, not
  on the random split. Adaptive testing's version starts at the best selection agent, not at the selection mean.
- Not shown: gp-IRT scoring of random, MAP scoring of random, standard IRT and aim higher, aim higher's other headrooms
  (run_frontier_headroom.py), and pilot-then-aim and its baselines. So first means first of these seven, not of every method we
  tested.
- Aim higher's headroom was set before its sweep, but the method was not designed blind: standard IRT's failure under the shift was
  known. The averages and the version rule were set after these taus were known.
- The gap is aim higher's tau minus the other method's with the same repeat number, averaged in the same way, with a 95 % bootstrap
  interval over the 20 repeats. The date and weak-to-strong test agents are fixed, so the intervals are for these agents and
  benchmarks only, with no correction for multiple comparisons. The two splits share 50-100 % of their weak-to-strong test agents
  (all of them on METR 1.1), so they are not independent.
- Compare methods within a split only. Except on METR 1.1's date and weak-to-strong splits, the splits rank different agents. Weak
  to strong sorts the agents by their final scores: it is a stress test, not a real use.

Writes results/method_ranking/ranking.csv.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from subset_eval.intervals import bootstrap_mean_interval

logger = logging.getLogger(__name__)

SUBSET_SIZES_BY_BENCHMARK = {
    "swe_bench_verified": (25, 50, 100, 200),
    "swe_bench_lite": (25, 50, 100),
    "terminal_bench": (10, 20, 40),
    "terminal_bench_4_1_highest_effort": (10, 20, 40),
    "metr_1_0": (10, 20, 40),
    "metr_1_1": (10, 20, 40),
    "multi_swe_bench": (25, 50, 100, 200),
}
SPLIT_KINDS = ("weak_to_strong", "date", "random")
NUM_REPEATS = 20
SHARED_METHODS = ["random", "irt_max_information", "irt_frontier"]
VERSIONS_BY_METHOD = {
    "random": ("random",),
    "stratified": ("stratified",),
    "pass_rate_band": ("pass_rate_band",),
    "anchor_points": (
        "anchor_correctness",
        "anchor_correctness_gp_irt",
        "anchor_irt",
        "anchor_irt_gp_irt",
    ),
    "standard_irt": ("irt_max_information",),
    "aim_higher": ("irt_frontier",),
    "adaptive_testing": (
        "adaptive",
        "adaptive_frontier_prior",
        "adaptive_aim_higher",
        "adaptive_frontier_prior_aim_higher",
    ),
}
CELL_COLUMNS = ["split", "benchmark", "subset_size", "repeat"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=0)
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    expected_index = pd.MultiIndex.from_tuples(
        [
            (split_kind, benchmark_name, subset_size, repeat)
            for split_kind in SPLIT_KINDS
            for benchmark_name, subset_sizes in SUBSET_SIZES_BY_BENCHMARK.items()
            for subset_size in subset_sizes
            for repeat in range(NUM_REPEATS)
        ],
        names=CELL_COLUMNS,
    )
    # note (Haoling Pu): pivot, not pivot_table, so a duplicated row raises instead of being averaged.
    core_loop_tau = pd.concat(
        [
            pd.read_csv(
                cli_arguments.results_dir / f"{benchmark_name}_core_loop.csv"
            ).assign(benchmark=benchmark_name)
            for benchmark_name in SUBSET_SIZES_BY_BENCHMARK
        ]
    ).pivot(index=CELL_COLUMNS, columns="method", values="kendall_tau")
    adaptive_testing_tau = pd.concat(
        [
            pd.read_csv(
                cli_arguments.results_dir
                / "adaptive_testing"
                / f"{benchmark_name}_adaptive_testing.csv"
            ).assign(benchmark=benchmark_name)
            for benchmark_name in SUBSET_SIZES_BY_BENCHMARK
        ]
    ).pivot(index=CELL_COLUMNS, columns="method", values="kendall_tau")
    unexpected_core_loop_rows = core_loop_tau.index.difference(expected_index)
    num_extra_adaptive_rows = len(adaptive_testing_tau.index.difference(expected_index))
    # note (Haoling Pu): reindex turns a row that a file lacks into NaN, so the check below also sees rows missing for every method.
    core_loop_tau = core_loop_tau.reindex(expected_index)
    adaptive_testing_tau = adaptive_testing_tau.reindex(expected_index)
    if len(unexpected_core_loop_rows) > 0:
        raise ValueError(
            f"core-loop rows outside the expected cells: {unexpected_core_loop_rows.tolist()[:5]}"
        )
    elif core_loop_tau.isna().any(axis=None) or adaptive_testing_tau.isna().any(
        axis=None
    ):
        raise ValueError("a core-loop or adaptive-testing tau is missing")
    elif not core_loop_tau[SHARED_METHODS].equals(adaptive_testing_tau[SHARED_METHODS]):
        raise ValueError("a method in both files has different taus")
    else:
        logger.info(
            f"{len(expected_index)} (split, benchmark, subset size, repeat) rows are complete in both files; "
            f"{num_extra_adaptive_rows} other adaptive-testing rows are left out"
        )
    kendall_tau_table = core_loop_tau.join(
        adaptive_testing_tau.drop(columns=SHARED_METHODS)
    )

    per_benchmark_tau = kendall_tau_table.groupby(
        level=["split", "benchmark", "repeat"]
    ).mean()
    # note (Haoling Pu): one row per (split, repeat) in every average; the first one is the main one.
    per_repeat_tau_by_average = {
        "every benchmark counts the same": per_benchmark_tau.groupby(
            level=["split", "repeat"]
        ).mean(),
        "without METR 1.1": per_benchmark_tau.drop(index="metr_1_1", level="benchmark")
        .groupby(level=["split", "repeat"])
        .mean(),
        "every cell counts the same": kendall_tau_table.groupby(
            level=["split", "repeat"]
        ).mean(),
    }
    main_mean_tau = (
        per_repeat_tau_by_average["every benchmark counts the same"]
        .groupby(level="split")
        .mean()
    )
    version_score = main_mean_tau.loc[["date", "weak_to_strong"]].mean()
    shown_version_by_method = {
        method: version_score[list(versions)].idxmax()
        for method, versions in VERSIONS_BY_METHOD.items()
    }

    rows = []
    for average_name, per_repeat_tau in per_repeat_tau_by_average.items():
        for split_kind in SPLIT_KINDS:
            split_tau = per_repeat_tau.loc[split_kind]
            for method, shown_version in shown_version_by_method.items():
                if method == "aim_higher":
                    mean_gap, gap_low, gap_high = None, None, None
                else:
                    per_repeat_gap = (
                        split_tau[shown_version_by_method["aim_higher"]]
                        - split_tau[shown_version]
                    )
                    mean_gap = per_repeat_gap.mean()
                    # note (Haoling Pu): one random stream per split and version, so the three averages resample the same repeats.
                    gap_low, gap_high = bootstrap_mean_interval(
                        per_repeat_gap,
                        seed=cli_arguments.seed,
                        purpose=f"method_ranking/{split_kind}/{shown_version}",
                    )
                rows.append(
                    {
                        "average": average_name,
                        "split": split_kind,
                        "method": method,
                        "shown_version": shown_version,
                        "mean_tau": split_tau[shown_version].mean(),
                        "aim_higher_minus_method": mean_gap,
                        "gap_low": gap_low,
                        "gap_high": gap_high,
                    }
                )
    ranking = pd.DataFrame(rows).sort_values(
        ["average", "split", "mean_tau"], ascending=[True, True, False]
    )

    output_dir = cli_arguments.results_dir / "method_ranking"
    output_dir.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(output_dir / "ranking.csv", index=False)
    all_versions = [
        version for versions in VERSIONS_BY_METHOD.values() for version in versions
    ]
    logger.info("\nEvery version, main average:")
    logger.info(
        main_mean_tau[all_versions]
        .T.assign(version_score=version_score[all_versions])
        .round(3)
        .to_string()
    )
    logger.info(
        "\nOne version per method, highest mean tau first within each average and split:"
    )
    logger.info(ranking.round(3).to_string(index=False))
    logger.info("\nMean tau per benchmark:")
    logger.info(
        per_benchmark_tau[list(shown_version_by_method.values())]
        .groupby(level=["split", "benchmark"])
        .mean()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
