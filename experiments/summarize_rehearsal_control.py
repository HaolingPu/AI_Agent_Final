"""Read run_rehearsal_control.py: does the date rehearsal look worse than one where the agents do not change?

Rules, written before any control result was seen and tightened by an independent review, also before any was seen. The date results
they are compared with were already known. Main setting: irt_frontier at tau 0.8.

1. In each world, the rehearsed size is the smallest enough size in the rehearsal and the needed size is the smallest enough size on
   the real test agents (smallest_sufficient_size, the definition of summarize_subset_size.py). The rehearsal picks too few tasks,
   exactly enough or too many. A rehearsal that asks for the full benchmark never picks too few; its share is also reported.
2. Count reading: each benchmark's share of worlds with too few tasks, averaged with equal weight, against the date split's 3 of 7
   benchmarks (3 of 6 without METR 1.1). At most 1/7, with at most 1/7 full-benchmark picks: misses are rare without a change, so the
   date misses are probably mostly about the agents changing. At least 2/7: misses are also common without a change, so their number
   does not show that the change matters. Anything else: inconclusive. Without a change the rehearsal and the test agents are drawn
   the same way, so either size can come out smaller. Apart from ties, too few is then expected in roughly half of the worlds, and
   "at least 2/7" is the likely answer even if the change does matter. It must not be read as "the change does not matter".
3. Drop reading, which adds how large the miss is: how far tau at the rehearsed size falls from the rehearsal to the real test agents. Each
   benchmark's date drop is placed among its control worlds' drops: the share of worlds that fall less, with ties counting half. It
   uses only worlds whose rehearsal picks a subset. A benchmark counts if its date rehearsal picks a subset and at least
   MIN_WORLDS_WITH_DROP worlds do; fewer than MIN_BENCHMARKS_WITH_DROP such benchmarks is inconclusive. The equal-weight mean of the
   shares is about 0.5 if the date split is nothing special. At least UNUSUAL_DROP_SHARE: the date drop is unusually large, a hint
   that the change makes rehearsals too optimistic. Below it: no clear sign, which is not evidence that the change has no effect.
   Limits: the date drops could already be computed when the threshold was set (the control drops could not). If the date split is
   nothing special, simulated ranks among 20 worlds (no ties) reach the threshold both with and without METR 1.1 in 3.4 % of cases
   when the benchmarks are independent and in 9.3 % when the benchmarks of a family share one rank. On three benchmarks the date
   drop is at or below 0 (Terminal-Bench 2.0 -0.012, METR 1.0 -0.018, METR 1.1 0.000), which makes the threshold hard to reach even
   if the change matters on the others.
4. Each reading must give the same answer with all 7 benchmarks and without METR 1.1 (5 test agents); otherwise it is inconclusive.
   With this few benchmarks from 4 families and no significance test, both readings are hints, not proof of a cause. irt_frontier
   also fits the two kinds of split differently (see run_rehearsal_control.py).
5. Also reported, not used for either reading: the other methods and the 0.9 target.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from subset_eval.metrics import SCORE_DECIMALS
from subset_eval.subset_size import SUBSET_SIZES, rehearsal_outcome

logger = logging.getLogger(__name__)

BENCHMARK_NAMES = (
    "swe_bench_verified",
    "swe_bench_lite",
    "terminal_bench",
    "terminal_bench_4_1_highest_effort",
    "metr_1_0",
    "metr_1_1",
    "multi_swe_bench",
)
BENCHMARK_GROUPS = {
    "all 7 benchmarks": BENCHMARK_NAMES,
    "without METR 1.1": tuple(name for name in BENCHMARK_NAMES if name != "metr_1_1"),
}
COMPARED_METHODS = ("random", "irt_max_information", "irt_frontier")
TARGET_TAUS = (0.8, 0.9)
NUM_WORLDS = 20
NUM_REPEATS = 20
MAIN_METHOD = "irt_frontier"
MAIN_TARGET_TAU = 0.8
LARGEST_RARE_SHARE = round(1 / 7, SCORE_DECIMALS)
SMALLEST_COMMON_SHARE = round(2 / 7, SCORE_DECIMALS)
MIN_WORLDS_WITH_DROP = 10
MIN_BENCHMARKS_WITH_DROP = 5
UNUSUAL_DROP_SHARE = 0.7


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    control_dir = cli_arguments.results_dir / "rehearsal_control"
    subset_size_dir = cli_arguments.results_dir / "subset_size"

    chosen_sizes = pd.read_csv(subset_size_dir / "chosen_size.csv")
    world_rows = []
    date_rows = []
    for benchmark_name in BENCHMARK_NAMES:
        control = pd.read_csv(control_dir / f"{benchmark_name}.csv")
        subset_size_results = pd.read_csv(subset_size_dir / f"{benchmark_name}.csv")
        date_results = subset_size_results[subset_size_results["split"] == "date"]
        num_tasks = int(date_results["num_tasks"].iloc[0])
        # note (Haoling Pu): every (world, stage, repeat, method, size) row must be there exactly once, so a partial run stops here instead of giving a verdict.
        expected_rows = pd.MultiIndex.from_product(
            [
                range(NUM_WORLDS),
                ("test", "rehearsal"),
                range(NUM_REPEATS),
                COMPARED_METHODS,
                [size for size in SUBSET_SIZES if size < num_tasks],
            ],
            names=["world", "stage", "repeat", "method", "subset_size"],
        )
        control_rows = pd.MultiIndex.from_frame(control[expected_rows.names])
        group_size_columns = ["num_selection_agents", "num_ranked_agents"]
        control_group_sizes = control.groupby("stage")[group_size_columns].agg(
            ["min", "max"]
        )
        date_group_sizes = date_results.groupby("stage")[group_size_columns].agg(
            ["min", "max"]
        )
        if (
            len(control_rows) != len(expected_rows)
            or not control_rows.is_unique
            or not control_rows.isin(expected_rows).all()
            or control["kendall_tau"].isna().any()
            or not (control["num_tasks"] == num_tasks).all()
            or not control_group_sizes.equals(date_group_sizes)
        ):
            raise ValueError(
                f"{benchmark_name}: the control run is incomplete, or its tasks or group sizes differ from the date split's"
            )
        else:
            pass
        # note (Haoling Pu): rounded, so a mean that equals a target exactly is not read as just below it.
        control_mean_tau = (
            control.groupby(["world", "stage", "method", "subset_size"])["kendall_tau"]
            .mean()
            .round(SCORE_DECIMALS)
        )
        date_mean_tau = (
            date_results.groupby(["stage", "method", "subset_size"])["kendall_tau"]
            .mean()
            .round(SCORE_DECIMALS)
        )
        for target_tau in TARGET_TAUS:
            for method in COMPARED_METHODS:
                row_labels = {
                    "benchmark": benchmark_name,
                    "target_tau": target_tau,
                    "method": method,
                }
                date_outcome = rehearsal_outcome(
                    date_mean_tau.loc["rehearsal", method],
                    date_mean_tau.loc["test", method],
                    target_tau=target_tau,
                    num_tasks=num_tasks,
                )
                published = chosen_sizes[
                    (chosen_sizes["benchmark"] == benchmark_name)
                    & (chosen_sizes["split"] == "date")
                    & (chosen_sizes["target_tau"] == target_tau)
                    & (chosen_sizes["size_rule"] == "rehearsed")
                    & (chosen_sizes["method_rule"] == method)
                ]
                if (
                    len(published) != 1
                    or published["chosen_size"].item() != date_outcome["rehearsed_size"]
                    or published["needed_size"].item() != date_outcome["needed_size"]
                ):
                    raise ValueError(
                        f"{benchmark_name}, {method}, {target_tau}: the date sizes differ from chosen_size.csv"
                    )
                else:
                    date_rows.append({**row_labels, **date_outcome})
                for world in range(NUM_WORLDS):
                    world_rows.append(
                        {
                            **row_labels,
                            "world": world,
                            **rehearsal_outcome(
                                control_mean_tau.loc[world, "rehearsal", method],
                                control_mean_tau.loc[world, "test", method],
                                target_tau=target_tau,
                                num_tasks=num_tasks,
                            ),
                        }
                    )
    logger.info(
        "Every control run is complete with the date split's group sizes, and the date sizes equal chosen_size.csv's."
    )
    worlds = pd.DataFrame(world_rows)
    date = pd.DataFrame(date_rows)
    worlds.to_csv(control_dir / "worlds.csv", index=False)

    label_columns = ["benchmark", "target_tau", "method"]
    benchmark_rows = []
    for row_labels, benchmark_worlds in worlds.groupby(label_columns):
        date_row = date[(date[label_columns] == list(row_labels)).all(axis=1)].iloc[0]
        control_drops = benchmark_worlds["tau_drop"].dropna()
        # note (Haoling Pu): rounded, so equal drops are ties; a tie counts half.
        drop_differences = (control_drops - date_row["tau_drop"]).round(SCORE_DECIMALS)
        is_drop_counted = (
            pd.notna(date_row["tau_drop"])
            and len(control_drops) >= MIN_WORLDS_WITH_DROP
        )
        if is_drop_counted:
            share_falling_less = (drop_differences < 0.0).mean() + (
                drop_differences == 0.0
            ).mean() / 2
        else:
            share_falling_less = float("nan")
        benchmark_rows.append(
            {
                **dict(zip(label_columns, row_labels, strict=True)),
                "control_too_few": benchmark_worlds["is_too_few"].mean(),
                "control_too_many": benchmark_worlds["is_too_many"].mean(),
                "control_full_benchmark": benchmark_worlds["is_full_benchmark"].mean(),
                "num_worlds_with_drop": len(control_drops),
                "control_mean_drop": control_drops.mean(),
                "date_is_too_few": date_row["is_too_few"],
                "date_rehearsed_size": date_row["rehearsed_size"],
                "date_needed_size": date_row["needed_size"],
                "date_drop": date_row["tau_drop"],
                "share_of_worlds_falling_less_than_date": share_falling_less,
            }
        )
    by_benchmark = pd.DataFrame(benchmark_rows)
    by_benchmark.to_csv(control_dir / "by_benchmark.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    count_readings = []
    drop_readings = []
    for group_name, benchmark_names in BENCHMARK_GROUPS.items():
        summary = (
            by_benchmark[by_benchmark["benchmark"].isin(benchmark_names)]
            .groupby(["target_tau", "method"])
            .agg(
                num_benchmarks=("benchmark", "size"),
                date_num_too_few=("date_is_too_few", "sum"),
                control_too_few=("control_too_few", "mean"),
                control_too_many=("control_too_many", "mean"),
                control_full_benchmark=("control_full_benchmark", "mean"),
                num_benchmarks_with_drop=(
                    "share_of_worlds_falling_less_than_date",
                    "count",
                ),
                share_of_worlds_falling_less_than_date=(
                    "share_of_worlds_falling_less_than_date",
                    "mean",
                ),
            )
            .round(SCORE_DECIMALS)
        )
        # note (Haoling Pu): the rest of the worlds needed exactly the rehearsed size.
        summary.insert(
            4,
            "control_exactly_enough",
            1.0 - summary["control_too_few"] - summary["control_too_many"],
        )
        logger.info(f"\nRehearsal against the real test agents, {group_name}:")
        logger.info(summary.round(3).to_string())

        main_summary = summary.loc[(MAIN_TARGET_TAU, MAIN_METHOD)]
        if (
            main_summary["control_too_few"] <= LARGEST_RARE_SHARE
            and main_summary["control_full_benchmark"] <= LARGEST_RARE_SHARE
        ):
            count_readings.append(
                "misses are rare without a change, so the date misses are probably mostly about the agents changing"
            )
        elif main_summary["control_too_few"] >= SMALLEST_COMMON_SHARE:
            count_readings.append(
                "misses are also common without a change, so their number does not show that the change matters"
            )
        else:
            count_readings.append("inconclusive")
        if main_summary["num_benchmarks_with_drop"] < MIN_BENCHMARKS_WITH_DROP:
            drop_readings.append("inconclusive: too few benchmarks have a drop")
        elif (
            main_summary["share_of_worlds_falling_less_than_date"] >= UNUSUAL_DROP_SHARE
        ):
            drop_readings.append(
                "the date drop is unusually large, a hint that the change makes rehearsals too optimistic"
            )
        else:
            drop_readings.append(
                "no clear sign that the date drop is unusually large (not evidence that the change has no effect)"
            )
        logger.info(f"Count reading: {count_readings[-1]}")
        logger.info(f"Drop reading: {drop_readings[-1]}")

    logger.info(f"\n{MAIN_METHOD} at tau {MAIN_TARGET_TAU}, per benchmark:")
    logger.info(
        by_benchmark[
            (by_benchmark["method"] == MAIN_METHOD)
            & (by_benchmark["target_tau"] == MAIN_TARGET_TAU)
        ]
        .drop(columns=["target_tau", "method"])
        .round(3)
        .to_string(index=False)
    )
    for reading_name, readings in (
        ("count", count_readings),
        ("drop", drop_readings),
    ):
        if len(set(readings)) == 1:
            conclusion = readings[0]
        else:
            conclusion = "inconclusive (the answer changes without METR 1.1)"
        logger.info(f"\nConclusion from the {reading_name}: {conclusion}")


if __name__ == "__main__":
    main()
