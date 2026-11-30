"""How many tasks are enough, and can the selection agents alone tell? Reads run_subset_size.py's CSVs.

A size is enough for a target when the mean tau over the repeats reaches the target at that size and at every larger size on the
grid. If no subset on the grid is enough, the size is the full benchmark (tau 1 by definition), which only says "more than the
largest size on the grid"; likewise the smallest size on the grid means "at most that size".

Written before any rehearsal result or new subset size was seen, but after the core loop's test results at 3-4 sizes per
benchmark, which also guided the choice of the three methods:

1. Needed size: the smallest size that is enough on the test agents (hindsight, it reads them), for tau 0.8 and tau 0.9.
2. Rehearsed size: the smallest size that is enough in the rehearsal, then checked on the test agents with the same definition.
3. Rehearsed method and size: the method with the smallest rehearsed size, a tie going to the higher rehearsal tau at that size.

Changed after the first results were seen: rule 1 lost a third target (the noise ceiling's low end), because for random subsets
its size mostly follows from the definition, and rule 2's check became the full definition of enough instead of the mean tau at
the rehearsed size alone. That turns one of the 84 method cells, and its copy under rule 3, from enough to not enough.

Also added after seeing those results, so post hoc and without a held-out check: twice the rehearsed size, rounded up to the next size
on the grid, and a baseline that needs no rehearsal, the first size on the grid that is at least half of the tasks. A full
benchmark always reaches its target, so it is counted apart from the subsets that reach it.

Read with care:
- tau reaches 1 at the full benchmark because the subset then is the reference. A target above the noise ceiling's high end asks
  for more agreement than a resample of the full benchmark's own tasks usually gives; needed_size.csv marks those cells.
- METR 1.1 ranks 5 test agents and rehearses on 4, and its date and weak-to-strong splits have the same agents; the chosen-size
  summary is also printed without it.
- The date and weak-to-strong test agents are fixed, so the gap intervals leave out uncertainty about new agents, and there is no
  correction for multiple comparisons. The cells are not independent either: the two splits share many test agents.

It also writes each IRT method's tau minus random's on the same repeat, per size, with the 95 % bootstrap interval of FINDINGS §3.
Every test-stage tau and noise ceiling at a core-loop size must equal run_core_loop.py's exactly; a mismatch stops the script.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from subset_eval.intervals import bootstrap_mean_interval
from subset_eval.metrics import SCORE_DECIMALS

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
COMPARED_METHODS = ("random", "irt_max_information", "irt_frontier")
TARGET_TAUS = (0.8, 0.9)


def smallest_sufficient_size(
    mean_tau_by_size: pd.Series, *, target_tau: float, num_tasks: int
) -> int:
    """Smallest size whose mean tau, and that of every larger size, reaches the target; num_tasks if none does."""
    sizes = mean_tau_by_size.index.to_numpy()
    sizes_below_target = sizes[mean_tau_by_size.to_numpy() < target_tau]
    if len(sizes_below_target) == 0:
        return int(sizes[0])
    elif sizes_below_target[-1] == sizes[-1]:
        return num_tasks
    else:
        return int(sizes[sizes > sizes_below_target[-1]][0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=0)
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    subset_size_dir = cli_arguments.results_dir / "subset_size"

    needed_rows = []
    chosen_rows = []
    gap_rows = []
    for benchmark_name in BENCHMARK_NAMES:
        results = pd.read_csv(subset_size_dir / f"{benchmark_name}.csv")
        num_tasks = int(results["num_tasks"].iloc[0])
        test_results = results[results["stage"] == "test"]

        core_loop = pd.read_csv(
            cli_arguments.results_dir / f"{benchmark_name}_core_loop.csv"
        )
        core_loop = core_loop[core_loop["method"].isin(COMPARED_METHODS)]
        shared_rows = test_results.merge(
            core_loop,
            on=["split", "repeat", "method", "subset_size"],
            suffixes=("", "_core_loop"),
        )
        is_same_as_core_loop = all(
            (shared_rows[column] == shared_rows[f"{column}_core_loop"]).all()
            for column in ("kendall_tau", "ceiling_low", "ceiling_high")
        )
        if len(shared_rows) != len(core_loop) or not is_same_as_core_loop:
            raise ValueError(
                f"{benchmark_name}: the test stage differs from the core loop"
            )
        else:
            logger.info(
                f"{benchmark_name}: {len(shared_rows)} test-stage taus and ceilings equal the core loop's"
            )

        tau_by_repeat = test_results.pivot_table(
            index=["split", "subset_size", "repeat"],
            columns="method",
            values="kendall_tau",
        )
        for (split_kind, subset_size), size_tau in tau_by_repeat.groupby(
            level=["split", "subset_size"]
        ):
            for selection_method in ("irt_max_information", "irt_frontier"):
                per_repeat_gap = size_tau[selection_method] - size_tau["random"]
                # note (Haoling Pu): the purpose string of the FINDINGS §3 intervals, so a size both tables show has one interval.
                low, high = bootstrap_mean_interval(
                    per_repeat_gap,
                    seed=cli_arguments.seed,
                    purpose=f"{benchmark_name}/{split_kind}/{subset_size}/{selection_method}",
                )
                gap_rows.append(
                    {
                        "benchmark": benchmark_name,
                        "num_tasks": num_tasks,
                        "split": split_kind,
                        "subset_size": subset_size,
                        "method": selection_method,
                        "gap_to_random": per_repeat_gap.mean(),
                        "gap_low": low,
                        "gap_high": high,
                    }
                )

        # note (Haoling Pu): rounded, so a mean that equals a target exactly is not read as just below it.
        mean_tau = (
            results.groupby(["split", "stage", "method", "subset_size"])["kendall_tau"]
            .mean()
            .round(SCORE_DECIMALS)
        )
        mean_ceiling = test_results.groupby("split")[
            ["ceiling_low", "ceiling_high"]
        ].mean()
        for split_kind in ("random", "date", "weak_to_strong"):
            for target_tau in TARGET_TAUS:
                for selection_method in COMPARED_METHODS:
                    needed_size = smallest_sufficient_size(
                        mean_tau.loc[split_kind, "test", selection_method],
                        target_tau=target_tau,
                        num_tasks=num_tasks,
                    )
                    needed_rows.append(
                        {
                            "benchmark": benchmark_name,
                            "num_tasks": num_tasks,
                            "split": split_kind,
                            "target_tau": target_tau,
                            "ceiling_low": mean_ceiling.loc[split_kind, "ceiling_low"],
                            "ceiling_high": mean_ceiling.loc[
                                split_kind, "ceiling_high"
                            ],
                            "target_above_ceiling": target_tau
                            > mean_ceiling.loc[split_kind, "ceiling_high"],
                            "method": selection_method,
                            "needed_size": needed_size,
                            "needed_share": needed_size / num_tasks,
                        }
                    )

        for split_kind in ("date", "weak_to_strong"):
            for target_tau in TARGET_TAUS:
                rehearsed_row_by_method = {}
                rehearsal_tau_by_method = {}
                for selection_method in COMPARED_METHODS:
                    rehearsal_tau = mean_tau.loc[
                        split_kind, "rehearsal", selection_method
                    ]
                    test_tau = mean_tau.loc[split_kind, "test", selection_method]
                    sizes = rehearsal_tau.index
                    rehearsed_size = smallest_sufficient_size(
                        rehearsal_tau, target_tau=target_tau, num_tasks=num_tasks
                    )
                    needed_size = smallest_sufficient_size(
                        test_tau, target_tau=target_tau, num_tasks=num_tasks
                    )
                    if rehearsed_size == num_tasks:
                        rehearsal_tau_by_method[selection_method] = 1.0
                    else:
                        rehearsal_tau_by_method[selection_method] = rehearsal_tau.loc[
                            rehearsed_size
                        ]
                    chosen_size_by_rule = {
                        "rehearsed": rehearsed_size,
                        "post hoc: doubled": int(
                            min(sizes[sizes >= 2 * rehearsed_size], default=num_tasks)
                        ),
                        "post hoc: half of tasks": int(
                            min(sizes[sizes >= num_tasks / 2], default=num_tasks)
                        ),
                    }
                    for size_rule, chosen_size in chosen_size_by_rule.items():
                        if chosen_size == num_tasks:
                            test_tau_at_size = 1.0
                            share_of_repeats_at_target = 1.0
                        else:
                            test_tau_at_size = test_tau.loc[chosen_size]
                            # note (Haoling Pu): someone who freezes one subset gets one repeat, not the mean of 20, so this share says how often a single subset reaches the target.
                            share_of_repeats_at_target = (
                                tau_by_repeat.loc[
                                    (split_kind, chosen_size), selection_method
                                ].round(SCORE_DECIMALS)
                                >= target_tau
                            ).mean()
                        chosen_row = {
                            "benchmark": benchmark_name,
                            "num_tasks": num_tasks,
                            "split": split_kind,
                            "target_tau": target_tau,
                            "size_rule": size_rule,
                            "method_rule": selection_method,
                            "method": selection_method,
                            "chosen_size": chosen_size,
                            "chosen_share": chosen_size / num_tasks,
                            "is_full_benchmark": chosen_size == num_tasks,
                            "needed_size": needed_size,
                            "test_tau": test_tau_at_size,
                            "share_of_repeats_at_target": share_of_repeats_at_target,
                            "is_enough": chosen_size >= needed_size,
                        }
                        chosen_rows.append(chosen_row)
                        if size_rule == "rehearsed":
                            rehearsed_row_by_method[selection_method] = chosen_row
                        else:
                            pass
                rehearsed_method = min(
                    COMPARED_METHODS,
                    key=lambda method: (
                        rehearsed_row_by_method[method]["chosen_size"],
                        -rehearsal_tau_by_method[method],
                    ),
                )
                chosen_rows.append(
                    {
                        **rehearsed_row_by_method[rehearsed_method],
                        "method_rule": "rehearsed method",
                    }
                )

    needed = pd.DataFrame(needed_rows)
    chosen = pd.DataFrame(chosen_rows)
    chosen["is_enough_subset"] = chosen["is_enough"] & ~chosen["is_full_benchmark"]
    needed.to_csv(subset_size_dir / "needed_size.csv", index=False)
    chosen.to_csv(subset_size_dir / "chosen_size.csv", index=False)
    pd.DataFrame(gap_rows).to_csv(subset_size_dir / "gap_by_size.csv", index=False)

    logger.info(
        "\nSize needed on the test agents (hindsight; num_tasks = more than the largest grid size):"
    )
    logger.info(
        needed.pivot(
            index=[
                "target_tau",
                "split",
                "benchmark",
                "num_tasks",
                "ceiling_low",
                "ceiling_high",
                "target_above_ceiling",
            ],
            columns="method",
            values="needed_size",
        )[list(COMPARED_METHODS)]
        .reset_index()
        .round(2)
        .to_string(index=False)
    )
    logger.info("\nShare of the tasks needed, over the benchmarks:")
    logger.info(
        needed.groupby(["target_tau", "split", "method"])["needed_share"]
        .agg(["median", "min", "max"])
        .round(2)
        .to_string()
    )
    for summary_name, summary_rows in (
        ("all 7 benchmarks", chosen),
        ("without METR 1.1", chosen[chosen["benchmark"] != "metr_1_1"]),
    ):
        logger.info(f"\nChosen size checked on the test agents, {summary_name}:")
        logger.info(
            summary_rows.groupby(["split", "target_tau", "method_rule", "size_rule"])
            .agg(
                num_benchmarks=("benchmark", "size"),
                num_full_benchmark=("is_full_benchmark", "sum"),
                num_enough_subset=("is_enough_subset", "sum"),
                median_share=("chosen_share", "median"),
                worst_test_tau=("test_tau", "min"),
                mean_share_of_repeats_at_target=("share_of_repeats_at_target", "mean"),
            )
            .round(2)
            .to_string()
        )


if __name__ == "__main__":
    main()
