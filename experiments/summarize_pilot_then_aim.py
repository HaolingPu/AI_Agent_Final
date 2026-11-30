"""Judge run_pilot_then_aim.py by rules written before any pilot or hedge result on a real benchmark was seen.

The random, irt_max_information and irt_frontier rows must equal run_adaptive_testing.py's, otherwise the script stops; its
adaptive-testing rows then come from the same splits and repeats and are compared directly.

How a method is scored: within a repeat, its mean tau over the benchmark's subset sizes minus a reference method's, averaged over the
20 repeats, is the benchmark's gap. A split's gap weighs every benchmark equally. A benchmark is a clear win (loss) when the 95 %
bootstrap interval of the per-repeat gap is above (below) 0. Every rule is checked with all 7 benchmarks and without METR 1.1, which
ranks only 5 test agents, and holds only if it holds both ways. TIE_MARGIN is 0.02 tau, about 1 of 100 pairs when there are no ties.

1. Better than random: on each split the mean gap to random is above 0, with more clear wins than clear losses.
2. Close to each split's specialist (random split: irt_max_information; date and weak-to-strong: irt_frontier): on each split the
   mean gap to it is at least -TIE_MARGIN.
3. The pilot helps: against each baseline without pilot results, hedged and aim_without_pilot, the method's worst split (the lowest of its
   three mean gaps to random) is at least TIE_MARGIN above the baseline's, and on every split its mean gap to the baseline is at
   least -TIE_MARGIN. By design, this asks for a better worst split without losing more than TIE_MARGIN on any split, so a gain on
   the other splits alone does not pass. Every split's gap to both baselines is printed. Only the comparison with aim_without_pilot
   says what the pilot results add; the one with hedged says whether the whole method is worth it over a simpler one.

Success means rules 1, 2 and 3. If 1 and 2 hold but 3 does not, the method is not shown to beat the baselines named in the
conclusion. If 1 or 2 fails, the method fails. Unless the method succeeds, a baseline without pilot results that passes rules 1 and
2 is recommended (hedged first, because it is simpler); if neither passes, none of the three is recommended, on purpose even when the
method itself passes rules 1 and 2. The stricter rule 3 and these outcomes come from an independent review
before any real result was seen; the first version compared only the worst split, and only with hedged.

Adaptive testing is not part of success. Worst splits are compared the same way: at least TIE_MARGIN above is a win, at least
TIE_MARGIN below is a loss, anything else (or different answers with and without METR 1.1) is a tie. The main opponent is
adaptive_frontier_prior (prior at the best selection agent), the most even version in the earlier results; only a win may be
described as better than adaptive testing.

The main setting is pilot_then_aim. Rules 1-3 are also shown for the sensitivity settings and rules 1-2 for the other methods, to
read how stable the answer is; they never replace the main setting. irt_discrimination is for reference only. oracle_aim reads the
test agents' full results: a diagnostic, not a method.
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
BENCHMARK_GROUPS = {
    "all 7 benchmarks": BENCHMARK_NAMES,
    "without METR 1.1": tuple(name for name in BENCHMARK_NAMES if name != "metr_1_1"),
}
REPRODUCED_METHODS = ("random", "irt_max_information", "irt_frontier")
PILOT_METHODS = (
    "pilot_then_aim",
    "pilot_then_aim_share_1_8",
    "pilot_then_aim_share_1_2",
    "pilot_then_aim_few_agents",
)
# note (Haoling Pu): the simpler one first, because it is the one recommended when both pass.
NO_PILOT_BASELINES = ("hedged", "aim_without_pilot")
ADAPTIVE_METHODS = ("adaptive_frontier_prior", "adaptive")
JUDGED_METHODS = (
    *PILOT_METHODS,
    *NO_PILOT_BASELINES,
    "irt_max_information",
    "irt_frontier",
    "irt_discrimination",
    *ADAPTIVE_METHODS,
    "oracle_aim",
)
SPECIALIST_BY_SPLIT = {
    "random": "irt_max_information",
    "date": "irt_frontier",
    "weak_to_strong": "irt_frontier",
}
TIE_MARGIN = 0.02


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=0)
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pilot_dir = cli_arguments.results_dir / "pilot_then_aim"

    row_keys = ["split", "repeat", "method", "subset_size"]
    tau_tables = []
    for benchmark_name in BENCHMARK_NAMES:
        pilot_rows = pd.read_csv(pilot_dir / f"{benchmark_name}.csv")
        adaptive_rows = pd.read_csv(
            cli_arguments.results_dir
            / "adaptive_testing"
            / f"{benchmark_name}_adaptive_testing.csv"
        )
        reproduced_rows = pilot_rows[pilot_rows["method"].isin(REPRODUCED_METHODS)]
        reference_rows = adaptive_rows[adaptive_rows["method"].isin(REPRODUCED_METHODS)]
        shared_rows = reproduced_rows.merge(
            reference_rows, on=row_keys, suffixes=("", "_reference")
        )
        if (
            len(shared_rows) != len(reproduced_rows)
            or len(shared_rows) != len(reference_rows)
            or not (
                shared_rows["kendall_tau"] == shared_rows["kendall_tau_reference"]
            ).all()
        ):
            raise ValueError(
                f"{benchmark_name}: the shared rows differ from run_adaptive_testing.py's"
            )
        else:
            logger.info(
                f"{benchmark_name}: {len(shared_rows)} shared taus equal run_adaptive_testing.py's"
            )
        tau_tables.append(
            pd.concat(
                [
                    pilot_rows,
                    adaptive_rows[adaptive_rows["method"].isin(ADAPTIVE_METHODS)],
                ]
            ).assign(benchmark=benchmark_name)
        )
    # note (Haoling Pu): pivot, not pivot_table, so a duplicated row raises instead of being averaged.
    tau_by_size = pd.concat(tau_tables).pivot(
        index=["benchmark", "split", "repeat", "subset_size"],
        columns="method",
        values="kendall_tau",
    )
    if tau_by_size.isna().any().any():
        raise ValueError(
            f"missing results for {tau_by_size.columns[tau_by_size.isna().any()].tolist()}"
        )
    else:
        pass
    tau_by_repeat = tau_by_size.groupby(level=["benchmark", "split", "repeat"]).mean()

    gap_rows = []
    for (benchmark_name, split_kind), repeat_tau in tau_by_repeat.groupby(
        level=["benchmark", "split"]
    ):
        for method in JUDGED_METHODS:
            for reference in (
                "random",
                SPECIALIST_BY_SPLIT[split_kind],
                *NO_PILOT_BASELINES,
            ):
                per_repeat_gap = repeat_tau[method] - repeat_tau[reference]
                low, high = bootstrap_mean_interval(
                    per_repeat_gap,
                    seed=cli_arguments.seed,
                    purpose=f"pilot_then_aim/{benchmark_name}/{split_kind}/{method}_minus_{reference}",
                )
                gap_rows.append(
                    {
                        "benchmark": benchmark_name,
                        "split": split_kind,
                        "method": method,
                        "reference": reference,
                        "gap": per_repeat_gap.mean(),
                        "gap_low": low,
                        "gap_high": high,
                        # note (Haoling Pu): rounded, so float noise around an interval end of exactly 0 is not read as a win or a loss.
                        "is_clear_win": round(low, SCORE_DECIMALS) > 0.0,
                        "is_clear_loss": round(high, SCORE_DECIMALS) < 0.0,
                    }
                )
    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv(pilot_dir / "gap_by_benchmark.csv", index=False)

    split_rows = []
    worst_split_gap_by_group = {}
    for group_name, benchmark_names in BENCHMARK_GROUPS.items():
        group_gaps = gaps[gaps["benchmark"].isin(benchmark_names)]
        # note (Haoling Pu): rounded, so a mean exactly on a threshold is not read as just below it.
        split_summary = (
            group_gaps.groupby(["split", "method", "reference"])
            .agg(
                mean_gap=("gap", "mean"),
                num_clear_wins=("is_clear_win", "sum"),
                num_clear_losses=("is_clear_loss", "sum"),
            )
            .round(SCORE_DECIMALS)
        )
        split_rows.append(
            split_summary.reset_index().assign(benchmark_group=group_name)
        )
        worst_split_gap_by_group[group_name] = (
            split_summary.xs("random", level="reference")["mean_gap"]
            .groupby(level="method")
            .min()
        )
    by_split = pd.concat(split_rows)
    by_split.to_csv(pilot_dir / "gap_by_split.csv", index=False)

    split_gaps = by_split.set_index(["benchmark_group", "method", "reference", "split"])
    verdict_rows = []
    for method in JUDGED_METHODS:
        verdict_row: dict[str, str | float] = {"method": method}
        random_gaps = split_gaps.loc[
            [
                (group_name, method, "random", split_kind)
                for group_name in BENCHMARK_GROUPS
                for split_kind in SPECIALIST_BY_SPLIT
            ]
        ]
        specialist_gaps = split_gaps.loc[
            [
                (group_name, method, specialist, split_kind)
                for group_name in BENCHMARK_GROUPS
                for split_kind, specialist in SPECIALIST_BY_SPLIT.items()
            ]
        ]
        verdict_row["1 better than random"] = bool(
            (
                (random_gaps["mean_gap"] > 0.0)
                & (random_gaps["num_clear_wins"] > random_gaps["num_clear_losses"])
            ).all()
        )
        verdict_row["2 near the specialist"] = bool(
            (specialist_gaps["mean_gap"] >= -TIE_MARGIN).all()
        )
        for baseline in NO_PILOT_BASELINES:
            if method in PILOT_METHODS:
                baseline_gaps = split_gaps.loc[
                    [
                        (group_name, method, baseline, split_kind)
                        for group_name in BENCHMARK_GROUPS
                        for split_kind in SPECIALIST_BY_SPLIT
                    ]
                ]
                worst_split_differences = [
                    round(
                        worst_split_gap[method] - worst_split_gap[baseline],
                        SCORE_DECIMALS,
                    )
                    for worst_split_gap in worst_split_gap_by_group.values()
                ]
                verdict_row[f"3 beats {baseline}"] = bool(
                    min(worst_split_differences) >= TIE_MARGIN
                    and (baseline_gaps["mean_gap"] >= -TIE_MARGIN).all()
                )
            else:
                verdict_row[f"3 beats {baseline}"] = "-"
        for group_name, worst_split_gap in worst_split_gap_by_group.items():
            verdict_row[f"worst split, {group_name}"] = worst_split_gap[method]
        verdict_rows.append(verdict_row)
    verdicts = pd.DataFrame(verdict_rows).set_index("method")
    verdicts.to_csv(pilot_dir / "verdicts.csv")

    adaptive_verdict_rows = []
    for method in (*PILOT_METHODS, *NO_PILOT_BASELINES):
        for adaptive_method in ADAPTIVE_METHODS:
            worst_split_differences = [
                round(
                    worst_split_gap_by_group[group_name][method]
                    - worst_split_gap_by_group[group_name][adaptive_method],
                    SCORE_DECIMALS,
                )
                for group_name in BENCHMARK_GROUPS
            ]
            if all(gap >= TIE_MARGIN for gap in worst_split_differences):
                verdict = "win"
            elif all(gap <= -TIE_MARGIN for gap in worst_split_differences):
                verdict = "loss"
            else:
                verdict = "tie"
            adaptive_verdict_rows.append(
                {
                    "method": method,
                    "against": adaptive_method,
                    **{
                        f"worst-split difference, {group_name}": difference
                        for group_name, difference in zip(
                            BENCHMARK_GROUPS, worst_split_differences, strict=True
                        )
                    },
                    "verdict": verdict,
                }
            )
    adaptive_verdicts = pd.DataFrame(adaptive_verdict_rows)
    adaptive_verdicts.to_csv(pilot_dir / "adaptive_verdicts.csv", index=False)

    pd.set_option("display.width", 250)
    for group_name in BENCHMARK_GROUPS:
        group_rows = by_split[
            (by_split["benchmark_group"] == group_name)
            & (by_split["reference"] == "random")
        ]
        logger.info(
            f"\nMean tau minus random per split, every benchmark weighing the same, {group_name}:"
        )
        logger.info(
            group_rows.pivot(index="method", columns="split", values="mean_gap")
            .loc[list(JUDGED_METHODS), list(SPECIALIST_BY_SPLIT)]
            .round(3)
            .to_string()
        )
        logger.info("Clear wins / clear losses against random:")
        logger.info(
            group_rows.assign(
                clear_wins_and_losses=group_rows["num_clear_wins"].astype(str)
                + " / "
                + group_rows["num_clear_losses"].astype(str)
            )
            .pivot(index="method", columns="split", values="clear_wins_and_losses")
            .loc[list(JUDGED_METHODS), list(SPECIALIST_BY_SPLIT)]
            .to_string()
        )
        logger.info(
            "Main setting's mean gap per split to each specialist and each baseline without pilot results:"
        )
        logger.info(
            by_split[
                (by_split["benchmark_group"] == group_name)
                & (by_split["method"] == "pilot_then_aim")
                & (by_split["reference"] != "random")
            ]
            .pivot(index="reference", columns="split", values="mean_gap")[
                list(SPECIALIST_BY_SPLIT)
            ]
            .round(3)
            .to_string()
        )
    logger.info("\nRules 1-3, each checked with and without METR 1.1:")
    logger.info(verdicts.round(3).to_string())
    logger.info("\nWorst split against adaptive testing:")
    logger.info(adaptive_verdicts.round(3).to_string(index=False))

    main_verdict = verdicts.loc["pilot_then_aim"]
    passes_rules_1_and_2 = (
        main_verdict["1 better than random"] and main_verdict["2 near the specialist"]
    )
    unbeaten_baselines = [
        baseline
        for baseline in NO_PILOT_BASELINES
        if not main_verdict[f"3 beats {baseline}"]
    ]
    passing_baselines = [
        baseline
        for baseline in NO_PILOT_BASELINES
        if verdicts.loc[baseline, "1 better than random"]
        and verdicts.loc[baseline, "2 near the specialist"]
    ]
    if passes_rules_1_and_2 and not unbeaten_baselines:
        conclusion = "pilot_then_aim succeeds: rules 1, 2 and 3 hold"
        recommendation = "pilot_then_aim"
    else:
        if passes_rules_1_and_2:
            conclusion = f"pilot_then_aim passes rules 1 and 2 but not rule 3: it is not shown to beat {unbeaten_baselines}"
        else:
            conclusion = "pilot_then_aim fails rule 1 or rule 2"
        if passing_baselines:
            recommendation = passing_baselines[0]
        else:
            recommendation = "none of the three"
    logger.info(f"\nConclusion: {conclusion}")
    logger.info(
        f"Baselines without pilot results that pass rules 1 and 2: {passing_baselines}"
    )
    logger.info(f"Recommendation: {recommendation}")


if __name__ == "__main__":
    main()
