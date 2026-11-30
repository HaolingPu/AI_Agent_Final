"""Read run_answer_key_check.py: how much does sharing runs with the answer key raise tau, and does it change a conclusion?

These reading rules were written before the check ran. There is no pass or fail: every number is reported.

What this check can and cannot say. It compares two keys with the same number of runs for an exam of 1 or 2 runs per task. It does
not measure how far the published taus are off, because the published subsets keep every run and their key has every run: with 5
runs per cell, the one-run exam is 1 of the 3 runs of the shared key here, and 1 of the 5 runs of the key in run_cost.py. In a cell
with 4 runs (55 % of METR 1.1's cells) the shared key is exactly the two-run exam.

1. Size of the effect: tau against the shared key minus tau against the separate key, for the same exam, averaged over the repeats.
   Subset methods are averaged over the report table's sizes on these benchmarks (10, 20 and 40 tasks); every task is its own row.
   No single sentence of the report depends on this row.
2. Methods against random. This bears on these four benchmarks' cells in Table tab:methods, and so on its last row and on the
   sentences in section 'Selection under shift' that say on how many benchmarks irt_max_information or irt_frontier beats, ties with
   or loses to random. As in summarize_report_table.py, the per-repeat gap (averaged over the three sizes) is a win when its 95 %
   bootstrap interval is above 0, a loss when it is below 0 and a tie otherwise. The published result is shown for context only: it
   uses every run as the exam and as the key, and on METR and Terminal-Bench 2.0 also more tasks or agents.
3. Cost (date split, the three benchmarks of the report's cost result). This checks one part of one sentence in section 'Cost: cut
   trials, not tasks', and recommendation (2) of the practical guide which rests on it: one trial of every task beats every subset at
   the same or lower cost by 0.025-0.05 tau when the subset's trials may be cut too. The other part (0.05-0.12 tau when the subset
   keeps all its trials) cannot be checked, because no runs would be left for a separate key. The gap is the tau of one run of every
   task minus that of the subset plan with the highest mean tau at the same or lower mean cost, in runs and in dollars (the median
   cost share over all agents with a known cost on every run and a positive total, close to run_cost.py's). That subset is chosen
   for each key in hindsight, which favours the subset; its gap is then taken on each repeat and gets a win, tie or loss as in 2.
   Only the report's sizes (10, 20 and 40 tasks) with 1 or 2 runs count, because nearly every task is not a subset in that claim;
   this came from a dry run on made-up data, before any real result.

When a conclusion changes. A label (win, tie or loss) that differs between the keys is not enough. A conclusion changes only when
the label differs and the 95 % bootstrap interval of (gap with the shared key - gap with the separate key), paired by repeat,
excludes 0. This rule was added after a made-up test of this script and before any real result. With two keys that both leave the
exam out, so that only noise can differ, 38 of 400 method labels differed and 4 counted as changed, and 16 (dollars) and 20 (runs) of
100 cost labels differed and 4 of each counted as changed. With a key that does hold the exam, 12 of 400 method rows and 18 and 21
of 100 cost rows counted as changed, so the rule can also miss a real change. Every label that differs is therefore still listed
and counted. Both keys use one bootstrap stream, so the interval's draws cannot cause a difference.

Every changed conclusion is corrected in the report and FINDINGS. For cost, any row that is not a win with the separate key is
also stated next to the report's claim, changed or not. The splits share agents and the sizes share repeats, so the rows are not
independent, there is no correction for multiple comparisons, and the intervals hold for these test agents only.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from subset_eval.exam import EVERY_TASK, MAX_EXAM_TRIALS, require_complete_results
from subset_eval.intervals import bootstrap_mean_interval
from subset_eval.metrics import SCORE_DECIMALS

logger = logging.getLogger(__name__)

BENCHMARK_NAMES = (
    "terminal_bench",
    "terminal_bench_4_1_highest_effort",
    "metr_1_0",
    "metr_1_1",
)
COST_BENCHMARK_NAMES = (
    "terminal_bench",
    "terminal_bench_4_1_highest_effort",
    "metr_1_0",
)
REPORT_TABLE_SIZES = (10, 20, 40)
COMPARED_METHODS = ("irt_max_information", "irt_frontier")
SPLIT_KINDS = ("random", "date", "weak_to_strong")
PLAN_COLUMNS = ["method", "subset_size", "num_exam_trials"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-repeats", type=int, default=20)
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    answer_key_dir = cli_arguments.results_dir / "answer_key_check"

    def _gap_result(per_repeat_gap: pd.Series, purpose: str) -> tuple[str, str]:
        low, high = bootstrap_mean_interval(
            per_repeat_gap, seed=cli_arguments.seed, purpose=purpose
        )
        if low > 0.0:
            outcome = "win"
        elif high < 0.0:
            outcome = "loss"
        else:
            outcome = "tie"
        return outcome, f"{per_repeat_gap.mean():+.3f} [{low:+.3f}, {high:+.3f}]"

    effect_rows = []
    method_rows = []
    cost_rows = []
    for benchmark_name in BENCHMARK_NAMES:
        results = pd.read_csv(answer_key_dir / f"{benchmark_name}.csv")
        require_complete_results(
            results,
            expected_draws=pd.MultiIndex.from_product(
                [SPLIT_KINDS, ("shared", "separate"), range(cli_arguments.num_repeats)],
                names=["split", "answer_key", "repeat"],
            ),
            methods=("random", *COMPARED_METHODS),
            max_exam_trials=MAX_EXAM_TRIALS,
        )
        core_loop = pd.read_csv(
            cli_arguments.results_dir / f"{benchmark_name}_core_loop.csv"
        )
        if tuple(sorted(core_loop["subset_size"].unique())) != REPORT_TABLE_SIZES:
            raise ValueError(
                f"{benchmark_name}: the report table's sizes are not {REPORT_TABLE_SIZES}"
            )
        else:
            pass
        is_compared = results["subset_size"].isin(REPORT_TABLE_SIZES) | (
            results["method"] == EVERY_TASK
        )
        tau_by_repeat = results[is_compared].pivot_table(
            index=["split", "num_exam_trials", "method", "repeat"],
            columns="answer_key",
            values="kendall_tau",
            aggfunc="mean",
        )
        for (split_kind, num_exam_trials, method), method_tau in tau_by_repeat.groupby(
            level=["split", "num_exam_trials", "method"]
        ):
            effect_rows.append(
                {
                    "benchmark": benchmark_name,
                    "split": split_kind,
                    "exam runs": num_exam_trials,
                    "method": method,
                    "shared": method_tau["shared"].mean(),
                    "separate": method_tau["separate"].mean(),
                    "shared - separate": (
                        method_tau["shared"] - method_tau["separate"]
                    ).mean(),
                }
            )

        for split_kind in SPLIT_KINDS:
            published_tau = core_loop[core_loop["split"] == split_kind].pivot_table(
                index="repeat", columns="method", values="kendall_tau", aggfunc="mean"
            )
            for method in COMPARED_METHODS:
                published_outcome, published_text = _gap_result(
                    published_tau[method] - published_tau["random"],
                    f"poster/{benchmark_name}/{split_kind}/{method}",
                )
                for num_exam_trials in range(1, MAX_EXAM_TRIALS + 1):
                    split_tau = tau_by_repeat.loc[(split_kind, num_exam_trials)]
                    method_row = {
                        "benchmark": benchmark_name,
                        "split": split_kind,
                        "exam runs": num_exam_trials,
                        "method": method,
                        "published": f"{published_outcome} {published_text}",
                    }
                    purpose = f"answer_key/{benchmark_name}/{split_kind}/{num_exam_trials}/{method}"
                    per_repeat_gap_by_key = {}
                    outcome_by_key = {}
                    for answer_key in ("shared", "separate"):
                        per_repeat_gap_by_key[answer_key] = (
                            split_tau.loc[method, answer_key]
                            - split_tau.loc["random", answer_key]
                        )
                        outcome_by_key[answer_key], text = _gap_result(
                            per_repeat_gap_by_key[answer_key], purpose
                        )
                        method_row[answer_key] = f"{outcome_by_key[answer_key]} {text}"
                    difference_outcome, method_row["shared - separate"] = _gap_result(
                        per_repeat_gap_by_key["shared"]
                        - per_repeat_gap_by_key["separate"],
                        f"{purpose}/shared_minus_separate",
                    )
                    method_row["label differs"] = (
                        outcome_by_key["shared"] != outcome_by_key["separate"]
                    )
                    method_row["changed"] = (
                        method_row["label differs"] and difference_outcome != "tie"
                    )
                    method_rows.append(method_row)

        if benchmark_name in COST_BENCHMARK_NAMES:
            date_results = results[results["split"] == "date"]
            date_plans = (
                date_results.groupby(["answer_key", *PLAN_COLUMNS])[
                    ["kendall_tau", "run_share", "dollar_share"]
                ]
                .mean()
                .round(SCORE_DECIMALS)
                .reset_index()
            )
            tau_by_plan_and_repeat = date_results.set_index(
                ["answer_key", *PLAN_COLUMNS, "repeat"]
            )["kendall_tau"].sort_index()
            for cost_unit in ("run_share", "dollar_share"):
                cost_row = {
                    "benchmark": benchmark_name,
                    "cost": cost_unit,
                    "costed agents": results["num_costed_agents"].iloc[0],
                }
                purpose = f"answer_key/cost/{benchmark_name}/{cost_unit}"
                per_repeat_gap_by_key = {}
                outcome_by_key = {}
                for answer_key in ("shared", "separate"):
                    key_plans = date_plans[date_plans["answer_key"] == answer_key]
                    is_every_task = key_plans["method"] == EVERY_TASK
                    every_task_once = key_plans[
                        is_every_task & (key_plans["num_exam_trials"] == 1)
                    ].iloc[0]
                    cheaper_subsets = key_plans[
                        ~is_every_task
                        & key_plans["subset_size"].isin(REPORT_TABLE_SIZES)
                        & (key_plans[cost_unit] <= every_task_once[cost_unit])
                    ]
                    best_subset = cheaper_subsets.loc[
                        cheaper_subsets["kendall_tau"].idxmax()
                    ]
                    per_repeat_gap_by_key[answer_key] = (
                        tau_by_plan_and_repeat.loc[
                            (answer_key, *every_task_once[PLAN_COLUMNS])
                        ]
                        - tau_by_plan_and_repeat.loc[
                            (answer_key, *best_subset[PLAN_COLUMNS])
                        ]
                    )
                    outcome_by_key[answer_key], text = _gap_result(
                        per_repeat_gap_by_key[answer_key], purpose
                    )
                    cost_row[f"{answer_key}: every task once"] = every_task_once[
                        "kendall_tau"
                    ]
                    cost_row[f"{answer_key}: best subset"] = (
                        f"{best_subset['kendall_tau']:.3f} ({best_subset['method']}, {best_subset['subset_size']} tasks x "
                        f"{best_subset['num_exam_trials']}, cost {best_subset[cost_unit]:.2f})"
                    )
                    cost_row[f"{answer_key}: gap"] = (
                        f"{outcome_by_key[answer_key]} {text}"
                    )
                difference_outcome, cost_row["shared - separate"] = _gap_result(
                    per_repeat_gap_by_key["shared"] - per_repeat_gap_by_key["separate"],
                    f"{purpose}/shared_minus_separate",
                )
                cost_row["label differs"] = (
                    outcome_by_key["shared"] != outcome_by_key["separate"]
                )
                cost_row["changed"] = (
                    cost_row["label differs"] and difference_outcome != "tie"
                )
                cost_row["state next to the claim"] = (
                    cost_row["changed"] or outcome_by_key["separate"] != "win"
                )
                cost_rows.append(cost_row)
        else:
            pass

    effects = pd.DataFrame(effect_rows)
    methods = pd.DataFrame(method_rows)
    costs = pd.DataFrame(cost_rows)
    effects.to_csv(answer_key_dir / "effect.csv", index=False)
    methods.to_csv(answer_key_dir / "methods_vs_random.csv", index=False)
    costs.to_csv(answer_key_dir / "cost.csv", index=False)

    logger.info(
        "\n1. How much the shared key raises tau (positive: the shared key makes tau look higher)"
    )
    logger.info(effects.round(3).to_string(index=False))
    logger.info("\nMean effect over the rows above, by benchmark and exam runs:")
    logger.info(
        effects.groupby(["benchmark", "exam runs"])["shared - separate"]
        .agg(["mean", "min", "max"])
        .round(3)
        .to_string()
    )
    logger.info("\n2. Method minus random (win / tie / loss)")
    logger.info(methods.to_string(index=False))
    logger.info(
        f"labels that differ: {methods['label differs'].sum()} of {len(methods)} rows; "
        f"changed conclusions: {methods['changed'].sum()}"
    )
    logger.info("\n3. One run of every task against subsets at the same or lower cost")
    logger.info(costs.round(3).to_string(index=False))
    logger.info(
        f"labels that differ: {costs['label differs'].sum()} of {len(costs)} rows; "
        f"changed conclusions: {costs['changed'].sum()}; "
        f"rows to state next to the report's claim: {costs['state next to the claim'].sum()}"
    )


if __name__ == "__main__":
    main()
