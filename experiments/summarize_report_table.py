"""The report's main table: irt_max_information and irt_frontier (aim higher) minus plain random, per benchmark and split.

Each cell is the mean over the benchmark's subset sizes within a repeat, minus plain random on the same repeat, averaged over the
20 repeats; the 95 % bootstrap interval is over repeats, with the same seed and purpose pattern as experiments/plot_report_figures.py, so the
weak→strong cells match figure 2 exactly (the random and date cells reuse the "poster/" prefix though no figure draws them). A cell is bold when its interval is above 0 and italic when it is below 0. Written as
the body of a LaTeX tabular (one row per benchmark, a row counting cells above / below 0, the closing rule) to report/tables/.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from subset_eval.intervals import bootstrap_mean_interval

logger = logging.getLogger(__name__)

BENCHMARK_LABELS = {
    "swe_bench_verified": "SWE-bench Verified",
    "swe_bench_lite": "SWE-bench Lite",
    "terminal_bench": "Terminal-Bench 2.0",
    "terminal_bench_4_1_highest_effort": "Terminal-Bench 4.1",
    "metr_1_0": "METR 1.0",
    "metr_1_1": "METR 1.1",
    "multi_swe_bench": "Multi-SWE-bench",
}
SPLIT_KINDS = ("random", "date", "weak_to_strong")
SELECTION_METHODS = ("irt_max_information", "irt_frontier")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("report/tables/methods_minus_random.tex"),
    )
    parser.add_argument("--seed", type=int, default=0)
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    table_rows = []
    num_above_by_column = {
        (split_kind, selection_method): 0
        for split_kind in SPLIT_KINDS
        for selection_method in SELECTION_METHODS
    }
    num_below_by_column = {
        (split_kind, selection_method): 0
        for split_kind in SPLIT_KINDS
        for selection_method in SELECTION_METHODS
    }
    for benchmark_name, benchmark_label in BENCHMARK_LABELS.items():
        core_loop = pd.read_csv(
            cli_arguments.results_dir / f"{benchmark_name}_core_loop.csv"
        )
        cells = []
        for split_kind in SPLIT_KINDS:
            tau_by_repeat = core_loop[core_loop["split"] == split_kind].pivot_table(
                index="repeat", columns="method", values="kendall_tau", aggfunc="mean"
            )
            for selection_method in SELECTION_METHODS:
                per_repeat_gap = (
                    tau_by_repeat[selection_method] - tau_by_repeat["random"]
                )
                low, high = bootstrap_mean_interval(
                    per_repeat_gap,
                    seed=cli_arguments.seed,
                    purpose=f"poster/{benchmark_name}/{split_kind}/{selection_method}",
                )
                # note (Haoling Pu): text mode, not math, so \textbf / \textit reach the digits; \textminus is the minus sign.
                mean_text = f"{per_repeat_gap.mean():+.3f}".replace(
                    "-", r"\textminus{}"
                )
                if low > 0.0:
                    cells.append(f"\\textbf{{{mean_text}}}")
                    num_above_by_column[(split_kind, selection_method)] += 1
                elif high < 0.0:
                    cells.append(f"\\textit{{{mean_text}}}")
                    num_below_by_column[(split_kind, selection_method)] += 1
                else:
                    cells.append(mean_text)
                logger.info(
                    f"{benchmark_name} {split_kind} {selection_method}: "
                    f"{per_repeat_gap.mean():+.3f} [{low:+.3f}, {high:+.3f}]"
                )
        table_rows.append(f"{benchmark_label} & " + " & ".join(cells) + r" \\")
    count_cells = [
        f"{num_above_by_column[column]} / {num_below_by_column[column]}"
        for column in num_above_by_column
    ]
    table_rows.append(r"\midrule")
    table_rows.append(r"above / below 0 & " + " & ".join(count_cells) + r" \\")
    # note (Haoling Pu): the closing rule lives here, because a rule right after \input inside a tabular is a "Misplaced \noalign" error.
    table_rows.append(r"\bottomrule")
    cli_arguments.output_path.parent.mkdir(parents=True, exist_ok=True)
    cli_arguments.output_path.write_text("\n".join(table_rows) + "\n")
    logger.info(f"wrote {cli_arguments.output_path}")


if __name__ == "__main__":
    main()
