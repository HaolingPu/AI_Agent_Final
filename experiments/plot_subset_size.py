"""Report figure: Kendall tau against the share of the benchmark's tasks in the subset, on the date and weak-to-strong splits.

Reads run_subset_size.py's test stage: one column per benchmark, one row per split, mean tau over the 20 repeats. The dotted line
is the lower target of summarize_subset_size.py (tau 0.8: 90 of 100 pairs in the right order when there are no ties).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# note (Haoling Pu): the report's colours (experiments/plot_report_figures.py): ours blue, standard IRT orange, plain random gray.
METHOD_STYLES = {
    "random": ("random", "#888780"),
    "irt_max_information": ("standard IRT", "#eb6834"),
    "irt_frontier": ("aim higher", "#2a78d6"),
}
SPLIT_LABELS = {"date": "Date split", "weak_to_strong": "Weak→strong"}
BENCHMARK_LABELS = {
    "swe_bench_verified": "SWE-bench\nVerified",
    "swe_bench_lite": "SWE-bench\nLite",
    "terminal_bench": "Terminal-\nBench 2.0",
    "terminal_bench_4_1_highest_effort": "Terminal-\nBench 4.1",
    "metr_1_0": "METR 1.0",
    "metr_1_1": "METR 1.1",
    "multi_swe_bench": "Multi-SWE-\nbench",
}
TARGET_TAU = 0.8
TEXT_COLOR = "#2c2c2a"
GRID_COLOR = "#e3e1da"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subset-size-dir", type=Path, default=Path("results/subset_size")
    )
    parser.add_argument(
        "--output-path", type=Path, default=Path("report/figures/subset_size.pdf")
    )
    cli_arguments = parser.parse_args()
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            # note (Haoling Pu): TrueType (42), not the default Type 3, so the report PDF embeds real fonts.
            "pdf.fonttype": 42,
            "text.color": TEXT_COLOR,
            "axes.edgecolor": GRID_COLOR,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    figure, axes = plt.subplots(
        len(SPLIT_LABELS),
        len(BENCHMARK_LABELS),
        figsize=(11.0, 4.3),
        sharex=True,
        sharey=True,
    )
    for column, (benchmark_name, benchmark_label) in enumerate(
        BENCHMARK_LABELS.items()
    ):
        results = pd.read_csv(cli_arguments.subset_size_dir / f"{benchmark_name}.csv")
        mean_tau = (
            results[results["stage"] == "test"]
            .groupby(["split", "method", "subset_size"])["kendall_tau"]
            .mean()
        )
        num_tasks = results["num_tasks"].iloc[0]
        for row, (split_kind, split_label) in enumerate(SPLIT_LABELS.items()):
            axis = axes[row, column]
            axis.grid(color=GRID_COLOR, linewidth=0.6)
            axis.set_axisbelow(True)
            axis.axhline(
                TARGET_TAU, color=TEXT_COLOR, linewidth=0.8, linestyle=(0, (1, 2))
            )
            for selection_method, (method_label, color) in METHOD_STYLES.items():
                method_tau = mean_tau.loc[split_kind, selection_method]
                axis.plot(
                    100.0 * method_tau.index.to_numpy() / num_tasks,
                    method_tau.to_numpy(),
                    color=color,
                    linewidth=1.8,
                    label=method_label,
                )
            axis.set_xscale("log")
            axis.set_xlim(0.3, 100.0)
            axis.set_ylim(-0.1, 1.02)
            axis.set_xticks([1, 10, 100], ["1", "10", "100"])
            axis.tick_params(which="both", length=0)
            if row == 0:
                axis.set_title(f"{benchmark_label}\n({num_tasks:,} tasks)", fontsize=9)
            else:
                pass
            if column == 0:
                axis.set_ylabel(f"{split_label}\nKendall τ")
            else:
                pass
    figure.supxlabel("Subset size, % of the benchmark's tasks (log scale)", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncols=len(METHOD_STYLES),
        frameon=False,
        bbox_to_anchor=(0.5, 1.05),
    )
    figure.tight_layout()
    cli_arguments.output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(cli_arguments.output_path, bbox_inches="tight")


if __name__ == "__main__":
    main()
