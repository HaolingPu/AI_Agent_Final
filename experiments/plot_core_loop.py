"""C1 and X1 / X5 figures from run_core_loop.py outputs, one panel per benchmark.

C1 (`--figure c1`): plain random subsets, tau against subset size on the random split and the date split, with each split's
noise ceiling (2.5th percentile, dashed). Bands: the central 95 % of tau across repeats.
Methods (`--figure methods`): each method minus random on one split, paired by repeat, against subset size.
Bars: 95 % bootstrap intervals of the mean, drawn with the same random streams as summarize_core_loop.py, so they match its table.
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from subset_eval.intervals import bootstrap_mean_interval

# note (Haoling Pu): method names as in the report; same colours and markers as plot_cost.py.
METHOD_LABELS = {
    "stratified": "stratified",
    "irt_max_information": "Max-Info (standard IRT)",
    "irt_frontier": "Aim-Higher (ours)",
}
METHOD_STYLES = {
    "stratified": ("#eb6834", "s"),
    "irt_max_information": ("#eda100", "D"),
    "irt_frontier": ("#8a5cd6", "X"),
}
# note (Haoling Pu): split colours are new here; the methods figure never shows them.
SPLIT_STYLES = {"random": ("#2a78d6", "o"), "date": ("#d63a5c", "^")}
SPLIT_LABELS = {"random": "random", "date": "date", "weak_to_strong": "weak→strong"}
TEXT_COLOR = "#52514e"
GRID_COLOR = "#e8e7e3"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        required=True,
        help="names whose results/<name>_core_loop.csv exist",
    )
    parser.add_argument(
        "--labels", nargs="+", required=True, help="one panel title per benchmark"
    )
    parser.add_argument("--figure", choices=("c1", "methods"), required=True)
    parser.add_argument(
        "--split",
        choices=("random", "date", "weak_to_strong"),
        default="weak_to_strong",
        help="split of the methods figure",
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--font-size", type=float, default=9, help="larger for figures shrunk into the report"
    )
    parser.add_argument(
        "--columns", type=int, default=4, help="panels per row; fewer gives larger text once shrunk to a page"
    )
    parser.add_argument(
        "--caption",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="--no-caption drops the note under the panels when the document's caption says it",
    )
    cli_arguments = parser.parse_args()
    if len(cli_arguments.labels) != len(cli_arguments.benchmarks):
        raise ValueError("give one label per benchmark")
    else:
        pass

    plt.rcParams.update(
        {
            "font.size": cli_arguments.font_size,
            "text.color": TEXT_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "axes.edgecolor": GRID_COLOR,
        }
    )
    num_columns = min(cli_arguments.columns, len(cli_arguments.benchmarks))
    num_rows = math.ceil(len(cli_arguments.benchmarks) / num_columns)
    figure, axes = plt.subplots(
        num_rows,
        num_columns,
        figsize=(3.3 * num_columns, 2.9 * num_rows),
        squeeze=False,
    )
    num_repeats_by_panel = []
    for axis, benchmark_name, label in zip(
        axes.flat, cli_arguments.benchmarks, cli_arguments.labels
    ):
        results = pd.read_csv(
            cli_arguments.results_dir / f"{benchmark_name}_core_loop.csv"
        )
        num_repeats_by_panel.append(results["repeat"].nunique())
        kendall_tau_table = results.pivot_table(
            index=["split", "subset_size", "repeat"],
            columns="method",
            values="kendall_tau",
        )
        subset_sizes = sorted(results["subset_size"].unique())
        if cli_arguments.figure == "c1":
            for split_kind, (color, marker) in SPLIT_STYLES.items():
                random_tau = kendall_tau_table.loc[split_kind, "random"].groupby(
                    "subset_size"
                )
                axis.plot(
                    subset_sizes,
                    random_tau.mean(),
                    color=color,
                    marker=marker,
                    markersize=4,
                    linewidth=1.5,
                    label=f"random subsets, {SPLIT_LABELS[split_kind]} split",
                )
                axis.fill_between(
                    subset_sizes,
                    random_tau.quantile(0.025),
                    random_tau.quantile(0.975),
                    color=color,
                    alpha=0.15,
                    linewidth=0,
                )
                ceiling_low = (
                    results[results["split"] == split_kind]
                    .groupby("subset_size")["ceiling_low"]
                    .mean()
                )
                axis.plot(
                    subset_sizes,
                    ceiling_low,
                    color=color,
                    linestyle="--",
                    linewidth=1,
                    label=f"noise ceiling (2.5 %), {SPLIT_LABELS[split_kind]} split",
                )
            axis.set_ylabel("Kendall tau vs full ranking")
        else:
            for offset_index, (selection_method, (color, marker)) in enumerate(
                METHOD_STYLES.items()
            ):
                mean_gaps = []
                interval_lows = []
                interval_highs = []
                for subset_size in subset_sizes:
                    split_tau = kendall_tau_table.loc[
                        (cli_arguments.split, subset_size)
                    ]
                    per_repeat_gap = split_tau[selection_method] - split_tau["random"]
                    # note (Haoling Pu): same function and purpose string as summarize_core_loop.py, so the interval is the table's.
                    low, high = bootstrap_mean_interval(
                        per_repeat_gap,
                        seed=cli_arguments.seed,
                        purpose=f"{benchmark_name}/{cli_arguments.split}/{subset_size}/{selection_method}",
                    )
                    mean_gaps.append(per_repeat_gap.mean())
                    interval_lows.append(low)
                    interval_highs.append(high)
                # note (Haoling Pu): small horizontal offsets on the log axis so the three methods' bars do not overlap.
                shifted_sizes = np.array(subset_sizes) * 1.10 ** (offset_index - 1)
                axis.errorbar(
                    shifted_sizes,
                    mean_gaps,
                    yerr=[
                        np.array(mean_gaps) - interval_lows,
                        np.array(interval_highs) - mean_gaps,
                    ],
                    color=color,
                    marker=marker,
                    markersize=4,
                    linewidth=1.5,
                    elinewidth=0.8,
                    capsize=2,
                    label=f"{METHOD_LABELS[selection_method]} − random",
                )
            axis.axhline(0, color=TEXT_COLOR, linewidth=0.8)
            axis.set_ylabel(f"tau gap ({SPLIT_LABELS[cli_arguments.split]} split)")
        axis.set_xscale("log")
        axis.set_xticks(subset_sizes, labels=[str(size) for size in subset_sizes])
        axis.minorticks_off()
        axis.set_xlabel("subset size k")
        axis.set_title(label, color=TEXT_COLOR)
        axis.grid(color=GRID_COLOR, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes.flat[len(cli_arguments.benchmarks) :]:
        axis.set_visible(False)
    if len(set(num_repeats_by_panel)) != 1:
        raise ValueError(
            f"the csvs have different repeat counts {num_repeats_by_panel}; rerun them alike"
        )
    else:
        pass
    handles, legend_labels = axes[0][0].get_legend_handles_labels()
    # note (Haoling Pu): large report fonts do not fit every legend entry on one row.
    if cli_arguments.font_size > 10:
        legend_columns = math.ceil(len(legend_labels) / 2)
    else:
        legend_columns = len(legend_labels)
    figure.legend(
        handles,
        legend_labels,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=legend_columns,
    )
    if cli_arguments.figure == "c1":
        caption = (
            f"Mean tau of the same plain random subsets on each split; bands: central 95 % over {num_repeats_by_panel[0]} repeats. "
            "Plain random never reads the selection agents, so a lower date-split curve means newer agents are harder to rank, not staleness."
        )
    else:
        caption = (
            f"Each method minus plain random on the same repeat; bars: 95 % bootstrap interval of the mean over {num_repeats_by_panel[0]} repeats, "
            "not corrected for multiple comparisons."
        )
        # note (Haoling Pu): the date and weak-to-strong test agents are fixed, so their intervals say nothing about other agents.
        if cli_arguments.split == "random":
            caption += " Each repeat draws new test agents."
        else:
            caption += " The test agents are fixed; repeats resample the selection agents only."
    if cli_arguments.caption:
        figure.text(0.0, -0.09, caption, fontsize=7, color=TEXT_COLOR, ha="left", va="top")
    else:
        pass
    figure.tight_layout()
    cli_arguments.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(cli_arguments.output, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
