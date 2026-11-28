"""Task-lifecycle figure from run_task_lifecycle.py outputs: the share of a frozen subset's tasks that each later window's agents
have used up (mean solve rate >= 0.9), against months after the cutoff, one panel per benchmark.

Black: every task (one line, no repeats). Coloured: each method's subset of size k, mean over repeats, band = central 95 % across repeats.
Read a method only against the every-task line of the same panel: windows differ in size and agents.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# note (Haoling Pu): same colours and markers as plot_cost.py.
METHOD_STYLES = {
    "random": ("#2a78d6", "o"),
    "irt_max_information": ("#eda100", "D"),
    "irt_frontier": ("#8a5cd6", "X"),
}
EVERY_TASK_COLOR = "#2b2a27"
TEXT_COLOR = "#52514e"
GRID_COLOR = "#e8e7e3"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lifecycle-csv",
        type=Path,
        nargs="+",
        required=True,
        help="one run_task_lifecycle.py output per benchmark",
    )
    parser.add_argument(
        "--labels", nargs="+", required=True, help="one panel title per csv"
    )
    parser.add_argument(
        "--subset-sizes",
        type=int,
        nargs="+",
        required=True,
        help="one subset size k per csv",
    )
    parser.add_argument(
        "--window-months",
        type=int,
        nargs="+",
        required=True,
        help="one window length per csv, as passed to run_task_lifecycle.py",
    )
    parser.add_argument("--output", type=Path, required=True)
    cli_arguments = parser.parse_args()
    if not (
        len(cli_arguments.labels)
        == len(cli_arguments.subset_sizes)
        == len(cli_arguments.window_months)
        == len(cli_arguments.lifecycle_csv)
    ):
        raise ValueError(
            "give one label, subset size and window length per --lifecycle-csv"
        )
    else:
        pass

    plt.rcParams.update(
        {
            "font.size": 9,
            "text.color": TEXT_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "axes.edgecolor": GRID_COLOR,
        }
    )
    figure, axes = plt.subplots(
        1,
        len(cli_arguments.lifecycle_csv),
        figsize=(4.0 * len(cli_arguments.lifecycle_csv), 3.4),
        sharey=True,
        squeeze=False,
    )
    for axis, lifecycle_csv, label, subset_size, window_months in zip(
        axes[0],
        cli_arguments.lifecycle_csv,
        cli_arguments.labels,
        cli_arguments.subset_sizes,
        cli_arguments.window_months,
    ):
        results = pd.read_csv(lifecycle_csv)
        if subset_size not in set(results["subset_size"]):
            raise ValueError(
                f"{lifecycle_csv} has no subset size {subset_size}; it has {sorted(set(results['subset_size']))}"
            )
        else:
            pass
        every_task = results[results["method"] == "every_task"].sort_values(
            "window_start_month"
        )
        axis.plot(
            every_task["window_start_month"],
            every_task["used_up_share"],
            color=EVERY_TASK_COLOR,
            marker="*",
            linewidth=1.5,
            label="every task",
        )
        for selection_method, (color, marker) in METHOD_STYLES.items():
            used_up_share = results[
                (results["method"] == selection_method)
                & (results["subset_size"] == subset_size)
            ].groupby("window_start_month")["used_up_share"]
            months = sorted(used_up_share.groups)
            axis.plot(
                months,
                used_up_share.mean(),
                color=color,
                marker=marker,
                markersize=4,
                linewidth=1.5,
                label=selection_method.replace("_", " "),
            )
            axis.fill_between(
                months,
                used_up_share.quantile(0.025),
                used_up_share.quantile(0.975),
                color=color,
                alpha=0.15,
                linewidth=0,
            )
        # note (Haoling Pu): windows differ in size and strength, so each tick names its agent count.
        axis.set_xticks(
            every_task["window_start_month"],
            labels=[
                f"{month}\nn={num_agents}"
                for month, num_agents in zip(
                    every_task["window_start_month"], every_task["num_window_agents"]
                )
            ],
        )
        axis.set_xlabel("months after the cutoff (window start)")
        axis.set_title(
            f"{label}\nk = {subset_size}, {window_months}-month windows",
            color=TEXT_COLOR,
        )
        axis.set_ylim(0, 1)
        axis.grid(color=GRID_COLOR, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("share of tasks used up")
    handles, legend_labels = axes[0][0].get_legend_handles_labels()
    figure.legend(
        handles,
        legend_labels,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.1),
        ncol=len(legend_labels),
    )
    figure.text(
        0.0,
        -0.14,
        "Used up: the window's agents solve the task at least 90 % of the time (with under 10 agents, about every agent solves it). "
        "Subsets frozen at the cutoff, as in run_decay.py; n = agents in the window.\n"
        "Lines: mean over repeats; bands: central 95 % across repeats. Windows differ in size and strength, so read each method against the every-task line.",
        fontsize=7,
        color=TEXT_COLOR,
        ha="left",
        va="top",
    )
    figure.tight_layout()
    cli_arguments.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(cli_arguments.output, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
