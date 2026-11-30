"""The three poster charts, drawn at print size (inches) as SVG, from the same CSVs as FINDINGS.md.

The report's versions (same numbers, smaller text, subset sizes in the labels) come from experiments/plot_report_figures.py.

1. `random_vs_date.svg` (FINDINGS §2): Kendall tau of plain random subsets on the random and the date split, at the k of the §2
   table, one row per benchmark.
2. `weak_to_strong_methods.svg` (§3): irt_frontier (aim higher) and irt_max_information minus plain random on the weak→strong split,
   per benchmark, averaged over the benchmark's subset sizes within each repeat; bars are 95 % bootstrap intervals over the 20 repeats.
3. `selection_strength.svg` (§3 relative-strength table): share of (band, k) cells where irt_frontier is ahead of random, by the
   strongest selection agent's solve rate over the test agents' mean, on the four benchmarks of that table.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from subset_eval.intervals import bootstrap_mean_interval

# note (Haoling Pu): one colour per meaning across the poster: ours blue, standard IRT orange, plain random gray.
AIM_HIGHER_COLOR = "#2a78d6"
MAX_INFORMATION_COLOR = "#eb6834"
RANDOM_COLOR = "#888780"
# note (Haoling Pu): chart 1 shows only plain random subsets, so its two splits stay in the gray family, away from the method colours.
RANDOM_SPLIT_COLOR = "#a9a79f"
DATE_SPLIT_COLOR = "#2c2c2a"
TEXT_COLOR = "#2c2c2a"
SECONDARY_TEXT_COLOR = "#5f5e5a"
GRID_COLOR = "#e3e1da"
FONT_SIZE = 31
CHART_WIDTH_INCHES = 14.2
BENCHMARK_LABELS = {
    "swe_bench_verified": "SWE-bench Verified",
    "swe_bench_lite": "SWE-bench Lite",
    "terminal_bench": "Terminal-Bench 2.0",
    "terminal_bench_4_1_highest_effort": "Terminal-Bench 4.1",
    "metr_1_0": "METR 1.0",
    "metr_1_1": "METR 1.1",
    "multi_swe_bench": "Multi-SWE-bench",
}
# note (Haoling Pu): the k of each FINDINGS §2 row.
RANDOM_VS_DATE_SUBSET_SIZE = {
    "swe_bench_verified": 25,
    "swe_bench_lite": 25,
    "terminal_bench": 10,
    "terminal_bench_4_1_highest_effort": 10,
    "metr_1_0": 10,
    "metr_1_1": 20,
    "multi_swe_bench": 50,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("poster/figures"))
    parser.add_argument("--seed", type=int, default=0)
    cli_arguments = parser.parse_args()
    cli_arguments.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": FONT_SIZE,
            "svg.fonttype": "none",
            "text.color": TEXT_COLOR,
            "axes.labelcolor": SECONDARY_TEXT_COLOR,
            "axes.edgecolor": GRID_COLOR,
            "xtick.color": SECONDARY_TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "axes.spines.top": False,
            "axes.spines.right": False,
            # note (Haoling Pu): no background, so the charts sit on the poster's cards.
            "savefig.transparent": True,
        }
    )
    core_loop_by_benchmark = {
        benchmark_name: pd.read_csv(
            cli_arguments.results_dir / f"{benchmark_name}_core_loop.csv"
        )
        for benchmark_name in BENCHMARK_LABELS
    }

    # note (Haoling Pu): chart 1, first benchmark on top, so the y order is reversed.
    figure, axis = plt.subplots(figsize=(CHART_WIDTH_INCHES, 5.6))
    benchmark_names = list(BENCHMARK_LABELS)[::-1]
    for row, benchmark_name in enumerate(benchmark_names):
        core_loop = core_loop_by_benchmark[benchmark_name]
        random_rows = core_loop[
            (core_loop["method"] == "random")
            & (core_loop["subset_size"] == RANDOM_VS_DATE_SUBSET_SIZE[benchmark_name])
        ]
        random_split_tau = random_rows[random_rows["split"] == "random"][
            "kendall_tau"
        ].mean()
        date_split_tau = random_rows[random_rows["split"] == "date"][
            "kendall_tau"
        ].mean()
        print(
            f"random subset, {benchmark_name}: random split {random_split_tau:.3f}, date split {date_split_tau:.3f}"
        )
        axis.plot(
            [random_split_tau, date_split_tau],
            [row, row],
            color=GRID_COLOR,
            linewidth=9,
            zorder=1,
        )
        axis.scatter(
            random_split_tau,
            row,
            s=520,
            color=RANDOM_SPLIT_COLOR,
            zorder=2,
            linewidths=0,
        )
        axis.scatter(
            date_split_tau,
            row,
            s=480,
            color=DATE_SPLIT_COLOR,
            marker="D",
            zorder=3,
            linewidths=0,
        )
    axis.set_yticks(range(len(benchmark_names)))
    axis.set_yticklabels([BENCHMARK_LABELS[name] for name in benchmark_names])
    axis.set_ylim(-0.5, len(benchmark_names) - 0.5)
    axis.set_xlim(0.28, 0.92)
    axis.set_xlabel("Kendall τ of a random subset")
    axis.grid(axis="x", color=GRID_COLOR, linewidth=1.5)
    axis.set_axisbelow(True)
    axis.tick_params(axis="y", length=0)
    axis.scatter([], [], s=520, color=RANDOM_SPLIT_COLOR, label="random split")
    axis.scatter([], [], s=480, color=DATE_SPLIT_COLOR, marker="D", label="date split")
    axis.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.98),
        ncol=2,
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.5,
    )
    figure.tight_layout(pad=0.2)
    figure.savefig(cli_arguments.output_dir / "random_vs_date.svg")
    plt.close(figure)

    # note (Haoling Pu): chart 2, rows sorted by irt_frontier's gain, largest on top.
    gap_by_benchmark = {}
    for benchmark_name, core_loop in core_loop_by_benchmark.items():
        weak_to_strong = core_loop[core_loop["split"] == "weak_to_strong"]
        tau_by_repeat = weak_to_strong.pivot_table(
            index="repeat", columns="method", values="kendall_tau", aggfunc="mean"
        )
        gap_by_benchmark[benchmark_name] = {
            selection_method: tau_by_repeat[selection_method] - tau_by_repeat["random"]
            for selection_method in ("irt_frontier", "irt_max_information")
        }
    benchmark_names = sorted(
        gap_by_benchmark, key=lambda name: gap_by_benchmark[name]["irt_frontier"].mean()
    )
    num_above = {"irt_frontier": 0, "irt_max_information": 0}
    num_below = {"irt_frontier": 0, "irt_max_information": 0}
    figure, axis = plt.subplots(figsize=(CHART_WIDTH_INCHES, 7.3))
    for row, benchmark_name in enumerate(benchmark_names):
        for offset, selection_method, color, marker in (
            (0.21, "irt_frontier", AIM_HIGHER_COLOR, "o"),
            (-0.21, "irt_max_information", MAX_INFORMATION_COLOR, "s"),
        ):
            per_repeat_gap = gap_by_benchmark[benchmark_name][selection_method]
            low, high = bootstrap_mean_interval(
                per_repeat_gap,
                seed=cli_arguments.seed,
                purpose=f"poster/{benchmark_name}/weak_to_strong/{selection_method}",
            )
            if low > 0.0:
                num_above[selection_method] += 1
            elif high < 0.0:
                num_below[selection_method] += 1
            else:
                pass
            axis.plot(
                [low, high],
                [row + offset, row + offset],
                color=color,
                linewidth=5,
                solid_capstyle="round",
            )
            axis.scatter(
                per_repeat_gap.mean(),
                row + offset,
                s=480,
                color=color,
                marker=marker,
                zorder=3,
                linewidths=2.5,
                edgecolors="white",
            )
    print(f"weak→strong intervals above random {num_above}, below {num_below}")
    # note (Haoling Pu): a white band behind every other row groups each benchmark's two marks.
    for row in range(0, len(benchmark_names), 2):
        axis.axhspan(row - 0.5, row + 0.5, color="white", linewidth=0, zorder=0)
    axis.axvline(0.0, color=RANDOM_COLOR, linewidth=4, zorder=1)
    axis.set_yticks(range(len(benchmark_names)))
    axis.set_yticklabels([BENCHMARK_LABELS[name] for name in benchmark_names])
    axis.set_ylim(-0.5, len(benchmark_names) - 0.5)
    # note (Haoling Pu): three texts, because SVG collapses the runs of spaces that would spread one label.
    axis.set_xlabel("τ minus plain random")
    axis.xaxis.set_label_coords(0.5, -0.12)
    for horizontal_position, alignment, direction_label in (
        (0.0, "left", "← worse"),
        (1.0, "right", "better →"),
    ):
        axis.text(
            horizontal_position,
            -0.12,
            direction_label,
            transform=axis.transAxes,
            ha=alignment,
            va="top",
            color=SECONDARY_TEXT_COLOR,
        )
    axis.grid(axis="x", color=GRID_COLOR, linewidth=1.5)
    axis.set_axisbelow(True)
    axis.tick_params(axis="y", length=0)
    axis.scatter([], [], s=480, color=AIM_HIGHER_COLOR, marker="o", label="aim higher")
    axis.scatter(
        [], [], s=480, color=MAX_INFORMATION_COLOR, marker="s", label="standard IRT"
    )
    axis.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.98),
        ncol=2,
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.5,
    )
    figure.tight_layout(pad=0.2)
    figure.savefig(cli_arguments.output_dir / "weak_to_strong_methods.svg")
    plt.close(figure)

    # note (Haoling Pu): chart 3, the four benchmarks and band widths of the FINDINGS §3 relative-strength table.
    selection_strength = pd.concat(
        [
            pd.read_csv(
                cli_arguments.results_dir
                / "selection_strength"
                / "band_0.1"
                / f"{benchmark_name}_selection_strength.csv"
            ).assign(benchmark=benchmark_name)
            for benchmark_name in (
                "swe_bench_verified",
                "swe_bench_lite",
                "terminal_bench",
                "metr_1_0",
            )
        ]
    )
    selection_strength["relative_strength"] = (
        selection_strength["band_best_solve_rate"]
        / selection_strength["test_mean_solve_rate"]
    )
    cell_values_by_repeat = selection_strength.pivot_table(
        index=["benchmark", "band", "subset_size", "repeat"],
        columns="method",
        values=["kendall_tau", "relative_strength"],
    )
    cell_gap = (
        (
            cell_values_by_repeat[("kendall_tau", "irt_frontier")]
            - cell_values_by_repeat[("kendall_tau", "random")]
        )
        .groupby(level=["benchmark", "band", "subset_size"])
        .mean()
    )
    cell_strength = (
        cell_values_by_repeat[("relative_strength", "random")]
        .groupby(level=["benchmark", "band", "subset_size"])
        .mean()
    )
    strength_bins = pd.cut(
        cell_strength,
        bins=[0.0, 0.7, 0.8, 0.9, np.inf],
        right=False,
        labels=["< 70 %", "70–80 %", "80–90 %", "≥ 90 %"],
    )
    bin_summary = pd.DataFrame(
        {
            "num_cells": cell_gap.groupby(strength_bins, observed=False).size(),
            "share_ahead": (cell_gap > 0).groupby(strength_bins, observed=False).mean(),
            "mean_gap": cell_gap.groupby(strength_bins, observed=False).mean(),
        }
    )
    print(f"selection strength bins ({len(cell_gap)} cells):\n{bin_summary.round(3)}")
    figure, axis = plt.subplots(figsize=(CHART_WIDTH_INCHES, 4.5))
    bar_positions = np.arange(len(bin_summary))
    axis.bar(
        bar_positions,
        bin_summary["share_ahead"] * 100,
        width=0.58,
        color=AIM_HIGHER_COLOR,
    )
    for position, (_, bin_row) in zip(bar_positions, bin_summary.iterrows()):
        axis.text(
            position,
            bin_row["share_ahead"] * 100 + 3,
            f"{bin_row['share_ahead'] * 100:.0f} %",
            ha="center",
            va="bottom",
            color=TEXT_COLOR,
            fontsize=FONT_SIZE + 5,
            fontweight="bold",
        )
    axis.set_xticks(bar_positions)
    axis.set_xticklabels(bin_summary.index)
    axis.tick_params(axis="x", length=0, pad=10, labelcolor=TEXT_COLOR)
    axis.set_ylim(0, 124)
    axis.set_yticks([])
    axis.spines["left"].set_visible(False)
    axis.set_title(
        "How often aiming higher is ahead of random tasks",
        loc="left",
        color=SECONDARY_TEXT_COLOR,
        fontsize=FONT_SIZE,
    )
    axis.set_xlabel("best old agent's solve rate ÷ new agents' average")
    figure.tight_layout(pad=0.2)
    figure.savefig(cli_arguments.output_dir / "selection_strength.svg")
    plt.close(figure)


if __name__ == "__main__":
    main()
