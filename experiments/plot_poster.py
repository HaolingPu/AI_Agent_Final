"""The four poster figures, drawn at print size (inches) as SVG (or PDF), from the same CSVs as FINDINGS.md.

With --figure-format pdf the same figures are written as PDF with embedded TrueType fonts, for the report, where they are
shrunk to 0.6-0.9 of the 6.3-inch text width of the two-column ACL page (text at about 8-9 pt). The file names below end in .pdf then.

1. `random_vs_date.svg` (FINDINGS §2): Kendall tau of plain random subsets on the random and the date split, at the k of the §2
   table, one row per benchmark.
2. `weak_to_strong_methods.svg` (§3): irt_frontier (aim higher) and irt_max_information minus plain random on the weak→strong split,
   per benchmark, averaged over the benchmark's subset sizes within each repeat; bars are 95 % bootstrap intervals over the 20 repeats.
3. `selection_strength.svg` (§3 relative-strength table): share of (band, k) cells where irt_frontier is ahead of random, by the
   strongest selection agent's solve rate over the test agents' mean, on the four benchmarks of that table.
4. `used_up_share.svg` (§5): share of a frozen SWE-bench Verified subset's tasks that later agents solve at least 90 % of the time.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from subset_eval.intervals import bootstrap_mean_interval

# note (Haoling Pu): one colour per meaning across the whole poster: ours blue, standard IRT orange, plain random gray.
AIM_HIGHER_COLOR = "#2a78d6"
MAX_INFORMATION_COLOR = "#eb6834"
RANDOM_COLOR = "#888780"
# note (Haoling Pu): figure 1 shows only plain random subsets, so its two splits stay in the gray family, away from the method colours.
RANDOM_SPLIT_COLOR = "#b4b2a9"
DATE_SPLIT_COLOR = "#2c2c2a"
TEXT_COLOR = "#2c2c2a"
SECONDARY_TEXT_COLOR = "#5f5e5a"
GRID_COLOR = "#e3e1da"
FONT_SIZE = 26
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
    parser.add_argument("--figure-format", choices=["svg", "pdf"], default="svg")
    cli_arguments = parser.parse_args()
    cli_arguments.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": FONT_SIZE,
            "svg.fonttype": "none",
            # note (Haoling Pu): TrueType (42), not the default Type 3, so the report PDF embeds real fonts.
            "pdf.fonttype": 42,
            "text.color": TEXT_COLOR,
            "axes.labelcolor": SECONDARY_TEXT_COLOR,
            "axes.edgecolor": GRID_COLOR,
            "xtick.color": SECONDARY_TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    core_loop_by_benchmark = {
        benchmark_name: pd.read_csv(
            cli_arguments.results_dir / f"{benchmark_name}_core_loop.csv"
        )
        for benchmark_name in BENCHMARK_LABELS
    }

    # note (Haoling Pu): figure 1, top row first, so the y order is reversed.
    figure, axis = plt.subplots(figsize=(17.0, 6.0))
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
        axis.plot(
            [random_split_tau, date_split_tau],
            [row, row],
            color=GRID_COLOR,
            linewidth=6,
            zorder=1,
        )
        axis.scatter(
            random_split_tau,
            row,
            s=420,
            color=RANDOM_SPLIT_COLOR,
            zorder=2,
            linewidths=0,
        )
        axis.scatter(
            date_split_tau,
            row,
            s=420,
            color=DATE_SPLIT_COLOR,
            marker="D",
            zorder=3,
            linewidths=0,
        )
        axis.text(
            1.0,
            row,
            f"{date_split_tau - random_split_tau:+.2f}".replace("-", "−"),
            va="center",
            ha="right",
            color=TEXT_COLOR,
        )
    axis.set_yticks(range(len(benchmark_names)))
    axis.set_yticklabels(
        [
            f"{BENCHMARK_LABELS[name]} (k = {RANDOM_VS_DATE_SUBSET_SIZE[name]})"
            for name in benchmark_names
        ]
    )
    axis.text(
        1.0,
        len(benchmark_names) - 0.35,
        "date − random",
        va="center",
        ha="right",
        color=SECONDARY_TEXT_COLOR,
        fontsize=FONT_SIZE - 4,
    )
    axis.set_ylim(-0.6, len(benchmark_names) - 0.05)
    axis.set_xlim(0.25, 1.0)
    axis.set_xlabel("Kendall τ of a random subset vs the full benchmark")
    axis.grid(axis="x", color=GRID_COLOR, linewidth=1.5)
    axis.tick_params(axis="y", length=0)
    axis.scatter(
        [],
        [],
        s=420,
        color=RANDOM_SPLIT_COLOR,
        label="random split",
    )
    axis.scatter(
        [],
        [],
        s=420,
        color=DATE_SPLIT_COLOR,
        marker="D",
        label="date split (newest agents tested)",
    )
    axis.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=2,
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.5,
    )
    figure.tight_layout()
    figure.savefig(
        cli_arguments.output_dir / f"random_vs_date.{cli_arguments.figure_format}"
    )
    plt.close(figure)

    # note (Haoling Pu): figure 2, rows sorted by irt_frontier's gain, largest on top.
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
    figure, axis = plt.subplots(figsize=(17.0, 5.9))
    for row, benchmark_name in enumerate(benchmark_names):
        for offset, selection_method, color, marker in (
            (0.17, "irt_frontier", AIM_HIGHER_COLOR, "o"),
            (-0.17, "irt_max_information", MAX_INFORMATION_COLOR, "s"),
        ):
            per_repeat_gap = gap_by_benchmark[benchmark_name][selection_method]
            low, high = bootstrap_mean_interval(
                per_repeat_gap,
                seed=cli_arguments.seed,
                purpose=f"poster/{benchmark_name}/weak_to_strong/{selection_method}",
            )
            axis.plot(
                [low, high],
                [row + offset, row + offset],
                color=color,
                linewidth=4,
                solid_capstyle="round",
            )
            axis.scatter(
                per_repeat_gap.mean(),
                row + offset,
                s=380,
                color=color,
                marker=marker,
                zorder=3,
                linewidths=2.5,
                edgecolors="white",
            )
    axis.axvline(0.0, color=RANDOM_COLOR, linewidth=3, zorder=0)
    axis.text(
        0.008,
        len(benchmark_names) - 0.45,
        "plain random",
        color=SECONDARY_TEXT_COLOR,
        va="center",
        ha="left",
    )
    axis.set_yticks(range(len(benchmark_names)))
    axis.set_yticklabels([BENCHMARK_LABELS[name] for name in benchmark_names])
    axis.set_ylim(-0.6, len(benchmark_names) - 0.2)
    axis.set_xlabel("Kendall τ minus plain random, weak→strong split (mean over k)")
    axis.grid(axis="x", color=GRID_COLOR, linewidth=1.5)
    axis.tick_params(axis="y", length=0)
    axis.scatter(
        [], [], s=380, color=AIM_HIGHER_COLOR, marker="o", label="aim higher (ours)"
    )
    axis.scatter(
        [],
        [],
        s=380,
        color=MAX_INFORMATION_COLOR,
        marker="s",
        label="standard IRT (max information)",
    )
    axis.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=2,
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.5,
    )
    figure.tight_layout()
    figure.savefig(
        cli_arguments.output_dir
        / f"weak_to_strong_methods.{cli_arguments.figure_format}"
    )
    plt.close(figure)

    # note (Haoling Pu): figure 3, the four benchmarks and band widths of the FINDINGS §3 relative-strength table.
    selection_strength = pd.concat(
        [
            pd.read_csv(
                cli_arguments.results_dir
                / "selection_strength"
                / band_folder
                / f"{benchmark_name}_selection_strength.csv"
            ).assign(benchmark=benchmark_name)
            for benchmark_name, band_folder in (
                ("swe_bench_verified", "band_0.1"),
                ("swe_bench_lite", "band_0.1"),
                ("terminal_bench", "band_0.1"),
                ("metr_1_0", "band_0.1"),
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
        labels=["< 0.7", "0.7–0.8", "0.8–0.9", "≥ 0.9"],
    )
    bin_summary = pd.DataFrame(
        {
            "num_cells": cell_gap.groupby(strength_bins, observed=False).size(),
            "share_ahead": (cell_gap > 0).groupby(strength_bins, observed=False).mean(),
            "mean_gap": cell_gap.groupby(strength_bins, observed=False).mean(),
        }
    )
    print(f"selection strength bins ({len(cell_gap)} cells):\n{bin_summary.round(3)}")
    figure, axis = plt.subplots(figsize=(12.4, 4.4))
    bar_positions = np.arange(len(bin_summary))
    axis.bar(
        bar_positions,
        bin_summary["share_ahead"] * 100,
        width=0.6,
        # note (Haoling Pu): blue where aiming higher gains on average, gray where it does not.
        color=np.where(bin_summary["mean_gap"] > 0, AIM_HIGHER_COLOR, RANDOM_COLOR),
    )
    for position, (_, bin_row) in zip(bar_positions, bin_summary.iterrows()):
        axis.text(
            position,
            bin_row["share_ahead"] * 100 + 3,
            f"{bin_row['share_ahead'] * 100:.0f} %",
            ha="center",
            va="bottom",
            color=TEXT_COLOR,
        )
    axis.set_xticks(bar_positions)
    axis.set_xticklabels(bin_summary.index)
    axis.tick_params(axis="x", length=0, pad=10)
    axis.set_ylim(0, 122)
    axis.set_yticks([0, 50, 100])
    axis.set_yticklabels(["0 %", "50 %", "100 %"])
    axis.set_ylabel("cells ahead of random")
    axis.set_xlabel("best selection agent's solve rate / new agents' mean")
    axis.grid(axis="y", color=GRID_COLOR, linewidth=1.5)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(
        cli_arguments.output_dir / f"selection_strength.{cli_arguments.figure_format}"
    )
    plt.close(figure)

    # note (Haoling Pu): figure 4, the SWE-bench Verified rows of the FINDINGS §5 table (cutoff 2024-12, k = 25): first and last window only, as there; the middle windows differ in size and agents.
    lifecycle = pd.read_csv(
        cli_arguments.results_dir / "swe_bench_verified_task_lifecycle.csv"
    )
    figure, axis = plt.subplots(figsize=(12.4, 4.4))
    for subset_name, subset_size, color, marker, label in (
        ("irt_max_information", 25, MAX_INFORMATION_COLOR, "s", "standard IRT"),
        ("every_task", 500, TEXT_COLOR, "o", "every task"),
        ("irt_frontier", 25, AIM_HIGHER_COLOR, "o", "aim higher"),
    ):
        used_up_share = (
            lifecycle[
                (lifecycle["method"] == subset_name)
                & (lifecycle["subset_size"] == subset_size)
            ]
            .groupby("window_start_month")["used_up_share"]
            .mean()
        )
        print(
            f"used-up share, {subset_name} k = {subset_size}: {used_up_share.round(2).tolist()}"
        )
        first_and_last = used_up_share.iloc[[0, -1]]
        axis.plot(
            [0, 1],
            first_and_last * 100,
            color=color,
            linewidth=4,
            marker=marker,
            markersize=15,
            markeredgecolor="white",
            markeredgewidth=2.5,
        )
        axis.text(
            1.06,
            first_and_last.iloc[-1] * 100,
            f"{label} {first_and_last.iloc[-1] * 100:.0f} %",
            color=TEXT_COLOR,
            va="center",
            ha="left",
        )
    axis.set_xlim(-0.15, 1.95)
    axis.set_xticks([0, 1])
    # note (Haoling Pu): run_task_lifecycle.py's windows are 3 months long, named by their start month.
    last_window_start_month = lifecycle["window_start_month"].max()
    axis.set_xticklabels(
        [
            "first 3 months",
            f"months {last_window_start_month}–{last_window_start_month + 3}",
        ]
    )
    axis.set_ylim(-3, 85)
    axis.set_yticks([0, 25, 50, 75])
    axis.set_yticklabels(["0 %", "25 %", "50 %", "75 %"])
    axis.set_ylabel("tasks used up")
    axis.grid(color=GRID_COLOR, linewidth=1.5)
    figure.tight_layout()
    figure.savefig(
        cli_arguments.output_dir / f"used_up_share.{cli_arguments.figure_format}"
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
