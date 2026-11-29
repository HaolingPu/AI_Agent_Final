"""Figure for the selection-strength test: X1 (irt_frontier) minus random against how strong the selection agents are.

x = relative strength: the strongest selection agent's full-benchmark solve rate over the test agents' mean solve rate.
Left: run_selection_strength.py, one line per benchmark at its middle subset size; bars are 95 % bootstrap intervals of the mean.
Right: every (band, k) point of the left runs, plus run_core_loop.py's weak-to-strong split at every k (outlined), whose
selection group is the weakest 70 % of agents.
"""

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from subset_eval.data import outcome_matrix
from subset_eval.intervals import bootstrap_mean_interval
from subset_eval.loaders import load_benchmark
from subset_eval.split import split_weak_to_strong

logger = logging.getLogger(__name__)

# note (Haoling Pu): categorical slots in plot_cost.py's order, one per benchmark.
BENCHMARK_STYLES = (
    ("#2a78d6", "o"),
    ("#eb6834", "s"),
    ("#1baf7a", "^"),
    ("#eda100", "D"),
    ("#8a5cd6", "X"),
    ("#d63a5c", "v"),
    ("#52514e", "P"),
)
TEXT_COLOR = "#52514e"
GRID_COLOR = "#e8e7e3"
# note (Haoling Pu): run_core_loop.py's default selection fraction, so the right panel's outlined points are its weak-to-strong split.
CORE_LOOP_SELECTION_FRACTION = 0.7


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmarks", nargs="+", required=True, help="benchmark names"
    )
    parser.add_argument(
        "--labels", nargs="+", required=True, help="one legend label per benchmark"
    )
    parser.add_argument(
        "--strength-dir",
        type=Path,
        default=Path("results/selection_strength/band_0.1"),
        help="run_selection_strength.py outputs; a benchmark without one has only its core-loop points",
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    cli_arguments = parser.parse_args()
    if len(cli_arguments.labels) != len(cli_arguments.benchmarks):
        raise ValueError("give one label per benchmark")
    elif len(cli_arguments.benchmarks) > len(BENCHMARK_STYLES):
        raise ValueError(f"at most {len(BENCHMARK_STYLES)} benchmarks fit one figure")
    else:
        pass
    logging.basicConfig(level=logging.WARNING)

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
    figure, (curve_axis, pooled_axis) = plt.subplots(
        1, 2, figsize=(10.0, 3.8), sharey=True
    )
    legend_handles = []
    band_sizes: set[int] = set()
    num_repeats: set[int] = set()
    for benchmark_name, label, (color, marker) in zip(
        cli_arguments.benchmarks, cli_arguments.labels, BENCHMARK_STYLES
    ):
        outcomes = outcome_matrix(
            load_benchmark(
                benchmark_name,
                raw_data_dir=cli_arguments.raw_data_dir,
                seed=cli_arguments.seed,
            )
        )
        full_solve_rate = outcomes.mean(axis=1)
        agent_split = split_weak_to_strong(
            full_solve_rate, selection_fraction=CORE_LOOP_SELECTION_FRACTION
        )
        # note (Haoling Pu): split_weak_to_strong lists the selection agents weakest first, so the last one is the strongest.
        core_loop_relative_strength = (
            full_solve_rate[agent_split.selection_agent_ids[-1]]
            / outcomes.loc[agent_split.test_agent_ids].to_numpy().mean()
        )
        core_loop = pd.read_csv(
            cli_arguments.results_dir / f"{benchmark_name}_core_loop.csv"
        )
        # note (Haoling Pu): the core-loop csv does not record its selection fraction, so check the test group size it implies.
        if set(
            core_loop["num_test_agents"][core_loop["split"] == "weak_to_strong"]
        ) != {len(agent_split.test_agent_ids)}:
            raise ValueError(
                f"{benchmark_name}_core_loop.csv was not run at selection fraction {CORE_LOOP_SELECTION_FRACTION}"
            )
        else:
            pass
        strength_csv = (
            cli_arguments.strength_dir / f"{benchmark_name}_selection_strength.csv"
        )
        if strength_csv.exists():
            strength = pd.read_csv(strength_csv)
            if set(strength["num_test_agents"]) != {len(agent_split.test_agent_ids)}:
                raise ValueError(
                    f"{strength_csv} does not use the core loop's weak-to-strong test group"
                )
            else:
                pass
            band_sizes.update(strength["band_size"])
            num_repeats.add(strength["repeat"].nunique())
            strength["relative_strength"] = (
                strength["band_best_solve_rate"] / strength["test_mean_solve_rate"]
            )
            subset_sizes = sorted(strength["subset_size"].unique())
            middle_subset_size = subset_sizes[len(subset_sizes) // 2]
            legend_label = f"{label} (left: k = {middle_subset_size})"
            band_rows = []
            for (band, subset_size), band_results in strength.groupby(
                ["band", "subset_size"]
            ):
                kendall_tau = band_results.pivot_table(
                    index="repeat", columns="method", values="kendall_tau"
                )
                per_repeat_gap = kendall_tau["irt_frontier"] - kendall_tau["random"]
                low, high = bootstrap_mean_interval(
                    per_repeat_gap,
                    seed=cli_arguments.seed,
                    purpose=f"{benchmark_name}/selection_strength/{band}/{subset_size}",
                )
                band_rows.append(
                    {
                        "subset_size": subset_size,
                        "relative_strength": band_results["relative_strength"].iloc[0],
                        "gap": per_repeat_gap.mean(),
                        "low": low,
                        "high": high,
                    }
                )
            band_gaps = pd.DataFrame(band_rows)
            middle_gaps = band_gaps[band_gaps["subset_size"] == middle_subset_size]
            curve_axis.errorbar(
                middle_gaps["relative_strength"],
                middle_gaps["gap"],
                yerr=[
                    middle_gaps["gap"] - middle_gaps["low"],
                    middle_gaps["high"] - middle_gaps["gap"],
                ],
                color=color,
                marker=marker,
                markersize=4,
                linewidth=1.5,
                elinewidth=0.8,
                capsize=2,
            )
            pooled_axis.scatter(
                band_gaps["relative_strength"],
                band_gaps["gap"],
                color=color,
                marker=marker,
                s=14,
                alpha=0.6,
                linewidths=0,
            )
        else:
            logger.warning(
                f"no {strength_csv}; {benchmark_name} has only its core-loop points"
            )
            legend_label = label

        weak_to_strong_tau = core_loop[
            core_loop["split"] == "weak_to_strong"
        ].pivot_table(
            index=["subset_size", "repeat"], columns="method", values="kendall_tau"
        )
        core_loop_gap = (
            (weak_to_strong_tau["irt_frontier"] - weak_to_strong_tau["random"])
            .groupby("subset_size")
            .mean()
        )
        pooled_axis.scatter(
            np.full(len(core_loop_gap), core_loop_relative_strength),
            core_loop_gap,
            facecolors="none",
            edgecolors=color,
            marker=marker,
            s=46,
            linewidths=1.3,
        )
        legend_handles.append(
            Line2D(
                [],
                [],
                color=color,
                marker=marker,
                markersize=5,
                linewidth=1.5,
                label=legend_label,
            )
        )

    for axis in (curve_axis, pooled_axis):
        axis.axhline(0, color=TEXT_COLOR, linewidth=0.8)
        axis.grid(color=GRID_COLOR, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlabel(
            "relative strength: strongest selection agent / test agents' mean"
        )
    curve_axis.set_ylabel("X1 irt_frontier − random (tau)")
    curve_axis.set_title(
        "One benchmark at a time: weaker selection bands", color=TEXT_COLOR
    )
    pooled_axis.set_title(
        "All points; outlined = main weak→strong split", color=TEXT_COLOR
    )
    if len(num_repeats) != 1:
        raise ValueError(f"the band runs have different repeat counts {num_repeats}")
    else:
        pass
    figure.legend(
        handles=legend_handles,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=4,
        fontsize=7,
    )
    figure.text(
        0.0,
        -0.15,
        f"Test agents fixed (the core loop's weak→strong test group); each band of {min(band_sizes)}-{max(band_sizes)} weaker agents selects in turn, "
        f"bootstrapped over {num_repeats.pop()} repeats, paired with the same random subsets.\n"
        "Bars: 95 % bootstrap interval of the mean, not corrected for multiple comparisons.",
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
