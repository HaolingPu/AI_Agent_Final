"""Three report figures that show how IRT selection works, as PDF with embedded TrueType fonts.

1. `irt_method.pdf`: a toy with three old agents (ability -1, 0, 1) and three tasks (a = 2, b = 0, 1.5, 3).
   Left, the chance to solve P_i(theta); right, the information I_i(theta), with the points each method averages it over:
   max information at the old agents' abilities, aim higher at 21 abilities from theta_max to theta_max + 1.
2. `agent_task_table.pdf`: SWE-bench Verified, date split, the selection agents x tasks table sorted by the fitted ability and
   difficulty, with the 25 tasks each IRT method keeps.
3. `test_information.pdf`: the same fit, the test information T(theta) = sum of I_i(theta) of each method's 25 tasks, with the
   selection agents' fitted abilities and, as a diagnostic only, the test agents' abilities estimated afterwards from all their
   results with the task parameters held fixed.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

from subset_eval.data import outcome_matrix
from subset_eval.irt import (
    ABILITY_PRIOR_SD,
    DIFFICULTY_PRIOR_SD,
    LOG_DISCRIMINATION_PRIOR_SD,
    fit_irt,
)
from subset_eval.loaders import load_benchmark
from subset_eval.select import FRONTIER_GRID_POINTS
from subset_eval.split import split_by_date

AIM_HIGHER_COLOR = "#2a78d6"
MAX_INFORMATION_COLOR = "#eb6834"
TEXT_COLOR = "#2c2c2a"
SECONDARY_TEXT_COLOR = "#5f5e5a"
GRID_COLOR = "#e3e1da"
FONT_SIZE = 26
TOY_OLD_ABILITIES = np.array([-1.0, 0.0, 1.0])
TOY_DISCRIMINATION = 2.0
TOY_TASKS = (("task A", 0.0, "#888780"), ("task B", 1.5, "#0b3d6e"), ("task C", 3.0, "#b3261e"))
TABLE_SUBSET_SIZE = 25
# note (Haoling Pu): the appendix's discrimination example: four agents at fixed abilities, three tasks that two of them solve.
DISCRIMINATION_EXAMPLE_ABILITIES = np.array([-1.5, -0.5, 0.5, 1.5])
DISCRIMINATION_EXAMPLE_TASKS = (
    ("two strongest", np.array([0, 0, 1, 1])),
    ("first and third", np.array([1, 0, 1, 0])),
    ("two weakest", np.array([1, 1, 0, 0])),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("report/figures"))
    cli_arguments = parser.parse_args()
    cli_arguments.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": FONT_SIZE,
            # note (Haoling Pu): TrueType (42), not the default Type 3, so the report PDF embeds real fonts.
            "pdf.fonttype": 42,
            "text.color": TEXT_COLOR,
            "axes.labelcolor": SECONDARY_TEXT_COLOR,
            "axes.edgecolor": SECONDARY_TEXT_COLOR,
            "xtick.color": SECONDARY_TEXT_COLOR,
            "ytick.color": SECONDARY_TEXT_COLOR,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # note (Haoling Pu): figure 1, the toy. Both panels share the ability axis; tasks and agents sit on it at b_i and theta_j.
    ability_axis = np.linspace(-2.5, 4.5, 400)
    toy_ability_max = TOY_OLD_ABILITIES.max()
    toy_window = np.linspace(
        toy_ability_max, toy_ability_max + ABILITY_PRIOR_SD, FRONTIER_GRID_POINTS
    )
    figure, (probability_axis, information_axis) = plt.subplots(
        1, 2, figsize=(22.0, 7.6), sharex=True
    )
    for axis in (probability_axis, information_axis):
        axis.axvspan(
            toy_ability_max,
            toy_ability_max + ABILITY_PRIOR_SD,
            color=AIM_HIGHER_COLOR,
            alpha=0.10,
            linewidth=0,
        )
        axis.axvline(toy_ability_max, color=TEXT_COLOR, linestyle="--", linewidth=1.5)
        axis.set_xlabel(r"ability $\theta$")
    for name, difficulty, color in TOY_TASKS:
        solve_probability = expit(TOY_DISCRIMINATION * (ability_axis - difficulty))
        old_agent_probability = expit(
            TOY_DISCRIMINATION * (TOY_OLD_ABILITIES - difficulty)
        )
        probability_axis.plot(
            ability_axis, solve_probability, color=color, linewidth=4, label=f"{name}, $b$ = {difficulty:g}"
        )
        probability_axis.scatter([difficulty], [0.5], s=160, color=color, zorder=4)
        probability_axis.scatter(
            TOY_OLD_ABILITIES,
            old_agent_probability,
            marker="s",
            s=110,
            color=color,
            edgecolor="white",
            zorder=4,
        )

        information = TOY_DISCRIMINATION**2 * solve_probability * (1 - solve_probability)
        old_agent_information = (
            TOY_DISCRIMINATION**2 * old_agent_probability * (1 - old_agent_probability)
        )
        window_probability = expit(TOY_DISCRIMINATION * (toy_window - difficulty))
        window_information = (
            TOY_DISCRIMINATION**2 * window_probability * (1 - window_probability)
        )
        information_axis.plot(
            ability_axis,
            information,
            color=color,
            linewidth=4,
            label=f"{name}: {old_agent_information.mean():.2f} / {window_information.mean():.2f}",
        )
        information_axis.scatter(
            TOY_OLD_ABILITIES,
            old_agent_information,
            marker="^",
            s=170,
            color=MAX_INFORMATION_COLOR,
            edgecolor="white",
            zorder=5,
        )
        information_axis.scatter(
            toy_window, window_information, s=22, color=AIM_HIGHER_COLOR, zorder=5
        )
    probability_axis.axhline(0.5, color=GRID_COLOR, linewidth=2, zorder=0)
    probability_axis.scatter(
        TOY_OLD_ABILITIES,
        np.full(len(TOY_OLD_ABILITIES), -0.07),
        marker="^",
        s=300,
        color=MAX_INFORMATION_COLOR,
        clip_on=False,
        zorder=5,
        label=r"selection agents at $\theta_j$",
    )
    probability_axis.set_ylim(-0.09, 1.04)
    probability_axis.set_ylabel(r"chance to solve $P_i(\theta)$")
    probability_axis.set_title("(a) one curve per task, 50% at its $b_i$", loc="left")
    probability_axis.legend(loc="upper left", frameon=False, fontsize=FONT_SIZE - 4)
    information_axis.set_ylim(0, 1.5)
    information_axis.set_ylabel(r"information $I_i(\theta)$")
    information_axis.set_title("(b) peak at $b_i$; mean over each target", loc="left")
    information_axis.legend(
        loc="upper right",
        frameon=False,
        fontsize=FONT_SIZE - 4,
        title="mean I: Max-Info / Aim-Higher",
        title_fontsize=FONT_SIZE - 4,
    )
    figure.tight_layout()
    figure.savefig(cli_arguments.output_dir / "irt_method.pdf")
    for name, difficulty, color in TOY_TASKS:
        old_agent_probability = expit(TOY_DISCRIMINATION * (TOY_OLD_ABILITIES - difficulty))
        window_probability = expit(TOY_DISCRIMINATION * (toy_window - difficulty))
        print(
            f"toy {name}: mean information at the old agents "
            f"{np.mean(TOY_DISCRIMINATION**2 * old_agent_probability * (1 - old_agent_probability)):.2f}, "
            f"in the window {np.mean(TOY_DISCRIMINATION**2 * window_probability * (1 - window_probability)):.2f}"
        )
    for name, solved in DISCRIMINATION_EXAMPLE_TASKS:

        def negative_log_posterior(parameters: np.ndarray) -> float:
            log_discrimination, difficulty = parameters
            logit = np.exp(log_discrimination) * (DISCRIMINATION_EXAMPLE_ABILITIES - difficulty)
            return float(
                np.sum(np.logaddexp(0.0, logit) - solved * logit)
                + 0.5 * log_discrimination**2 / LOG_DISCRIMINATION_PRIOR_SD**2
                + 0.5 * difficulty**2 / DIFFICULTY_PRIOR_SD**2
            )

        fitted = minimize(negative_log_posterior, x0=np.zeros(2)).x
        print(f"discrimination example, solved by the {name}: a = {np.exp(fitted[0]):.2f}, b = {fitted[1]:.2f}")

    # note (Haoling Pu): figure 2, the real table the fit reads. The date split keeps the same 70 % as every other experiment.
    benchmark = load_benchmark(
        "swe_bench_verified", raw_data_dir=cli_arguments.raw_data_dir, seed=0
    )
    outcomes = outcome_matrix(benchmark)
    cutoff_date = benchmark.agents["submit_date"].quantile(0.7)
    agent_split = split_by_date(benchmark.agents, cutoff_date=cutoff_date)
    selection_outcomes = outcomes.loc[agent_split.selection_agent_ids]
    irt_parameters = fit_irt(selection_outcomes)
    ability_max = irt_parameters.ability.max()
    max_information_tasks = irt_parameters.fisher_information(
        irt_parameters.ability.to_numpy()
    ).nlargest(TABLE_SUBSET_SIZE).index
    aim_higher_tasks = irt_parameters.fisher_information(
        np.linspace(ability_max, ability_max + ABILITY_PRIOR_SD, FRONTIER_GRID_POINTS)
    ).nlargest(TABLE_SUBSET_SIZE).index
    solved_by_none = selection_outcomes.columns[selection_outcomes.sum(axis=0) == 0]
    window_center_distance = (irt_parameters.difficulty - (ability_max + ABILITY_PRIOR_SD / 2)).abs()
    selection_pass_rate = selection_outcomes.mean(axis=0)
    print(
        f"SWE-bench Verified date split: theta_max {ability_max:.2f}; "
        f"discrimination 10th / 90th percentile {irt_parameters.discrimination.quantile(0.1):.2f} / {irt_parameters.discrimination.quantile(0.9):.2f}; "
        f"{len(solved_by_none)} tasks solved by none, difficulty {irt_parameters.difficulty[solved_by_none].mean():.2f}"
    )
    print(
        f"selection agents solve {selection_pass_rate[max_information_tasks].mean():.0%} of max-info's {TABLE_SUBSET_SIZE} tasks, "
        f"{selection_pass_rate[aim_higher_tasks].mean():.0%} of aim-higher's"
    )
    for subset_size in (25, 50):
        aim_higher_top = set(
            irt_parameters.fisher_information(
                np.linspace(ability_max, ability_max + ABILITY_PRIOR_SD, FRONTIER_GRID_POINTS)
            ).nlargest(subset_size).index
        )
        nearest_difficulty = set(window_center_distance.nsmallest(subset_size).index)
        print(
            f"k = {subset_size}: ranking by the distance of b from the window centre keeps "
            f"{len(aim_higher_top & nearest_difficulty)} of aim-higher's tasks"
        )
    agent_order = irt_parameters.ability.sort_values().index
    task_order = irt_parameters.difficulty.sort_values().index
    task_position = {task_id: position for position, task_id in enumerate(task_order)}

    figure, axis = plt.subplots(figsize=(22.0, 9.0))
    axis.imshow(
        selection_outcomes.loc[agent_order, task_order].to_numpy(),
        aspect="auto",
        cmap="Greys",
        interpolation="nearest",
        origin="lower",
    )
    for task_ids, color, row in (
        (max_information_tasks, MAX_INFORMATION_COLOR, -4),
        (aim_higher_tasks, AIM_HIGHER_COLOR, -10),
    ):
        axis.scatter(
            [task_position[task_id] for task_id in task_ids],
            [row] * len(task_ids),
            marker="|",
            s=400,
            linewidths=3,
            color=color,
            clip_on=False,
        )
    axis.set_ylim(-13, len(agent_order) - 0.5)
    axis.set_xlabel(r"tasks, sorted by fitted difficulty $b_i$ (easy to hard)")
    axis.set_ylabel(r"agents, by fitted $\theta_j$")
    figure.tight_layout()
    figure.savefig(cli_arguments.output_dir / "agent_task_table.pdf")

    # note (Haoling Pu): figure 3. The test agents' abilities read their full results, so they only show where those agents sit.
    discrimination = irt_parameters.discrimination.to_numpy()
    difficulty = irt_parameters.difficulty.to_numpy()
    test_abilities = []
    for agent_id in agent_split.test_agent_ids:
        solved = outcomes.loc[agent_id, irt_parameters.difficulty.index].to_numpy()

        def negative_log_posterior(ability: float) -> float:
            logit = discrimination * (ability - difficulty)
            return float(
                np.sum(np.logaddexp(0.0, logit) - solved * logit)
                + 0.5 * ability**2 / ABILITY_PRIOR_SD**2
            )

        test_abilities.append(
            minimize_scalar(negative_log_posterior, bounds=(-8, 8), method="bounded").x
        )
    ability_grid = np.linspace(-6, 6, 600)
    test_abilities = np.array(test_abilities)
    test_information_by_method = {}
    figure, axis = plt.subplots(figsize=(22.0, 8.0))
    axis.axvspan(
        ability_max,
        ability_max + ABILITY_PRIOR_SD,
        color=AIM_HIGHER_COLOR,
        alpha=0.10,
        linewidth=0,
    )
    for task_ids, color, label in (
        (max_information_tasks, MAX_INFORMATION_COLOR, "Max-Info's 25 tasks"),
        (aim_higher_tasks, AIM_HIGHER_COLOR, "Aim-Higher's 25 tasks"),
    ):
        subset = pd.Index(task_ids)
        subset_discrimination = irt_parameters.discrimination[subset].to_numpy()
        solve_probability = expit(
            subset_discrimination[None, :]
            * (ability_grid[:, None] - irt_parameters.difficulty[subset].to_numpy()[None, :])
        )
        test_information_by_method[label] = (
            subset_discrimination**2 * solve_probability * (1 - solve_probability)
        ).sum(axis=1)
        axis.plot(
            ability_grid,
            test_information_by_method[label],
            color=color,
            linewidth=5,
            label=label,
        )
    axis.plot(
        irt_parameters.ability,
        np.full(len(irt_parameters.ability), -1.0),
        "|",
        color=SECONDARY_TEXT_COLOR,
        markersize=26,
        markeredgewidth=2.5,
        label="selection agents",
    )
    axis.plot(
        test_abilities,
        np.full(len(test_abilities), -2.6),
        "|",
        color="#1d9e75",
        markersize=26,
        markeredgewidth=2.5,
        label="test agents (diagnostic)",
    )
    axis.axhline(0, color=GRID_COLOR, linewidth=2)
    axis.set_xlabel(r"ability $\theta$")
    axis.set_ylabel(r"test information $T(\theta)$")
    axis.legend(loc="upper left", frameon=False, fontsize=FONT_SIZE - 2)
    figure.tight_layout()
    figure.savefig(cli_arguments.output_dir / "test_information.pdf")
    max_information_curve = test_information_by_method["Max-Info's 25 tasks"]
    aim_higher_curve = test_information_by_method["Aim-Higher's 25 tasks"]
    between_peaks = (ability_grid > 0.5) & (ability_grid < ability_max)
    crossing = ability_grid[between_peaks][
        np.argmin(np.abs(max_information_curve - aim_higher_curve)[between_peaks])
    ]
    max_information_at_test = np.interp(test_abilities, ability_grid, max_information_curve)
    aim_higher_at_test = np.interp(test_abilities, ability_grid, aim_higher_curve)
    print(
        f"test information peaks: max-info {max_information_curve.max():.1f} at {ability_grid[max_information_curve.argmax()]:.2f}, "
        f"aim-higher {aim_higher_curve.max():.1f} at {ability_grid[aim_higher_curve.argmax()]:.2f}; crossing {crossing:.2f}"
    )
    print(
        f"test agents: median ability {np.median(test_abilities):.2f}, {int((test_abilities > ability_max).sum())} of "
        f"{len(test_abilities)} above theta_max; aim-higher's information higher for {np.mean(aim_higher_at_test > max_information_at_test):.0%}; "
        f"mean test information max-info {max_information_at_test.mean():.1f}, aim-higher {aim_higher_at_test.mean():.1f}"
    )


if __name__ == "__main__":
    main()
