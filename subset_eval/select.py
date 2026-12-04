"""Task selection methods: each returns the task ids of one subset."""

import numpy as np
import pandas as pd

from subset_eval.irt import ABILITY_PRIOR_SD, IrtParameters
from subset_eval.metrics import SCORE_DECIMALS

# note (Haoling Pu): Ndzomga (arXiv 2603.23749) keeps tasks that 30-70 % of past agents solved.
PASS_RATE_BAND = (0.3, 0.7)
# note (Haoling Pu): X1 aims the subset from the best selection agent to one ability prior SD beyond it, on an even grid.
FRONTIER_HEADROOM = ABILITY_PRIOR_SD
FRONTIER_GRID_POINTS = 21


def select_random(
    task_ids: pd.Index, *, subset_size: int, random_generator: np.random.Generator
) -> list[str]:
    """Floor baseline: a uniform random subset that ignores every agent's results."""
    return random_generator.choice(
        task_ids.to_numpy(), size=subset_size, replace=False
    ).tolist()


def select_stratified(
    selection_outcomes: pd.DataFrame,
    *,
    subset_size: int,
    random_generator: np.random.Generator,
) -> list[str]:
    """Sort tasks by the selection agents' pass rate, cut them into subset_size near-equal groups, draw one per group.

    The subset keeps the full benchmark's mix of easy, medium and hard tasks, which a random subset only does on average.
    """
    pass_rate = selection_outcomes.mean(axis=0).round(SCORE_DECIMALS)
    if subset_size > len(pass_rate):
        raise ValueError(
            f"subset_size {subset_size} exceeds the {len(pass_rate)} tasks"
        )
    else:
        pass
    # note (Haoling Pu): many tasks share a pass rate (0 or 1 especially), so a random draw orders ties before cutting the groups.
    task_ids_by_difficulty = (
        pd.DataFrame(
            {
                "pass_rate": pass_rate,
                "tie_break_draw": random_generator.random(len(pass_rate)),
            }
        )
        .sort_values(["pass_rate", "tie_break_draw"])
        .index.to_numpy()
    )
    return [
        random_generator.choice(difficulty_group)
        for difficulty_group in np.array_split(task_ids_by_difficulty, subset_size)
    ]


def select_pass_rate_band(
    selection_outcomes: pd.DataFrame,
    *,
    subset_size: int,
    random_generator: np.random.Generator,
) -> list[str]:
    """Keep tasks the selection agents solved 30-70 % of the time, in random order.

    When the band holds fewer than subset_size tasks, the rest are the tasks closest to the band.
    """
    pass_rate = selection_outcomes.mean(axis=0).round(SCORE_DECIMALS)
    if subset_size > len(pass_rate):
        raise ValueError(
            f"subset_size {subset_size} exceeds the {len(pass_rate)} tasks"
        )
    else:
        pass
    band_low, band_high = PASS_RATE_BAND
    distance_to_band = np.maximum(band_low - pass_rate, pass_rate - band_high).clip(
        lower=0.0
    )
    # note (Haoling Pu): a random draw breaks ties, so tasks inside the band (distance 0) come out in random order.
    ranked_tasks = pd.DataFrame(
        {
            "distance_to_band": distance_to_band,
            "tie_break_draw": random_generator.random(len(pass_rate)),
        }
    ).sort_values(["distance_to_band", "tie_break_draw"])
    return ranked_tasks.index[:subset_size].tolist()


def select_irt_max_information(
    irt_parameters: IrtParameters,
    *,
    subset_size: int,
    random_generator: np.random.Generator,
) -> list[str]:
    """Keep the tasks with the highest Fisher information over the selection agents' abilities.

    The chosen tasks cluster near the selection agents' abilities; newer, stronger agents may sit elsewhere.
    This is IRT max-information selection; tinyBenchmarks' anchor points are in subset_eval/tiny_benchmarks.py.
    """
    fisher_information = irt_parameters.fisher_information(
        irt_parameters.ability.to_numpy()
    )
    if subset_size > len(fisher_information):
        raise ValueError(
            f"subset_size {subset_size} exceeds the {len(fisher_information)} tasks"
        )
    else:
        pass
    # note (Haoling Pu): tasks with one response pattern share one information value; a random draw breaks those ties instead of task-id order (e.g. language on Multi-SWE-bench), and rounding makes float-noise near-ties real ties.
    ranked_tasks = pd.DataFrame(
        {
            "fisher_information": fisher_information.round(SCORE_DECIMALS),
            "tie_break_draw": random_generator.random(len(fisher_information)),
        }
    ).sort_values(["fisher_information", "tie_break_draw"], ascending=[False, True])
    return ranked_tasks.index[:subset_size].tolist()


def select_irt_frontier(
    irt_parameters: IrtParameters,
    *,
    subset_size: int,
    random_generator: np.random.Generator,
    headroom: float = FRONTIER_HEADROOM,
) -> list[str]:
    """X1: keep the tasks with the highest Fisher information over abilities from the best selection agent to `headroom` beyond it (default one prior SD).

    Later agents are stronger, so the subset is aimed slightly above the current best rather than at the selection agents' average,
    which is where select_irt_max_information aims and why it fails on stronger agents (X5).
    Tasks no selection agent solves are not drawn in: they all get one fitted difficulty far above the window (4.8 against [2.5, 3.5] on
    SWE-bench Verified's date split), so they carry little information there.
    """
    target_ability = np.linspace(
        irt_parameters.ability.max(),
        irt_parameters.ability.max() + headroom,
        FRONTIER_GRID_POINTS,
    )
    fisher_information = irt_parameters.fisher_information(target_ability)
    if subset_size > len(fisher_information):
        raise ValueError(
            f"subset_size {subset_size} exceeds the {len(fisher_information)} tasks"
        )
    else:
        pass
    # note (Haoling Pu): tasks with one response pattern share one information value; a random draw breaks those ties instead of task-id order (e.g. language on Multi-SWE-bench), and rounding makes float-noise near-ties real ties.
    ranked_tasks = pd.DataFrame(
        {
            "fisher_information": fisher_information.round(SCORE_DECIMALS),
            "tie_break_draw": random_generator.random(len(fisher_information)),
        }
    ).sort_values(["fisher_information", "tie_break_draw"], ascending=[False, True])
    return ranked_tasks.index[:subset_size].tolist()
