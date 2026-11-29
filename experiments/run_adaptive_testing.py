"""Adaptive testing (Fluid Benchmarking style) against fixed subsets, on the random, date and weak-to-strong splits.

Every test agent gets k tasks chosen one at a time at (or, for `_aim_higher`, above) its current ability estimate
(subset_eval/adaptive.py), with task parameters
from a 2PL fit on the selection agents, and is ranked by its MAP ability estimate. Two priors: centred at the selection agents'
mean fitted ability (as in Fluid Benchmarking), and at the strongest selection agent's ability (expecting new agents at the frontier).
Each prior also runs aiming higher (`_aim_higher`): every task is the one most informative at the current estimate plus
irt_frontier's headroom (one prior SD), fixed in advance, not tuned. X1 spreads its aim from the best selection agent to one headroom
above it (centre about half a headroom up); here every task is aimed the full headroom above the agent's own estimate.
One adaptive run per split, prior and aim gives every k as a prefix of the same test, so results across k are paired.
Adaptive testing changes two things at once, the tasks (per agent) and the score (MAP ability instead of a plain mean), so the fixed
subsets are also scored by MAP ability with the selection-mean prior (`random_map`, `irt_max_information_map`,
`irt_frontier_map`): adaptive against irt_frontier_map isolates the adaptive choice of tasks, and irt_frontier_map against
irt_frontier the scoring. irt_max_information, the fixed subset aimed at the selection agents, is there too.
Splits, selection-agent bootstrap, IRT fit and random streams are run_core_loop.py's, so the random, irt_max_information and
irt_frontier rows reproduce its rows, and every method is read against plain random on the same split and repeat.
"""

import argparse
import logging
from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd

from subset_eval.adaptive import map_ability, run_adaptive_test
from subset_eval.data import outcome_matrix
from subset_eval.intervals import bootstrap_mean_interval
from subset_eval.irt import fit_irt
from subset_eval.loaders import BenchmarkName, load_benchmark
from subset_eval.metrics import score_subset
from subset_eval.seeding import purpose_generator
from subset_eval.select import (
    FRONTIER_HEADROOM,
    select_irt_frontier,
    select_irt_max_information,
    select_random,
)
from subset_eval.split import (
    AgentSplit,
    split_by_date,
    split_random,
    split_weak_to_strong,
)

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-repeats", type=int, default=20)
    parser.add_argument("--subset-sizes", type=int, nargs="+", required=True)
    parser.add_argument("--selection-fraction", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--benchmark", choices=get_args(BenchmarkName), required=True)
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    benchmark = load_benchmark(
        cli_arguments.benchmark,
        raw_data_dir=cli_arguments.raw_data_dir,
        seed=cli_arguments.seed,
    )
    outcomes = outcome_matrix(benchmark)
    # note (Haoling Pu): same cutoff rule as run_core_loop.py, so the date split is its date split.
    cutoff_date = benchmark.agents["submit_date"].quantile(
        cli_arguments.selection_fraction
    )

    rows = []
    for repeat in range(cli_arguments.num_repeats):

        def _purpose_generator(purpose: str) -> np.random.Generator:
            return purpose_generator(
                seed=cli_arguments.seed, repeat=repeat, purpose=purpose
            )

        for split_kind in ("random", "date", "weak_to_strong"):
            # note (Haoling Pu): splits, bootstrap and purpose strings copied from run_core_loop.py, so every random draw is the same as there.
            if split_kind == "random":
                agent_split: AgentSplit = split_random(
                    benchmark.agents,
                    selection_fraction=cli_arguments.selection_fraction,
                    random_generator=_purpose_generator("random_split"),
                )
            elif split_kind == "date":
                agent_split = split_by_date(benchmark.agents, cutoff_date=cutoff_date)
            else:
                agent_split = split_weak_to_strong(
                    outcomes.mean(axis=1),
                    selection_fraction=cli_arguments.selection_fraction,
                )
            if split_kind == "random":
                selection_agent_ids = agent_split.selection_agent_ids
            else:
                selection_agent_ids = (
                    _purpose_generator(f"{split_kind}_selection_bootstrap")
                    .choice(
                        agent_split.selection_agent_ids,
                        size=len(agent_split.selection_agent_ids),
                        replace=True,
                    )
                    .tolist()
                )
            test_outcomes = outcomes.loc[agent_split.test_agent_ids]
            irt_parameters = fit_irt(outcomes.loc[selection_agent_ids])
            selection_mean_ability = float(irt_parameters.ability.mean())
            best_selection_ability = float(irt_parameters.ability.max())
            # note (Haoling Pu): the _aim_higher pair aims one irt_frontier headroom above the estimate, fixed in advance, not tuned.
            adaptive_setting_by_method = {
                "adaptive": {
                    "prior_mean": selection_mean_ability,
                    "aim_above_estimate": 0.0,
                },
                "adaptive_frontier_prior": {
                    "prior_mean": best_selection_ability,
                    "aim_above_estimate": 0.0,
                },
                "adaptive_aim_higher": {
                    "prior_mean": selection_mean_ability,
                    "aim_above_estimate": FRONTIER_HEADROOM,
                },
                "adaptive_frontier_prior_aim_higher": {
                    "prior_mean": best_selection_ability,
                    "aim_above_estimate": FRONTIER_HEADROOM,
                },
            }
            adaptive_result_by_method = {
                selection_method: run_adaptive_test(
                    irt_parameters,
                    test_outcomes,
                    checkpoints=cli_arguments.subset_sizes,
                    random_generator=_purpose_generator(
                        f"adaptive/{split_kind}/{selection_method}"
                    ),
                    **adaptive_setting,
                )
                for selection_method, adaptive_setting in adaptive_setting_by_method.items()
            }
            test_difficulty = irt_parameters.difficulty.loc[
                test_outcomes.columns
            ].to_numpy()
            test_discrimination = irt_parameters.discrimination.loc[
                test_outcomes.columns
            ].to_numpy()
            test_solve_rate = test_outcomes.to_numpy(dtype=float)
            for subset_size in cli_arguments.subset_sizes:
                estimate_by_method = {}
                solve_rate_on_tasks_by_method = {}
                num_distinct_tasks_by_method = {}
                fixed_subsets = {
                    "random": select_random(
                        outcomes.columns,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"random_subsets/{subset_size}"
                        ),
                    ),
                    "irt_max_information": select_irt_max_information(
                        irt_parameters,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"selection/{split_kind}/irt_max_information/{subset_size}"
                        ),
                    ),
                    "irt_frontier": select_irt_frontier(
                        irt_parameters,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"selection/{split_kind}/irt_frontier/{subset_size}"
                        ),
                    ),
                }
                for selection_method, subset_task_ids in fixed_subsets.items():
                    subset_outcomes = test_outcomes[subset_task_ids]
                    estimate_by_method[selection_method] = subset_outcomes.mean(axis=1)
                    # note (Haoling Pu): the same tasks scored as adaptive testing scores them, so the score's effect can be told apart from the tasks'.
                    is_in_subset = np.broadcast_to(
                        test_outcomes.columns.isin(subset_task_ids),
                        test_solve_rate.shape,
                    )
                    estimate_by_method[f"{selection_method}_map"] = pd.Series(
                        map_ability(
                            difficulty=test_difficulty,
                            discrimination=test_discrimination,
                            solve_rate=test_solve_rate,
                            is_administered=is_in_subset,
                            prior_mean=selection_mean_ability,
                            start_ability=np.full(
                                len(test_outcomes), selection_mean_ability
                            ),
                        ),
                        index=test_outcomes.index,
                    )
                    for method_name in (selection_method, f"{selection_method}_map"):
                        solve_rate_on_tasks_by_method[method_name] = (
                            subset_outcomes.to_numpy().mean()
                        )
                        num_distinct_tasks_by_method[method_name] = subset_size
                for (
                    selection_method,
                    adaptive_result,
                ) in adaptive_result_by_method.items():
                    estimate_by_method[selection_method] = (
                        adaptive_result.ability_by_num_tasks[subset_size]
                    )
                    solve_rate_on_tasks_by_method[selection_method] = (
                        adaptive_result.solve_rate_on_administered_by_num_tasks[
                            subset_size
                        ].mean()
                    )
                    # note (Haoling Pu): the tasks the whole test pool must keep at this budget; each agent still runs subset_size of them.
                    num_distinct_tasks_by_method[selection_method] = len(
                        {
                            task_id
                            for task_ids in adaptive_result.administered_task_ids.values()
                            for task_id in task_ids[:subset_size]
                        }
                    )
                for selection_method, estimate in estimate_by_method.items():
                    subset_score = score_subset(
                        test_outcomes, estimate, top_k=cli_arguments.top_k
                    )
                    rows.append(
                        {
                            "split": split_kind,
                            "repeat": repeat,
                            "method": selection_method,
                            "subset_size": subset_size,
                            "num_test_agents": len(test_outcomes),
                            "kendall_tau": subset_score.kendall_tau,
                            "top_k_overlap": subset_score.top_k_overlap,
                            "test_mean_solve_rate_on_tasks": solve_rate_on_tasks_by_method[
                                selection_method
                            ],
                            "num_distinct_tasks": num_distinct_tasks_by_method[
                                selection_method
                            ],
                        }
                    )
        logger.info(f"repeat {repeat} done")

    results = pd.DataFrame(rows)
    output_path = cli_arguments.output_dir / f"{benchmark.name}_adaptive_testing.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    kendall_tau_table = results.pivot_table(
        index=["split", "subset_size", "repeat"],
        columns="method",
        values="kendall_tau",
    )
    summary_rows = []
    for (split_kind, subset_size), split_tau in kendall_tau_table.groupby(
        level=["split", "subset_size"]
    ):
        for selection_method in kendall_tau_table.columns.drop("random"):
            per_repeat_gap = split_tau[selection_method] - split_tau["random"]
            low, high = bootstrap_mean_interval(
                per_repeat_gap,
                seed=cli_arguments.seed,
                purpose=f"{benchmark.name}/{split_kind}/{subset_size}/{selection_method}",
            )
            summary_rows.append(
                {
                    "split": split_kind,
                    "k": subset_size,
                    "method": selection_method,
                    "minus random": f"{per_repeat_gap.mean():+.3f} [{low:+.3f}, {high:+.3f}]",
                }
            )
    logger.info(
        pd.DataFrame(summary_rows)
        .pivot(index=["split", "k"], columns="method", values="minus random")
        .to_string()
    )
    logger.info(f"wrote {len(results)} rows to {output_path}")


if __name__ == "__main__":
    main()
