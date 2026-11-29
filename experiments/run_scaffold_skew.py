"""Why IRT selection loses on Multi-SWE-bench's weak-to-strong split: does its subset shift whole scaffolds against each other?

Multi-SWE-bench is a grid of 3 scaffolds x 12 models. Hypothesis: a 2PL IRT has one ability, so tasks that one scaffold's selection
agents solve look discriminating; on the test agents such a subset then moves each scaffold's agents up or down together, which
reorders scaffolds rather than strength. Per weak-to-strong repeat (run_core_loop.py's split, bootstrap and purpose strings, so the
IRT subsets are its subsets), for X1 irt_frontier, irt_max_information, random among the tasks some selection agent solved, and
plain random:
- tau against the test agents' full ranking;
- each scaffold's share of the selection agents' solves on the subset, its share on every task, and the share a scaffold-free 2PL
  predicts on the subset (sum of sigmoid(a (theta - b)) over its selection agents); observed minus predicted is the part of the
  lean that ability does not explain;
- among the selection agents' failures on the subset, the share that are empty or error patches, per scaffold;
- each test scaffold's shift: its agents' mean (subset solve rate - full solve rate).
Diagnostics that read the test agents' full results, so they explain a loss but are not methods:
- kendall_tau_shift_removed: tau after subtracting each test scaffold's shift from its agents' subset scores (additive);
- kendall_tau_shift_removed_fake_groups: the same with the test agents put in random groups of the scaffolds' sizes, the floor
  that any grouping reaches by reusing the test agents' full scores;
- kendall_tau_scale_removed: tau after dividing each test scaffold's subset scores by its mean subset / full ratio (the subset
  scales scores up several times, so the additive form is not the only fair one);
- kendall_tau_within_scaffold: tau over the pairs of test agents in the same scaffold, weighted by each scaffold's pair count
  (15 pairs here, so coarse), where no scaffold shift can matter.
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from subset_eval.data import outcome_matrix
from subset_eval.irt import fit_irt
from subset_eval.loaders import load_benchmark
from subset_eval.loaders.multi_swe_bench import LANGUAGES, SCAFFOLDS, SUBMISSIONS_ROOT
from subset_eval.metrics import rank_agreement, score_subset
from subset_eval.seeding import purpose_generator
from subset_eval.select import (
    select_irt_frontier,
    select_irt_max_information,
    select_random,
)
from subset_eval.split import split_weak_to_strong

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-repeats", type=int, default=20)
    parser.add_argument("--subset-sizes", type=int, nargs="+", default=[25, 50, 100])
    parser.add_argument("--selection-fraction", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    benchmark = load_benchmark(
        "multi_swe_bench",
        raw_data_dir=cli_arguments.raw_data_dir,
        seed=cli_arguments.seed,
    )
    outcomes = outcome_matrix(benchmark)
    scaffold_by_agent = benchmark.agents.set_index("agent_id")["scaffold"]
    is_empty_or_error = pd.DataFrame(
        False, index=outcomes.index, columns=outcomes.columns
    )
    for agent_id in scaffold_by_agent.index:
        for language in LANGUAGES:
            # note (Haoling Pu): same folder rule and task id prefix as the loader.
            (submission_dir,) = (
                cli_arguments.raw_data_dir / SUBMISSIONS_ROOT / language / "verified"
            ).glob(f"2025????_{agent_id}")
            raw_results = json.loads(
                (submission_dir / "results" / "results.json").read_text()
            )
            is_empty_or_error.loc[
                agent_id,
                [
                    f"{language}/{task_id}"
                    for task_id in raw_results["empty_error_patch_ids"]
                ],
            ] = True
    agent_split = split_weak_to_strong(
        outcomes.mean(axis=1), selection_fraction=cli_arguments.selection_fraction
    )
    test_outcomes = outcomes.loc[agent_split.test_agent_ids]
    test_scaffold = scaffold_by_agent.loc[test_outcomes.index]
    test_full_solve_rate = test_outcomes.mean(axis=1)

    rows = []
    for repeat in range(cli_arguments.num_repeats):

        def _purpose_generator(purpose: str) -> np.random.Generator:
            return purpose_generator(
                seed=cli_arguments.seed, repeat=repeat, purpose=purpose
            )

        def _tau_by_groups(subset_solve_rate: pd.Series, groups: pd.Series) -> float:
            group_shift = (
                (subset_solve_rate - test_full_solve_rate).groupby(groups).mean()
            )
            return score_subset(
                test_outcomes,
                subset_solve_rate - groups.map(group_shift),
                top_k=cli_arguments.top_k,
            ).kendall_tau

        selection_agent_ids = (
            _purpose_generator("weak_to_strong_selection_bootstrap")
            .choice(
                agent_split.selection_agent_ids,
                size=len(agent_split.selection_agent_ids),
                replace=True,
            )
            .tolist()
        )
        selection_outcomes = outcomes.loc[selection_agent_ids]
        selection_scaffold = scaffold_by_agent.loc[selection_agent_ids].to_numpy()
        irt_parameters = fit_irt(selection_outcomes)
        # note (Haoling Pu): fit_irt keeps the bootstrap's row order, so abilities line up with selection_outcomes by position.
        selection_ability = irt_parameters.ability.to_numpy()
        solved_task_ids = outcomes.columns[selection_outcomes.max(axis=0) > 0]
        solves_by_scaffold_all_tasks = (
            selection_outcomes.sum(axis=1).groupby(selection_scaffold).sum()
        )
        fake_test_groups = pd.Series(
            _purpose_generator("fake_scaffold_groups").permutation(
                test_scaffold.to_numpy()
            ),
            index=test_scaffold.index,
        )
        for subset_size in cli_arguments.subset_sizes:
            subset_task_ids_by_method = {
                "random": select_random(
                    outcomes.columns,
                    subset_size=subset_size,
                    random_generator=_purpose_generator(
                        f"random_subsets/{subset_size}"
                    ),
                ),
                "random_among_solved": select_random(
                    solved_task_ids,
                    subset_size=subset_size,
                    random_generator=_purpose_generator(
                        f"random_among_solved/{subset_size}"
                    ),
                ),
                "irt_max_information": select_irt_max_information(
                    irt_parameters,
                    subset_size=subset_size,
                    random_generator=_purpose_generator(
                        f"selection/weak_to_strong/irt_max_information/{subset_size}"
                    ),
                ),
                "irt_frontier": select_irt_frontier(
                    irt_parameters,
                    subset_size=subset_size,
                    random_generator=_purpose_generator(
                        f"selection/weak_to_strong/irt_frontier/{subset_size}"
                    ),
                ),
            }
            for selection_method, subset_task_ids in subset_task_ids_by_method.items():
                subset_selection_outcomes = selection_outcomes[subset_task_ids]
                solves_by_scaffold = (
                    subset_selection_outcomes.sum(axis=1)
                    .groupby(selection_scaffold)
                    .sum()
                )
                predicted_solves_by_scaffold = (
                    pd.Series(
                        expit(
                            irt_parameters.discrimination[subset_task_ids].to_numpy()[
                                None, :
                            ]
                            * (
                                selection_ability[:, None]
                                - irt_parameters.difficulty[subset_task_ids].to_numpy()[
                                    None, :
                                ]
                            )
                        ).sum(axis=1)
                    )
                    .groupby(selection_scaffold)
                    .sum()
                )
                is_failure = subset_selection_outcomes.to_numpy() == 0
                is_empty_failure = (
                    is_empty_or_error.loc[
                        selection_agent_ids, subset_task_ids
                    ].to_numpy()
                    & is_failure
                )
                test_subset_solve_rate = test_outcomes[subset_task_ids].mean(axis=1)
                test_shift_by_scaffold = (
                    (test_subset_solve_rate - test_full_solve_rate)
                    .groupby(test_scaffold)
                    .mean()
                )
                test_scale_by_scaffold = (
                    test_subset_solve_rate.groupby(test_scaffold).mean()
                    / test_full_solve_rate.groupby(test_scaffold).mean()
                )
                within_scaffold_tau = []
                within_scaffold_num_pairs = []
                for scaffold_agent_ids in test_scaffold.groupby(
                    test_scaffold
                ).groups.values():
                    within_scaffold_tau.append(
                        rank_agreement(
                            test_full_solve_rate[scaffold_agent_ids].to_numpy(),
                            test_subset_solve_rate[scaffold_agent_ids].to_numpy(),
                        )
                    )
                    within_scaffold_num_pairs.append(
                        len(scaffold_agent_ids) * (len(scaffold_agent_ids) - 1) // 2
                    )
                row = {
                    "repeat": repeat,
                    "method": selection_method,
                    "subset_size": subset_size,
                    "kendall_tau": score_subset(
                        test_outcomes,
                        test_subset_solve_rate,
                        top_k=cli_arguments.top_k,
                    ).kendall_tau,
                    "kendall_tau_shift_removed": _tau_by_groups(
                        test_subset_solve_rate, test_scaffold
                    ),
                    "kendall_tau_shift_removed_fake_groups": _tau_by_groups(
                        test_subset_solve_rate, fake_test_groups
                    ),
                    "kendall_tau_scale_removed": score_subset(
                        test_outcomes,
                        test_subset_solve_rate
                        / test_scaffold.map(test_scale_by_scaffold),
                        top_k=cli_arguments.top_k,
                    ).kendall_tau,
                    "kendall_tau_within_scaffold": np.average(
                        within_scaffold_tau, weights=within_scaffold_num_pairs
                    ),
                }
                for scaffold in SCAFFOLDS:
                    is_scaffold = selection_scaffold == scaffold
                    row[f"solve_share_{scaffold}"] = (
                        solves_by_scaffold[scaffold] / solves_by_scaffold.sum()
                    )
                    row[f"predicted_solve_share_{scaffold}"] = (
                        predicted_solves_by_scaffold[scaffold]
                        / predicted_solves_by_scaffold.sum()
                    )
                    row[f"solve_share_all_tasks_{scaffold}"] = (
                        solves_by_scaffold_all_tasks[scaffold]
                        / solves_by_scaffold_all_tasks.sum()
                    )
                    row[f"empty_share_of_failures_{scaffold}"] = (
                        is_empty_failure[is_scaffold].sum()
                        / is_failure[is_scaffold].sum()
                    )
                    row[f"test_shift_{scaffold}"] = test_shift_by_scaffold[scaffold]
                rows.append(row)
        logger.info(f"repeat {repeat} done")

    skew = pd.DataFrame(rows)
    output_path = cli_arguments.output_dir / "multi_swe_bench_scaffold_skew.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    skew.to_csv(output_path, index=False)
    logger.info(
        f"mean over {cli_arguments.num_repeats} repeats:\n"
        f"{skew.drop(columns='repeat').groupby(['subset_size', 'method']).mean().round(3).T.to_string()}"
    )
    logger.info(f"wrote {len(skew)} rows to {output_path}")


if __name__ == "__main__":
    main()
