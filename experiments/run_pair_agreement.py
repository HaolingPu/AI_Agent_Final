"""Of 100 pairs of test agents, how many does a subset put in the same order as all of SWE-bench Verified?

Kendall tau-b is hard to read as a number of pairs, because a small subset gives many agents the same score. When tau-b is positive
and any pair is tied, (1 + tau) / 2 is above the share of pairs in the same order. This script counts the pairs instead. Each pair of
test agents is in exactly one state:
- same order: the same agent is ahead on the subset and on all tasks;
- reversed: one agent is ahead on the subset, the other one on all tasks;
- tied: the two agents have equal solve rates on the subset, on all tasks or on both.
The three shares are of all pairs and add up to 1, so a tie is never counted as the same order. This was fixed before any share was
seen, but after the taus and the (1 + tau) / 2 values were known. tied_on_all_tasks is the part of tied that no choice of subset can
change, because the full benchmark gives no order to match. tied_on_subset and tied_on_all_tasks can share pairs, so they need not
add up to tied.

Subsets: the splits and random streams of run_subset_size.py (test stage, irt_frontier and random). As there, the selection agents
are bootstrapped on the date and weak-to-strong splits only. Every tau must equal that script's exactly. Up to float error, the three
shares must add up to 1 and tau-b worked out from the shares must match the tau. Otherwise the script stops. Random was added as a
baseline after irt_frontier's shares and an unreviewed count of random's were known.

Read with care:
- The log shows means over the repeats. To round one, average the CSV rows first and do not round the logged value again. Rounded
  shares may not add up to 100.
- The date and weak-to-strong test agents are the same in every repeat, so the repeats say nothing about new agents. Pairs share
  agents, so they are not independent, and every pair counts the same, however close its two agents are. The subset's tasks are
  also part of all tasks.
- Compare methods within a split, not splits. The splits do not rank the same agents, and irt_frontier's order of the splits depends
  on how ties are counted. The gap between two methods depends on it too: part of it can be fewer ties, not fewer reversed pairs.
- The methods have the same number of tasks, not the same cost: for GPT-5, on the date and weak-to-strong splits, irt_frontier's
  tasks cost more (run_gpt5_subset_cost.py).
- Within a repeat, all three splits use the same random subset, so random's rows are not independent.

Writes results/pair_agreement/swe_bench_verified_<subset size>_tasks.csv, one row per (split, repeat, method).
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from subset_eval.data import outcome_matrix
from subset_eval.irt import fit_irt
from subset_eval.loaders import load_benchmark
from subset_eval.metrics import SCORE_DECIMALS, rank_agreement
from subset_eval.seeding import purpose_generator
from subset_eval.select import select_irt_frontier, select_random
from subset_eval.split import split_by_date, split_random, split_weak_to_strong

logger = logging.getLogger(__name__)

SPLIT_KINDS = ("random", "date", "weak_to_strong")
METHODS = ("irt_frontier", "random")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-repeats", type=int, default=20)
    parser.add_argument("--selection-fraction", type=float, default=0.7)
    parser.add_argument("--subset-size", type=int, default=25)
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # note (Haoling Pu): round_trip reads back the exact floats, so the check below can ask for equal taus.
    subset_size_results = pd.read_csv(
        cli_arguments.results_dir / "subset_size" / "swe_bench_verified.csv",
        float_precision="round_trip",
    )
    subset_size_results = subset_size_results[
        (subset_size_results["stage"] == "test")
        & (subset_size_results["method"].isin(METHODS))
        & (subset_size_results["subset_size"] == cli_arguments.subset_size)
    ]
    num_expected_rows = len(SPLIT_KINDS) * len(METHODS) * cli_arguments.num_repeats
    if len(subset_size_results) != num_expected_rows:
        raise ValueError(
            f"run_subset_size.py has {len(subset_size_results)} rows for {cli_arguments.subset_size} tasks, not {num_expected_rows}"
        )
    else:
        pass

    benchmark = load_benchmark(
        "swe_bench_verified",
        raw_data_dir=cli_arguments.raw_data_dir,
        seed=cli_arguments.seed,
    )
    outcomes = outcome_matrix(benchmark)
    date_split = split_by_date(
        benchmark.agents,
        cutoff_date=benchmark.agents["submit_date"].quantile(
            cli_arguments.selection_fraction
        ),
    )
    weak_to_strong_split = split_weak_to_strong(
        outcomes.mean(axis=1), selection_fraction=cli_arguments.selection_fraction
    )

    rows = []
    for repeat in range(cli_arguments.num_repeats):

        def _purpose_generator(purpose: str) -> np.random.Generator:
            return purpose_generator(
                seed=cli_arguments.seed, repeat=repeat, purpose=purpose
            )

        # note (Haoling Pu): purpose strings copied from run_subset_size.py, so the splits and subsets are its test-stage ones.
        for split_kind in SPLIT_KINDS:
            if split_kind == "random":
                agent_split = split_random(
                    benchmark.agents,
                    selection_fraction=cli_arguments.selection_fraction,
                    random_generator=_purpose_generator("random_split"),
                )
                selection_agent_ids = agent_split.selection_agent_ids
            else:
                if split_kind == "date":
                    agent_split = date_split
                else:
                    agent_split = weak_to_strong_split
                selection_agent_ids = (
                    _purpose_generator(f"{split_kind}_selection_bootstrap")
                    .choice(
                        agent_split.selection_agent_ids,
                        size=len(agent_split.selection_agent_ids),
                        replace=True,
                    )
                    .tolist()
                )
            subset_task_ids_by_method = {
                "irt_frontier": select_irt_frontier(
                    fit_irt(outcomes.loc[selection_agent_ids]),
                    subset_size=cli_arguments.subset_size,
                    random_generator=_purpose_generator(
                        f"selection/{split_kind}/irt_frontier/{cli_arguments.subset_size}"
                    ),
                ),
                "random": select_random(
                    outcomes.columns,
                    subset_size=cli_arguments.subset_size,
                    random_generator=_purpose_generator(
                        f"random_subsets/{cli_arguments.subset_size}"
                    ),
                ),
            }
            test_outcomes = outcomes.loc[agent_split.test_agent_ids]
            # note (Haoling Pu): rounded as in rank_agreement, so a tie here is a tie for tau-b too.
            full_solve_rate = (
                test_outcomes.mean(axis=1).round(SCORE_DECIMALS).to_numpy()
            )
            first_agent_index, second_agent_index = np.triu_indices(
                len(test_outcomes), k=1
            )
            full_gap_sign = np.sign(
                full_solve_rate[first_agent_index] - full_solve_rate[second_agent_index]
            )
            for method in METHODS:
                subset_solve_rate = (
                    test_outcomes[subset_task_ids_by_method[method]]
                    .mean(axis=1)
                    .round(SCORE_DECIMALS)
                    .to_numpy()
                )
                subset_gap_sign = np.sign(
                    subset_solve_rate[first_agent_index]
                    - subset_solve_rate[second_agent_index]
                )
                gap_sign_product = full_gap_sign * subset_gap_sign
                rows.append(
                    {
                        "split": split_kind,
                        "repeat": repeat,
                        "method": method,
                        "subset_size": cli_arguments.subset_size,
                        "num_test_agents": len(test_outcomes),
                        "num_pairs": len(first_agent_index),
                        "same_order": np.mean(gap_sign_product > 0),
                        "reversed": np.mean(gap_sign_product < 0),
                        "tied": np.mean(gap_sign_product == 0),
                        "tied_on_subset": np.mean(subset_gap_sign == 0),
                        "tied_on_all_tasks": np.mean(full_gap_sign == 0),
                        "kendall_tau": rank_agreement(
                            full_solve_rate, subset_solve_rate
                        ),
                    }
                )
    results = pd.DataFrame(rows)

    compared = results.merge(
        subset_size_results[["split", "repeat", "method", "kendall_tau"]],
        on=["split", "repeat", "method"],
        suffixes=("", "_subset_size_run"),
        validate="one_to_one",
    )
    has_same_taus = (
        compared["kendall_tau"] == compared["kendall_tau_subset_size_run"]
    ).all()
    tau_from_shares = (results["same_order"] - results["reversed"]) / np.sqrt(
        (1.0 - results["tied_on_subset"]) * (1.0 - results["tied_on_all_tasks"])
    )
    if len(compared) != num_expected_rows or not has_same_taus:
        raise ValueError("the taus differ from run_subset_size.py's")
    elif not np.allclose(
        results[["same_order", "reversed", "tied"]].sum(axis=1),
        1.0,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("the same-order, reversed and tied shares do not add up to 1")
    elif not np.allclose(tau_from_shares, results["kendall_tau"], rtol=0.0, atol=1e-12):
        raise ValueError("the pair shares do not give the taus")
    else:
        logger.info(
            f"{len(compared)} taus equal run_subset_size.py's and match the pair shares"
        )

    output_dir = cli_arguments.results_dir / "pair_agreement"
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(
        output_dir / f"swe_bench_verified_{cli_arguments.subset_size}_tasks.csv",
        index=False,
    )
    logger.info("\nMean over the repeats (compare methods within a split):")
    logger.info(
        results.drop(columns=["repeat", "subset_size"])
        .groupby(["split", "method"])
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
