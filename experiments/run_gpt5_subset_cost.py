"""What one GPT-5 run on SWE-bench Verified costs: all 500 tasks against a subset, in that run's recorded dollars.

GPT-5 (medium effort, mini-SWE-agent) has a recorded cost on every task, so a subset's cost is the sum over its tasks, with no
cost model. Nothing here shows that the recorded cost is the amount billed. run_cost.py instead uses the median cost share over
all the agents with a known cost. This is one agent, one scaffold and one trial per task.

Subsets: the date and weak-to-strong splits, selection-agent bootstrap and random streams of run_subset_size.py. Every tau must
equal that script's test-stage tau exactly; a mismatch stops the script. A tau compares the rankings of all the test agents, not
only GPT-5. Selecting tasks needs the selection agents' results on every task; they are public, so their cost is not counted.

GPT-5's role differs by split (is_test_agent in the output):
- Date: GPT-5 is a test agent, so its outcomes are not used to pick the tasks. It is one only just: its date is the cutoff date.
- Weak to strong: GPT-5 is a selection agent. Its outcomes can affect which tasks are picked and the taus do not rank it, so those
  dollars are not a new agent's cost. This split also needs the test agents' scores, so it cannot be used in practice.

Random at no more cost (rule set before any result of this script was seen, but after run_cost.py's date-split costs and
run_subset_size.py's taus were known): irt_frontier's tasks cost more than random ones, so each irt_frontier size is compared with
the largest random size on the grid whose mean cost over the repeats is not higher. The gap is irt_frontier's tau minus random's
with the same repeat number, with a 95 % bootstrap interval over the repeats. The two methods share no random draws, so the
pairing removes no shared noise.

Read with care:
- The matched random subset always costs less, on average by 12.5 % on the date split and 11.1 % on weak to strong (up to 22.6 %
  and 26.5 %). This favours irt_frontier, so the rows are not "the same money", and some of its wins come from the coarse size grid.
- The match uses GPT-5's own costs on these subsets, so it is made in hindsight. Nobody could know it before the run.
- The test agents are fixed, so the intervals leave out uncertainty about new agents, and there is no correction for multiple
  comparisons. Random subsets are the same on both splits, so the splits are not independent evidence.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from subset_eval.data import outcome_matrix
from subset_eval.intervals import bootstrap_mean_interval
from subset_eval.irt import fit_irt
from subset_eval.loaders import load_benchmark
from subset_eval.metrics import rank_agreement
from subset_eval.seeding import purpose_generator
from subset_eval.select import (
    select_irt_frontier,
    select_irt_max_information,
    select_random,
)
from subset_eval.split import split_by_date, split_weak_to_strong

logger = logging.getLogger(__name__)

GPT5_AGENT_ID = "20250807_mini-v1.7.0_gpt-5"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-repeats", type=int, default=20)
    parser.add_argument("--selection-fraction", type=float, default=0.7)
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    benchmark = load_benchmark(
        "swe_bench_verified",
        raw_data_dir=cli_arguments.raw_data_dir,
        seed=cli_arguments.seed,
    )
    outcomes = outcome_matrix(benchmark)
    gpt5_runs = benchmark.runs[benchmark.runs["agent_id"] == GPT5_AGENT_ID]
    gpt5_task_cost_usd = gpt5_runs.set_index("task_id")["cost_usd"].loc[
        outcomes.columns
    ]
    if len(gpt5_runs) != outcomes.shape[1] or gpt5_task_cost_usd.isna().any():
        raise ValueError(f"{GPT5_AGENT_ID} needs one run with a cost on every task")
    else:
        logger.info(
            f"all {len(gpt5_task_cost_usd)} tasks: ${gpt5_task_cost_usd.sum():.2f}, ${gpt5_task_cost_usd.mean():.4f} per task "
            f"(${gpt5_task_cost_usd.min():.2f} to ${gpt5_task_cost_usd.max():.2f})"
        )

    # note (Haoling Pu): round_trip reads back the exact floats, so the check below can ask for equal taus.
    subset_size_results = pd.read_csv(
        cli_arguments.results_dir / "subset_size" / "swe_bench_verified.csv",
        float_precision="round_trip",
    )
    subset_size_results = subset_size_results[
        (subset_size_results["stage"] == "test")
        & (subset_size_results["split"] != "random")
    ]
    subset_sizes = sorted(subset_size_results["subset_size"].unique())
    agent_split_by_kind = {
        "date": split_by_date(
            benchmark.agents,
            cutoff_date=benchmark.agents["submit_date"].quantile(
                cli_arguments.selection_fraction
            ),
        ),
        "weak_to_strong": split_weak_to_strong(
            outcomes.mean(axis=1), selection_fraction=cli_arguments.selection_fraction
        ),
    }

    rows = []
    for repeat in range(cli_arguments.num_repeats):

        def _purpose_generator(purpose: str) -> np.random.Generator:
            return purpose_generator(
                seed=cli_arguments.seed, repeat=repeat, purpose=purpose
            )

        for split_kind, agent_split in agent_split_by_kind.items():
            # note (Haoling Pu): purpose strings copied from run_subset_size.py, so the subsets are its test-stage subsets.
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
            full_solve_rate = test_outcomes.mean(axis=1).to_numpy()
            irt_parameters = fit_irt(outcomes.loc[selection_agent_ids])
            for subset_size in subset_sizes:
                subset_task_ids_by_method = {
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
                for (
                    selection_method,
                    subset_task_ids,
                ) in subset_task_ids_by_method.items():
                    rows.append(
                        {
                            "split": split_kind,
                            "repeat": repeat,
                            "method": selection_method,
                            "subset_size": subset_size,
                            "is_test_agent": GPT5_AGENT_ID
                            in agent_split.test_agent_ids,
                            "gpt5_cost_usd": gpt5_task_cost_usd[subset_task_ids].sum(),
                            "kendall_tau": rank_agreement(
                                full_solve_rate,
                                test_outcomes[subset_task_ids].mean(axis=1).to_numpy(),
                            ),
                        }
                    )
    results = pd.DataFrame(rows)

    compared = results.merge(
        subset_size_results,
        on=["split", "repeat", "method", "subset_size"],
        suffixes=("", "_subset_size_run"),
        validate="one_to_one",
    )
    has_same_taus = (
        compared["kendall_tau"] == compared["kendall_tau_subset_size_run"]
    ).all()
    if (
        len(compared) != len(results)
        or len(compared) != len(subset_size_results)
        or not has_same_taus
    ):
        raise ValueError("the taus differ from run_subset_size.py's")
    else:
        logger.info(f"{len(compared)} taus equal run_subset_size.py's")

    summary = results.groupby(["split", "method", "subset_size"]).agg(
        is_test_agent=("is_test_agent", "first"),
        mean_cost_usd=("gpt5_cost_usd", "mean"),
        lowest_cost_usd=("gpt5_cost_usd", "min"),
        highest_cost_usd=("gpt5_cost_usd", "max"),
        mean_tau=("kendall_tau", "mean"),
    )
    tau_by_repeat = results.pivot_table(
        index="repeat",
        columns=["split", "method", "subset_size"],
        values="kendall_tau",
    )
    same_money_rows = []
    for split_kind in agent_split_by_kind:
        random_cost_usd = summary.loc[(split_kind, "random"), "mean_cost_usd"]
        for subset_size in subset_sizes:
            frontier_cost_usd = summary.loc[
                (split_kind, "irt_frontier", subset_size), "mean_cost_usd"
            ]
            random_size = random_cost_usd.index[
                random_cost_usd <= frontier_cost_usd
            ].max()
            per_repeat_gap = (
                tau_by_repeat[(split_kind, "irt_frontier", subset_size)]
                - tau_by_repeat[(split_kind, "random", random_size)]
            )
            gap_low, gap_high = bootstrap_mean_interval(
                per_repeat_gap,
                seed=cli_arguments.seed,
                purpose=f"same_money/{split_kind}/{subset_size}",
            )
            same_money_rows.append(
                {
                    "split": split_kind,
                    "frontier_size": subset_size,
                    "frontier_cost_usd": frontier_cost_usd,
                    "frontier_tau": summary.loc[
                        (split_kind, "irt_frontier", subset_size), "mean_tau"
                    ],
                    "random_size": random_size,
                    "random_cost_usd": random_cost_usd.loc[random_size],
                    "random_tau": summary.loc[
                        (split_kind, "random", random_size), "mean_tau"
                    ],
                    "tau_gap": per_repeat_gap.mean(),
                    "gap_low": gap_low,
                    "gap_high": gap_high,
                }
            )
    same_money = pd.DataFrame(same_money_rows)

    output_dir = cli_arguments.results_dir / "gpt5_subset_cost"
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "per_repeat.csv", index=False)
    same_money.to_csv(output_dir / "same_money.csv", index=False)
    logger.info("\nGPT-5's cost and the mean tau over the repeats:")
    logger.info(summary.round(3).to_string())
    logger.info("\nirt_frontier against random tasks that cost no more:")
    logger.info(same_money.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
