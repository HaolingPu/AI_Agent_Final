"""Does dropping the questions answered below a guess rescue X1 on multiple-choice data? (MMLU, FINDINGS §3)

On a 4-choice test, a question whose mean correctness is below a uniform guess's mostly draws models to one wrong option (a lure
or a wrong answer key). The 2PL fit has no guessing floor, so it reads such a question as one of the hardest, and irt_frontier (X1)
aims there. This run drops, per split and repeat, every question whose mean correctness over the selection agents (after the
bootstrap, as fitted) is below --guess-rate, refits the 2PL on the questions kept and selects from them. Only the selection agents'
answers decide what is dropped; the test agents are still ranked against their full-benchmark score over every question. The 2PL
on the kept questions still has no guessing floor, so X1 may move to the questions just above the cut; the summary prints the
selection and test agents' solve rate on each subset to show where it lands.

Splits, selection-agent bootstrap, 2PL fit and random streams are run_core_loop.py's (and run_adaptive_testing.py's), so the
unfiltered rows reproduce theirs. Methods, each read against plain random on the same split and repeat:
- random, irt_frontier, irt_max_information: every question, as in the core loop;
- random_kept: random among the kept questions, i.e. the effect of dropping them alone (the kept pool is also easier);
- irt_frontier_kept, irt_max_information_kept: chosen from the 2PL refit on the kept questions.
"""

import argparse
import logging
from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd

from subset_eval.data import outcome_matrix
from subset_eval.intervals import bootstrap_mean_interval
from subset_eval.irt import fit_irt
from subset_eval.loaders import BenchmarkName, load_benchmark
from subset_eval.metrics import SCORE_DECIMALS, score_subset
from subset_eval.seeding import purpose_generator
from subset_eval.select import (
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
    parser.add_argument(
        "--guess-rate",
        type=float,
        required=True,
        help="a uniform guess's chance of being right, e.g. 0.25 for 4 choices",
    )
    parser.add_argument("--selection-fraction", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--benchmark", choices=get_args(BenchmarkName), required=True)
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/guess_filter"))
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
            selection_outcomes = outcomes.loc[selection_agent_ids]
            test_outcomes = outcomes.loc[agent_split.test_agent_ids]
            # note (Haoling Pu): rounded like every other pass-rate threshold, so a multi-trial rate of exactly the guess rate is kept.
            kept_task_ids = selection_outcomes.columns[
                selection_outcomes.mean(axis=0).round(SCORE_DECIMALS)
                >= cli_arguments.guess_rate
            ]
            if max(cli_arguments.subset_sizes) > len(kept_task_ids):
                raise ValueError(
                    f"{split_kind} repeat {repeat}: {len(kept_task_ids)} questions kept, fewer than k = {max(cli_arguments.subset_sizes)}"
                )
            else:
                pass
            irt_parameters = fit_irt(selection_outcomes)
            kept_irt_parameters = fit_irt(selection_outcomes[kept_task_ids])
            for subset_size in cli_arguments.subset_sizes:
                # note (Haoling Pu): a _kept method uses its unfiltered twin's purpose string, so with nothing dropped the twins are identical.
                subset_task_ids_by_method = {
                    "random": select_random(
                        outcomes.columns,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"random_subsets/{subset_size}"
                        ),
                    ),
                    "random_kept": select_random(
                        kept_task_ids,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"random_subsets/{subset_size}"
                        ),
                    ),
                    "irt_frontier": select_irt_frontier(
                        irt_parameters,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"selection/{split_kind}/irt_frontier/{subset_size}"
                        ),
                    ),
                    "irt_frontier_kept": select_irt_frontier(
                        kept_irt_parameters,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"selection/{split_kind}/irt_frontier/{subset_size}"
                        ),
                    ),
                    "irt_max_information": select_irt_max_information(
                        irt_parameters,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"selection/{split_kind}/irt_max_information/{subset_size}"
                        ),
                    ),
                    "irt_max_information_kept": select_irt_max_information(
                        kept_irt_parameters,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"selection/{split_kind}/irt_max_information/{subset_size}"
                        ),
                    ),
                }
                for (
                    selection_method,
                    subset_task_ids,
                ) in subset_task_ids_by_method.items():
                    subset_outcomes = test_outcomes[subset_task_ids]
                    subset_score = score_subset(
                        test_outcomes,
                        subset_outcomes.mean(axis=1),
                        top_k=cli_arguments.top_k,
                    )
                    rows.append(
                        {
                            "split": split_kind,
                            "repeat": repeat,
                            "method": selection_method,
                            "subset_size": subset_size,
                            "num_kept_tasks": len(kept_task_ids),
                            "kendall_tau": subset_score.kendall_tau,
                            "top_k_overlap": subset_score.top_k_overlap,
                            "test_mean_solve_rate_on_subset": subset_outcomes.to_numpy().mean(),
                            "selection_mean_solve_rate_on_subset": selection_outcomes[
                                subset_task_ids
                            ]
                            .to_numpy()
                            .mean(),
                        }
                    )
        logger.info(f"repeat {repeat} done")

    results = pd.DataFrame(rows)
    output_path = cli_arguments.output_dir / f"{benchmark.name}_guess_filter.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    # note (Haoling Pu): pivot, not pivot_table, so a duplicated row raises instead of being averaged.
    kendall_tau_table = results.pivot(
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
        f"questions kept of {outcomes.shape[1]} (mean over repeats): "
        f"{results.groupby('split')['num_kept_tasks'].mean().round().astype(int).to_dict()}"
    )
    logger.info(
        pd.DataFrame(summary_rows)
        .pivot(index=["split", "k"], columns="method", values="minus random")
        .to_string()
    )
    for solve_rate_column in (
        "selection_mean_solve_rate_on_subset",
        "test_mean_solve_rate_on_subset",
    ):
        logger.info(
            f"{solve_rate_column} (mean over repeats):\n"
            + results.pivot_table(
                index=["split", "subset_size"],
                columns="method",
                values=solve_rate_column,
            )
            .round(3)
            .to_string()
        )
    logger.info(f"wrote {len(results)} rows to {output_path}")


if __name__ == "__main__":
    main()
