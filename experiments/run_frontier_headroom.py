"""X1 ablation: does the result depend on how far above the best selection agent irt_frontier aims?

irt_frontier keeps the tasks with the most Fisher information over abilities from the best selection agent to `headroom` beyond it.
The default headroom is one prior SD (ABILITY_PRIOR_SD); this run tries --headrooms (in prior SDs) on the random, date and
weak-to-strong splits of run_core_loop.py, with its splits, its selection-agent bootstrap and its random streams, so the random
subsets are run_core_loop.py's and headroom 1 reproduces its irt_frontier rows. Each headroom is read against plain random on the
same split and repeat.
"""

import argparse
import logging
from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd

from subset_eval.data import outcome_matrix
from subset_eval.intervals import bootstrap_mean_interval
from subset_eval.irt import ABILITY_PRIOR_SD, fit_irt
from subset_eval.loaders import BenchmarkName, load_benchmark
from subset_eval.metrics import score_subset
from subset_eval.seeding import purpose_generator
from subset_eval.select import select_irt_frontier, select_random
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
        "--headrooms",
        type=float,
        nargs="+",
        default=[0.0, 0.5, 1.0, 1.5, 2.0],
        help="in prior SDs; 1 is irt_frontier's default",
    )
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
            for subset_size in cli_arguments.subset_sizes:
                subset_task_ids_by_method = {
                    "random": select_random(
                        outcomes.columns,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"random_subsets/{subset_size}"
                        ),
                    )
                }
                for headroom_in_prior_sds in cli_arguments.headrooms:
                    # note (Haoling Pu): one random stream for every headroom, so only the aim changes, not the tie-breaking draws.
                    subset_task_ids_by_method[
                        f"irt_frontier_headroom_{headroom_in_prior_sds}"
                    ] = select_irt_frontier(
                        irt_parameters,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"selection/{split_kind}/irt_frontier/{subset_size}"
                        ),
                        headroom=headroom_in_prior_sds * ABILITY_PRIOR_SD,
                    )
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
                            "kendall_tau": subset_score.kendall_tau,
                            "top_k_overlap": subset_score.top_k_overlap,
                            "test_mean_solve_rate_on_subset": subset_outcomes.to_numpy().mean(),
                        }
                    )
        logger.info(f"repeat {repeat} done")

    results = pd.DataFrame(rows)
    output_path = cli_arguments.output_dir / f"{benchmark.name}_frontier_headroom.csv"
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
