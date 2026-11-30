"""No-shift control for run_subset_size.py's rehearsal: how often does a rehearsal pick too few tasks when the agents do not change?

On the date split, a rehearsal on the selection agents picked too few tasks for irt_frontier at tau 0.8 on 3 of 7 benchmarks. That can
come from newer agents differing from the selection agents, or from a rehearsal being unreliable anyway. Here the same procedure runs
where no change is built in. Each benchmark's agents are shuffled and split --num-worlds times. In each world, as on the date split,
the selection agents are split once more by the same rule (here: at random) for the rehearsal. Both stages keep the date split's group
sizes, size grid, methods and number of selection-agent bootstraps, so the splits differ only in who is in which group.
Given the outer split, the rehearsal reads no test agent's outcomes.

The comparison has limits. Worlds of one benchmark share agents, so they are not independent. irt_frontier aims above the selection
agents, and on run_subset_size.py's random split it needs more tasks for tau 0.8 than on the date split on 5 of 7 benchmarks, so a
difference can also come from how well the method fits each split. The reading rules are in summarize_rehearsal_control.py. They were written before any control result was seen
and tightened by an independent review, also before any was seen.
"""

import argparse
import logging
from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd

from subset_eval.data import outcome_matrix
from subset_eval.irt import fit_irt
from subset_eval.loaders import BenchmarkName, load_benchmark
from subset_eval.metrics import rank_agreement
from subset_eval.seeding import purpose_generator
from subset_eval.select import (
    select_irt_frontier,
    select_irt_max_information,
    select_random,
)
from subset_eval.split import split_by_date, split_random
from subset_eval.subset_size import SUBSET_SIZES

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-worlds", type=int, default=20)
    parser.add_argument("--num-repeats", type=int, default=20)
    parser.add_argument("--selection-fraction", type=float, default=0.7)
    parser.add_argument("--benchmark", choices=get_args(BenchmarkName), required=True)
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/rehearsal_control")
    )
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    benchmark = load_benchmark(
        cli_arguments.benchmark,
        raw_data_dir=cli_arguments.raw_data_dir,
        seed=cli_arguments.seed,
    )
    outcomes = outcome_matrix(benchmark)
    num_tasks = outcomes.shape[1]
    subset_sizes = [size for size in SUBSET_SIZES if size < num_tasks]

    # note (Haoling Pu): run_subset_size.py's two date splits, used only for their group sizes; split_random rounds fraction x agents, so these fractions give exactly those sizes.
    date_test_split = split_by_date(
        benchmark.agents,
        cutoff_date=benchmark.agents["submit_date"].quantile(
            cli_arguments.selection_fraction
        ),
    )
    date_selection_agents = benchmark.agents[
        benchmark.agents["agent_id"].isin(date_test_split.selection_agent_ids)
    ]
    date_rehearsal_split = split_by_date(
        date_selection_agents,
        cutoff_date=date_selection_agents["submit_date"].quantile(
            cli_arguments.selection_fraction
        ),
    )
    test_selection_fraction = len(date_test_split.selection_agent_ids) / len(
        benchmark.agents
    )
    rehearsal_selection_fraction = len(date_rehearsal_split.selection_agent_ids) / len(
        date_selection_agents
    )

    rows = []
    for world in range(cli_arguments.num_worlds):
        test_split = split_random(
            benchmark.agents,
            selection_fraction=test_selection_fraction,
            random_generator=purpose_generator(
                seed=cli_arguments.seed,
                repeat=world,
                purpose="rehearsal_control/test_split",
            ),
        )
        # note (Haoling Pu): the rehearsal splits the real selection agents, not their bootstrap, so no agent can be on both sides of it.
        rehearsal_split = split_random(
            benchmark.agents[
                benchmark.agents["agent_id"].isin(test_split.selection_agent_ids)
            ],
            selection_fraction=rehearsal_selection_fraction,
            random_generator=purpose_generator(
                seed=cli_arguments.seed,
                repeat=world,
                purpose="rehearsal_control/rehearsal_split",
            ),
        )
        for stage, agent_split in (
            ("test", test_split),
            ("rehearsal", rehearsal_split),
        ):
            ranked_outcomes = outcomes.loc[agent_split.test_agent_ids]
            full_solve_rate = ranked_outcomes.mean(axis=1).to_numpy()
            for repeat in range(cli_arguments.num_repeats):

                def _purpose_generator(purpose: str) -> np.random.Generator:
                    return purpose_generator(
                        seed=cli_arguments.seed,
                        repeat=repeat,
                        purpose=f"rehearsal_control/{world}/{stage}/{purpose}",
                    )

                selection_agent_ids = (
                    _purpose_generator("selection_bootstrap")
                    .choice(
                        agent_split.selection_agent_ids,
                        size=len(agent_split.selection_agent_ids),
                        replace=True,
                    )
                    .tolist()
                )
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
                                f"irt_max_information/{subset_size}"
                            ),
                        ),
                        "irt_frontier": select_irt_frontier(
                            irt_parameters,
                            subset_size=subset_size,
                            random_generator=_purpose_generator(
                                f"irt_frontier/{subset_size}"
                            ),
                        ),
                    }
                    for (
                        selection_method,
                        subset_task_ids,
                    ) in subset_task_ids_by_method.items():
                        rows.append(
                            {
                                "world": world,
                                "stage": stage,
                                "repeat": repeat,
                                "method": selection_method,
                                "subset_size": subset_size,
                                "num_tasks": num_tasks,
                                "num_selection_agents": len(
                                    agent_split.selection_agent_ids
                                ),
                                "num_ranked_agents": len(agent_split.test_agent_ids),
                                "kendall_tau": rank_agreement(
                                    full_solve_rate,
                                    ranked_outcomes[subset_task_ids]
                                    .mean(axis=1)
                                    .to_numpy(),
                                ),
                            }
                        )
        logger.info(f"world {world} done")

    results = pd.DataFrame(rows)
    output_path = cli_arguments.output_dir / f"{cli_arguments.benchmark}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    logger.info(f"wrote {len(results)} rows to {output_path}")


if __name__ == "__main__":
    main()
