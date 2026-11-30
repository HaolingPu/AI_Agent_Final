"""How many tasks are enough? Kendall tau over a dense grid of subset sizes, plus a rehearsal on the selection agents.

Test stage: the splits, selection-agent bootstrap and random streams of run_core_loop.py, so the sizes both scripts run give the
same taus. Rehearsal stage (date and weak-to-strong splits only): the selection agents are split once more by the same rule, and
their newest / strongest part plays the new agents. Given the outer split, the rehearsal reads no test agent's outcomes;
summarize_subset_size.py uses it to choose a subset size and checks that size on the real test agents.

Limits. Only the date rehearsal can be run in practice: the weak-to-strong outer split is itself made from the test agents' scores.
The task list is the outer benchmark's, so on METR 1.0 three tasks are left out because test agents did not run them. There is no
rehearsal on the random split: its test agents change every repeat, so a size chosen from the mean over the repeats would mix
rehearsal and test agents. Splitting again inside each repeat would avoid that and give a no-shift control, which is not run here;
without it, a rehearsal that falls short cannot be blamed on agent shift alone.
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
from subset_eval.metrics import noise_ceiling, rank_agreement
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

# note (Haoling Pu): one grid for every benchmark, fixed before any rehearsal or new size was run, but after the core loop's results at 3-4 sizes per benchmark; it holds every core-loop size, and sizes at or above the task count are skipped.
SUBSET_SIZES = (
    5,
    10,
    15,
    20,
    25,
    30,
    40,
    50,
    60,
    75,
    100,
    125,
    150,
    200,
    250,
    300,
    400,
    500,
    650,
    800,
    1000,
    1250,
    1500,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-repeats", type=int, default=20)
    parser.add_argument("--num-bootstrap", type=int, default=200)
    parser.add_argument("--selection-fraction", type=float, default=0.7)
    parser.add_argument("--benchmark", choices=get_args(BenchmarkName), required=True)
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/subset_size"))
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
            # note (Haoling Pu): the rehearsal splits the real selection agents, not their bootstrap, so no agent can be on both sides of it.
            if split_kind == "random":
                split_by_stage: dict[str, AgentSplit] = {
                    "test": split_random(
                        benchmark.agents,
                        selection_fraction=cli_arguments.selection_fraction,
                        random_generator=_purpose_generator("random_split"),
                    )
                }
            elif split_kind == "date":
                test_split = split_by_date(benchmark.agents, cutoff_date=cutoff_date)
                selection_agents = benchmark.agents[
                    benchmark.agents["agent_id"].isin(test_split.selection_agent_ids)
                ]
                split_by_stage = {
                    "test": test_split,
                    "rehearsal": split_by_date(
                        selection_agents,
                        cutoff_date=selection_agents["submit_date"].quantile(
                            cli_arguments.selection_fraction
                        ),
                    ),
                }
            else:
                test_split = split_weak_to_strong(
                    outcomes.mean(axis=1),
                    selection_fraction=cli_arguments.selection_fraction,
                )
                split_by_stage = {
                    "test": test_split,
                    "rehearsal": split_weak_to_strong(
                        outcomes.loc[test_split.selection_agent_ids].mean(axis=1),
                        selection_fraction=cli_arguments.selection_fraction,
                    ),
                }

            for stage, agent_split in split_by_stage.items():
                # note (Haoling Pu): the test stage uses run_core_loop.py's purpose strings unchanged; the rehearsal draws its own random subsets, so its size is not chosen on the test stage's subsets.
                if stage == "test":
                    purpose_prefix = ""
                else:
                    purpose_prefix = "rehearsal/"
                if split_kind == "random":
                    selection_agent_ids = agent_split.selection_agent_ids
                else:
                    selection_agent_ids = (
                        _purpose_generator(
                            f"{purpose_prefix}{split_kind}_selection_bootstrap"
                        )
                        .choice(
                            agent_split.selection_agent_ids,
                            size=len(agent_split.selection_agent_ids),
                            replace=True,
                        )
                        .tolist()
                    )
                ranked_outcomes = outcomes.loc[agent_split.test_agent_ids]
                full_solve_rate = ranked_outcomes.mean(axis=1).to_numpy()
                ceiling = noise_ceiling(
                    ranked_outcomes,
                    num_bootstrap=cli_arguments.num_bootstrap,
                    random_generator=_purpose_generator(
                        f"{purpose_prefix}ceiling/{split_kind}"
                    ),
                )
                irt_parameters = fit_irt(outcomes.loc[selection_agent_ids])
                for subset_size in subset_sizes:
                    subset_task_ids_by_method = {
                        "random": select_random(
                            outcomes.columns,
                            subset_size=subset_size,
                            random_generator=_purpose_generator(
                                f"{purpose_prefix}random_subsets/{subset_size}"
                            ),
                        ),
                        "irt_max_information": select_irt_max_information(
                            irt_parameters,
                            subset_size=subset_size,
                            random_generator=_purpose_generator(
                                f"{purpose_prefix}selection/{split_kind}/irt_max_information/{subset_size}"
                            ),
                        ),
                        "irt_frontier": select_irt_frontier(
                            irt_parameters,
                            subset_size=subset_size,
                            random_generator=_purpose_generator(
                                f"{purpose_prefix}selection/{split_kind}/irt_frontier/{subset_size}"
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
                                "ceiling_low": ceiling.kendall_tau_low,
                                "ceiling_high": ceiling.kendall_tau_high,
                            }
                        )
    results = pd.DataFrame(rows)
    output_path = cli_arguments.output_dir / f"{cli_arguments.benchmark}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    logger.info(f"wrote {len(results)} rows to {output_path}")


if __name__ == "__main__":
    main()
