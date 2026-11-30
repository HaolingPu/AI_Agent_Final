"""Pilot, then aim: does measuring the new agents' level with a few pilot tasks beat guessing it?

The splits, selection-agent bootstrap, IRT fit and random streams are run_core_loop.py's, and the subset sizes are
run_adaptive_testing.py's, so the random, irt_max_information and irt_frontier rows must equal that script's and its adaptive-testing
rows can be compared repeat by repeat (summarize_pilot_then_aim.py checks this).

Rules, written before any pilot or hedge result on a real benchmark was seen. Already seen: every earlier result, and a scratch run
of the oracle_aim diagnostic below.

1. Pilot tasks: PILOT_SHARE of the k tasks, rounded up to an even number, so half come from irt_max_information's ranking (are the
   new agents like the selection agents?) and half from irt_frontier's (are they stronger?), skipping repeats (rank_hedged).
2. Level: every new agent runs the pilot, and their results together estimate the group's mean ability and its spread
   (estimate_group_ability; the task parameters come from the selection agents only).
3. Other tasks: the most informative ones for that group (select_aimed_at_group). Every new agent runs the same k tasks, the pilot
   tasks count, and agents are ranked by their plain mean.
4. Two baselines use no pilot results. hedged is the first k tasks of rank_hedged's ranking. aim_without_pilot is the main method with
   no pilot agents: the same pilot tasks, tie-breaking draws and rule for the other tasks, with every group mean and SD on the grid
   equally likely. Only the gap to aim_without_pilot is what the pilot results add; the gap to hedged also includes the change of rule.
5. Sensitivity runs, never a replacement for the main setting: a pilot of 1/8 or 1/2 of the tasks, and a pilot run by only
   NUM_FEW_PILOT_AGENTS of the new agents (on the date split the earliest ones, otherwise random ones). Rounding up matters at
   k = 10: the 1/8, 1/4 and 1/2 pilots have 2, 4 and 6 tasks.
6. irt_discrimination, for reference only, keeps the tasks with the highest fitted discrimination, whatever their difficulty. It shows
   what discrimination alone gives without aiming.
7. How success is judged is in summarize_pilot_then_aim.py.
8. The main setting is not tuned on the results, and a failure is reported. After a bug fix, everything is rerun and the fix noted.

An independent review, also before any real pilot or hedge result was seen, led to aim_without_pilot and the stricter rule 3 in
summarize_pilot_then_aim.py. irt_discrimination was added at the same stage.

num_pilot_tasks is how many of rank_hedged's first tasks a subset starts with; aim_without_pilot starts with them too but uses no
results on them. The estimated_group_* columns describe the estimated ability distribution, so its SD includes the uncertainty about
the group's mean; test_ability_sd is the spread of the test agents' point estimates. They are not like for like.

oracle_aim is a diagnostic, not a method: it reads the test agents' results on every task. It estimates each one's ability from all of
them and keeps the tasks with the most information averaged over those abilities, so it shows what knowing the level could be worth
(not a strict upper bound). Its stream is the scratch run's, so the scratch numbers can be checked.
"""

import argparse
import logging
import math
from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd

from subset_eval.adaptive import map_ability
from subset_eval.data import outcome_matrix
from subset_eval.irt import fit_irt
from subset_eval.loaders import BenchmarkName, load_benchmark
from subset_eval.metrics import SCORE_DECIMALS, score_subset
from subset_eval.pilot import (
    GroupAbility,
    estimate_group_ability,
    rank_hedged,
    select_aimed_at_group,
)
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

PILOT_SHARE = 0.25
NUM_FEW_PILOT_AGENTS = 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-repeats", type=int, default=20)
    parser.add_argument("--subset-sizes", type=int, nargs="+", required=True)
    parser.add_argument("--selection-fraction", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--benchmark", choices=get_args(BenchmarkName), required=True)
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/pilot_then_aim")
    )
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    benchmark = load_benchmark(
        cli_arguments.benchmark,
        raw_data_dir=cli_arguments.raw_data_dir,
        seed=cli_arguments.seed,
    )
    outcomes = outcome_matrix(benchmark)
    submit_date = benchmark.agents.set_index("agent_id")["submit_date"]
    # note (Haoling Pu): same cutoff rule as run_core_loop.py, so the date split is its date split.
    cutoff_date = submit_date.quantile(cli_arguments.selection_fraction)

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
            if split_kind == "date":
                # note (Haoling Pu): agents with the same date are ordered by agent id, so the pick never depends on row order.
                few_pilot_agent_ids = sorted(
                    agent_split.test_agent_ids,
                    key=lambda agent_id: (submit_date[agent_id], agent_id),
                )[:NUM_FEW_PILOT_AGENTS]
            else:
                few_pilot_agent_ids = (
                    _purpose_generator(f"pilot_agents/{split_kind}")
                    .choice(
                        agent_split.test_agent_ids,
                        size=NUM_FEW_PILOT_AGENTS,
                        replace=False,
                    )
                    .tolist()
                )
            pilot_setting_by_method = {
                "pilot_then_aim": (PILOT_SHARE, agent_split.test_agent_ids),
                "pilot_then_aim_share_1_8": (0.125, agent_split.test_agent_ids),
                "pilot_then_aim_share_1_2": (0.5, agent_split.test_agent_ids),
                "pilot_then_aim_few_agents": (PILOT_SHARE, few_pilot_agent_ids),
                "aim_without_pilot": (PILOT_SHARE, []),
            }
            test_outcomes = outcomes.loc[agent_split.test_agent_ids]
            num_test_agents, num_tasks = test_outcomes.shape
            irt_parameters = fit_irt(outcomes.loc[selection_agent_ids])
            hedged_ranking = rank_hedged(
                irt_parameters,
                random_generator=_purpose_generator(f"selection/{split_kind}/hedged"),
            )
            selection_mean_ability = float(irt_parameters.ability.mean())
            # note (Haoling Pu): from every result, so only oracle_aim and the columns that check the pilot's estimate may read it.
            test_ability = map_ability(
                difficulty=irt_parameters.difficulty.loc[
                    test_outcomes.columns
                ].to_numpy(),
                discrimination=irt_parameters.discrimination.loc[
                    test_outcomes.columns
                ].to_numpy(),
                solve_rate=test_outcomes.to_numpy(dtype=float),
                is_administered=np.ones((num_test_agents, num_tasks), dtype=bool),
                prior_mean=0.0,
                start_ability=np.zeros(num_test_agents),
            )
            oracle_information = irt_parameters.fisher_information(test_ability).round(
                SCORE_DECIMALS
            )
            for subset_size in cli_arguments.subset_sizes:
                oracle_ranking = pd.DataFrame(
                    {
                        "information": oracle_information,
                        "tie_break_draw": _purpose_generator(
                            f"selection/{split_kind}/oracle_aim/{subset_size}"
                        ).random(num_tasks),
                    }
                ).sort_values(
                    ["information", "tie_break_draw"], ascending=[False, True]
                )
                discrimination_ranking = pd.DataFrame(
                    {
                        "discrimination": irt_parameters.discrimination.round(
                            SCORE_DECIMALS
                        ),
                        "tie_break_draw": _purpose_generator(
                            f"selection/{split_kind}/irt_discrimination/{subset_size}"
                        ).random(num_tasks),
                    }
                ).sort_values(
                    ["discrimination", "tie_break_draw"], ascending=[False, True]
                )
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
                    "hedged": hedged_ranking[:subset_size],
                    "irt_discrimination": discrimination_ranking.index[
                        :subset_size
                    ].tolist(),
                    "oracle_aim": oracle_ranking.index[:subset_size].tolist(),
                }
                num_pilot_tasks_by_method: dict[str, int] = {}
                group_ability_by_method: dict[str, GroupAbility] = {}
                for selection_method, (
                    pilot_share,
                    pilot_agent_ids,
                ) in pilot_setting_by_method.items():
                    num_pilot_tasks = 2 * math.ceil(pilot_share * subset_size / 2)
                    pilot_task_ids = hedged_ranking[:num_pilot_tasks]
                    # note (Haoling Pu): the pilot agents' pilot results are all that is passed on, so no other result can reach the choice of tasks.
                    group_ability = estimate_group_ability(
                        irt_parameters,
                        test_outcomes.loc[pilot_agent_ids, pilot_task_ids],
                    )
                    # note (Haoling Pu): one stream for every pilot setting, so only the pilot changes, not the tie-breaking draws.
                    subset_task_ids_by_method[selection_method] = select_aimed_at_group(
                        irt_parameters,
                        group_ability,
                        pilot_task_ids=pilot_task_ids,
                        subset_size=subset_size,
                        random_generator=_purpose_generator(
                            f"selection/{split_kind}/pilot_then_aim/{subset_size}"
                        ),
                    )
                    num_pilot_tasks_by_method[selection_method] = num_pilot_tasks
                    group_ability_by_method[selection_method] = group_ability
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
                    if selection_method in group_ability_by_method:
                        num_pilot_tasks = num_pilot_tasks_by_method[selection_method]
                        group_ability = group_ability_by_method[selection_method]
                        estimated_group_mean = (
                            group_ability.weight @ group_ability.ability
                        )
                        estimated_group_sd = np.sqrt(
                            group_ability.weight
                            @ (group_ability.ability - estimated_group_mean) ** 2
                        )
                    else:
                        num_pilot_tasks = 0
                        estimated_group_mean = np.nan
                        estimated_group_sd = np.nan
                    rows.append(
                        {
                            "split": split_kind,
                            "repeat": repeat,
                            "method": selection_method,
                            "subset_size": subset_size,
                            "num_test_agents": num_test_agents,
                            "num_pilot_tasks": num_pilot_tasks,
                            "kendall_tau": subset_score.kendall_tau,
                            "top_k_overlap": subset_score.top_k_overlap,
                            "test_mean_solve_rate_on_tasks": subset_outcomes.to_numpy().mean(),
                            "estimated_group_mean": estimated_group_mean,
                            "estimated_group_sd": estimated_group_sd,
                            "test_ability_mean": test_ability.mean(),
                            "test_ability_sd": test_ability.std(),
                            "selection_mean_ability": selection_mean_ability,
                            "best_selection_ability": float(
                                irt_parameters.ability.max()
                            ),
                        }
                    )
        logger.info(f"repeat {repeat} done")

    results = pd.DataFrame(rows)
    output_path = cli_arguments.output_dir / f"{cli_arguments.benchmark}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    logger.info(f"wrote {len(results)} rows to {output_path}")


if __name__ == "__main__":
    main()
