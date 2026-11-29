import numpy as np
import pandas as pd

from subset_eval.alarm import repair_subset, task_status


def test_task_status_flags_used_up_and_out_of_reach_tasks() -> None:
    # note (Haoling Pu): 4 new agents with several trials; "edge" averages exactly 0.9 (used up), though its float mean is 0.8999999999999999.
    new_agent_outcomes = pd.DataFrame(
        {
            "all_solved": [1.0] * 4,
            "edge": [0.8, 1.0, 1.0, 0.8],
            "none_solved": [0.0] * 4,
            "trials": [0.2, 0.8] * 2,
        }
    )
    status = task_status(new_agent_outcomes)
    assert status["status"].to_dict() == {
        "all_solved": "used_up",
        "edge": "used_up",
        "none_solved": "out_of_reach",
        "trials": "informative",
    }
    assert status.loc["trials", "new_agent_solve_share"] == 0.5


def test_repair_subset_swaps_each_dead_task_for_a_distinct_outside_task() -> None:
    all_task_ids = pd.Index([f"task_{index}" for index in range(20)])
    subset_task_ids = [f"task_{index}" for index in range(5)]
    dead_task_ids = ["task_1", "task_3"]
    repaired_task_ids = repair_subset(
        subset_task_ids,
        dead_task_ids,
        all_task_ids,
        random_generator=np.random.default_rng(0),
    )
    assert len(repaired_task_ids) == len(set(repaired_task_ids)) == 5
    assert repaired_task_ids[:3] == ["task_0", "task_2", "task_4"]
    assert set(repaired_task_ids[3:]).isdisjoint(subset_task_ids)
