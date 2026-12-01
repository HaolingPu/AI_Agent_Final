"""How long a task stays useful: its state at monthly checks, each made with the agents submitted in the months that follow."""

from typing import Literal

import pandas as pd

AgentGroup = Literal["every_agent", "stronger_half"]
TaskState = Literal[
    "useful", "used_up", "out_of_reach", "used_up_by_now", "used_up_from_now_on"
]


def window_agent_ids(
    submit_month: pd.Series,
    full_solve_rate: pd.Series,
    *,
    start_month: pd.Period,
    window_months: int,
    agent_group: AgentGroup,
) -> list[str]:
    """The agents submitted in the window_months calendar months from start_month on, or the stronger half of them.

    submit_month and full_solve_rate: one value per agent id. The stronger half (one more when the number is odd) is taken by the
    solve rate on every task; equal solve rates are ordered by agent id, so the group never depends on the order of the rows.
    """
    is_in_window = (submit_month >= start_month) & (
        submit_month < start_month + window_months
    )
    agent_ids = submit_month.index[is_in_window]
    if agent_group == "every_agent":
        return agent_ids.tolist()
    else:
        strongest_first = (
            full_solve_rate.loc[agent_ids]
            .sort_index()
            .sort_values(ascending=False, kind="stable")
        )
        return strongest_first.index[: (len(agent_ids) + 1) // 2].tolist()


def task_states(
    solve_share_by_check: pd.DataFrame, *, used_up_solve_share: float
) -> dict[TaskState, pd.DataFrame]:
    """One tasks x checks table of booleans per state.

    solve_share_by_check: tasks x checks in time order, the agents' mean solve rate, rounded so a mean of exactly the threshold or 0
    is not split by float error. At a check a task is used up (at least the threshold), out of reach (0) or useful (neither).
    A task can come back when a weaker group of agents follows, so two more tables say when it is used up, over these checks only:
    used_up_by_now is true from the first check at which it is used up, and used_up_from_now_on only from the check after which it
    stays used up to the last one. Both count an out-of-reach task as not used up, and a weak last group can make the second one late.
    """
    is_used_up = solve_share_by_check >= used_up_solve_share
    is_out_of_reach = solve_share_by_check == 0
    return {
        "useful": ~is_used_up & ~is_out_of_reach,
        "used_up": is_used_up,
        "out_of_reach": is_out_of_reach,
        "used_up_by_now": is_used_up.cummax(axis=1),
        "used_up_from_now_on": is_used_up.iloc[:, ::-1].cummin(axis=1).iloc[:, ::-1],
    }
