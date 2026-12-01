import pandas as pd

from subset_eval.lifetime import task_states, window_agent_ids


def test_window_agent_ids_uses_calendar_months_and_the_stronger_half() -> None:
    submit_month = pd.Series(
        pd.PeriodIndex(
            ["2024-12", "2025-01", "2025-03", "2025-02", "2025-01", "2025-04"],
            freq="M",
        ),
        index=["before", "strong", "tied_b", "tied_a", "weak", "after"],
    )
    full_solve_rate = pd.Series(
        {
            "before": 0.9,
            "strong": 0.8,
            "tied_b": 0.5,
            "tied_a": 0.5,
            "weak": 0.1,
            "after": 0.9,
        }
    )
    start_month = pd.Period("2025-01", freq="M")
    assert window_agent_ids(
        submit_month,
        full_solve_rate,
        start_month=start_month,
        window_months=3,
        agent_group="every_agent",
    ) == ["strong", "tied_b", "tied_a", "weak"]
    assert window_agent_ids(
        submit_month,
        full_solve_rate,
        start_month=start_month,
        window_months=3,
        agent_group="stronger_half",
    ) == ["strong", "tied_a"]
    # note (Haoling Pu): three agents, so the stronger half has two.
    assert window_agent_ids(
        submit_month,
        full_solve_rate,
        start_month=start_month,
        window_months=2,
        agent_group="stronger_half",
    ) == ["strong", "tied_a"]


def test_task_states_brackets_a_task_that_comes_back() -> None:
    solve_share_by_check = pd.DataFrame(
        {
            0: [0.0, 0.9, 0.2, 1.0],
            1: [0.1, 0.5, 0.3, 1.0],
            2: [0.5, 0.9, 0.4, 1.0],
            3: [0.95, 1.0, 0.89, 1.0],
        },
        index=["late", "comes_back", "never", "always"],
    )
    states = task_states(solve_share_by_check, used_up_solve_share=0.9)
    assert states["useful"].sum(axis=1).to_dict() == {
        "late": 2,
        "comes_back": 1,
        "never": 4,
        "always": 0,
    }
    assert states["out_of_reach"].sum(axis=1).to_dict() == {
        "late": 1,
        "comes_back": 0,
        "never": 0,
        "always": 0,
    }
    # note (Haoling Pu): the checks before a task is used up, i.e. its months until then, capped at the number of checks.
    assert (~states["used_up_by_now"]).sum(axis=1).to_dict() == {
        "late": 3,
        "comes_back": 0,
        "never": 4,
        "always": 0,
    }
    assert (~states["used_up_from_now_on"]).sum(axis=1).to_dict() == {
        "late": 3,
        "comes_back": 2,
        "never": 4,
        "always": 0,
    }
