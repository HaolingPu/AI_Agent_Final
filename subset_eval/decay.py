"""Time windows after a cutoff date, and when a frozen subset falls behind a refreshed one (C2)."""

import pandas as pd

from subset_eval.loaders import BenchmarkName

# note (Haoling Pu): (results directory, benchmark, cutoff, window months, family) of each run_decay.py run; runs that share agents share a family.
DECAY_RUNS: tuple[tuple[str, BenchmarkName, str, int, str], ...] = (
    (
        "results/c2/2024-12-31",
        "swe_bench_verified",
        "2024-12-31",
        3,
        "swe_bench_verified",
    ),
    (
        "results/c2/2025-03-31",
        "swe_bench_verified",
        "2025-03-31",
        3,
        "swe_bench_verified",
    ),
    (
        "results/c2/2025-06-30",
        "swe_bench_verified",
        "2025-06-30",
        3,
        "swe_bench_verified",
    ),
    (
        "results/c2/2025-09-30",
        "swe_bench_verified",
        "2025-09-30",
        3,
        "swe_bench_verified",
    ),
    ("results/c2_lite/2024-06-30", "swe_bench_lite", "2024-06-30", 6, "swe_bench_lite"),
    ("results/c2_lite/2024-09-30", "swe_bench_lite", "2024-09-30", 3, "swe_bench_lite"),
    ("results/c2_metr_1_0/2024-12-31", "metr_1_0", "2024-12-31", 6, "metr_1_0"),
    (
        "results/c2_one_per_model/2024-12-31",
        "swe_bench_verified_one_per_model",
        "2024-12-31",
        3,
        "swe_bench_verified",
    ),
    (
        "results/c2_tb41/2026-09-01",
        "terminal_bench_4_1_highest_effort",
        "2026-09-01",
        1,
        "terminal_bench_4_1_highest_effort",
    ),
)
# note (Haoling Pu): with 20 repeats this percentile falls between the two largest gaps; with one repeat it is that repeat's gap.
SHELF_LIFE_UPPER_QUANTILE = 0.975


def window_start_month(
    submit_date: pd.Series, *, cutoff_date: pd.Timestamp, window_months: int
) -> pd.Series:
    """Months from the cutoff's month to the start of each later agent's window; agents before the cutoff are dropped.

    Windows are window_months calendar months; window 0 runs from the cutoff day to the end of its last month, so it can be shorter.
    """
    later_submit_date = submit_date[submit_date >= cutoff_date]
    months_after_cutoff = (later_submit_date.dt.year - cutoff_date.year) * 12 + (
        later_submit_date.dt.month - cutoff_date.month
    )
    return (months_after_cutoff // window_months) * window_months


def shelf_life_months(decay_results: pd.DataFrame, *, window_months: int) -> pd.Series:
    """First window that starts two windows in a row where the frozen subset is clearly behind a refreshed one, per (subset size, method).

    decay_results: run_decay.py rows, one per (repeat, window, subset size, method), with kendall_tau_gap = tau(frozen) - tau(refreshed).
    A window is behind when the 97.5th percentile of the gap over repeats is below 0, i.e. the whole 95 % band is under zero; a mean below 0 alone is mostly noise.
    A window left out for too few test agents breaks a run, so two windows in a row are always adjacent in time.
    NaN means never behind in two windows in a row, including behind only in the last window, which has no next window to confirm it.
    """
    upper_gap_by_window = decay_results.pivot_table(
        index=["subset_size", "method"],
        columns="window_start_month",
        values="kendall_tau_gap",
        aggfunc=lambda gap: gap.quantile(SHELF_LIFE_UPPER_QUANTILE),
    )
    all_window_months = range(
        0, int(upper_gap_by_window.columns.max()) + 1, window_months
    )
    is_behind = upper_gap_by_window.reindex(columns=all_window_months).lt(0)
    starts_two_behind = is_behind & is_behind.shift(-1, axis=1, fill_value=False)
    return starts_two_behind.idxmax(axis=1).where(starts_two_behind.any(axis=1))
