"""Does the expiry alarm's dead share say when to re-select a frozen subset, beyond the calendar? Read from a run_alarm_backtest.py CSV.

Run the backtest with --new-agent-pool-size: by default the alarm reads every agent since the cutoff, a pool that grows and takes in
older, weaker agents, which dilutes the dead share as the subset ages. Each point is one (method, run, window), averaged over repeats
and subset sizes. The target is the refresh gain, the refreshed subset's tau minus the frozen one's on the window's agents; the
calendar is window_start_month, the months from the cutoff's month to the window's refresh day.

Benchmarks differ in level (a month is more progress on one than another, subset sizes differ), so every quantity is centred on its
run's mean before the Spearman correlations, over the runs with at least 2 windows: dead share vs refresh gain, calendar vs refresh
gain, dead share vs calendar, and dead share vs refresh gain once the calendar is taken out (both residuals of a straight line on the
centred calendar). Then each run with at least --min-windows windows is listed window by window.

A coarse read, not a test, and not to be read to the second decimal: the points are few, mostly SWE-bench Verified, and not
independent (runs with different cutoffs but the same refresh day share the alarm's pool, the test agents and the refreshed tau);
centring removes each run's level but not its scale (a window is 1 month on Terminal-Bench 4.1, 3-6 on SWE-bench); and the
calendar-out number moves with the analysis choice (ranks instead of straight-line residuals, standardising per run). Plain random
is left out: its refreshed subset is the same subset, so its refresh gain is always 0.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backtest-csv",
        type=Path,
        default=Path("results/alarm_backtest_pool10/alarm_backtest.csv"),
    )
    parser.add_argument("--min-windows", type=int, default=3)
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    backtest = pd.read_csv(cli_arguments.backtest_csv)
    window_points = (
        backtest[backtest["method"] != "random"]
        .groupby(["method", "run", "window_start_month"])[
            ["dead_share", "refreshed_gain"]
        ]
        .mean()
        .reset_index()
    )
    num_windows_by_run = window_points.groupby("run")["window_start_month"].nunique()
    if num_windows_by_run.max() < cli_arguments.min_windows:
        raise ValueError(
            f"no run has {cli_arguments.min_windows} windows (most: {num_windows_by_run.max()})"
        )
    else:
        pass
    centred_points = window_points[
        window_points["run"].map(num_windows_by_run) >= 2
    ].copy()
    for column in ("dead_share", "refreshed_gain", "window_start_month"):
        centred_points[column] = centred_points[column] - centred_points.groupby(
            ["method", "run"]
        )[column].transform("mean")

    def _residual_on_calendar(values: pd.Series, calendar: pd.Series) -> pd.Series:
        slope = np.dot(calendar, values) / np.dot(calendar, calendar)
        return values - slope * calendar

    centred_rows = []
    for selection_method, method_points in centred_points.groupby("method"):
        centred_rows.append(
            {
                "method": selection_method,
                "num_windows": len(method_points),
                "num_runs": method_points["run"].nunique(),
                "dead_share_vs_refresh_gain": spearmanr(
                    method_points["dead_share"], method_points["refreshed_gain"]
                ).statistic,
                "calendar_vs_refresh_gain": spearmanr(
                    method_points["window_start_month"],
                    method_points["refreshed_gain"],
                ).statistic,
                "dead_share_vs_calendar": spearmanr(
                    method_points["dead_share"], method_points["window_start_month"]
                ).statistic,
                "dead_share_vs_refresh_gain_calendar_out": spearmanr(
                    _residual_on_calendar(
                        method_points["dead_share"],
                        method_points["window_start_month"],
                    ),
                    _residual_on_calendar(
                        method_points["refreshed_gain"],
                        method_points["window_start_month"],
                    ),
                ).statistic,
            }
        )
    within_run_rows = []
    for (selection_method, run_name), run_points in window_points.groupby(
        ["method", "run"]
    ):
        if len(run_points) >= cli_arguments.min_windows:
            within_run_rows.append(
                {
                    "method": selection_method,
                    "run": run_name,
                    "window_months": " ".join(
                        str(month) for month in run_points["window_start_month"]
                    ),
                    "dead_share_by_window": " ".join(
                        f"{value:.2f}" for value in run_points["dead_share"]
                    ),
                    "refresh_gain_by_window": " ".join(
                        f"{value:+.3f}" for value in run_points["refreshed_gain"]
                    ),
                }
            )
        else:
            pass
    logger.info(
        f"{cli_arguments.backtest_csv}: {backtest['num_new_agents'].unique().tolist()} new agents read per window; "
        f"{window_points['run'].nunique()} runs, {num_windows_by_run.sum()} windows; "
        f"Spearman over the {centred_points['run'].nunique()} runs with at least 2 windows, points centred on their run's mean:\n"
        f"{pd.DataFrame(centred_rows).set_index('method').round(2).to_string()}"
    )
    logger.info(
        f"runs with at least {cli_arguments.min_windows} windows, in time order:\n"
        f"{pd.DataFrame(within_run_rows).set_index(['method', 'run']).to_string()}"
    )


if __name__ == "__main__":
    main()
