"""How fast a frozen subset falls behind a refreshed one: per month of age, and against how far the best agent has moved.

Reads the results of every run_decay.py run (DECAY_RUNS). For each later window (window 0's refreshed subset is the frozen one, so
its gap is 0 by construction) and method:
- stale gap: tau(frozen) - tau(refreshed) on the window's agents, averaged over repeats and the run's subset sizes;
- age: days from the cutoff to the day the window's subset is refreshed, in months of 30.44 days (a cutoff on the last day of a
  month makes "window 3" about 2 months old);
- frontier progress: log(best full-benchmark solve rate among the agents the refreshed subset is chosen from / the same among the
  frozen subset's agents). It stays 0 while no new agent beats the old best, although the selection group still changes.
The gap is 0 at age 0, so the age clock gets a slope through the origin; the progress clock is fit the same way for comparison,
though the gap is not 0 at progress 0. Windows are weighted by their test agents (tau over 9 agents is far noisier than over 38).
Slopes are given pooled and per benchmark family (runs that share agents); the intervals resample runs, which share agents
within a family, so they are too narrow, and are left out for a scope of fewer than 3 runs. Only SWE-bench Verified (with its
one-per-model variant) has enough windows (14 of 20) for a slope of its own; a slope is the fitted mean trend over repeats, runs
and subset sizes, not the per-(method, size) shelf life of run_decay.py.
Which clock carries over to a new benchmark: each clock's slope is fit without one family and scored on that family's windows,
next to two clock-free baselines, a gap of 0 and the other families' mean gap.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from subset_eval.data import outcome_matrix
from subset_eval.decay import window_start_month
from subset_eval.loaders import BenchmarkName, load_benchmark
from subset_eval.seeding import purpose_generator

logger = logging.getLogger(__name__)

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
CLOCKS = ("age_months", "frontier_progress")
DAYS_PER_MONTH = 365.25 / 12
NUM_CLUSTER_BOOTSTRAP = 2000
MIN_RUNS_FOR_INTERVAL = 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        help="tau a frozen subset may fall behind a refreshed one",
    )
    parser.add_argument("--raw-data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/shelf_life"))
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    window_rows = []
    for results_dir, benchmark_name, cutoff, window_months, family in DECAY_RUNS:
        decay = pd.read_csv(Path(results_dir) / f"{benchmark_name}_decay.csv")
        benchmark = load_benchmark(
            benchmark_name, raw_data_dir=cli_arguments.raw_data_dir, seed=0
        )
        solve_rate = outcome_matrix(benchmark).mean(axis=1)
        submit_date = benchmark.agents.set_index("agent_id")["submit_date"]
        cutoff_date = pd.Timestamp(cutoff)
        start_month_by_agent = window_start_month(
            submit_date, cutoff_date=cutoff_date, window_months=window_months
        )
        # note (Haoling Pu): the window settings above are copied by hand from the runs, so every window's agent count (window 0 too, which pins the cutoff) is checked against the run.
        num_agents_by_window = decay.groupby("window_start_month")[
            "num_test_agents"
        ].first()
        num_agents_here = start_month_by_agent.value_counts().reindex(
            num_agents_by_window.index, fill_value=0
        )
        if not num_agents_here.equals(num_agents_by_window):
            raise ValueError(
                f"{results_dir}: agents per window {num_agents_here.to_dict()} here, "
                f"{num_agents_by_window.to_dict()} in the run; wrong cutoff or window months?"
            )
        else:
            pass
        frozen_best_solve_rate = solve_rate[
            submit_date.index[submit_date < cutoff_date]
        ].max()
        for start_month, window in decay[decay["window_start_month"] > 0].groupby(
            "window_start_month"
        ):
            # note (Haoling Pu): run_decay.py refreshes a window's subset from every agent before the window's first day.
            refresh_date = (cutoff_date.to_period("M") + int(start_month)).start_time
            refreshed_best_solve_rate = solve_rate[
                submit_date.index[submit_date < refresh_date]
            ].max()
            for method, stale_gap in (
                window[window["method"] != "random"]
                .groupby("method")["kendall_tau_gap"]
                .mean()
                .items()
            ):
                window_rows.append(
                    {
                        "run": results_dir,
                        "benchmark": benchmark_name,
                        "family": family,
                        "window_start_month": int(start_month),
                        "age_months": (refresh_date - cutoff_date).days
                        / DAYS_PER_MONTH,
                        "num_test_agents": num_agents_by_window[start_month],
                        "method": method,
                        "frontier_progress": np.log(
                            refreshed_best_solve_rate / frozen_best_solve_rate
                        ),
                        "stale_gap": stale_gap,
                    }
                )
    windows = pd.DataFrame(window_rows)

    slope_rows = []
    for (method, scope), scope_windows in pd.concat(
        [windows.assign(scope="pooled"), windows.assign(scope=windows["family"])]
    ).groupby(["method", "scope"]):
        scope_run_names = scope_windows["run"].unique()
        # note (Haoling Pu): one resampling of the runs per (method, scope), shared by both clocks, so their intervals are paired.
        resampled_runs = purpose_generator(
            seed=cli_arguments.seed, repeat=0, purpose=f"shelf_life/{method}/{scope}"
        ).choice(
            scope_run_names,
            size=(NUM_CLUSTER_BOOTSTRAP, len(scope_run_names)),
            replace=True,
        )
        weight = scope_windows["num_test_agents"].to_numpy(dtype=float)
        stale_gap = scope_windows["stale_gap"].to_numpy()
        for clock in CLOCKS:
            clock_value = scope_windows[clock].to_numpy()
            slope = (
                (weight * clock_value)
                @ stale_gap
                / ((weight * clock_value) @ clock_value)
            )
            bootstrap_slopes = []
            for run_draw in resampled_runs:
                # note (Haoling Pu): a run drawn twice counts twice.
                draw_rows = np.concatenate(
                    [np.flatnonzero(scope_windows["run"] == run) for run in run_draw]
                )
                draw_clock_sum_of_squares = (
                    weight[draw_rows] * clock_value[draw_rows]
                ) @ clock_value[draw_rows]
                # note (Haoling Pu): a draw of runs whose clock is all 0 (no progress since the cutoff) has no slope; it is skipped and counted.
                if draw_clock_sum_of_squares > 0:
                    bootstrap_slopes.append(
                        (weight[draw_rows] * clock_value[draw_rows])
                        @ stale_gap[draw_rows]
                        / draw_clock_sum_of_squares
                    )
                else:
                    pass
            # note (Haoling Pu): resampling one or two runs gives an interval of zero or near-zero width that only looks precise.
            if len(scope_run_names) >= MIN_RUNS_FOR_INTERVAL:
                slope_low, slope_high = np.quantile(bootstrap_slopes, [0.025, 0.975])
            else:
                slope_low, slope_high = np.nan, np.nan
            slope_rows.append(
                {
                    "method": method,
                    "scope": scope,
                    "clock": clock,
                    "num_runs": len(scope_run_names),
                    "num_windows": len(scope_windows),
                    "slope": slope,
                    "slope_low_runs_share_agents": slope_low,
                    "slope_high_runs_share_agents": slope_high,
                    "num_draws_without_slope": NUM_CLUSTER_BOOTSTRAP
                    - len(bootstrap_slopes),
                    # note (Haoling Pu): in the clock's own unit (months, or log progress); a slope at or above 0 never reaches the tolerance.
                    "clock_at_tolerance": cli_arguments.tolerance / -slope
                    if slope < 0
                    else np.inf,
                }
            )
    slopes = pd.DataFrame(slope_rows)

    # note (Haoling Pu): which predictor carries over to a family it was not fit on; every error is weighted by the held-out windows' test agents.
    held_out_rows = []
    for (method, held_out_family), held_out_windows in windows.groupby(
        ["method", "family"]
    ):
        fit_windows = windows[
            (windows["method"] == method) & (windows["family"] != held_out_family)
        ]
        prediction_by_predictor = {
            "gap_0": np.zeros(len(held_out_windows)),
            "other_families_mean_gap": np.full(
                len(held_out_windows),
                np.average(
                    fit_windows["stale_gap"], weights=fit_windows["num_test_agents"]
                ),
            ),
        }
        for clock in CLOCKS:
            fit_slope = (
                (fit_windows["num_test_agents"] * fit_windows[clock])
                @ (fit_windows["stale_gap"])
                / (
                    (fit_windows["num_test_agents"] * fit_windows[clock])
                    @ fit_windows[clock]
                )
            )
            prediction_by_predictor[clock] = (
                fit_slope * held_out_windows[clock].to_numpy()
            )
        for predictor, prediction in prediction_by_predictor.items():
            held_out_rows.append(
                {
                    "method": method,
                    "held_out_family": held_out_family,
                    "predictor": predictor,
                    "num_windows": len(held_out_windows),
                    "num_test_agents": held_out_windows["num_test_agents"].sum(),
                    "mean_absolute_error": np.average(
                        np.abs(held_out_windows["stale_gap"].to_numpy() - prediction),
                        weights=held_out_windows["num_test_agents"],
                    ),
                }
            )
    held_out = pd.DataFrame(held_out_rows)
    held_out_error = {}
    for error_scope, scope_rows in (
        ("every family", held_out),
        (
            "without SWE-bench Verified",
            held_out[held_out["held_out_family"] != "swe_bench_verified"],
        ),
    ):
        held_out_error[error_scope] = (
            scope_rows.assign(
                weighted_error=scope_rows["mean_absolute_error"]
                * scope_rows["num_test_agents"]
            )
            .groupby(["method", "predictor"])[["weighted_error", "num_test_agents"]]
            .sum()
            .pipe(lambda totals: totals["weighted_error"] / totals["num_test_agents"])
            .unstack("predictor")
        )

    cli_arguments.output_dir.mkdir(parents=True, exist_ok=True)
    windows.to_csv(cli_arguments.output_dir / "stale_gap_windows.csv", index=False)
    slopes.to_csv(cli_arguments.output_dir / "stale_gap_slopes.csv", index=False)
    held_out.to_csv(cli_arguments.output_dir / "held_out_family_error.csv", index=False)
    pd.set_option("display.width", 250)
    logger.info(
        f"{windows.drop_duplicates(['run', 'window_start_month']).shape[0]} later windows from {windows['run'].nunique()} runs; "
        f"stale gap per month of age, weighted by test agents; interval resamples runs (too narrow: runs share agents); "
        f"months until {cli_arguments.tolerance} behind:\n"
        f"{slopes[slopes['clock'] == 'age_months'].drop(columns='clock').round(4).to_string(index=False)}"
    )
    for error_scope, error_table in held_out_error.items():
        logger.info(
            f"held-out family error ({error_scope}), weighted by test agents:\n{error_table.round(4).to_string()}"
        )


if __name__ == "__main__":
    main()
