"""How many more months does a useful task stay useful? Reads run_task_lifetime.py's CSV.

Words: a check is one of the monthly checks of run_task_lifetime.py; a variant is one changed setting. The main case is the cutoff
2024-12, variant main, 12 checks. Its four variant cases are stronger_half, threshold_0.8 and threshold_0.95 at the same cutoff, and
variant main at the cutoff 2024-09, all with 12 checks. The main task set is useful_today.

Seen before these rules were written:
- run_task_lifecycle.py's used-up and out-of-reach shares for the cutoff 2024-12-31 (windows 0, 3, 6, 9 and 12; k = 25 and 100).
  Windows 3-12 are checks 2, 5, 8 and 11 of the main case, for every task and every subset, and window 0 (January-February 2025) has
  14 of check 0's 16 agents. The shares of every task and of random subsets depend only on the window, so these windows are also
  checks 5, 8 and 11 of 2024-09 and checks 2 and 5 of 2025-03 and 2025-06 for them.
- The mean solve rate and the weakest agents of those windows, expiry_alarm.py's counts for k = 50, and the number of agents, submit
  days and scaffolds of the windows here.
Nothing had been computed for useful_today, the solve-rate groups, the variants or today's window. What the seen numbers settle:
- At the main case's last check 49.4 % of all 500 tasks are used up, so every_task's median until used up for good is more than 12
  months there. The shares at the last check also settle whether a subset reaches that median. The medians of useful_today and of
  the solve-rate groups are open.
- Rule 1(a) will very likely fail for useful_today. 253 tasks are not used up at the last check, and (a) can pass only if at least
  226 of them are out of reach or used up today. 88 tasks were out of reach in January-February 2025; today's window was not seen.
- Rule 2: at the four seen checks (k = 25) a task was useful at 3.59 of 4 checks on average for irt_frontier, 2.22 for
  irt_max_information and 2.26 for random. So irt_frontier's direction against both is expected in the main case and the only test
  is whether it also holds in the other listed cases. The direction of irt_max_information - random is unclear.

Three quantities per task, in months after the cutoff:
- useful months: at how many of the checks the task is useful (neither used up nor out of reach);
- months until first used up: 0 when it is used up at check 0, the number of checks when it never is;
- months until used up for good: the same, but it must then stay used up at every later check of the same follow-up.
The last two count an out-of-reach task as not used up. A task that outlives the checks counts as the number of checks. Leaving such
tasks out would make the mean too short, so every mean is capped at the number of checks: it is a lower bound on the same quantity
with no end to the follow-up. Nothing is extrapolated. The (lower) median needs only half of the tasks, so a cap does not change it.
When fewer than half are used up, it is "more than" the checks.

1. Average or not, for useful_today and for every group of today's solve rate from above 0 to below 90 % (the tasks in the other two
   groups are not useful today, so they are only shown). Each must have at least 20 tasks in the main case and in all four variant
   cases. One average, the mean months until first used up, is quoted only if
   (a) at most 10 % of the tasks are not used up for good, in the main case and in all four variant cases,
   (b) the two means are at most 3 months (one window) apart, in the main case and in all four variant cases, and
   (c) both means of every variant case are at most 3 months from the main case's.
   Otherwise no average is quoted. We then say how long half of the tasks last: from the median until first used up to the median
   until used up for good, or "more than 12 months" where a median is not reached, with the range over the variant cases, and we
   also report the useful months out of 12. A case without the group is called missing. A frozen subset never gets an average
   lifetime.
2. Methods, with 20 repeats: irt_frontier - irt_max_information, irt_frontier - random and irt_max_information - random, as the
   difference in useful months between their subsets on the same repeat. A difference is clear when the 95 % bootstrap interval of
   its mean over the 20 repeats excludes 0. There are three outcomes: no clear difference in the main case (k = 25); clear there and,
   with the same sign, at k = 100 in the main case and at k = 25 in all four variant cases; or clear in the main case but it depends
   on the setting. The other subset methods are reported without a comparison. We also report in how many repeats the difference is
   above 0. Random subsets are the same at every cutoff, and every_task is what a random subset has on average.
3. By today's solve rate, every group is reported. Rule 1 alone decides whether a group gets an average.
4. The four cutoffs are compared over the first 6 checks, which is all 2025-06 has. They are only reported.
5. shuffled_months is one reference without change over time, for variant main only. It is reported next to main's useful_today at
   the same cutoff and follow-up, with no pass or fail. It follows another set of tasks, mixes the agents' strengths and may
   understate chance when agents come in batches, so it is a reference and not a correction.

Read with care:
- One benchmark. The cutoffs, the checks and the variants share agents. Nothing here covers uncertainty about which agents come
  later, and there is no correction for multiple comparisons. The intervals of rule 2 shrink as repeats are added, so they say how
  well 20 repeats fix the mean, not how much the result varies with the agents that chose the subset.
- "Used up" depends on who is tested: a task can be used up for a strong batch and useful for a weaker one. Chance alone can also
  make a task look used up, above all in small windows (compare shuffled_months).
- The window sizes set the real bars. At 0.9 the bar is 13 of 14 agents, 15 of 16, 18 of 20 or 35 of 38, and in fewer than 10 agents
  (today at 2024-09 has 9, the stronger half of some windows 7 or 8) every one must solve the task. At 0.95, every agent must in
  windows of fewer than 20. Out of reach, and so useful months, also depends on the size: a small group misses a hard task more often.
- The last window decides "for good". In the main case it is 2025-12 to 2026-02, where 11 of 20 agents came on one day and 18 use one
  scaffold (mini-SWE-agent). That scaffold grew over time, so a later window is also a different mix of scaffolds. The 2024-09 case
  ends earlier, at 2025-09 to 2025-11, so it does not rest on that window.
- Today's solve rate is measured on one window, so it is noisy, and some tasks are in the wrong group by chance. Today has fewer
  agents at 2024-09 than at 2024-12, so the two cutoffs' groups do not hold the same tasks.

The main case must have checks 2, 5, 8 and 11 of run_task_lifecycle.py (windows 3, 6, 9 and 12) for every task and for every
repeat, size and equal-weight method, with the same shares and the same number of agents. Anything missing or different stops the
script.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from subset_eval.alarm import EQUAL_WEIGHT_METHODS
from subset_eval.intervals import bootstrap_mean_interval
from subset_eval.metrics import SCORE_DECIMALS

logger = logging.getLogger(__name__)

NUM_MAIN_CHECKS = 12
NUM_SHORT_CHECKS = 6
NUM_REPEATS = 20
MAIN_CASE = ("2024-12", "main")
VARIANT_CASES = (
    ("2024-12", "stronger_half"),
    ("2024-12", "threshold_0.8"),
    ("2024-12", "threshold_0.95"),
    ("2024-09", "main"),
)
MAIN_SUBSET_SIZE = 25
OTHER_SUBSET_SIZE = 100
METHOD_PAIRS = (
    ("irt_frontier", "irt_max_information"),
    ("irt_frontier", "random"),
    ("irt_max_information", "random"),
)
MAX_OUTLIVING_SHARE = 0.1
MAX_MONTHS_APART = 3
MIN_GROUP_TASKS = 20
# note (Haoling Pu): nobody solves the first group today and the second is used up, so neither holds tasks that are useful today.
NOT_USEFUL_TODAY_GROUPS = ("0 %", "90 % or more")
LIFECYCLE_CHECKS = (2, 5, 8, 11)
KEY_COLUMNS = [
    "cutoff_month",
    "variant",
    "num_checks",
    "task_set",
    "group",
    "subset_size",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="swe_bench_verified")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=0)
    cli_arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    lifetime_dir = cli_arguments.results_dir / "task_lifetime"
    checks = pd.read_csv(lifetime_dir / f"{cli_arguments.benchmark}.csv")

    # note (Haoling Pu): the lifecycle's window 3 starts 3 months after the cutoff's own month, so it is check 2 here.
    lifecycle = pd.read_csv(
        cli_arguments.results_dir / f"{cli_arguments.benchmark}_task_lifecycle.csv"
    ).rename(columns={"subset_size": "num_tasks"})
    lifecycle["check"] = lifecycle["window_start_month"] - 1
    lifecycle["group"] = lifecycle["method"].replace("every_task", "all")
    shared_groups = ("all", *EQUAL_WEIGHT_METHODS)
    shared_rows = checks[
        (checks["cutoff_month"] == MAIN_CASE[0])
        & (checks["variant"] == MAIN_CASE[1])
        & (checks["num_checks"] == NUM_MAIN_CHECKS)
        & checks["task_set"].isin(["every_task", "subset"])
        & checks["check"].isin(LIFECYCLE_CHECKS)
    ].merge(
        lifecycle[
            lifecycle["group"].isin(shared_groups)
            & lifecycle["check"].isin(LIFECYCLE_CHECKS)
        ],
        on=["group", "repeat", "num_tasks", "check"],
        how="outer",
        suffixes=("", "_lifecycle"),
        validate="one_to_one",
        indicator=True,
    )
    # note (Haoling Pu): one row for every task, and one per method, size and repeat, at each of the four checks.
    num_expected_rows = len(LIFECYCLE_CHECKS) * (
        1 + len(EQUAL_WEIGHT_METHODS) * 2 * NUM_REPEATS
    )
    is_same_as_lifecycle = all(
        np.allclose(
            shared_rows[column],
            shared_rows[f"{column}_lifecycle"],
            rtol=0,
            atol=10**-SCORE_DECIMALS,
        )
        for column in ("used_up_share", "out_of_reach_share", "num_window_agents")
    )
    if (
        len(shared_rows) != num_expected_rows
        or not (shared_rows["_merge"] == "both").all()
        or not is_same_as_lifecycle
    ):
        raise ValueError(
            f"the main case and run_task_lifecycle.py share {(shared_rows['_merge'] == 'both').sum()} of "
            f"{num_expected_rows} rows, or a share or a number of agents differs"
        )
    else:
        logger.info(
            f"{num_expected_rows} rows (used up, out of reach, number of agents) equal run_task_lifecycle.py's"
        )

    per_repeat = (
        checks.groupby([*KEY_COLUMNS, "repeat"])
        .agg(
            num_tasks=("num_tasks", "first"),
            useful_months=("useful_share", "sum"),
            first_used_up_checks=("used_up_by_now_share", "sum"),
            for_good_checks=("used_up_from_now_on_share", "sum"),
            used_up_once_share=("used_up_by_now_share", "max"),
            used_up_for_good_share=("used_up_from_now_on_share", "max"),
        )
        .reset_index()
    )
    per_repeat["months_until_first"] = (
        per_repeat["num_checks"] - per_repeat["first_used_up_checks"]
    )
    per_repeat["months_until_for_good"] = (
        per_repeat["num_checks"] - per_repeat["for_good_checks"]
    )
    per_repeat["never_used_up"] = 1 - per_repeat["used_up_once_share"]
    per_repeat["not_for_good"] = 1 - per_repeat["used_up_for_good_share"]
    per_repeat = per_repeat.drop(
        columns=[
            "first_used_up_checks",
            "for_good_checks",
            "used_up_once_share",
            "used_up_for_good_share",
        ]
    )

    # note (Haoling Pu): the first check at which the share, averaged over the repeats, is at least half; it stays empty when that is past the last check.
    mean_by_check = (
        checks.groupby([*KEY_COLUMNS, "check"])[
            ["used_up_by_now_share", "used_up_from_now_on_share"]
        ]
        .mean()
        .round(SCORE_DECIMALS)
        .reset_index()
    )
    medians = pd.DataFrame(
        {
            median_column: mean_by_check[mean_by_check[share_column] >= 0.5]
            .groupby(KEY_COLUMNS)["check"]
            .min()
            for median_column, share_column in (
                ("median_until_first", "used_up_by_now_share"),
                ("median_until_for_good", "used_up_from_now_on_share"),
            )
        }
    )
    summary = (
        per_repeat.drop(columns="repeat")
        .groupby(KEY_COLUMNS)
        .mean()
        .join(medians)
        .reset_index()
    )
    summary.to_csv(lifetime_dir / f"{cli_arguments.benchmark}_summary.csv", index=False)

    is_main_variant = summary["variant"] == MAIN_CASE[1]
    is_long = summary["num_checks"] == NUM_MAIN_CHECKS
    for title, is_shown in (
        (
            "Tasks useful today, 12 checks",
            (summary["task_set"] == "useful_today") & is_long,
        ),
        (
            "By today's solve rate, variant main, 12 checks",
            (summary["task_set"] == "today_solve_rate") & is_long & is_main_variant,
        ),
        (
            "Every task and frozen subsets, variant main, 12 checks",
            summary["task_set"].isin(["every_task", "subset"])
            & is_long
            & is_main_variant,
        ),
        (
            "Tasks useful today, 6 checks, every cutoff",
            (summary["task_set"] == "useful_today")
            & (summary["num_checks"] == NUM_SHORT_CHECKS)
            & summary["variant"].isin([MAIN_CASE[1], "shuffled_months"]),
        ),
        (
            f"Frozen subsets of {MAIN_SUBSET_SIZE}, variant main, 6 checks, every cutoff",
            (summary["task_set"] == "subset")
            & (summary["num_checks"] == NUM_SHORT_CHECKS)
            & (summary["subset_size"] == MAIN_SUBSET_SIZE)
            & is_main_variant,
        ),
    ):
        logger.info(
            f"\n{title} (means are capped at the checks; an empty median is past the last check):"
        )
        logger.info(
            summary[is_shown].drop(columns="num_checks").round(2).to_string(index=False)
        )

    useful_months = per_repeat[
        (per_repeat["task_set"] == "subset")
        & (per_repeat["num_checks"] == NUM_MAIN_CHECKS)
    ].pivot_table(
        index=["cutoff_month", "variant", "subset_size", "repeat"],
        columns="group",
        values="useful_months",
    )
    gap_rows = []
    for (cutoff_month, variant, subset_size), repeats in useful_months.groupby(
        level=["cutoff_month", "variant", "subset_size"]
    ):
        for method, other_method in METHOD_PAIRS:
            per_repeat_gap = repeats[method] - repeats[other_method]
            low, high = bootstrap_mean_interval(
                per_repeat_gap,
                seed=cli_arguments.seed,
                purpose=f"task_lifetime/{cutoff_month}/{variant}/{subset_size}/{method}-{other_method}",
            )
            gap_rows.append(
                {
                    "method": method,
                    "other_method": other_method,
                    "cutoff_month": cutoff_month,
                    "variant": variant,
                    "subset_size": subset_size,
                    "useful_months_gap": per_repeat_gap.mean(),
                    "gap_low": low,
                    "gap_high": high,
                    "clear_sign": int(low > 0) - int(high < 0),
                    "num_repeats_above_0": int(
                        (per_repeat_gap.round(SCORE_DECIMALS) > 0).sum()
                    ),
                }
            )
    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv(lifetime_dir / f"{cli_arguments.benchmark}_gaps.csv", index=False)
    logger.info(
        "\nDifference in useful months out of 12 (95 % interval of the mean over 20 repeats):"
    )
    logger.info(gaps.round(2).to_string(index=False))

    logger.info("\nRule 1, one average or not:")
    cases = summary[is_long & (summary["task_set"] != "subset")].set_index(
        ["task_set", "group", "cutoff_month", "variant"]
    )
    main_cases = cases.xs(MAIN_CASE, level=["cutoff_month", "variant"])
    mean_columns = ["months_until_first", "months_until_for_good"]
    for (task_set, group), main_row in main_cases.iterrows():
        every_case = cases.reindex(
            [(task_set, group, *case) for case in (MAIN_CASE, *VARIANT_CASES)]
        )
        num_case_tasks = every_case["num_tasks"].fillna(0).astype(int).tolist()
        if task_set == "every_task" or group in NOT_USEFUL_TODAY_GROUPS:
            verdict = "shown only, not a case for rule 1"
        elif min(num_case_tasks) < MIN_GROUP_TASKS:
            verdict = f"no average, fewer than {MIN_GROUP_TASKS} tasks in a case"
        else:
            # note (Haoling Pu): skipna=False, so a missing value can never pass a limit; rounded, so a distance of exactly a limit passes.
            largest_not_for_good = round(
                every_case["not_for_good"].max(skipna=False), SCORE_DECIMALS
            )
            largest_distance = round(
                (
                    every_case["months_until_for_good"]
                    - every_case["months_until_first"]
                ).max(skipna=False),
                SCORE_DECIMALS,
            )
            largest_move = round(
                (every_case[mean_columns] - main_row[mean_columns].astype(float))
                .abs()
                .max(skipna=False)
                .max(skipna=False),
                SCORE_DECIMALS,
            )
            limits = (
                f"(a) not used up for good at most {largest_not_for_good:.1%}, (b) means at most {largest_distance:.2f} months "
                f"apart, (c) moves by at most {largest_move:.2f} months"
            )
            if (
                largest_not_for_good <= MAX_OUTLIVING_SHARE
                and largest_distance <= MAX_MONTHS_APART
                and largest_move <= MAX_MONTHS_APART
            ):
                verdict = f"ONE AVERAGE, {main_row['months_until_first']:.1f} months until first used up; {limits}"
            else:
                verdict = f"no average; {limits}"
        logger.info(
            f"{task_set} {group}: {verdict}. Tasks per case (main case first): {num_case_tasks}"
        )
        for median_column in ("median_until_first", "median_until_for_good"):
            median_by_case = [
                "missing"
                if num_tasks == 0
                else f"more than {NUM_MAIN_CHECKS}"
                if np.isnan(median)
                else f"{median:.0f}"
                for num_tasks, median in zip(
                    num_case_tasks, every_case[median_column], strict=True
                )
            ]
            logger.info(f"    {median_column}: {', '.join(median_by_case)}")

    logger.info("\nRule 2, methods:")
    for method, other_method in METHOD_PAIRS:
        clear_sign = gaps[
            (gaps["method"] == method) & (gaps["other_method"] == other_method)
        ].set_index(["cutoff_month", "variant", "subset_size"])["clear_sign"]
        main_sign = clear_sign.loc[(*MAIN_CASE, MAIN_SUBSET_SIZE)]
        other_signs = [
            clear_sign.loc[(*MAIN_CASE, OTHER_SUBSET_SIZE)],
            *(clear_sign.loc[(*case, MAIN_SUBSET_SIZE)] for case in VARIANT_CASES),
        ]
        if main_sign == 0:
            outcome = "no clear difference in the main case"
        elif all(sign == main_sign for sign in other_signs):
            outcome = (
                "clear in the main case and, with the same sign, in every listed case"
            )
        else:
            outcome = "clear in the main case, but it depends on the setting"
        logger.info(
            f"{method} - {other_method}: {outcome} (signs: {main_sign}, then {[int(sign) for sign in other_signs]})"
        )


if __name__ == "__main__":
    main()
