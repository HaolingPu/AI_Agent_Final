"""MMLU on the Open LLM Leaderboard as tinyBenchmarks (arXiv 2402.14992) ship it: 395 models x 14,042 questions in 57 subjects.

Not an agent benchmark (one 0/1 answer per model and question, no scaffold, no cost); it checks whether a finding holds outside agents.
Data: data/lb.pickle of github.com/felipemaiapolo/efficbench (commit c9df154), saved as <raw_data_dir>/efficbench/lb.pickle:

    curl -L -o data/raw/efficbench/lb.pickle https://raw.githubusercontent.com/felipemaiapolo/efficbench/c9df1547a460d5f1d2ad1ad88b6a117979858fbc/data/lb.pickle

The pickle has no dates, only the order: models newest first, the order tinyBenchmarks' date split reads. So submit_date is a made-up
day per position (the oldest model on ORDER_EPOCH, each newer one a day later) and only the order of these dates means anything.
So use it only where the date enters as an order (the 0.7-quantile date split of run_core_loop.py, run_adaptive_testing.py,
run_frontier_headroom.py); month windows and absolute cutoffs (run_decay.py, run_saturation.py, run_task_lifecycle.py) mean nothing here.
With the 0.7 fraction the date split tests the newest 119 models; tinyBenchmarks tests the newest 98.
"""

import pickle
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from subset_eval.data import BenchmarkData

PICKLE_PATH = Path("efficbench/lb.pickle")
MMLU_SCENARIO_PREFIX = "harness_hendrycksTest_"
LEADERBOARD_NAME_PREFIX = "open-llm-leaderboard/details_"
ORDER_EPOCH = pd.Timestamp("2000-01-01")
# note (Haoling Pu): lb.pickle needs only these two; numpy 2 renamed numpy.core to numpy._core.
ALLOWED_PICKLE_GLOBALS = {
    ("numpy", "dtype"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
}


class NumpyArrayUnpickler(pickle.Unpickler):
    """The pickle comes from the internet: rebuild numpy arrays only, never run other code."""

    def find_class(self, module: str, name: str) -> Callable[..., object]:
        if (module, name) in ALLOWED_PICKLE_GLOBALS:
            return super().find_class(module, name)
        else:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")


def read_mmlu_correctness(pickle_path: Path) -> pd.DataFrame:
    """Models x questions 0/1 correctness, models newest first as in the pickle; a question id is "<scenario>/<index>"."""
    with pickle_path.open("rb") as pickle_file:
        leaderboard = NumpyArrayUnpickler(pickle_file).load()
    # note (Haoling Pu): a leaderboard name is "open-llm-leaderboard/details_<org>__<model>"; the model's Hub id is "<org>/<model>".
    model_ids = [
        model_name.removeprefix(LEADERBOARD_NAME_PREFIX).replace("__", "/", 1)
        for model_name in leaderboard["models"]
    ]
    # note (Haoling Pu): each scenario stores correctness as (questions, models).
    return pd.concat(
        [
            pd.DataFrame(
                scenario["correctness"].T,
                index=model_ids,
                columns=[
                    f"{scenario_name}/{question}"
                    for question in range(scenario["correctness"].shape[0])
                ],
            )
            for scenario_name, scenario in leaderboard["data"].items()
            if scenario_name.startswith(MMLU_SCENARIO_PREFIX)
        ],
        axis=1,
    )


def load_open_llm_leaderboard_mmlu(raw_data_dir: Path) -> BenchmarkData:
    correctness = read_mmlu_correctness(raw_data_dir / PICKLE_PATH)
    num_models = len(correctness)
    agents = pd.DataFrame(
        {
            "agent_id": correctness.index,
            "scaffold": "lm-evaluation-harness",
            "model": correctness.index,
            "model_org": correctness.index.str.split("/").str[0],
            "open_weight": True,
            "submit_date": ORDER_EPOCH
            + pd.to_timedelta(num_models - 1 - np.arange(num_models), unit="D"),
            "model_release_date": pd.NaT,
        }
    )
    tasks = pd.DataFrame(
        {
            "task_id": correctness.columns,
            "category": correctness.columns.str.split("/").str[0],
        }
    )
    runs = (
        correctness.rename_axis(index="agent_id", columns="task_id")
        .stack()
        .astype(int)
        .rename("resolved")
        .reset_index()
        .assign(trial=0, cost_usd=np.nan, total_tokens=np.nan)
    )
    return BenchmarkData(
        name="open_llm_leaderboard_mmlu", agents=agents, tasks=tasks, runs=runs
    )
