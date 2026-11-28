"""95 % bootstrap interval of a mean over repeats, shared by the summary tables and the report figures so both show the same numbers."""

import numpy as np
import pandas as pd

from subset_eval.seeding import purpose_generator

NUM_BOOTSTRAP = 2000


def bootstrap_mean_interval(
    per_repeat_values: pd.Series, *, seed: int, purpose: str
) -> tuple[float, float]:
    """2.5th and 97.5th percentiles of the mean of the repeats, resampled with replacement.

    One random stream per purpose, so adding a benchmark, method or figure leaves every other interval unchanged.
    """
    bootstrap_means = (
        purpose_generator(seed=seed, repeat=0, purpose=purpose)
        .choice(
            per_repeat_values.to_numpy(),
            size=(NUM_BOOTSTRAP, len(per_repeat_values)),
            replace=True,
        )
        .mean(axis=1)
    )
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    return float(low), float(high)
