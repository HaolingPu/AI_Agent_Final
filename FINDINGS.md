# Findings

Status on 2026-11-30: how long one task stays useful added (§5), its rules and code pushed (commit 5aa57d3) before it ran on real data; pilot, then aim and the rehearsal control added (§3); their rules and code were pushed (commit 437fb13) before either ran on a real benchmark. On 2026-11-29: MMLU added (§1, §3), on the same code. Before that, on 2026-11-28, after the tie-break fix (commit 7743097) and the 12-decimal rounding of every ranked score (commit cc8da4f). Every result was rerun on cc8da4f; it matches every number Wilson reported from his Linux run of the same commit, and no conclusion changed (the 31 summary-table rows that moved are all Terminal-Bench or METR; the largest change is 0.046, Terminal-Bench 2.0 weak→strong k = 10, anchor_irt − random, whose interval crosses 0 before and after). Every number comes from `results/` (gitignored) and can be regenerated with the commands at the end. Definitions are in [BACKGROUND.md](BACKGROUND.md); the plan is in [ROADMAP.md](ROADMAP.md).

## 1. Benchmarks

| Benchmark (`--benchmark`) | Agents | Tasks | Trials per task | Dated by | Span | Top / median solve rate |
|---|---|---|---|---|---|---|
| `swe_bench_verified` | 173 | 500 | 1 | submission folder | 2023-10 to 2026-09 | 0.79 / 0.57 |
| `swe_bench_verified_one_per_model` | 110 | 500 | 1 | submission folder | 2023-10 to 2026-09 | 0.79 / 0.58 |
| `swe_bench_lite` | 84 | 300 | 1 | submission folder | 2023-10 to 2025-09 | 0.60 / 0.34 |
| `terminal_bench` (2.0) | 74 | 89 | 4.9 | first trial | 2025-11 to 2026-05 | 0.90 / 0.67 |
| `terminal_bench_4_1` | 67 | 66 | 5 | model release | 2026-02 to 2026-11 | 0.71 / 0.39 |
| `terminal_bench_4_1_highest_effort` | 54 | 66 | 5 | model release | 2026-02 to 2026-11 | 0.71 / 0.30 |
| `terminal_bench_4_1_graded_only` | 67 | 53 | 5 | model release | 2026-02 to 2026-11 | 0.69 / 0.39 |
| `metr_1_0` (time horizon 1.0) | 31 | 157 | 7.4 | model release | 2022-03 to 2025-11 | 0.85 / 0.72 |
| `metr_1_1` (time horizon 1.1) | 17 | 226 | 4.9 | model release | 2023-11 to 2026-02 | 0.84 / 0.71 |
| `multi_swe_bench` (7 languages, no Python) | 36 | 1,632 | 1 | model release | 2024-09 to 2025-04 | 0.14 / 0.05 |
| `open_llm_leaderboard_mmlu` (not agents) | 395 | 14,042 | 1 | leaderboard order only | – | 0.79 / 0.58 |

- Multi-SWE-bench is a grid: 3 scaffolds (MagentLess, MopenHands, MSWE-agent) × 12 models, all run by the benchmark's authors.
- MMLU on the Open LLM Leaderboard, as tinyBenchmarks ships it (`lb.pickle`), checks whether a finding holds outside agents: one 4-choice answer per model and question, no scaffold, no cost. It has no dates, only the order, so it enters only where a date is an order (the 0.7-quantile date split); it is used for the adaptive-testing run of §3, whose random, irt_max_information and X1 rows are the core loop's.
- **Not used: tau2-bench.** Its public per-task `results.json` for about 14 of the 25 banking_knowledge submissions predates the v1.0.1 regrade, so they disagree with the leaderboard by up to 8.8 points. The regraded trajectory files are 90-230 MB each, and the airline / retail / telecom domains have only 8 submissions.
- **Not used: HAL.** Its traces are 113 GB of encrypted archives.

## 2. C1: random splits overstate how well subsets rank new agents

Plain random subsets of k tasks, the same subsets on both splits (paired by repeat), Kendall tau against the full benchmark. Brackets: 95 % bootstrap interval over 20 repeats. Figure: `figures/c1/c1_random_vs_date.png` (every k).

| Benchmark | k | Random split | Date split | Date − random | Noise ceiling (2.5 %), date − random |
|---|---|---|---|---|---|
| SWE-bench Verified | 25 | 0.804 | 0.697 | −0.107 [−0.135, −0.081] | −0.05 |
| SWE-bench Verified | 100 | 0.905 | 0.836 | −0.069 [−0.079, −0.058] | −0.05 |
| SWE-bench Lite | 25 | 0.737 | 0.676 | −0.062 [−0.104, −0.018] | −0.03 |
| Terminal-Bench 2.0 | 10 | 0.766 | 0.795 | +0.028 [−0.007, +0.060] | +0.02 |
| Terminal-Bench 4.1 (highest effort) | 10 | 0.843 | 0.806 | −0.037 [−0.060, −0.014] | −0.06 |
| METR 1.0 | 10 | 0.766 | 0.603 | −0.162 [−0.239, −0.091] | −0.08 |
| METR 1.1 | 20 | 0.848 | 0.334 | −0.515 [−0.630, −0.393] | −0.41 |
| Multi-SWE-bench | 50 | 0.527 | 0.512 | −0.015 [−0.133, +0.104] | +0.02 |

- On 5 of 7 benchmarks the date split is lower. The two exceptions span only 6-7 months: Terminal-Bench 2.0 (submissions) and Multi-SWE-bench (model releases).
- **What this does and does not show.** Plain random subsets never look at the selection agents. So this gap is not staleness. It shows that **the newest agents are harder to rank than a random 30 %**. On four of the five benchmarks they also sit closer together (both SWE-bench, both METR: a smaller SD and median gap of the test agents' solve rates); on Terminal-Bench 4.1 they do not. The noise ceiling falls too, but less than tau on SWE-bench and METR 1.0. A random-split evaluation therefore promises a tau that new agents do not get.
- METR 1.1 has only 5 test agents (10 pairs), so its tau is coarse.

## 3. X1 and X5: which selection method survives a shift

Each method minus plain random, on the same split and repeat (paired). k = smallest size, then a middle size. Figures, every k: `figures/x1/method_minus_random_weak_to_strong.png` and `figures/x1/method_minus_random_date.png`.

| Benchmark | Split | k | Random tau | X1 irt_frontier − random | irt_max_information − random |
|---|---|---|---|---|---|
| SWE-bench Verified | date | 25 | 0.697 | **+0.054** [+0.028, +0.082] | +0.027 [+0.006, +0.049] |
| SWE-bench Verified | weak→strong | 25 | 0.406 | **+0.143** [+0.088, +0.191] | −0.041 [−0.102, +0.014] |
| SWE-bench Verified | weak→strong | 100 | 0.618 | **+0.131** [+0.101, +0.164] | −0.082 [−0.112, −0.047] |
| SWE-bench Lite | weak→strong | 25 | 0.472 | **+0.164** [+0.115, +0.215] | +0.104 [+0.028, +0.179] |
| Terminal-Bench 2.0 | weak→strong | 20 | 0.449 | **+0.220** [+0.164, +0.278] | −0.243 [−0.316, −0.176] |
| Terminal-Bench 4.1 (highest effort) | weak→strong | 40 | 0.729 | **+0.081** [+0.038, +0.125] | −0.084 [−0.125, −0.046] |
| METR 1.0 | date | 10 | 0.603 | **+0.223** [+0.143, +0.304] | +0.114 [+0.027, +0.206] |
| METR 1.0 | weak→strong | 20 | 0.431 | **+0.338** [+0.213, +0.460] | −0.152 [−0.271, −0.051] |
| METR 1.1 | date | 20 | 0.334 | **+0.614** [+0.457, +0.759] | +0.009 [−0.191, +0.211] |
| Multi-SWE-bench | date | 50 | 0.512 | **+0.112** [+0.016, +0.216] | +0.021 [−0.100, +0.146] |
| Multi-SWE-bench | weak→strong | 50 | 0.385 | −0.199 [−0.331, −0.064] | −0.193 [−0.334, −0.044] |

- **X1 (irt_frontier)** keeps the k tasks with the most Fisher information for abilities from the best selection agent up to one prior SD above it.
  - Under a weak→strong shift it beats random on every benchmark except two: Terminal-Bench 4.1 at k = 10 and 20 (a tie), and Multi-SWE-bench, where its mean is below random at k = 25-100 (−0.15 to −0.26; the interval is below 0 at 50 and 100, and at every grid size from 40 to 150) and its interval is above 0 from k = 300 to 1,000 (see "How many tasks are enough?" below).
  - At the core loop's sizes, on the date split it wins or ties everywhere except SWE-bench Lite.
  - **The Multi-SWE-bench counterexample.** The weak selection agents solve 3.5 % of all tasks; 86 % of a random 50 are solved by none of them. A task no selection agent solves has no usable difficulty estimate, so both IRT methods can only pick tasks the weak agents did solve. For the test agents those are easy: they solve 44 % of X1's 50 tasks (56 % of irt_max_information's) but only 8 % of all tasks. The ranking on easy tasks differs from the ranking on the whole benchmark, and irt_max_information loses just as much (−0.193 at k = 50).
  - **Test of that idea: a larger selection group.** Rerun on weak→strong with other selection fractions (`--selection-fraction`, 20 repeats each). The selection group barely gets stronger (mean solve 2.8 % → 4.1 %), because the whole grid is weak, and X1 never beats random significantly (the two positive cells have intervals crossing 0):

    | Selection fraction | Selection / test agents | Selection mean solve | Tasks any selection agent solves | X1 − random, k = 25 / 50 / 100 |
    |---|---|---|---|---|
    | 0.5 | 18 / 18 | 2.8 % | 16 % | −0.095 / −0.049 / +0.056 (none significant) |
    | 0.6 | 22 / 14 | 3.2 % | 19 % | −0.167 / −0.125 / −0.116 |
    | 0.7 (main) | 25 / 11 | 3.5 % | 21 % | −0.153 / −0.199 / −0.261 |
    | 0.8 | 29 / 7 | 3.9 % | 24 % | −0.014 / −0.102 / −0.117 |
    | 0.85 | 31 / 5 | 4.1 % | 26 % | +0.065 / −0.105 / −0.099 |

    So the counterexample holds across splits, but this design cannot vary the selection agents' strength enough to test the cause. Read it as: **at k = 25-100, when the selection agents solve almost nothing, IRT-based selection has nothing to work with, and plain random is the safer choice.**
  - **Does selection-agent strength explain it? On four benchmarks yes, on Multi-SWE-bench itself no** (`experiments/run_selection_strength.py`, figure `figures/x1/selection_strength.png`). Keep the test agents fixed (the weak→strong test group), cut the other agents into equal bands of 10 % of all agents from the strong end down, and let each band select in turn (20 bootstrap repeats, paired with the same random subsets). Only the selection agents' strength changes. SWE-bench Verified, k = 50, bands of 5 % (9 agents):

    | Selection band mean solve | 15 % | 34 % | 45 % | 55 % | 61 % | 66 % |
    |---|---|---|---|---|---|---|
    | X1 − random | −0.330 | −0.058 | +0.023 | +0.066 | +0.116 | +0.139 |
    | Test agents' solve rate on X1's tasks (random: 72 %) | 91 % | 87 % | 81 % | 75 % | 63 % | 59 % |

    With weak bands, SWE-bench Verified shows the failure seen on Multi-SWE-bench: X1 aims just above the selection agents, so its tasks are ones the test agents nearly all solve, and they cannot rank them. The predictor is *relative strength* = the strongest selection agent's solve rate / the test agents' mean solve rate. Within a benchmark X1 − random rises with it on SWE-bench Verified, Lite, Terminal-Bench 2.0 and METR 1.0 (Spearman 0.91, 0.83, 0.78, 0.78). Their band points (84 (band, k) cells):

    | Relative strength | Cells | Mean X1 − random | X1 ahead | Interval above 0 / below 0 |
    |---|---|---|---|---|
    | < 0.7 | 36 | −0.06 | 19 % | 6 % / 47 % |
    | 0.7-0.8 | 15 | +0.10 | 93 % | 60 % / 0 % |
    | 0.8-0.9 | 21 | +0.11 | 86 % | 67 % / 5 % |
    | ≥ 0.9 | 12 | +0.21 | 100 % | 92 % / 0 % |

    The main weak→strong results of these four (relative strength 0.84-0.97) and of METR 1.1 (0.97) all sit in the winning range.
  - **Two exceptions, including the counterexample itself.** Terminal-Bench 4.1 shows no trend (Spearman −0.31; every band within about ±0.05 of random). Inside Multi-SWE-bench the trend is reversed (Spearman −0.67): bands of 3-4 agents at relative strength 0.30-0.52 *beat* random (+0.06 to +0.20), while the strongest band (0.71, the same as the main split's 25-agent group) is near 0 and the main split loses (−0.15 to −0.26). So on Multi-SWE-bench the loss is not explained by the selection agents being too weak; the cause stays open (11 test agents, very small bands).
  - **What does explain much of it: the subset moves whole scaffolds against each other** (`experiments/run_scaffold_skew.py`, weak→strong, the core loop's subsets, 20 repeats). Multi-SWE-bench is a 3-scaffold × 12-model grid, and a 2PL IRT has one ability. Diagnostics that read the test agents' full results (so they explain, they are not methods), tau at k = 25 / 50 / 100:

    | Subset | tau | Scaffold shift removed (additive) | Same with random groups of the scaffolds' sizes | Scaffold scale removed (ratio) | Within one scaffold (15 pairs) |
    |---|---|---|---|---|---|
    | X1 irt_frontier | 0.16 / 0.19 / 0.28 | 0.34 / 0.42 / 0.41 | 0.19 / 0.21 / 0.29 | 0.44 / 0.57 / 0.63 | 0.38 / 0.44 / 0.51 |
    | irt_max_information | 0.07 / 0.19 / 0.30 | 0.40 / 0.44 / 0.47 | 0.11 / 0.20 / 0.31 | 0.56 / 0.63 / 0.68 | 0.49 / 0.58 / 0.66 |
    | plain random | 0.31 / 0.39 / 0.54 | 0.33 / 0.49 / 0.57 | 0.35 / 0.43 / 0.57 | 0.32 / 0.47 / 0.57 | 0.30 / 0.43 / 0.58 |
    | random among tasks a selection agent solved | 0.49 / 0.56 / 0.60 | 0.44 / 0.49 / 0.54 | 0.46 / 0.51 / 0.52 | 0.56 / 0.64 / 0.71 | 0.55 / 0.62 / 0.71 |

    - Taking out each scaffold's offset helps the IRT subsets a lot, and random groups of the same sizes do not, so the loss is largely a per-scaffold shift. How much of it depends on the form: the additive form closes 35-100 % of X1's gap to random, the ratio form puts both IRT methods above random. Within one scaffold, X1 still ranks below random among solved tasks (coarse: 15 pairs, the same 11 agents every repeat); irt_max_information comes close.
    - The lean on the selection side is partly ability: on X1's 25 tasks MagentLess's selection agents have 46 % of the solves (36 % over all tasks), MopenHands 12 % (25 %). A scaffold-free 2PL already predicts 40 % and 19 %, because MagentLess has the strongest selection agents; the scaffold-specific part is about +0.06 and −0.07.
    - Practical reading: when the selection agents solve very few tasks, plain random among the tasks they solved is the safest choice here at k = 25-100 (0.49-0.60 vs 0.16-0.28 for X1); IRT selection should not be trusted at these sizes on a grid where one factor (here the scaffold) moves groups of agents together.
  - **Practical reading, with that limit.** On the four benchmarks where the pattern holds, use X1 when the strongest agent you can select with reaches about 70-80 % of the level of the agents you will rank; well below that, plain random is as good or better. The test agents' level is not known in advance, so this is a guide (e.g. from a pilot run of a few new agents), not a test. Cells are not independent (bands share subsets across k), and there is no correction for multiple comparisons.
  - Its cost: on a random split, where the test agents look like the selection agents, it loses (SWE-bench Verified −0.143 at k = 25). It spends its tasks above the agents being ranked.
  - **How far above the best selection agent to aim** (`experiments/run_frontier_headroom.py`; X1's headroom, set a priori to one prior SD). Same splits and random streams as the core loop (headroom 1 reproduces its rows exactly). Mean X1 − random over the 7 benchmarks × 3 subset sizes:

    | Headroom (prior SDs) | 0 | 0.5 | 1 (default) | 1.5 | 2 |
    |---|---|---|---|---|---|
    | weak→strong | +0.085 | +0.117 | +0.133 | +0.136 | +0.131 |
    | date | +0.105 | +0.109 | +0.107 | +0.093 | +0.069 |
    | random split | +0.011 | −0.010 | −0.028 | −0.059 | −0.091 |

    The result does not hinge on the default: under weak→strong any headroom from 1 to 2 does about as well, and the sign of X1 − random matches the default's in 90-95 % of (benchmark, k) cells. Aiming exactly at the best selection agent (0) is clearly worse under the shift. More headroom buys more under weak→strong and costs more on a random split, so one SD is a middle point. Under weak→strong, Multi-SWE-bench loses at every headroom at k = 25, 50 and 100 (−0.11 to −0.28); Terminal-Bench 4.1 is the one benchmark that wants more headroom (−0.130 at 0 to +0.037 at 2, k = 20).
- **Against adaptive testing** (`experiments/run_adaptive_testing.py`, `subset_eval/adaptive.py`; the approach of Fluid Benchmarking and Agent Psychometrics). Each test agent gets its own k tasks, one at a time, the most informative one at its current ability estimate, with task parameters from the selection agents' 2PL fit; it is ranked by its MAP ability. Same splits, bootstrap and random subsets as the core loop (its random, irt_max_information and X1 rows are reproduced exactly); one adaptive run per split gives every k as a prefix. Adaptive testing also changes the score (MAP ability instead of a plain mean), so X1's own subset is scored by MAP ability too (`irt_frontier_map`); comparing with that row isolates the adaptive choice of tasks. Mean minus random over the 7 benchmarks × 3-4 subset sizes:

    | Split | X1 (subset mean) | X1, MAP score | irt_max_information (subset mean / MAP score) | Adaptive, prior at the selection mean | Adaptive, prior at the best selection agent | Adaptive vs X1 MAP: cells significantly better / worse | Adaptive vs irt_max_information MAP |
    |---|---|---|---|---|---|---|---|
    | random | −0.025 | −0.034 | +0.075 / +0.068 | **+0.092** | +0.087 | 23 / 0 of 24 | 17 / 0 of 24 |
    | date | +0.090 | +0.080 | −0.005 / −0.019 | +0.091 | +0.094 | 12 / 6 of 24 | 19 / 1 of 24 |
    | weak→strong | **+0.121** | +0.091 | −0.121 / −0.151 | +0.036 | +0.072 | 0 / 12 of 24 | 17 / 0 of 24 |

  - Each fits a different setting: adaptive testing is clearly best when new agents look like the old ones, the two tie under the date split, and under weak→strong a fixed subset aimed above the best selection agent wins, even with the scoring held equal.
  - Adaptive testing also beats the best fixed subset of a random split, irt_max_information (17 of 24 cells, none worse): choosing each agent's own tasks adds to choosing one informative subset. Both aim at abilities the selection agents calibrate, but only adaptive testing moves with the agent, so under weak→strong it stays above random (+0.036) while irt_max_information falls far below (−0.121).
  - Why adaptive testing falls behind under the shift: the test agents solve 65 % of the tasks it gives them (it aims for 50 %). It can only use tasks the selection agents' data calibrate, and the ones above their level are poorly calibrated, so it runs out of hard enough tasks (it uses only 1.1-2.1× k distinct tasks over all test agents, against 1.3-5.3× k on a random split).
  - Multi-SWE-bench: adaptive testing also loses under weak→strong (−0.195 to −0.289, k = 25-200), so the counterexample is not specific to X1.
  - Scoring a fixed subset by MAP ability instead of its plain mean costs a little on its own (random subsets −0.011 to −0.026 on average).
  - **Aiming higher at every step does not help adaptive testing** (`adaptive_aim_higher`: each task is the one most informative at the current estimate plus X1's headroom, one prior SD, fixed in advance; same run, the earlier rows reproduce exactly). Mean minus random:

    | Split | Adaptive | Adaptive, aiming higher | Prior at the best selection agent | Same, aiming higher | Aiming higher vs standard: cells better / worse | Aiming higher vs X1 MAP |
    |---|---|---|---|---|---|---|
    | random | +0.092 | +0.063 | +0.087 | +0.038 | 0 / 12 of 24 | 21 / 0 of 24 |
    | date | +0.091 | +0.062 | +0.094 | +0.049 | 5 / 15 of 24 | 5 / 5 of 24 |
    | weak→strong | +0.036 | +0.053 | +0.072 | +0.043 | 8 / 10 of 24 | 5 / 13 of 24 |

    - It does reach harder tasks: under weak→strong the test agents solve 40 % of them (65 % before). It gains on METR 1.0 (+0.073 to +0.227) and both Terminal-Benches, loses on both SWE-benches, and stays well below X1's fixed subset (+0.121).
    - Likely reason: the harder tasks are the ones the selection agents calibrate worst. Adaptive testing gives each agent different tasks, so only the task parameters put the agents on one scale, and errors in them move the ranking; a fixed subset gives every agent the same tasks, and its plain mean needs no parameters at all.
    - Adaptive testing with the prior at the best selection agent and no extra aim stays the most even method in this table (+0.087 / +0.094 / +0.072). Pilot, then aim (below) ties it by rules set in advance.
- **Outside agents: MMLU** (`open_llm_leaderboard_mmlu`, 395 models, k = 25 / 50 / 100 / 200, the same adaptive-testing run). X1's advantage does not carry over. Mean minus random, as in the table above:

    | Split | X1 (subset mean) | X1, MAP score | irt_max_information (subset mean / MAP score) | Adaptive, prior at the selection mean | Adaptive, prior at the best selection agent | Adaptive vs X1 MAP | Adaptive vs irt_max_information MAP |
    |---|---|---|---|---|---|---|---|
    | random | −0.589 | −0.591 | +0.051 / +0.046 | **+0.146** | +0.143 | 4 / 0 of 4 | 4 / 0 of 4 |
    | date (leaderboard order) | −0.177 | −0.188 | −0.128 / −0.136 | +0.114 | **+0.145** | 4 / 0 of 4 | 4 / 0 of 4 |
    | weak→strong | −0.285 | −0.315 | −0.686 / −0.676 | −0.539 | −0.514 | 0 / 4 of 4 | 4 / 0 of 4 |

  - Adaptive testing is best on the random and date splits, as on agents. Under weak→strong plain random beats every IRT method (random tau 0.40-0.69 by k, X1 0.24-0.31).
  - Why X1 fails here: on a 4-choice test the hardest questions are not the ones only strong models get right. 21 % of MMLU's questions are answered correctly by fewer than a quarter of the 395 models, below what a uniform guess gets (7.6 % by fewer than a tenth): the models agree on a wrong option, as with a lure or a wrong answer key. The 2PL fit, which has no guessing floor, places them at the top of the difficulty scale, and X1 aims there. On a random-split repeat every one of its 25 and of its 100 questions is such a question (median 5-7 % of models correct; the top tenth of models gets 32-41 %; 34-40 % are professional law, 11 % of MMLU). At k = 100 its tau is then 0.72 among the top third of test models and −0.31 among the rest: below the top, a stronger model picks the lure more often. Under weak→strong 38-64 % of X1's questions are below a guess. On the agent benchmarks no task is solved by guessing and a task nobody solves is simply hard, so the top of the difficulty scale does mean "only the strongest agents".
  - Under weak→strong, the item parameters fit on the weaker 70 % (some near the 25 % guess level) do not carry to the strongest models: scoring a random subset by MAP ability instead of its mean costs 0.296 (agents: 0.011-0.026), and adaptive testing, which relies on those parameters, falls with them. irt_max_information hits the ceiling as on agents (test models answer 99 % of its 100 questions on one repeat).
  - Aiming higher at every step (`adaptive_aim_higher`, same run, the earlier MMLU rows reproduce exactly): −0.120 / +0.079 / −0.086 on the random / date / weak→strong split (standard adaptive +0.146 / +0.114 / −0.539); with the prior at the best selection model −0.239 / +0.006 / −0.065. As on agents it is worse than standard where new models look like the old ones (4 of 4 cells worse on the random and the date split); under weak→strong it is far better than standard and than X1 MAP (4 of 4 cells each) but still below plain random.
  - **Dropping the questions answered below a guess helps only where there is no shift** (`experiments/run_guess_filter.py`, `--guess-rate 0.25`; per split and repeat, a question goes when its mean correctness over the selection agents is below 0.25, about 21-26 % of them; the 2PL is refit on the rest; same splits and random streams, the unfiltered rows reproduce the adaptive-testing run's). Mean minus plain random over k = 25-200:

    | Split | X1 | X1 after the cut | Random among the questions kept | X1 after the cut minus random among the kept, per k |
    |---|---|---|---|---|
    | random | −0.589 | −0.111 | +0.017 | −0.051 / −0.100 / −0.169 / −0.191 (all below 0) |
    | date (leaderboard order) | −0.177 | +0.024 | −0.048 | +0.141 / +0.074 / +0.041 / +0.033 (3 of 4 above 0) |
    | weak→strong | −0.285 | −0.595 | −0.224 | −0.226 / −0.398 / −0.365 / −0.497 (all below 0) |

    - On the random and date splits the cut takes away the lures X1 was stuck on, and on the date split X1 then beats random at k = 25 (+0.137, interval above 0) and random among the kept questions at most k, as on the agent benchmarks. But the 2PL still has no guessing floor, so X1 moves to the questions just above the cut: the selection agents answer 26-29 % of its picks, the test agents 25-27 % on the random split, still guess level.
    - Under weak→strong the cut backfires (−0.285 to −0.595). The questions the weaker 70 % answer below a guess include the ones only the strongest models get right, the very questions X1 needs: the test models now answer 76 % of X1's picks (44-57 % before), and even random among the kept questions loses 0.224. A cut on the selection agents' rate cannot tell a lure from a question beyond their reach. irt_max_information is unchanged (it never aimed at these questions).
    - A guessing floor in the model (3PL) is the principled fix but was not run; under weak→strong, item parameters from the weaker models carry badly anyway (MAP scoring of a random subset costs 0.296).
- **irt_max_information**, the best method on random splits (+0.041 on SWE-bench Verified at k = 25), drops below random under weak→strong on most benchmarks. It aims at the selection agents' abilities, which the new agents have passed. Over the 20 weak→strong repeats, SWE-bench Verified's test agents solve on average 95 % of its 50 tasks (random 50: 72 %; X1's 50: 65 %), and METR 1.0's solve 99 % of its 20 (random 20: 84 %; X1's 20: 58 %) (`experiments/summarize_test_solve_rate.py`, which checks every rebuilt subset's tau against the core loop).
- The tinyBenchmarks anchor methods and gp-IRT beat random only on the random split, and never under the date or weak→strong split. Averaged over k, their interval is above 0 on the random split for all four on Multi-SWE-bench (+0.145 to +0.153), three on METR 1.0 (+0.036 to +0.061), anchor_correctness on METR 1.1 (+0.069) and anchor_correctness with gp-IRT on both SWE-benches (+0.006, +0.021). Our reproduction keeps the paper's ordering of methods on its own MMLU data, with estimation errors 0.001-0.008 higher (MAP instead of py-irt), so this is not a bug.
- **Mean tau of seven methods** (`experiments/summarize_method_ranking.py`; 23 (benchmark, k) cells, 20 repeats, every benchmark counts the same). Anchor points and adaptive testing show the best of their 4 versions over the date and weak→strong splits (`anchor_irt` and the prior at the best selection agent), chosen on the test results:

    | Method | weak→strong | date | random split |
    |---|---|---|---|
    | X1 irt_frontier | **0.646** | 0.817 | 0.782 |
    | Adaptive testing (best of 4) | 0.600 | **0.821** | **0.895** |
    | Random tasks | 0.509 | 0.714 | 0.807 |
    | Stratified | 0.498 | 0.716 | 0.820 |
    | Anchor points (best of 4) | 0.483 | 0.703 | 0.832 |
    | irt_max_information | 0.381 | 0.709 | 0.882 |
    | Pass-rate band | 0.353 | 0.667 | 0.865 |

  - Compare within a column only. Weak→strong is a stress test, and X1 is first there: ahead of adaptive testing by 0.046 [0.036, 0.056] and of random tasks by 0.137 [0.112, 0.163]. By date X1 is close to adaptive testing on average (−0.004 [−0.012, +0.003]), and on the random split it is last.
  - **METR 1.1 (5 test agents) carries much of X1's lead over random tasks.** Without it the lead falls from 0.137 to 0.078 [0.056, 0.102] under weak→strong and from 0.103 to 0.037 [0.024, 0.050] by date. X1 is still first under weak→strong (0.041 [0.032, 0.050] ahead of adaptive testing), but by date adaptive testing is ahead by 0.011 [0.006, 0.016].
  - The intervals cover the 20 repeats only, for these agents and benchmarks, with no correction for multiple comparisons. Random, stratified and anchor points are too close under weak→strong to rank. First means first of these seven: pilot-then-aim (below) is not in the table.
- **Agent pairs in the same order, SWE-bench Verified, 25 tasks** (`experiments/run_pair_agreement.py`; 20 repeats). Percent of all pairs of test agents, compared with the ranking on all 500 tasks. A tie on either side is never the same order. The numbers are rounded, so a cell may not add up to 100:

    | Split | X1: same order / reversed / tied | Random tasks: same order / reversed / tied |
    |---|---|---|
    | date | **82** / 10 / 7 | 77 / 11 / 11 |
    | weak→strong | **71** / 19 / 10 | 58 / 21 / 21 |
    | random split | 60 / 6 / 33 | **85** / 8 / 7 |

  - When tau is positive, as in every repeat here, (1 + tau) / 2 is too high if any pair is tied: it would give 88 instead of 82 for X1 by date. Compare methods within a split only.
  - **Same number of tasks, not the same cost.** On the date split, 25 X1 tasks cost GPT-5 $12.52 and 25 random ones $6.61 (§7). 40 random tasks ($11.55) also get 82 (81.5, against 82.5 for X1), so there is no clear advantage at a similar cost. Most of the gap at 25 tasks is fewer ties (7 against 11), not fewer reversed pairs (10 against 11).
  - On the random split a third of X1's pairs are tied. In a one-off check (not in the repo), 28 of the 52 test agents solved none of its 25 tasks on average.
- Robustness (k = 10 / 25, weak→strong, X1 − random): Terminal-Bench 4.1 all rows +0.138, graded-only +0.221; SWE-bench one-per-model +0.124.
- Intervals hold for these agents. The date and weak→strong test groups are fixed, so repeats vary only the selection-agent bootstrap. There is no correction for the many comparisons.

### Pilot, then aim

irt_max_information assumes the new agents are like the selection agents; X1 assumes they are stronger. Pilot-then-aim measures their level with a few tasks first (`subset_eval/pilot.py`, `experiments/run_pilot_then_aim.py`, judged by `experiments/summarize_pilot_then_aim.py`):

1. **Pilot.** Every new agent runs the same pilot tasks: a quarter of k, rounded up to an even number, taken in turn from irt_max_information's and X1's rankings.
2. **Level.** All their pilot results together estimate the new agents' ability distribution: normals over a grid of means and SDs, each weighted by how likely it makes the results. The task parameters come from the selection agents only.
3. **Aim.** The other tasks are the ones with the most information averaged over that distribution. Every new agent runs the same k tasks, the pilot tasks count, and agents are ranked by their plain mean.

Two baselines use no pilot results. `hedged` is the first k tasks of the same alternating ranking. `aim_without_pilot` has the same pilot tasks and the same rule for the others, but every mean and SD on the grid is equally likely. Only the gap to `aim_without_pilot` is what the pilot results add; the gap to `hedged` also includes the change of rule.

**Rules set in advance.** The rules, code and tests were reviewed and pushed (commit 437fb13) before any pilot, hedge or `aim_without_pilot` result on a real benchmark. Every earlier result had been seen by then, and so had an unreviewed first run of the level-known diagnostic below. Gaps are mean tau minus the reference on the same split and repeat, over the core loop's sizes (plus k = 200 on SWE-bench Lite), and every benchmark weighs the same. A rule holds only if it holds both with and without METR 1.1 (5 test agents). The margin is 0.02 tau, about 1 of 100 pairs.

1. Better than random on every split: the mean gap is above 0, with more benchmarks clearly above random than clearly below (95 % interval).
2. Near the specialist on every split: at most 0.02 behind irt_max_information on the random split and X1 on the other two.
3. Better than **both** baselines without pilot results: its worst split is at least 0.02 higher, and no split is more than 0.02 lower.

Mean tau minus random, all 7 benchmarks / without METR 1.1:

| Method | Random | Date | Weak→strong | Worst split |
|---|---|---|---|---|
| **Pilot, then aim** | +0.079 / +0.065 | +0.112 / +0.045 | +0.119 / +0.061 | **+0.079 / +0.045** |
| hedged (no pilot) | +0.058 / +0.045 | +0.090 / +0.044 | +0.070 / +0.010 | +0.058 / +0.010 |
| aim_without_pilot | +0.068 / +0.053 | +0.064 / +0.040 | −0.034 / −0.084 | −0.034 / −0.084 |
| irt_max_information | +0.073 / +0.063 | −0.005 / +0.005 | −0.128 / −0.134 | −0.128 / −0.134 |
| X1 irt_frontier | −0.022 / −0.038 | +0.101 / +0.035 | +0.135 / +0.076 | −0.022 / −0.038 |
| irt_discrimination (reference) | +0.068 / +0.054 | −0.009 / +0.008 | −0.134 / −0.140 | −0.134 / −0.140 |
| Adaptive, prior at the best selection agent | +0.086 / +0.073 | +0.105 / +0.045 | +0.088 / +0.033 | +0.086 / +0.033 |
| Adaptive, prior at the selection mean | +0.091 / +0.079 | +0.102 / +0.042 | +0.047 / −0.008 | +0.047 / −0.008 |
| Level known (diagnostic, reads the test agents' full results) | +0.080 / +0.067 | +0.115 / +0.049 | +0.131 / +0.064 | +0.080 / +0.049 |

- **All three rules hold, but narrowly.** Clear wins / losses against random are 6/0, 6/0 and 5/1 on the random, date and weak→strong splits (5/0, 5/0 and 4/1 without METR 1.1). The closest calls, both with all 7 benchmarks: the worst split is 0.0205 above `hedged` (0.02 needed), and under weak→strong it is 0.0161 behind X1 (0.02 allowed).
- **Every sensitivity run misses a rule**, so the pass depends on the setting:

    | Setting | Weak→strong minus X1 (rule 2, at least −0.02) | Worst split minus hedged (rule 3, at least +0.02) | Rules missed |
    |---|---|---|---|
    | **Main: 1/4 of k, every new agent** | −0.0161 / −0.0146 | +0.0205 / +0.0354 | none |
    | Pilot of 1/8 of k | −0.0223 / −0.0216 | +0.0213 / +0.0359 | 2 |
    | Pilot of 1/2 of k | −0.0203 / −0.0189 | +0.0192 / +0.0353 | 2 and 3 |
    | Pilot run by only 3 new agents | −0.0373 / −0.0375 | +0.0184 / +0.0289 | 2 and 3 |

    (All 7 benchmarks / without METR 1.1.) The first two miss by at most 0.0023, the 3-agent pilot by 0.017. These runs were planned in advance and never replace the main setting.
- **The pilot results matter most under weak→strong.** Against `aim_without_pilot` they add +0.011 / +0.048 / +0.153 on random / date / weak→strong (+0.012 / +0.005 / +0.146 without METR 1.1).
- **On the date split, the one that can be run in practice, the edge is small without METR 1.1.** The method is +0.001 ahead of `hedged` and +0.010 ahead of X1 (+0.023 and +0.011 with METR 1.1). What it offers is one fixed-subset method that stays above random on average on all three splits. On the date and weak→strong splits it is not clearly better than X1.
- **A tie with adaptive testing.** Its worst split minus that of adaptive testing with the prior at the best selection agent, the main opponent set in advance, is −0.007 with all 7 benchmarks and +0.012 without METR 1.1. A win needs at least +0.02 both ways, so we do not claim to beat adaptive testing. It does beat the version with the prior at the selection mean (+0.032 / +0.053).
- **Knowing the level would add little on average.** The level-known diagnostic is at most 0.004 better on any split without METR 1.1 (at most 0.012 with it). It is not an upper bound.
- **Multi-SWE-bench still fails under weak→strong** (−0.186; level known −0.205), so a wrong level estimate alone does not explain the failure there (§3's scaffold counterexample).

Mean tau minus random per benchmark (pilot, then aim / hedged / X1):

| Benchmark | Random | Date | Weak→strong |
|---|---|---|---|
| SWE-bench Verified | +0.006 / −0.017 / −0.108 | +0.035 / +0.029 / +0.025 | +0.115 / +0.083 / +0.135 |
| SWE-bench Lite | +0.040 / +0.007 / −0.141 | +0.040 / +0.021 / −0.053 | +0.086 / +0.065 / +0.094 |
| Terminal-Bench 2.0 | +0.034 / −0.003 / −0.057 | +0.045 / +0.028 / +0.007 | +0.166 / +0.109 / +0.211 |
| Terminal-Bench 4.1 (highest effort) | +0.018 / +0.010 / −0.015 | +0.012 / +0.015 / +0.017 | +0.019 / −0.081 / +0.020 |
| METR 1.0 | +0.072 / +0.069 / −0.014 | +0.139 / +0.150 / +0.137 | +0.170 / +0.069 / +0.168 |
| METR 1.1 (5 test agents) | +0.163 / +0.142 / +0.075 | +0.515 / +0.366 / +0.495 | +0.465 / +0.433 / +0.490 |
| Multi-SWE-bench | +0.220 / +0.201 / +0.109 | −0.001 / +0.019 / +0.077 | −0.186 / −0.188 / −0.172 |

- **Checks.** All 4,320 random, irt_max_information and X1 taus equal the adaptive-testing run's. In a one-off check before the review fixes (not in the repo; task choice has not changed since), scrambling every result outside the pilot left the chosen tasks unchanged in 864 of 864 cases. The estimated group mean was within two grid steps of a grid limit in 29 of 1,440 runs. On Terminal-Bench 4.1's weak→strong split it was near the top in 35 % of them, so the grid may hold the aim back there; we did not change it after seeing this.
- **Prior work: choosing one shared set for a group of new subjects is not new.** Rodriguez et al. (ACL 2021, §4.4) fit item parameters on existing annotations, with 80 % of SQuAD's subjects as the training group, and rank the other 20 % as new subjects. They seed with the 25 most discriminative items, estimate each subject's ability on the items selected so far, and choose further items by Fisher information summed over subjects. (We read §4.4 and Appendix D; neither says how the 80/20 split is made or reports a split by date or strength.) Two-stage testing is also an old idea in education. Different here: agent benchmarks, date and weak→strong splits, and a single switch within k. One possibly related paper (ACM 10.1145/3799682.3841162) could not be opened, so we make no novelty claim.
- **Limits.** The method needs all the new agents at once and two rounds of runs; we did not test agents that arrive later. The intervals vary the selection agents, and on the random split also the test agents, but not which future agents appear. The narrow pass and the sensitivity misses make this promising, not settled. It still needs new agents as a check.

### How many tasks are enough?

`experiments/run_subset_size.py` runs random, irt_max_information and X1 on a dense grid of sizes (5 to 1,500 tasks, below each benchmark's size); `experiments/summarize_subset_size.py` summarizes it. At the core loop's sizes, all 4,140 taus and noise ceilings are identical to the core loop's. A size is *enough* when the mean tau over the 20 repeats reaches the target at that size and at every larger size on the grid. The targets (0.8 = 90 of 100 pairs in the right order when there are no ties, 0.9 = 95), the grid and rules 1-3 in the script's docstring were written before any new size or rehearsal was run, but after the core loop's results at 3-4 sizes per benchmark. Two things changed after the first new results: the noise-ceiling target was dropped (see below), and the rehearsed size is now checked with the full definition of enough instead of its tau at that size alone, which flips one of 84 cells (METR 1.1, weak→strong, 0.9, X1) and its rehearsed-method copy to not enough. Curves: `report/figures/subset_size.pdf` (`experiments/plot_subset_size.py`).

Tasks needed for tau ≥ 0.8. This is hindsight: it reads the test agents.

| Benchmark | Tasks | Date: random / max-info / X1 | Weak→strong: random / max-info / X1 |
|---|---|---|---|
| SWE-bench Verified | 500 | 75 / 75 / **50** | 250 / 400 / **150** |
| SWE-bench Lite | 300 | **60** / 75 / 100 | 150 / 200 / **100** |
| Terminal-Bench 2.0 | 89 | 15 / **10** / 15 | 75 / > 75 / **40** |
| Terminal-Bench 4.1 (highest effort) | 66 | 10 / **≤ 5** / 10 | 50 / 50 / **40** |
| METR 1.0 | 157 | 40 / 50 / **10** | 100 / **75** / 100 |
| METR 1.1 | 226 | 125 / 150 / **15** | 125 / 150 / **10** |
| Multi-SWE-bench | 1,632 | 300 / **200** / 250 | 650 / **300** / **300** |
| Median share of the tasks [min, max] | | 18 % [15, 55] / 15 % [8, 66] / 15 % [6, 33] | 55 % [40, 84] / 67 % [18, 100] / 33 % [4, 64] |

- **No size fits every benchmark.** The curves mostly rise gradually, with no knee they share. X1 needs 10-250 tasks on the date split and 10-300 under weak→strong. For tau ≥ 0.9 the median shares (random / max-info / X1) are 50 / 66 / 40 % on the date split and 83 / 83 / 80 % under weak→strong.
- **0.9 under weak→strong is not a sensible target on four benchmarks.** On both SWE-benches and both Terminal-Benches it is above the high end of the noise ceiling (0.80-0.88): a resample of the full benchmark's own tasks rarely agrees that well with the full ranking. A subset gets there mostly by containing most of the benchmark (X1 67-91 % of the tasks, random more than 80 %), because tau is 1 by definition at all tasks.
- **Reaching the noise ceiling is not used as a target.** For random subsets that size mostly follows from the definition: a random subset of about half the tasks varies around the full score about as much as a bootstrap of all tasks does ((S²/k)(1 − k/N) = S²/N at k = N/2).
- **Can the old agents alone choose the size?** The rehearsal splits the selection agents once more by the same rule (on the date split, their newest 30-38 % play the new agents) and takes the smallest size that is enough there. Given the outer split it reads no test agent's outcomes: in a one-off review check that is not in the repo, scrambling them (4 repeats per benchmark and split; under weak→strong, within each agent so the outer split stays the same) left every rehearsal row unchanged. Only the date version can be run in practice. Date split, tau ≥ 0.8, checked on the real test agents with the same definition of enough:

    | How the size is chosen | X1: benchmarks where a subset is enough | X1: median share | Random: benchmarks / median share |
    |---|---|---|---|
    | Rehearsed size | 4 of 7 | 15 % | 6 of 7 / 31 % |
    | Post hoc: rehearsed size doubled, rounded up to the grid | 6 of 7, and the full benchmark on METR 1.1 | 30 % | 6 of 7, and the full benchmark on METR 1.1 / 61 % |
    | Post hoc: first grid size ≥ half of the tasks (50-64 %) | 7 of 7 | 56 % | 7 of 7 / 56 % |

  - X1's three misses (both SWE-benches and Multi-SWE-bench) fall 0.05-0.06 short (tau 0.74-0.75). With its rehearsed size, a single frozen subset (one repeat) reaches 0.8 only 53 % of the time on average; doubled, 99 % (98 % without METR 1.1, where doubling means the full benchmark). Random's rehearsed size: 74 %.
  - Letting the rehearsal also choose the method does not help: 4 of 7, worst tau 0.61 (always X1: 4 of 7, worst 0.74).
  - Doubling and the half-of-the-tasks rule were added after seeing these results, so they have no held-out check. Doubling is not a safe bound: for tau ≥ 0.9 on the date split X1 gets 2 subsets that are enough and 4 full benchmarks, and Multi-SWE-bench misses (500 tasks, tau 0.899; it needs 650). Under weak→strong, X1's rehearsed size on METR 1.0 is 5× too small for both targets (20 vs 100 for 0.8, 30 vs 150 for 0.9). The rehearsal can also pick far too many tasks (METR 1.1, date, 0.8: 125 vs 15), so treat its size as a first guess, not a bound.
  - Under weak→strong, where the outer split cannot be made in practice, X1's rehearsed size is enough for 0.8 on 6 of 7 (median share 42 %).
- **Rehearsal control: too few tasks is also common when nothing changes** (`experiments/run_rehearsal_control.py`, judged by `experiments/summarize_rehearsal_control.py`; rules pushed in advance, commit 437fb13). For each benchmark, 20 random worlds use the date split's exact group sizes, for the outer split and for the rehearsal inside it. The groups are random draws from the same agents, so nothing changes between them except chance. X1 at tau ≥ 0.8, 140 worlds:

    | | Too few tasks | Too many | Exactly the needed grid size |
    |---|---|---|---|
    | No change (20 worlds × 7 benchmarks) | 59 (42 %) | 54 (39 %) | 27 (19 %) |

    - **Count.** On the date split, X1's rehearsal picks too few on 3 of 7 benchmarks (43 %), about the control's 42 % (without METR 1.1: 3 of 6 and 42.5 %). By the rule set in advance, misses are also common without a change, so their number does not show that the change matters. That rule also said this outcome is likely even if the change does matter.
    - **Size of the drop.** At the rehearsed size, tau falls from the rehearsal to the test agents. Each benchmark's date drop was placed among its 20 control drops (0.5 = nothing unusual). The mean share is 0.557 (0.575 without METR 1.1), below the 0.7 set in advance: no clear sign that the date drop is unusually large. **This is not evidence that the change has no effect.** With 7 benchmarks the check can miss a small effect, and three date drops are at or below 0 (Terminal-Bench 2.0, METR 1.0 and METR 1.1), which makes 0.7 hard to reach.
    - The date drops could already be computed when 0.7 was set; the control drops could not. Simulated ranks without a real effect reach 0.7 in 3.4 % of cases if the benchmarks are independent, and in 9.3 % if the benchmarks of a family share one rank.
    - Reported but not part of the rules (control share with too few tasks, against the date split's count): irt_max_information 24 % against 2 of 7 and random 36 % against 1 of 7 at 0.8; at 0.9, X1 42 % against 3 of 7, irt_max_information 44 % against 3 of 7, and random 42 % against 2 of 7.
    - X1 aims above the selection agents, and on the random split it needs more tasks for 0.8 than on the date split on 5 of 7 benchmarks. A difference from the control can therefore also come from how well the method fits each split.
    - **Reading:** a rehearsal on old agents is a noisy first guess even when nothing changes, so its misses cannot be blamed on the shift.
- **About half of the tasks, aimed higher, reached 0.8 under both shifts (post hoc).** The first grid size ≥ half of the tasks (50-64 %, median 56 %) is enough with X1 on 7 of 7 benchmarks on the date split and 7 of 7 under weak→strong (lowest mean tau 0.86 and 0.81). Random: 7 and 5; irt_max_information: 6 and 2. A single frozen X1 subset of that size reaches 0.8 in 99 % of repeats on average (date) and 91 % (weak→strong; 60 % on Terminal-Bench 4.1). On the random split, X1 is enough on only 6 of 7: SWE-bench Lite gets 0.755 at 150 tasks and needs 200. Random and irt_max_information are enough on 7 of 7.
- **Multi-SWE-bench is a counterexample only for small subsets.** Under weak→strong, the interval of X1 minus random is below 0 at k = 40-150 (−0.196 to −0.270), crosses 0 at k ≤ 30, 200, 250 and 1,250, and is above 0 at k = 300-1,000 (+0.171 at 300, +0.028 at 1,000). irt_max_information is above 0 from 250 to 1,000. We did not test why.
- **How other papers choose k.** tinyBenchmarks uses 100 examples per scenario; Ndzomga lets the 30-70 % band decide; Fluid Benchmarking reports fixed sizes and demonstrates, on one model and one benchmark, a stopping rule (stop when the standard error of the ability estimate is below the average ability gap between rank-adjacent models; about 20 to over 80 items). Yauney et al. (ICLR 2026, arXiv 2510.08730) find that consistently ranking model pairs of relatively similar performance often takes as many as 250 examples, at which point random sampling is competitive with existing micro-benchmarking methods. Ndzomga's temporal split re-selects the tasks on all earlier agents before each new agent, so there the number of tasks does come from older agents and is checked on a newer one, but the fixed band sets it, not a target agreement. None of these, as far as we read them, chooses k to reach a target agreement on older agents and then checks that k on newer ones. We read parts of some of them only (of Ndzomga, Sections 1-4 and the start of 5.1), and could not read the full text of three others (arXiv 2605.25773, 2610.00651, 2606.27997), so this is not a claim that nobody has.
- **Limits.** METR 1.1 ranks 5 test agents and rehearses on 4 (one swapped pair costs 0.33), and its date and weak→strong splits have the same agents. Without it, on the date split at 0.8, X1's rehearsed size is enough on 3 of 6 benchmarks and the doubled size on 6 of 6 (median share 24 %, no full benchmark). The date and weak→strong cells share many test agents, so they are not independent. The rehearsal control above uses random worlds with the date split's group sizes; it covers the date split only, and both of its readings are hints, not proof.

## 4. C2: frozen subsets go stale slowly on SWE-bench

A subset frozen at the cutoff vs one re-selected before each later window, scored on the same window's agents (20 repeats).

- **SWE-bench Verified, cutoff 2024-12-31, 3-month windows.** The gap averaged over methods is −0.023, −0.011, −0.037 and −0.054 at 3, 6, 9 and 12 months. Its 95 % band is fully below 0 at 9 months (high −0.002) and 12 months (high −0.011).
- **Same test window, older subset** (`figures/c2/swe_bench_verified_decay_by_age.png`). The 2025-12 window falls from −0.015 (subset 2 months old) to −0.025, −0.046 and −0.054 (11 months old).
- **Almost no single (method, size) reaches a shelf life.** On SWE-bench Verified only pass_rate_band at k = 200, cutoff 2024-12-31, is behind beyond its band in two windows in a row (shelf life 3 months); every other method and size on all four cutoffs is not. On SWE-bench Lite, cutoff 2024-06-30, irt_max_information at k = 100 has a shelf life of 6 months. Both are single cells among many, with no correction for multiple comparisons.
- **The frozen X1 subset does not decay:** gap −0.007, +0.047, −0.004 and −0.005 at 3-12 months. irt_max_information's gap: −0.055, −0.012, −0.021 and −0.056.
- One-per-model SWE-bench: −0.079 at 12 months.
- Lite (6-month windows) and METR 1.0 have too few agents per window for a clear result (bands cross 0).
- **Terminal-Bench 4.1 (highest effort), cutoff 2026-09-01, 1-month windows** (20 selection agents; 15 / 9 / 10 in Sep / Oct / Nov): the method-averaged gap is −0.029 at 1 month and −0.047 at 2 months. That is the same direction as SWE-bench, but the band crosses 0 (high +0.009 at 2 months), and there are only 2 months of follow-up.
- **How long until a frozen subset is 0.05 behind, as a trend** (`experiments/summarize_shelf_life.py`, all 9 decay runs, 20 later windows). Each window's gap (frozen − refreshed, averaged over repeats and k) is set against the subset's age in days (a 12-31 cutoff makes "window 3" 2 months old), with one slope through 0 and windows weighted by their test agents. On SWE-bench Verified (4 cutoffs plus the one-per-model run, 14 windows), at the fitted mean rate:

    | Method | Months until 0.05 behind | Range (runs resampled; too narrow, runs share agents) |
    |---|---|---|
    | irt_max_information | 8.1 | 5.4-11.4 (10.2 without the one-per-model run, 5.3 with it alone) |
    | pass_rate_band | 5.0 | 4.7-5.8 |
    | anchor_irt | 7.1 | 6.4-8.2 |
    | X1 irt_frontier | never (+0.0013 per month) | |
    | stratified | never (0.0000 per month) | |

    Pooled over all 9 runs: 6.8, 4.8 and 6.9 months for the first three. This is a mean trend over k = 25-200, so it does not contradict the bullet above, where almost no single (method, k) is clearly behind in two windows in a row. irt_max_information's gaps do not grow steadily (cutoff 2024-12-31: −0.055, −0.012, −0.021, −0.056 at 2, 5, 8 and 11 months), so its 8 months is the least certain.
- **Months, or how far the best agent has moved?** The same fit against frontier progress (log of the best selection agent's solve rate, refreshed over frozen) instead of age: holding out one benchmark family at a time, progress has the lower error for 8 of 9 methods, but that rests on the 14 SWE-bench Verified windows; without them age wins for 6 of 9. Neither clock reliably beats the other, or a clock-free baseline (a gap of 0 is best for X1 and stratified; the other families' mean gap is best for anchor_correctness). Progress is also coarse: it stays 0 until a new agent beats the old best, while the gap already grows (SWE-bench Verified 2025-09-30, month 3: progress 0, gaps −0.005 to −0.025), and on Terminal-Bench 4.1 all of it is one model release. With 4 independent benchmark families the data cannot choose; months it is, re-measured per benchmark.

## 5. Why subsets go stale: tasks get used up

The share of a frozen subset's tasks that a later window's agents solve at least 90 % of the time (`figures/lifecycle/used_up_share.png`):

| Benchmark | Subset (k) | At the cutoff | Last window |
|---|---|---|---|
| SWE-bench Verified (cutoff 2024-12) | every task | 0.28 | 0.49 (12 months) |
| | irt_max_information (25) | 0.33 | 0.74 |
| | X1 irt_frontier (25) | 0.00 | 0.24 |
| METR 1.0 (cutoff 2024-12) | every task | 0.66 | 0.72 (6 months) |
| | irt_max_information (10) | 0.74 | 0.94 |
| | X1 irt_frontier (10) | 0.08 | 0.30 |

The subset that is most informative at the cutoff is the one that the next models solve first.

**An expiry alarm per task** (`subset_eval/alarm.py`; backtest `experiments/run_alarm_backtest.py` on all 9 decay runs of §4, 20 repeats, the frozen subsets rebuilt exactly). The alarm reads only the new agents' results on the subset itself (every agent from the cutoff up to the day the window's subset would be refreshed) and flags a task as dead when they solve it at least 90 % of the time (used up) or never (out of reach). The repair swaps each dead task for a random task outside the subset. Scored on the window's agents; gain = tau minus the frozen subset's tau, mean over windows, repeats and k:

| Method | Dead share | Repaired | Sham: as many random subset tasks swapped for the same replacements | Repaired − sham (runs above 0) | Dead tasks dropped, not replaced | Full refresh |
|---|---|---|---|---|---|---|
| irt_max_information | 24 % | +0.034 | +0.024 | +0.011 (8 of 9) | −0.005 | +0.045 |
| pass_rate_band | 25 % | +0.040 | +0.033 | +0.008 (9 of 9) | −0.012 | +0.062 |
| plain random | 35 % | +0.022 | 0.000 | +0.022 (9 of 9) | −0.015 | 0 (same subset) |
| stratified | 37 % | +0.022 | +0.002 | +0.020 (9 of 9) | −0.015 | +0.004 |
| X1 irt_frontier | 9 % | +0.003 | −0.002 | +0.005 (9 of 9) | −0.003 | −0.018 |

- **The alarm picks the right tasks.** Swapping the flagged tasks beats swapping as many randomly chosen ones (for the same replacement tasks) for every method, in 8-9 of the 9 runs. Any swap makes a chosen subset more like a random one, which by itself does most of the good for the two methods that go stale (sham +0.024 / +0.033); the alarm's choice adds +0.008 to +0.011 on top. On plain random and stratified subsets, where a blind swap does nothing, all of the +0.02 is the alarm's choice.
- **Most of a refresh, without the full results.** The repair gets three quarters of a full refresh's gain for irt_max_information (0.034 of 0.045) and two thirds for pass_rate_band (0.040 of 0.062). A refresh needs the new agents' results on every task; the repair needs them only on the subset, and from then on on the swapped-in tasks.
- **It needs new tasks.** Dropping the dead tasks without a replacement always hurts a little (fewer tasks, more noise).
- It also lifts a plain random subset by +0.022, which a refresh cannot (a random refresh is the same subset). X1 has few dead tasks and gains almost nothing; frozen, it is still the best of all (mean tau 0.852, against 0.823 for a repaired random subset and 0.804 for a refreshed irt_max_information subset).
- **When to refresh: the dead share adds no detectable signal beyond the calendar** (`run_alarm_backtest.py --new-agent-pool-size 10`, `experiments/summarize_refresh_trigger.py`). By default the alarm reads every agent since the cutoff, a growing pool that takes in older, weaker agents and so dilutes the dead share as the subset ages. Reading only the 10 most recent new agents in every window (18 windows of 8 runs; METR 1.0 and one window of SWE-bench Verified one-per-model have fewer) fixes the pool's size. Spearman over the (run, window) points of the 6 runs with at least 2 windows, each centred on its run's mean:

    | Method | Dead share vs refresh gain | Months since the cutoff vs refresh gain | Dead share vs months | Dead share vs refresh gain, months taken out |
    |---|---|---|---|---|
    | irt_max_information | 0.20 | **0.65** | 0.39 | 0.17 |
    | pass_rate_band | 0.32 | **0.70** | 0.36 | 0.07 |
    | X1 irt_frontier | 0.39 | 0.15 | 0.31 | 0.36 |
    | stratified | −0.24 | 0.15 | 0.22 | −0.36 |

    - For the two methods that go stale, the dead share tracks the refresh gain less well than the months do (0.20 / 0.32 against 0.65 / 0.70) and shows no detectable added signal once the months are taken out (0.17 / 0.07). This is a lack of evidence, not proof: with 16 points from 6 runs, a moderate added effect cannot be ruled out, and the months-out number moves with the analysis choice (ranks instead of straight-line residuals, standardising per run), so it is not to be read to the second decimal. With 10 agents the dead share jumps with who the latest 10 are (irt_max_information on SWE-bench Verified, cutoff 2024-12-31: 0.42 / 0.54 / 0.24 / 0.65 in four windows, the low one an August 2025 burst of one family's submissions) while the refresh gain grows more steadily. X1 and stratified barely gain from a refresh (±0.05), so their correlations read noise.
    - Reading: the alarm says which tasks to swap; for when to re-select the whole subset, the calendar is the simpler guide and the dead share has not shown it adds to it (§4: about 5-8 months for irt_max_information and pass_rate_band). A coarse read, not a test: 16 points, mostly SWE-bench Verified, and runs with the same refresh day share the pool, the test agents and the refreshed tau.
    - With the fixed pool the repair still beats the sham for every method (repaired − sham +0.003 to +0.025; above 0 in 6-8 of 8 runs).
- Every row weighs the same, so SWE-bench Verified (14 of 20 windows) dominates. Repeats vary only the selection bootstrap, so the run counts, not an interval, are the check.
- **As a tool** (`experiments/expiry_alarm.py`): the irt_max_information subset of 50 frozen at 2024-12-31 has 13 used-up tasks by 2025-07-01 (45 new agents). The selection agents solved them 47-73 % of the time; the new agents solve them 91-96 %.

### How long does one task stay useful?

`experiments/run_task_lifetime.py` follows every SWE-bench Verified task for 12 monthly checks after a cutoff; check m uses the agents submitted in the 3 months from month m on. `experiments/summarize_task_lifetime.py` holds the reading rules, and both were pushed (commit 5aa57d3) before any lifetime was computed on real data. Its docstring lists what had been seen by then: four of the 12 main checks were known for every task and the subsets. A task is *useful today* when the agents of the 3 months before the cutoff solve it more than never and less than 90 % of the time. This is the remaining life after the cutoff, not the life since the task was made. The 804 rows shared with the lifecycle run are identical, and in a one-off check (not in the repo) a second implementation gave the same numbers for useful_today and the solve-rate groups in variant main at both cutoffs.

**There is no single average lifetime (rule 1).** In the main case (cutoff 2024-12) 39 % of the 334 useful tasks are never used up within the 12 checks, and the answer moves with who is tested and what counts as used up:

| Case (useful today) | Useful checks of 12 | Median months until first used up | Median months until used up for good | Never used up in the 12 checks |
|---|---|---|---|---|
| **Main: all new agents, used up at 90 %** | **8.7** | **9** | 11 | 39 % |
| Stronger half of each window's agents | 4.4 | 2 | 6 | 17 % |
| Used up at 80 % | 6.2 | 2 | 8 | 25 % |
| Used up at 95 % | 9.9 | more than 12 | more than 12 | 51 % |
| Cutoff 2024-09 (305 tasks) | 8.1 | 5 | 11 | 34 % |
| Reference: submit months shuffled (2024-12) | 10.5 | more than 12 | more than 12 | 73 % |

- The rule needs, in every case, at most 10 % of the tasks not used up for good, the two means at most 3 months apart, and means at most 3 months from the main case's. The worst values are 60.5 %, 3.70 and 4.33. None of the solve-rate groups below passes either.
- "For good" at month 11 is the last check, with no later one to confirm it.
- **It is not only chance.** 61 % of the useful tasks are used up at least once, against 27 % when the submit months are shuffled (66 % against 31 % at 2024-09). The reference follows other tasks and may understate chance when agents come in batches, so it is not a correction.
- Over the first 6 checks, 53 / 33 / 39 / 46 % of the useful tasks are used up at least once at the cutoffs 2024-09 / 2024-12 / 2025-03 / 2025-06 (shuffled: 22 / 19 / 20 / 30 %).

**Easier tasks go first.** By the solve rate of today's agents (main case; the range covers the main case and its four variant cases):

| Solved today by | Tasks | Never used up in the 12 checks | Median months until first used up (range) | Median months until used up for good (range) |
|---|---|---|---|---|
| above 0, below 20 % | 86 | 78 % | more than 12 (9 to more than 12) | more than 12 (more than 12) |
| 20-40 % | 66 | 64 % | more than 12 (2 to more than 12) | more than 12 (8 to more than 12) |
| 40-60 % | 52 | 25 % | 8 (1 to 11) | 11 (2 to more than 12) |
| 60-80 % | 83 | 11 % | 2 (0 to 8) | 8 (1 to 11) |
| 80-90 % | 47 | 0 % | 0 (0 to 2) | 8 (0 to 8) |

- The months move a lot between the cases, but the order does not: in all five, neither median rises from a harder group to an easier one (seen after the results, no rule). Part of this is the definition, because an easier task starts closer to 90 %.

**Aim-Higher's tasks stay useful longer (rule 2).** Useful checks of 12, main case, k = 25: X1 irt_frontier 11.1, irt_max_information 7.8, random 7.3.

| Difference in useful checks | Main case (95 % interval) | In the five other listed cases | Outcome |
|---|---|---|---|
| X1 − irt_max_information | **+3.3** [3.0, 3.7] | +1.7 to +5.6, all clear | holds in every listed case |
| X1 − random | **+3.8** [3.4, 4.1] | +2.9 to +4.7, all clear | holds in every listed case |
| irt_max_information − random | +0.5 [0.1, 0.9] | −1.9 to +1.3 | depends on the setting |

- X1's direction in the main case was expected from the four checks already seen, so the test is whether it also holds in the other cases. They are k = 100 and the four variant cases. The intervals cover the mean over 20 repeats, not which agents come later.
- A quarter of X1's tasks (k = 25) are used up at least once within the 12 checks, against 83 % of irt_max_information's, so X1's median is past the follow-up (irt_max_information: 8 months until first used up, 9 for good).
- **The June-August 2025 dip mostly goes away with the stronger half of the agents** (seen after the results). This points to weaker agents as the main reason but does not prove it is the only one. From the window of March-May 2025 to June-August 2025, the share of useful tasks that are used up falls from 27 % to 6 % with every agent, but only from 61 % to 53 % with the stronger half. A used-up task can be useful again for a weaker batch.
- **Limits.** One benchmark. The cases share agents, and there is no correction for multiple comparisons. The last window decides "for good" in the main case: 11 of its 20 agents came on one day and 18 use mini-SWE-agent. Small windows make the real bar for used up vary between windows.

## 6. C3: the full benchmark stops telling the top 10 apart

The number of top-10 pairs (of 45) whose score gap is beyond task-resampling noise, on the leaderboard so far:

| Benchmark | First month | Last month |
|---|---|---|
| SWE-bench Verified | 39 (2024-06) | 2 (2026-09) |
| SWE-bench Verified, one per model | 40 (2024-07) | 5 (2026-09) |
| SWE-bench Lite | 35 (2024-05) | 25 (2025-09) |
| Terminal-Bench 2.0 | 20 (2026-01) | 7 (2026-05) |
| Terminal-Bench 4.1, highest effort | 32 (2026-07) | 6 (2026-11) |
| METR 1.0 | 32 (2024-09) | 19 (2025-11) |

- A pool of only recent agents separates more pairs (SWE-bench Verified, last 6 months: 24 in 2026-05; Terminal-Bench 4.1, last 2 months: 18 in 2026-11).
- So part of the drop comes from a growing pool packing its top 10 tighter. The rest is saturation: SWE-bench Verified still ends far lower than its 2024 level.
- **Run-to-run luck is a large part of it** (`experiments/run_noise_split.py`, the four benchmarks with several runs per task). Per pair of agents, the variance of their score gap splits without bias into task sampling and run luck (each cell's variance over its runs). Run luck's share, median over the top-10 pairs: 22-28 % at the runs these leaderboards use (4-8 per task), and 58-67 % with one run per task, the setting of SWE-bench. Keeping only r runs per task (20 draws, nested across r; the last row keeps every run and matches the saturation count):

    | Benchmark | 1 run | 2 runs | 3 runs | 5 runs | every run |
    |---|---|---|---|---|---|
    | METR 1.0 | 6.8 | 10.8 | 14.3 | 17.9 | 19.4 |
    | METR 1.1 | 24.6 | 28.4 | 29.7 | 30.4 | 30.8 |
    | Terminal-Bench 2.0 | 3.4 | 4.2 | 4.2 | 6.0 | 6.3 |
    | Terminal-Bench 4.1 (highest effort) | 3.0 | 3.8 | 4.8 | 5.7 | 5.7 |

    Separable top-10 pairs of 45 (pairs of the full data's top 10 that r runs confirm). One run per task confirms about half as many pairs as five; the gain flattens after about 5 runs. With the task set fixed, more runs is the remaining way to separate the top agents; under a fixed budget, start by covering every task (§7: one run of each beat or tied with subsets at the same or lower cost). Three Terminal-Bench 2.0 agents with one run on every task are left out of the variance split.

## 7. Cost: cut trials before tasks

Share of a full evaluation's dollars vs Kendall tau, date split (`figures/cost/cost_vs_tau_date.png`). A task's cost is the median share of a costed agent's spend.

| Benchmark | Every task, 1 trial: cost / tau | Best subset, all trials, same or lower cost | Best subset at any cost |
|---|---|---|---|
| Terminal-Bench 2.0 | 0.19 / **0.914** | irt_max_information k=10: 0.13 / 0.865 | irt_max_information k=40: 0.57 / 0.932 |
| Terminal-Bench 4.1 (highest effort) | 0.20 / **0.898** | irt_max_information k=10: 0.19 / 0.835 | X1 k=40: 0.61 / 0.936 |
| METR 1.0 | 0.15 / **0.880** | anchor_irt k=20: 0.15 / 0.781 (0.0003 above; strictly cheaper: stratified k=20, 0.12 / 0.755) | X1 k=20: 0.43 / 0.893 |

- When a benchmark runs several trials per task, one trial of every task beats every subset we ran at the same or lower cost on the date split: by 0.05-0.12 tau if the subset keeps all its trials (the table), by 0.025-0.05 if its trials may be cut too (Terminal-Bench 2.0: stratified k = 40 with 2 trials, 0.885 at cost 0.16; Terminal-Bench 4.1: stratified k = 40 with 1 trial, 0.873 at 0.12; METR 1.0: X1 k = 20 with 2 trials, 0.829 at 0.13). To catch up, a subset with all its trials needs about 3× the money or, if trials may be cut too, 1.2-3×. On METR 1.0's random split a subset ties it at lower cost (irt_max_information k = 40 with 2 trials, 0.937 at 0.10 against 0.936 at 0.14).
- **Answer-key check: the 0.025-0.05 lead does not hold everywhere** (`run_answer_key_check.py`, `summarize_answer_key_check.py`). The taus above score against every trial, including the ones a plan used. The check compares two keys of equal size, one of trials no tested plan uses (separate) and one that includes them (shared). Gap = one trial of every task minus the best subset at the same or lower cost (date split; random, irt_max_information and X1; k = 10 / 20 / 40; 1 or 2 trials), chosen in hindsight for each key, which favours the subset. 95 % intervals over 20 repeats:

    | Benchmark | Cost in | Costed agents | Separate key | Shared key |
    |---|---|---|---|---|
    | Terminal-Bench 2.0 | runs | 4 | **tie** +0.003 [-0.020, +0.026] | tie +0.006 |
    | Terminal-Bench 2.0 | dollars | 4 | win +0.022 [+0.008, +0.035] | win +0.043 |
    | Terminal-Bench 4.1 | runs | 20 | win +0.039 [+0.021, +0.057] | win +0.050 |
    | Terminal-Bench 4.1 | dollars | 20 | win +0.039 [+0.021, +0.057] | win +0.050 |
    | METR 1.0 | runs | 17 | **tie** -0.006 [-0.032, +0.019] | loss -0.037 [-0.069, -0.009] |
    | METR 1.0 | dollars | 17 | **tie** +0.007 [-0.020, +0.033] | tie +0.002 |

    - 3 wins, 3 ties and no loss with the separate key. By the rule set before the run, only METR 1.0 in runs counts as changed (paired shared - separate -0.030 [-0.056, -0.006]). Its dollar row is a tie with either key, so the key does not explain that tie.
    - The check keeps only agents and tasks with at least 3 trials in every cell: 70 of 74 Terminal-Bench 2.0 agents, and 30 of 31 METR 1.0 agents with 140 of 157 tasks. With fewer methods and trial counts too, its taus are not directly comparable with the table above, and it does not measure how far those taus are off. The costed-agent count matters only for the dollar rows.
    - The 0.05-0.12 lead over subsets that keep all their trials cannot be checked this way: no trials would be left for a separate key.
    - The catch-up costs above (about 3× and 1.2-3×) also use every trial as the key, and the check did not redo them.
    - For the methods against random, the same check changed none of 48 conclusions (2 labels differ, neither counts as changed).
- The frontier tasks X1 picks are long: an X1 subset costs 1.4-1.8× a random subset of the same size on SWE-bench, 1.0-1.5× on Terminal-Bench 2.0 and 4.1, and 3.6-4.2× on METR.
- On one-trial benchmarks (SWE-bench), a subset is the only way to save.
- **Example, one GPT-5 run on SWE-bench Verified** (`run_gpt5_subset_cost.py`; medium effort, mini-SWE-agent, one trial per task, GPT-5's recorded cost per task, 20 repeats). All 500 tasks cost $140.19. On the date split, where GPT-5 is a new agent (its date is the cutoff date), 25 X1 tasks cost $12.52 on average ($9.57-14.18), 9 % of that, with tau 0.751 over the 53 test agents. Fewer tasks explain most of the saving: an average X1 task costs 1.79× GPT-5's average task, and 25 random tasks cost about half as much ($6.61, tau 0.697).
    - **Date split, similar cost: no clear difference from random at 25 and 50 tasks.** The table compares X1 with the largest random size whose mean cost is not higher. It always costs less, which favours X1. The next larger random size at 25 tasks is 50 random tasks: 10 % more than X1's cost, tau 0.769.

        | Date split | X1: cost / tau | Random: cost / tau | Gap [95 % interval] |
        |---|---|---|---|
        | 25 X1, 40 random tasks | $12.52 / 0.751 | $11.55 / 0.740 | +0.011 [-0.011, +0.030] |
        | 50 X1, 75 random tasks | $21.54 / 0.814 | $20.35 / 0.801 | +0.013 [-0.002, +0.029] |

    - **Date split, 100-200 X1 tasks: random ranks better for less money.** The matched random subsets cost 7-18 % less and lead by 0.015-0.031 (every interval excludes 0). X1's wins at 20, 60 and 300 tasks are against random subsets that cost 20-23 % less, so they are not evidence of a better ranking at the same cost.
    - **Weak to strong (stress test): 25 X1 tasks rank better than 30 or 40 random tasks** (tau 0.549 against 0.420 and 0.457). X1 stays ahead of the matched random size at all 17 sizes, but falls behind the next larger one at 250 and 300 tasks. GPT-5 is an old agent here, so its costs ($8.84, $8.31 and $11.55) only price the tasks; they are not a new agent's cost.
    - One agent and one scaffold. The match uses GPT-5's own costs, so it is made in hindsight. The intervals cover the 20 repeats only, with no correction for multiple comparisons. X1 needs the old agents' results on every task; they are public, so their cost is not counted.

## 8. X3: model vs scaffold (Multi-SWE-bench grid)

Multi-SWE-bench runs every one of 12 models under each of 3 scaffolds (MagentLess, MopenHands, MSWE-agent), so the two can be separated. `experiments/run_model_vs_scaffold.py`, 20 repeats.

- **The model sets most of the score, but the scaffold reorders models.** Of the variance in solve rate across the 36 agents, 79 % is the model, 0.1 % the scaffold on average, and 21 % their interaction. These are plain sums of squares, not adjusted for degrees of freedom; on the logit scale they are 78 / 1.5 / 21 %. A scaffold effect near 0 means a scaffold helps some models and hurts others, not that scaffolds do not matter: the 12 models' ranking agrees across scaffold pairs only at Kendall tau 0.43, 0.49 and 0.68.
- **Transfer:** select k tasks with one scaffold's 12 agents, then rank the 12 models run under another scaffold. Mean tau over the 6 (source, target) pairs; brackets are 95 % bootstrap intervals over repeats:

| k | random | random among tasks a source agent solved | stratified | irt_max_information | X1 irt_frontier | IRT − random-among-solved (max-info / X1) |
|---|---|---|---|---|---|---|
| 25 | 0.477 | 0.663 | 0.479 | 0.675 | 0.672 | +0.012 [−0.021, +0.046] / +0.009 [−0.022, +0.040] |
| 50 | 0.589 | 0.761 | 0.595 | 0.751 | 0.751 | −0.010 [−0.039, +0.019] / −0.010 [−0.031, +0.008] |
| 100 | 0.655 | 0.841 | 0.704 | 0.853 | 0.828 | +0.012 [−0.004, +0.028] / −0.013 [−0.032, +0.005] |

- Both IRT methods beat plain random by +0.16 to +0.20 here, but **all of that comes from leaving out the 68 % of tasks no agent solves**: random sampling among the tasks some source agent solved does as well. At k = 100 these three reach the target's noise ceiling (2.5 %) for MSWE-agent (0.87) and MopenHands (0.84) targets, but not for MagentLess (0.73-0.77 vs 0.80).
- The same step that helps here (keep only tasks the selection agents solved) is what hurts on the weak→strong split (§3): it works when the test agents are like the selection agents (the same models under another scaffold) and fails when they are stronger. The targets are not stronger here, so this is not a test of X1's aim.

## 9. Caveats

- **Few test agents.** METR 1.1 has 5 test agents and METR 1.0 about 10. On METR 1.1 the date and weak→strong test groups are the same 5 agents.
- **Dates.** Terminal-Bench 4.1, METR and Multi-SWE-bench are dated by model release, not by submission. Multi-SWE-bench dates are hand-entered from the labs' announcements.
- **Weak→strong** splits by the very score being ranked, so it cannot be done in practice. Read it only relative to random.
- **Costs** come from few agents: mini-SWE-agent only on SWE-bench, and 23 of 31 models on METR 1.0. METR 1.1 and Multi-SWE-bench have no costs.

## 10. Reproduce

```bash
export UV_PROJECT_ENVIRONMENT=~/.venvs/ai_agent_final
uv run python experiments/run_core_loop.py --benchmark <name> --subset-sizes 10 20 40      # SWE-bench and Multi-SWE-bench: 25 50 100 200
uv run python experiments/plot_core_loop.py --benchmarks <names> --labels <titles> --figure c1 --output figures/c1/c1_random_vs_date.png   # --figure methods --split weak_to_strong / date
uv run python experiments/summarize_core_loop.py --benchmarks swe_bench_verified swe_bench_lite terminal_bench terminal_bench_4_1_highest_effort metr_1_0 metr_1_1 multi_swe_bench
uv run python experiments/summarize_test_solve_rate.py      # METR 1.0: --benchmark metr_1_0 --subset-size 20
uv run python experiments/run_decay.py --benchmark swe_bench_verified --cutoff-date 2024-12-31 --window-months 3 --subset-sizes 25 50 100 200 --output-dir results/c2/2024-12-31
uv run python experiments/run_decay.py --benchmark swe_bench_verified --cutoff-date 2025-03-31 --window-months 3 --subset-sizes 25 50 100 200 --output-dir results/c2/2025-03-31   # also 2025-06-30, 2025-09-30
uv run python experiments/run_decay.py --benchmark swe_bench_verified_one_per_model --cutoff-date 2024-12-31 --window-months 3 --subset-sizes 25 50 100 200 --output-dir results/c2_one_per_model/2024-12-31
uv run python experiments/run_decay.py --benchmark swe_bench_lite --cutoff-date 2024-06-30 --window-months 6 --subset-sizes 25 50 100 --output-dir results/c2_lite/2024-06-30
uv run python experiments/run_decay.py --benchmark swe_bench_lite --cutoff-date 2024-09-30 --window-months 3 --subset-sizes 25 50 100 --output-dir results/c2_lite/2024-09-30
uv run python experiments/run_decay.py --benchmark metr_1_0 --cutoff-date 2024-12-31 --window-months 6 --subset-sizes 10 20 40 --output-dir results/c2_metr_1_0/2024-12-31
uv run python experiments/run_decay.py --benchmark terminal_bench_4_1_highest_effort --cutoff-date 2026-09-01 --window-months 1 --subset-sizes 10 20 40 --output-dir results/c2_tb41/2026-09-01
uv run python experiments/summarize_shelf_life.py      # reads the 9 decay runs above; writes results/shelf_life/
uv run python experiments/run_saturation.py --benchmark <name>      # Terminal-Bench (2.0 and 4.1): --pool-months 2
uv run python experiments/run_model_vs_scaffold.py
uv run python experiments/run_cost.py --benchmark terminal_bench_4_1_highest_effort --trial-counts 1 2 3
uv run python experiments/run_gpt5_subset_cost.py      # needs run_subset_size.py's SWE-bench Verified file; writes results/gpt5_subset_cost/
uv run python experiments/run_pair_agreement.py      # also --subset-size 40; needs run_subset_size.py's SWE-bench Verified file; writes results/pair_agreement/
uv run python experiments/run_task_lifecycle.py --benchmark swe_bench_verified --cutoff-date 2024-12-31 --subset-sizes 25 100   # METR 1.0: --window-months 6 --subset-sizes 10 20 40
uv run python experiments/run_task_lifetime.py --benchmark swe_bench_verified      # writes results/task_lifetime/
uv run python experiments/summarize_task_lifetime.py      # also reads run_task_lifecycle.py's SWE-bench Verified file
uv run python experiments/run_alarm_backtest.py      # reads the 9 decay runs above; writes results/alarm_backtest/
uv run python experiments/run_alarm_backtest.py --new-agent-pool-size 10 --output-dir results/alarm_backtest_pool10
uv run python experiments/summarize_refresh_trigger.py      # reads results/alarm_backtest_pool10/
uv run python experiments/expiry_alarm.py --benchmark swe_bench_verified --method irt_max_information --subset-size 50 --cutoff-date 2024-12-31 --as-of-date 2025-07-01 --output-path results/alarm/repaired_subset.txt
uv run python experiments/run_core_loop.py --benchmark multi_swe_bench --subset-sizes 25 50 100 --selection-fraction 0.5 --output-dir results/mswe_selection_fraction_0.5   # also 0.6 0.8 0.85
uv run python experiments/run_selection_strength.py --benchmark <name> --output-dir results/selection_strength/band_0.1   # Terminal-Bench / METR: --subset-sizes 10 20 40; SWE-bench Verified also --band-fraction 0.05
uv run python experiments/plot_selection_strength.py --benchmarks <names> --labels <titles> --output figures/x1/selection_strength.png
uv run python experiments/run_frontier_headroom.py --benchmark <name> --subset-sizes 10 20 40 --output-dir results/frontier_headroom   # SWE-bench and Multi-SWE-bench: 25 50 100
uv run python experiments/run_subset_size.py --benchmark <name>      # all 7 benchmarks, about 2 min in all; writes results/subset_size/
uv run python experiments/summarize_subset_size.py      # the §3 "How many tasks are enough?" numbers; also reads the core-loop CSVs
uv run python experiments/plot_subset_size.py      # writes report/figures/subset_size.pdf
uv run python experiments/run_adaptive_testing.py --benchmark <name> --subset-sizes 10 20 40 --output-dir results/adaptive_testing   # SWE-bench and Multi-SWE-bench: 25 50 100 200
uv run python experiments/summarize_adaptive_testing.py      # the §3 adaptive-testing table from the 7 runs above
uv run python experiments/summarize_method_ranking.py      # the §3 mean tau of seven methods; reads the core-loop and adaptive-testing CSVs
uv run python experiments/run_pilot_then_aim.py --benchmark <name> --subset-sizes 10 20 40   # SWE-bench and Multi-SWE-bench: 25 50 100 200; a few minutes in all; writes results/pilot_then_aim/
uv run python experiments/summarize_pilot_then_aim.py      # the rules' verdicts; needs the 7 adaptive-testing runs above
uv run python experiments/run_rehearsal_control.py --benchmark <name>      # all 7 benchmarks, a few minutes in all; writes results/rehearsal_control/
uv run python experiments/summarize_rehearsal_control.py      # both readings; needs summarize_subset_size.py's chosen_size.csv
uv run python experiments/run_adaptive_testing.py --benchmark open_llm_leaderboard_mmlu --subset-sizes 25 50 100 200 --output-dir results/adaptive_testing   # ~2 h; needs data/raw/efficbench/lb.pickle (see the loader)
uv run python experiments/summarize_adaptive_testing.py --benchmarks open_llm_leaderboard_mmlu
uv run python experiments/run_guess_filter.py --benchmark open_llm_leaderboard_mmlu --guess-rate 0.25 --subset-sizes 25 50 100 200   # ~1 h; writes results/guess_filter/
uv run python experiments/run_noise_split.py --benchmark <name> --run-counts 1 2 3 4 5 --output-dir results/noise_split   # Terminal-Bench and METR only; METR 1.0: 1-8
uv run python experiments/run_scaffold_skew.py --output-dir results/scaffold_skew
```
