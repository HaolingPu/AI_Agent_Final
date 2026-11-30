# Report skeleton

One line per paragraph: the point that paragraph makes. Numbers come from [FINDINGS.md](../FINDINGS.md); figures from `figures/`.
Page budget assumes about 8 pages of main text (format and limit still to confirm).

**Title (working):** Do Benchmark Subsets Survive Agent Progress? Task Selection under Temporal and Weak-to-Strong Shift

## Abstract

- Running a full agent benchmark is expensive, so subset methods pick a few informative tasks; they are validated on random agent splits.
- In practice a subset is chosen with today's agents and used on tomorrow's stronger ones; we test that setting on 7 agent benchmarks with date and weak→strong splits against a noise ceiling.
- Random splits overstate how well subsets rank new agents (5 of 7 benchmarks); the usual IRT selection falls below random under shift.
- Aiming above the strongest selection agent (X1) beats random on most benchmarks, when the selection agents reach about 70-80 % of the new agents' level; Multi-SWE-bench is a counterexample, largely because its scaffolds move groups of agents together, and so is multiple-choice MMLU, whose hardest questions draw models to a wrong option rather than reward ability.
- Adaptive testing is best when new agents look like the old ones, but under weak→strong shift a fixed subset aimed above the selection agents wins.
- Subsets go stale slowly (about 5-8 months to fall 0.05 tau behind for the methods that do) because their most informative tasks are solved first; a per-task expiry alarm that swaps dead tasks recovers two thirds to three quarters of a full refresh without rerunning the full benchmark.
- On multi-trial benchmarks, cutting trials beats cutting tasks.

## 1. Introduction (~0.75 page)

- Agent benchmarks cost a lot per evaluation (long trajectories, several trials); subsets of ~25-100 tasks promise most of the ranking at a fraction of the cost.
- Prior subset methods (tinyBenchmarks, Agent Psychometrics, PTA-IRT) report agreement on random splits, where the evaluated agents look like the ones used to select.
- The real use is shifted: the subset is frozen, and the agents it later ranks are newer and stronger; we ask whether it still ranks them correctly.
- Contributions:
  1. An evaluation protocol: date and weak→strong splits, paired comparison with random subsets, and a bootstrap noise ceiling, on 7 public benchmarks.
  2. Random splits overstate subset agreement for new agents (C1).
  3. X1, a selection rule that aims above the selection agents, beats random under shift where IRT max-information fails; it needs selection agents near the new agents' level, and we report where it fails (Multi-SWE-bench; MMLU, outside agents).
  4. Against adaptive testing: it wins when new agents look like the old ones and loses under weak→strong shift, even with the scoring held equal.
  5. Over time: subsets go stale slowly because their informative tasks get used up; a per-task expiry alarm repairs most of the damage; the full benchmark itself stops separating the top 10, partly from run-to-run luck; and on multi-trial benchmarks, fewer trials beat fewer tasks.

## 2. Related work (~0.5 page)

- Efficient evaluation with IRT: tinyBenchmarks (anchor points, gp-IRT), Fluid Benchmarking and Agent Psychometrics (adaptive testing), PTA-IRT; all validated on random or leave-one-out splits. We reimplement adaptive testing as a baseline (§4.3).
- Pass-rate filtering on agent benchmarks (Ndzomga, by date on Terminal-Bench only) and prediction from cheap items (PACE).
- Benchmark saturation and dated leaderboards (SWE-bench, METR time horizon); observational scaling laws as prediction from weaker models.
- Gap we fill: shifted splits across several agent benchmarks, with a noise ceiling to say what "good enough" means.

## 3. Setup (~1.25 pages)

### 3.1 Benchmarks

- **Table 1** (from FINDINGS §1, 7 rows, plus MMLU as a non-agent check): agents, tasks, trials per task, dating source, span, top / median solve rate.
- Data cleaning in one sentence each (dropped SWE-bench submissions without per-task results; METR kept-model rule; TB4.1 highest-effort view); tau2-bench and HAL not used, one line why.

### 3.2 Splits and metric

- Selection agents fit the selection method; test agents are ranked on the subset and on the full benchmark; agreement = Kendall tau-b.
- Three splits at selection fraction 0.7: random (each repeat draws new test agents), date (cutoff at the 70 % quantile of submit dates), weak→strong (weakest 70 % select, strongest 30 % are tested; not doable in practice, read only relative to random).
- Paired design: every method is compared with plain random on the same split and repeat; 20 repeats, 95 % bootstrap interval of the mean difference; fixed test groups mean repeats vary only the selection-agent bootstrap.
- Noise ceiling: resample the full benchmark's tasks with replacement; its 2.5th percentile of tau says how much the full benchmark wobbles on its own.

### 3.3 Selection methods

- Baselines: random; stratified (one task per pass-rate stratum); pass_rate_band (tasks 30-70 % of selection agents solve); tinyBenchmarks anchor points and gp-IRT (reproduced; matches the paper on MMLU).
- IRT max-information: 2PL IRT fit on the selection agents; keep the tasks with the most Fisher information over their abilities.
- **X1 irt_frontier**: same IRT fit; keep the tasks with the most Fisher information over abilities from the strongest selection agent up to one prior SD above it (fixed a priori). Equation here.

## 4. Results

### 4.1 C1: random splits overstate agreement for new agents (~0.6 page)

- **Fig 1** `figures/c1/c1_random_vs_date.png`: tau of the same random subsets on the random and date split, with each split's noise ceiling.
- The date split is lower on 5 of 7 benchmarks (SWE-bench Verified k=25: −0.107; METR 1.1: −0.515); the two exceptions span only 6-7 months.
- Random subsets never read the selection agents, so this is not staleness: the newest agents are harder to rank (on four of the five they also sit closer together); the noise ceiling falls less than tau on SWE-bench and METR 1.0.
- Consequence: a random-split validation promises a tau new agents do not get.

### 4.2 X1 beats random under shift; max-information does not (~1 page)

- **Fig 2** `figures/x1/method_minus_random_weak_to_strong.png`: each method minus random, weak→strong, every k.
- **Table 2** (FINDINGS §3 table, trimmed): X1 and max-information minus random, one or two k per benchmark and split.
- X1 beats random under weak→strong on every benchmark but Terminal-Bench 4.1 at small k (tie) and Multi-SWE-bench (loses); on the date split it wins or ties everywhere but SWE-bench Lite.
- Max-information is the best method on random splits but drops below random under shift: it aims at the selection agents' level, which the new agents have passed (test agents solve 95 % of its SWE tasks vs 72 % of random, mean of 20 repeats).
- Anchor points and gp-IRT never beat random reliably.
- X1's cost: on a random split it loses (−0.143, SWE-bench Verified k=25), since it spends tasks above the agents being ranked.
- Outside agents, MMLU (tinyBenchmarks' leaderboard data, 395 models × 14,042 questions, date split by leaderboard order): X1 does not carry over (−0.59 / −0.18 / −0.29 minus random on random / date / weak→strong). A second limit, stated plainly: on a 4-choice test the "hardest" questions are ones the models agree on a wrong option for (21 % of MMLU is answered below a guess); the 2PL puts them at the top and X1 aims there (all of its picks on a random split). On agents a task nobody solves is simply hard. Dropping questions the selection models answer below a guess helps without a shift (date split: X1 −0.18 → +0.02, beats random at k = 25) but backfires under weak→strong (−0.29 → −0.60): to weak selectors, the strong models' frontier also looks below a guess. Detail in appendix G.

### 4.3 Against adaptive testing (~0.5 page)

- **Table** (FINDINGS §3): mean minus random over 7 benchmarks × 3-4 k, per split: X1 (subset mean), X1 scored by MAP ability, adaptive with prior at the selection mean, adaptive with prior at the best selection agent.
- Random split: adaptive testing wins clearly (+0.092; better than X1-MAP in 23 of 24 cells). Date split: a tie. Weak→strong: X1 wins (+0.121 vs +0.036-0.072; adaptive worse in 12 of 24 cells, better in none), even with the scoring held equal.
- Why: adaptive testing can only use tasks the selection agents calibrate; above their level it runs out of hard enough tasks (test agents solve 65 % of what it gives them, aiming at 50 %).
- Aiming higher at every step (one prior SD above the current estimate, fixed in advance) does not help: +0.063 / +0.062 / +0.053 (random / date / weak→strong) against +0.092 / +0.091 / +0.036. The harder tasks are the worst calibrated, and only the task parameters put agents with different tasks on one scale; a fixed subset's plain mean needs none. The prior at the best selection agent stays the most even (+0.087 / +0.094 / +0.072).
- MMLU: adaptive testing is best on the random and date splits there too (+0.146 random, +0.114-0.145 date); under weak→strong every IRT method loses to plain random, since item parameters fit on the weaker models do not carry to the strongest (MAP scoring of a random subset alone costs 0.30).

### 4.4 When does X1 work? Selection-agent strength (~1 page)

- **Fig 3** `figures/x1/selection_strength.png`: X1 minus random against relative strength (strongest selection agent / test agents' mean solve rate).
- Design: fix the weak→strong test agents, let equal bands of weaker agents select in turn, so only selection strength changes.
- SWE-bench Verified: from the weakest to the strongest band, X1 − random goes from −0.330 to +0.139, and the test agents' solve rate on X1's tasks from 91 % to 59 % (random: 72 %); weak selectors push X1 onto tasks everyone solves.
- **Table 3** (relative strength bins, 4 benchmarks, 84 cells): < 0.7 X1 ahead in 19 %; 0.7-0.8 in 93 %; ≥ 0.9 in 100 %; all main weak→strong points sit at 0.84-0.97.
- Exceptions stated plainly: Terminal-Bench 4.1 shows no trend; inside Multi-SWE-bench the trend is reversed (weak bands beat random, the main split loses), so its failure is not explained by selector weakness.
- What does explain much of the Multi-SWE-bench failure: its 3 scaffolds move groups of agents together, and a one-ability IRT cannot see that. Removing each scaffold's offset closes 35-100 % of X1's gap to random (random groups of the same sizes do not); short table in the appendix. Practical reading: on such a grid with very weak selectors, random among the tasks they solved is safest.
- Headroom: one sentence (any headroom from 1 to 2 prior SDs gives about the same gain; 0 is worse); full table in the appendix.

### 4.5 Over time: subsets go stale slowly, as their tasks get used up (~0.9 page)

- C2 in text: a frozen SWE-bench Verified subset falls behind a refreshed one by −0.023 at 3 months to −0.054 at 12, beyond noise only at 9-12 months; the frozen X1 subset does not decay.
- **Fig 4** `figures/lifecycle/used_up_share.png`: share of a frozen subset's tasks later agents solve ≥ 90 % of the time.
- Max-information's tasks are used up fastest (SWE 0.33 → 0.74; METR 0.74 → 0.94); X1's start near 0 and stay low: the most informative subset at the cutoff is the one the next models solve first.
- Shelf life as a trend (9 decay runs, 20 windows): on SWE-bench Verified a frozen subset is 0.05 behind a refreshed one after about 5 months (pass_rate_band), 7 (anchor_irt) and 8 (max-information, least certain); X1 and stratified never. Measuring time by how far the best agent has moved instead of months does not reliably do better with 4 benchmark families.
- **Expiry alarm** (small table): flag subset tasks the new agents solve ≥ 90 % of the time or never, reading only their results on the subset; swap each for a random outside task. Recovers 3/4 (max-information) and 2/3 (pass_rate_band) of a full refresh's gain; beats a sham swap of as many random subset tasks for every method in 8-9 of 9 runs; dropping dead tasks without replacing them hurts. When to refresh: with a fixed pool of the 10 latest agents, the refresh gain follows the calendar (Spearman 0.65-0.70 within runs) and the dead share shows no detectable added signal beyond it; only 16 points, mostly SWE-bench Verified, so a moderate effect cannot be ruled out. The alarm says which tasks; for when, the calendar is the simpler guide.

### 4.6 C3: the full benchmark stops separating the top 10 (~0.5 page)

- **Table 4** (FINDINGS §6): separable top-10 pairs, first vs last month (SWE-bench Verified 39 → 2).
- Part of the drop is a growing pool packing its top 10 tighter (a recent-only pool separates more); the rest is saturation.
- Run-to-run luck is a large part of the remaining noise: 58-67 % of a top-10 pair's gap variance with one run per task (SWE-bench's setting), 22-28 % at 4-8 runs; one run per task confirms about half as many pairs as five.

### 4.7 Cost: cut trials, not tasks (~0.5 page)

- **Fig 5** `figures/cost/cost_vs_tau_date.png`: share of full-evaluation dollars vs tau, date split.
- On multi-trial benchmarks one trial of every task beats every subset at the same or lower cost on the date split, by 0.05-0.12 tau (all-trial subsets) or 0.025-0.05 (subsets with fewer trials too).
- X1's frontier tasks are long (1.4-1.8× a random subset's cost on SWE-bench, 3.6-4.2× on METR); on one-trial benchmarks a subset is the only way to save.

## 5. Practical guide (~0.3 page)

- Several trials per task: run every task once before cutting tasks.
- One trial per task: if the strongest available selection agent reaches about 70-80 % of the target agents' level (a pilot of a few new agents), use X1; well below that, use random. On multiple-choice data, do not aim high with a 2PL: questions answered below a guess sit at its top, and cutting them out by the selection models' rate removes the strong models' frontier too.
- A frozen max-information or pass-rate-band subset: re-select it on the calendar, about every 5-8 months (the dead share has not shown it adds to that), and in between run the expiry alarm on each new batch of agents to swap its dead tasks; an X1 subset needs neither. Always report the noise ceiling next to tau.
- Adaptive testing when new agents resemble the calibration agents; a fixed subset aimed above them when they are clearly stronger.

## 6. Limitations (~0.3 page)

- Few test agents on METR (5 on 1.1, ~10 on 1.0); tau is coarse there.
- Terminal-Bench 4.1, METR and Multi-SWE-bench are dated by model release, not submission.
- Weak→strong splits by the ranked score itself; it is a stress test, not a deployable split.
- Costs come from few agents; no correction for multiple comparisons; the Multi-SWE-bench failure is explained only in part (scaffold shift).
- Shelf-life trends rest mostly on SWE-bench Verified (14 of 20 windows); the backtests vary only the selection bootstrap, so their intervals are too narrow.
- Only one non-agent benchmark (MMLU), where X1 fails; its dates are leaderboard order only.

## 7. Conclusion (~0.2 page)

- Validate subsets on shifted splits; aim above today's agents when the selectors are strong enough; prefer fewer trials over fewer tasks.

## Appendix

- A. Full per-benchmark tables (C1 every k; methods minus random on all three splits).
- B. Date-split methods figure `figures/x1/method_minus_random_date.png`.
- C. Multi-SWE-bench: selection-fraction table; headroom ablation table.
- D. C2 details: per-cutoff gaps, `figures/c2/swe_bench_verified_decay_by_age.png`, shelf-life cells, Terminal-Bench 4.1.
- E. X3: model vs scaffold on the Multi-SWE-bench grid (variance split 79 / 0.1 / 21 %; IRT gain = dropping unsolved tasks), and the scaffold-skew diagnostics behind §4.4.
- G. Adaptive testing details (MAP solver, distinct tasks used per split); MMLU details.
- F. tinyBenchmarks reproduction details; reproduce commands.
