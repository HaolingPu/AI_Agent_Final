# Report skeleton

One line per paragraph: the point that paragraph makes. Numbers come from [FINDINGS.md](../FINDINGS.md); figures from `figures/`.
Page budget assumes about 8 pages of main text (format and limit still to confirm).

**Title (working):** Do Benchmark Subsets Survive Agent Progress? Task Selection under Temporal and Weak-to-Strong Shift

## Abstract

- Running a full agent benchmark is expensive, so subset methods pick a few informative tasks; they are validated on random agent splits.
- In practice a subset is chosen with today's agents and used on tomorrow's stronger ones; we test that setting on 7 agent benchmarks with date and weak→strong splits against a noise ceiling.
- Random splits overstate how well subsets rank new agents (5 of 7 benchmarks); the usual IRT selection falls below random under shift.
- Aiming above the strongest selection agent (X1) beats random on most benchmarks, when the selection agents reach about 70-80 % of the new agents' level; Multi-SWE-bench is a counterexample.
- Subsets go stale slowly because their most informative tasks are solved first; on multi-trial benchmarks, cutting trials beats cutting tasks.

## 1. Introduction (~0.75 page)

- Agent benchmarks cost a lot per evaluation (long trajectories, several trials); subsets of ~25-100 tasks promise most of the ranking at a fraction of the cost.
- Prior subset methods (tinyBenchmarks, Agent Psychometrics, PTA-IRT) report agreement on random splits, where the evaluated agents look like the ones used to select.
- The real use is shifted: the subset is frozen, and the agents it later ranks are newer and stronger; we ask whether it still ranks them correctly.
- Contributions:
  1. An evaluation protocol: date and weak→strong splits, paired comparison with random subsets, and a bootstrap noise ceiling, on 7 public benchmarks.
  2. Random splits overstate subset agreement for new agents (C1).
  3. X1, a selection rule that aims above the selection agents, beats random under shift where IRT max-information fails; it needs selection agents near the new agents' level, and we report where it fails (Multi-SWE-bench).
  4. Over time: subsets go stale slowly because their informative tasks get used up; the full benchmark itself stops separating the top 10; and on multi-trial benchmarks, fewer trials beat fewer tasks.

## 2. Related work (~0.5 page)

- Efficient evaluation with IRT: tinyBenchmarks (anchor points, gp-IRT), Agent Psychometrics (adaptive testing), PTA-IRT; all validated on random or leave-one-out splits.
- Pass-rate filtering on agent benchmarks (Ndzomga, by date on Terminal-Bench only) and prediction from cheap items (PACE).
- Benchmark saturation and dated leaderboards (SWE-bench, METR time horizon); observational scaling laws as prediction from weaker models.
- Gap we fill: shifted splits across several agent benchmarks, with a noise ceiling to say what "good enough" means.

## 3. Setup (~1.25 pages)

### 3.1 Benchmarks

- **Table 1** (from FINDINGS §1, 7 rows): agents, tasks, trials per task, dating source, span, top / median solve rate.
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
- Random subsets never read the selection agents, so this is not staleness: the newest agents sit closer together and are harder to rank; the noise ceiling falls less than tau on SWE-bench and METR 1.0.
- Consequence: a random-split validation promises a tau new agents do not get.

### 4.2 X1 beats random under shift; max-information does not (~1 page)

- **Fig 2** `figures/x1/method_minus_random_weak_to_strong.png`: each method minus random, weak→strong, every k.
- **Table 2** (FINDINGS §3 table, trimmed): X1 and max-information minus random, one or two k per benchmark and split.
- X1 beats random under weak→strong on every benchmark but Terminal-Bench 4.1 at small k (tie) and Multi-SWE-bench (loses); on the date split it wins or ties everywhere but SWE-bench Lite.
- Max-information is the best method on random splits but drops below random under shift: it aims at the selection agents' level, which the new agents have passed (test agents solve 97 % of its SWE tasks vs 76 % of random).
- Anchor points and gp-IRT never beat random reliably.
- X1's cost: on a random split it loses (−0.143, SWE-bench Verified k=25), since it spends tasks above the agents being ranked.

### 4.3 When does X1 work? Selection-agent strength (~1 page)

- **Fig 3** `figures/x1/selection_strength.png`: X1 minus random against relative strength (strongest selection agent / test agents' mean solve rate).
- Design: fix the weak→strong test agents, let equal bands of weaker agents select in turn, so only selection strength changes.
- SWE-bench Verified: from the weakest to the strongest band, X1 − random goes from −0.330 to +0.139, and the test agents' solve rate on X1's tasks from 91 % to 59 % (random: 72 %); weak selectors push X1 onto tasks everyone solves.
- **Table 3** (relative strength bins, 4 benchmarks, 84 cells): < 0.7 X1 ahead in 19 %; 0.7-0.8 in 93 %; ≥ 0.9 in 100 %; all main weak→strong points sit at 0.84-0.97.
- Exceptions stated plainly: Terminal-Bench 4.1 shows no trend; inside Multi-SWE-bench the trend is reversed (weak bands beat random, the main split loses), so its failure is not explained by selector weakness and stays open.
- Headroom: one sentence (any headroom from 1 to 2 prior SDs gives about the same gain; 0 is worse); full table in the appendix.

### 4.4 Over time: subsets go stale slowly, as their tasks get used up (~0.6 page)

- C2 in text: a frozen SWE-bench Verified subset falls behind a refreshed one by −0.023 at 3 months to −0.054 at 12, beyond noise only at 9-12 months; the frozen X1 subset does not decay.
- **Fig 4** `figures/lifecycle/used_up_share.png`: share of a frozen subset's tasks later agents solve ≥ 90 % of the time.
- Max-information's tasks are used up fastest (SWE 0.33 → 0.74; METR 0.74 → 0.94); X1's start near 0 and stay low: the most informative subset at the cutoff is the one the next models solve first.

### 4.5 C3: the full benchmark stops separating the top 10 (~0.4 page)

- **Table 4** (FINDINGS §6): separable top-10 pairs, first vs last month (SWE-bench Verified 39 → 2).
- Part of the drop is a growing pool packing its top 10 tighter (a recent-only pool separates more); the rest is saturation.

### 4.6 Cost: cut trials, not tasks (~0.5 page)

- **Fig 5** `figures/cost/cost_vs_tau_date.png`: share of full-evaluation dollars vs tau, date split.
- On multi-trial benchmarks one trial of every task beats every subset at the same cost by 0.05-0.10 tau; a subset needs about 3× the money to catch up.
- X1's frontier tasks are long (1.4-1.8× a random subset's cost on SWE-bench, 3.6-4.2× on METR); on one-trial benchmarks a subset is the only way to save.

## 5. Practical guide (~0.3 page)

- Several trials per task: run every task once before cutting tasks.
- One trial per task: if the strongest available selection agent reaches about 70-80 % of the target agents' level (a pilot of a few new agents), use X1; well below that, use random.
- Refresh a frozen subset after about 6-9 months; always report the noise ceiling next to tau.

## 6. Limitations (~0.3 page)

- Few test agents on METR (5 on 1.1, ~10 on 1.0); tau is coarse there.
- Terminal-Bench 4.1, METR and Multi-SWE-bench are dated by model release, not submission.
- Weak→strong splits by the ranked score itself; it is a stress test, not a deployable split.
- Costs come from few agents; no correction for multiple comparisons; the Multi-SWE-bench failure is unexplained.

## 7. Conclusion (~0.2 page)

- Validate subsets on shifted splits; aim above today's agents when the selectors are strong enough; prefer fewer trials over fewer tasks.

## Appendix

- A. Full per-benchmark tables (C1 every k; methods minus random on all three splits).
- B. Date-split methods figure `figures/x1/method_minus_random_date.png`.
- C. Multi-SWE-bench: selection-fraction table; headroom ablation table.
- D. C2 details: per-cutoff gaps, `figures/c2/swe_bench_verified_decay_by_age.png`, shelf-life cells, Terminal-Bench 4.1.
- E. X3: model vs scaffold on the Multi-SWE-bench grid (variance split 79 / 0.1 / 21 %; IRT gain = dropping unsolved tasks).
- F. tinyBenchmarks reproduction details; reproduce commands.
