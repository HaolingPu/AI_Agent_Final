# Handoff: what the project did, and how we present the poster

For Wendy (Yujing) and Wilson. Every number here is on the poster (`poster/poster.pdf`) or in [FINDINGS.md](FINDINGS.md).

## Logistics

- **Thursday, December 3, 3:30–4:50 PM**, during class, in person.
- All three of us must be there and present. The poster is graded pass/fail on presenting it, and a member who misses the session gets zero for it.
- The course says it tests our understanding of the project through the poster presentation. So each of us should be able to walk through the whole poster and answer the questions in section 5.
- Haoling is handling the printing (48 × 36 in, landscape).

## 1. The project in one paragraph

Running a full agent benchmark is expensive: GPT-5 with mini-SWE-agent on all 500 SWE-bench Verified tasks cost about $140 ($0.28 per task). A common fix is to run only a small subset, for example 25 tasks. But the subset is picked with **today's** agents and then used to rank **tomorrow's** agents, which are usually stronger. We ask whether such a subset still ranks the new agents in the same order as the full benchmark, and how to pick its tasks so that it does. We test 7 ways to pick tasks on 7 agent benchmarks, using only public per-task results (we ran no agents ourselves). Our method, **aim higher**, picks the tasks that best separate agents just above the best old agent.

**Main takeaway (poster header): run fewer, harder tasks.** Fewer: about 90 % cheaper (GPT-5). Harder: usually better than random at ranking stronger agents.

## 2. Setup

### 7 benchmarks

| Benchmark | What the agent does | Agents | Tasks | Agents dated by | Span | Top / median solve rate |
|---|---|---|---|---|---|---|
| SWE-bench Verified | Fix a real GitHub issue in a Python repo; hidden unit tests check the patch | 173 | 500 | submission | 2023-10 to 2026-09 (35 months) | 79 % / 57 % |
| SWE-bench Lite | Same kind of task, 300 self-contained issues | 84 | 300 | submission | 2023-10 to 2025-09 (23 months) | 60 % / 34 % |
| Multi-SWE-bench | Same kind of task in 7 other languages (Java, Go, Rust, ...), no Python. Agents are a grid: 3 scaffolds × 12 models, all run by the benchmark's authors | 36 | 1,632 | model release | 2024-09 to 2025-04 (7 months) | 14 % / 5 % |
| Terminal-Bench 2.0 | Get a real job done in a terminal (build, configure, debug); a test script checks the result | 74 | 89 | first trial | 2025-11 to 2026-05 (6 months) | 90 % / 67 % |
| Terminal-Bench 4.1 | Later, harder version; official leaderboard; one model often appears at several reasoning-effort levels | 67 | 66 | model release | 2026-02 to 2026-11 (9 months) | 71 % / 39 % |
| METR 1.0 | Software, ML and security tasks, each with a measured human time (seconds to hours) | 31 | 157 | model release | 2022-03 to 2025-11 (44 months) | 85 % / 72 % |
| METR 1.1 | Updated METR task suite | 17 | 226 | model release | 2023-11 to 2026-02 (27 months) | 84 % / 71 % |

- An **agent** is one leaderboard entry: a scaffold (the program around the model: tools, loop) plus one or more models.
- SWE-bench Verified's agents run from 2023 RAG baselines (GPT-3.5: 0.4 %) to Claude Opus 4.5 agents (79 %).

### 3 agent splits (70 % pick, 30 % get ranked)

On each benchmark, 70 % of the agents (**old agents**) pick the tasks. The other 30 % (**new agents**) are ranked on those tasks, and we compare that ranking with their ranking on the full benchmark. Which 30 %:

| Split | New agents = | Role |
|---|---|---|
| Random | a random 30 % | similar level: what most papers test |
| By date | the newest 30 % | real use |
| Weak → strong | the strongest 30 % | stress test |

Each split is repeated 20 times (the old agents are bootstrap-resampled), and we report the mean.

### The score: Kendall τ

Take every pair of new agents. τ is (pairs in the same order as on the full benchmark − pairs in reversed order) / all pairs, with an adjustment for ties. 1 = same order, 0 = no relation, −1 = reversed.

### 7 ways to pick the tasks

| On the poster | What it keeps | Name in FINDINGS / code |
|---|---|---|
| Random | k tasks at random | `random` |
| Stratified | sort tasks by old agents' pass rate into k groups, one task from each (easy–hard mix) | `stratified` |
| Pass-rate band | tasks that 30–70 % of the old agents solve | `pass_rate_band` |
| Anchor points | cluster the tasks, keep one per cluster (from tinyBenchmarks) | `anchor_irt`, `anchor_correctness` |
| Standard IRT | tasks that best separate agents at the old agents' level | `irt_max_information` |
| **Aim higher (ours)** | tasks that best separate agents just above the best old agent | `irt_frontier` (X1 in FINDINGS) |
| Adaptive testing | each new agent gets its own tasks, one at a time, the most informative at its current estimate | `adaptive` |

### IRT in three steps (poster section 3)

Item Response Theory (2PL) is the core of standard IRT and of aim higher. Both use the same three steps and differ only in the target.

1. **Learn from old agents.** P = σ(a(θ − b)). θ is an agent's ability; b is a task's difficulty and a its steepness. P is the chance that an agent at ability θ solves the task. θ and b are fitted together on one scale, from the old agents' results only.
2. **Score each task.** I(θ) = a²P(1 − P) says how well the task separates agents near θ. It peaks where P = 50 %, at θ = b.
3. **Keep the best k tasks**: the k tasks with the highest average I over a target range of θ.
   - Standard IRT targets the old agents' abilities.
   - Aim higher targets θ_max to θ_max + 1: from the best old agent to one prior standard deviation above it.

The new agents are then ranked by their **pass rate** on the kept tasks. Only adaptive testing ranks by θ.

## 3. Results

### Section 4 table: average τ over the 7 benchmarks

| Method | Random split | By date | Weak → strong |
|---|---|---|---|
| Aim higher (ours) | 0.78 | 0.82 | **0.65** |
| Adaptive testing | **0.90** | 0.82 | 0.60 |
| Random tasks | 0.81 | 0.71 | 0.51 |
| Stratified | 0.82 | 0.72 | 0.50 |
| Anchor points | 0.83 | 0.70 | 0.48 |
| Standard IRT | 0.88 | 0.71 | 0.38 |
| Pass-rate band | 0.87 | 0.67 | 0.35 |
| **Our rank (of 7)** | 7th (last) | 2nd | 1st |

Compare within a column only. Every method looks good on the random split, and that is the split most papers report.

### Q1. Can a subset stand in for the full benchmark? Only roughly.

- Our 25 of 500 SWE-bench Verified tasks, by date: **τ = 0.75**.
- In pairs: of 100 pairs of new agents, about **82 in the same order, 10 reversed, 7 tied** (25 random tasks: 77 / 11 / 11).
- The same kind of subset gets τ 0.66 on the random split and 0.55 under weak → strong.
- So a 25-task subset sorts agents roughly, not close ones.

### Q2. How much money does it save? $140 → $13.

- GPT-5 on SWE-bench Verified: all 500 tasks $140; our 25 tasks $12.52 on average, about 90 % less. Same tasks as in Q1 (by date).
- Our tasks are harder, so they cost more each: 25 random tasks cost $6.61.
- **At a similar cost there is no clear difference by date**: 40 random tasks cost $11.55 and get τ 0.740 against our 0.751 (gap +0.011, 95 % interval −0.011 to +0.030), and also about 82 pairs in the same order.

### Q3. How to pick? Aim higher, if new agents are stronger.

The poster's picture shows where our tasks sit relative to the new agents on each split:

- **Random split, too hard.** The new agents are at the old level, and our tasks sit above them. About a third of the pairs end up tied (33 % against 7 % for random tasks, SWE-bench Verified, 25 tasks), so we are last.
- **By date, mostly right.** Newer agents are mostly stronger. We are 2nd, level with adaptive testing (0.82 each).
- **Weak → strong, just right.** The new agents are above all old agents, which is what aim higher assumes. We are 1st.
- **But:**
  - **Multi-SWE-bench is a loss** (weak → strong, 25–100 tasks). The old agents solve only 3.5 % of its tasks, so IRT can only pick tasks the weak old agents solved, and those are easy for the new agents (they solve 44 % of our 50 tasks against 8 % of all tasks). Much of the rest is the 3-scaffold grid: a subset moves whole scaffolds up or down together. When the old agents solve almost nothing, plain random is safer.
  - **At similar cost, by date we are no better than random** (Q2).

### Q4. How long are tasks useful? Aim higher lasts longest.

- Setup: SWE-bench Verified. Pick 25 tasks at the end of 2024, then check them every month, 12 times.
- At each check a task is **useful** if some agents of the next 3 months solve it but fewer than 90 % do; **too easy** if 90 % or more solve it; **too hard** if nobody does.
- Average number of useful checks per task, out of 12: **aim higher 11.1**, standard IRT 7.8, pass-rate band 7.5, random 7.3, stratified 7.1.
- **When to re-pick:** a frozen subset needs replacing once its τ is 0.05 behind a freshly picked one. Standard IRT reaches that after about 8 months (fitted trend; range 5.4–11.4). Aim higher shows no clear drop within the 11 months of data.

## 4. How to present

### 30-second version

> Running a full agent benchmark is expensive: GPT-5 on SWE-bench Verified costs about $140. So people run a small subset, like 25 of 500 tasks. But the subset is picked with today's agents and used to rank tomorrow's, which are stronger. We tested whether such subsets still rank new agents correctly, on 7 agent benchmarks with 7 ways to pick tasks. Our method aims the tasks just above the best old agent. The takeaway: run fewer, harder tasks. About 90 % cheaper, and usually better than random at ranking stronger agents.

### Walk-through (about 3 minutes), in poster order

1. **Header.** Read the takeaway: run fewer, harder tasks.
2. **Section 1, four questions.** Point at the picture: today's agents pick 25 of 500 tasks, which then rank tomorrow's agents. Name the four questions: can a subset stand in, how much it saves, how to pick, how long the tasks stay useful.
3. **Section 2, setup.** 7 benchmarks; 70 % of agents pick the tasks, 30 % get ranked. Three ways to choose the 30 %: random (similar level), newest (real use), strongest (stress test).
4. **Section 3, methods.** Seven ways to pick. Then IRT in three steps: learn each agent's ability and each task's difficulty from old agents; score how well each task separates agents at a given ability; keep the best k. Standard IRT aims at the old agents; we aim just above the best old agent.
5. **Section 4, the table.** τ near 1 means the same order as the full benchmark. Compare within a column. On the random split we are last; by date 2nd; weak → strong 1st.
6. **Q1–Q4 cards.** Q1: τ 0.75, about 82 of 100 pairs in the same order: only roughly. Q2: $140 → $13. Q3: aim higher when new agents are stronger; it fails on Multi-SWE-bench, and at similar cost by date it is no better than random. Q4: our tasks stay useful in 11.1 of 12 monthly checks, against 7–8 for the others.

### Splitting the talk

Any of us may be asked about any part, so each should be able to give the whole walk-through. One option: one person takes the left half (sections 1–3), another the right half (section 4 and Q1–Q4), and the third takes visitors' questions or the next visitor.

## 5. Questions we may get

- **Why Kendall τ?** We care about the order of agents, not their exact scores. τ counts pairs in the same order.
- **Why are you last on the random split?** There the new agents are at the old level, and our tasks sit above them, so many new agents solve few or none of them and many pairs tie (about a third). Aim higher only makes sense when new agents are stronger.
- **How do you know new agents will be stronger?** We don't know in advance. On these benchmarks newer agents were mostly stronger, and by date we are 2nd. If new agents may be at the old level, adaptive testing or standard IRT is the better choice.
- **Why not just use adaptive testing?** It is best when new agents look like the old ones (0.90 on the random split) and ties with us by date. Under weak → strong it falls behind (0.60 against 0.65): it can only use tasks the old agents' data describe, so it runs out of hard enough tasks.
- **Is τ 0.75 good enough?** For rough sorting yes; for close agents no. About 10 of 100 pairs are reversed.
- **Why do you lose on Multi-SWE-bench?** See Q3: the old agents solve almost nothing (3.5 %), and the agents form a scaffold × model grid.
- **Where does the data come from? Did you run agents?** Public per-task results from the leaderboards: SWE-bench's experiments repo, the Terminal-Bench leaderboards, METR's time-horizon reports, and the Multi-SWE-bench authors' runs. We ran no agents.
- **Are adaptive testing and anchor points at their best in the table?** Yes. Each shows the best of its 4 versions on the date and weak → strong splits, chosen on the test results, which favours them.
- **How big is your lead, and is it robust?** Give the ranks, not the size of the lead. METR 1.1 has only 5 new agents and carries much of our lead over random tasks; without it we keep the same ranks (7th / 2nd / 1st), with a smaller lead.
- **Does it work outside agents?** No. On MMLU (395 models, multiple choice) aim higher is below random on all three splits. The hardest-looking questions there are ones most models get wrong together (a misleading option or a wrong answer key), not ones only strong models get right.
- **Statistics?** 20 repeats per split, 95 % bootstrap intervals over those repeats, no correction for the many comparisons.

## 6. Easy mix-ups, and what not to say

- $0.28 per task is **dollars** (GPT-5 with mini-SWE-agent), not tokens.
- Stratified = k groups by difficulty, one task from each (not pairs).
- Anchor points cluster the tasks; the version on the poster clusters them on their IRT parameters, not on pass rate.
- Aim higher **moves the target ability**; it does not just pick the hardest tasks (a task nobody solves separates nobody).
- P is the chance for one ability level, not a task's pass rate.
- We rank new agents by pass rate on the subset; only adaptive testing ranks them by θ.
- Q4: 11.1 is the average number of useful monthly checks per task, out of 12. It is not a date, and it is not how long the subset lasts. Do **not** say "the subset lasts 12 months" or "the other methods expire after 7–8 months"; 7.8 and the others are counts of checks, not consecutive months.
- Cost: say "no clear difference at similar cost". Do not say "same money", "better per dollar" or "same ranking".
- GPT-5's date is exactly the date cutoff, so it is only just a new agent. Do not call it one of the newest.

## 7. Where to read more

- [FINDINGS.md](FINDINGS.md): §1 benchmarks; §3 the methods, the 7-method ranking, agent pairs, Multi-SWE-bench, adaptive testing, MMLU; §4 how fast frozen subsets fall behind (the re-pick trend); §5 how long one task stays useful; §7 cost; §8 the Multi-SWE-bench scaffold × model grid.
- [guide/project_guide.html](guide/project_guide.html): a longer plain-language guide to the project.
- [report/main.tex](report/main.tex): the report draft.
- [poster/poster.html](poster/poster.html) and [poster/README.md](poster/README.md): the poster source and how to rebuild the PDF.
