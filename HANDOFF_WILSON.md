# Handoff: Wilson runs the remaining experiments (due 2026-12-03)

For Wilson and his coding agent. Read this file first, then [FINDINGS.md](FINDINGS.md) (all results so far), [ROADMAP.md](ROADMAP.md) (plan, data, code layout) and [BACKGROUND.md](BACKGROUND.md) (terms).

> **Update 2026-11-28: pull `main` first.** Commit `7743097` fixed tie-breaking in IRT selection and in subset scores, so every selection result changed slightly. Haoling is rerunning everything on the fixed code and will update FINDINGS.md; compare your T1 numbers with FINDINGS **after** that update (its header will say "after the tie-break fix"). Haoling is also doing T2-T4 in parallel, so we can compare both sets of results: keep your outputs under your own names (e.g. `results/wilson/`, `figures/wilson/`) rather than overwriting ours.

**Due 12/03: report + presentation + code.** Haoling writes the report and slides from your outputs; you produce the numbers and figures below.

## 0. Setup (about 30 min, most of it downloads)

```bash
git clone https://github.com/HaolingPu/AI_Agent_Final.git && cd AI_Agent_Final
export UV_PROJECT_ENVIRONMENT=~/.venvs/ai_agent_final   # keep the venv outside iCloud folders
uv sync
uv run pytest -q                                        # 57 pass; real-data tests skip until the data is there
```

Raw data goes under `data/raw/` (gitignored). Each loader's docstring has its exact download steps:

| `--benchmark` | Loader (download steps at the top) | Size |
|---|---|---|
| `swe_bench_verified`, `swe_bench_verified_one_per_model`, `swe_bench_lite` | `subset_eval/loaders/swe_bench_verified.py` | ~200 MB sparse checkout |
| `terminal_bench` (2.0) | `subset_eval/loaders/terminal_bench.py` (HF; go slow, HTTP 429 above ~4 parallel) | ~1 GB |
| `terminal_bench_4_1*` | `scripts/fetch_terminal_bench_4_1.py` (needs your own free Harbor Hub account; never commit or print `~/.harbor/credentials.json`) | |
| `metr_1_0`, `metr_1_1` | `subset_eval/loaders/metr.py` | ~40 MB |
| `multi_swe_bench` | `subset_eval/loaders/multi_swe_bench.py` | ~6 MB |

After downloading, `uv run pytest -q` should show 57 passed with no skips.

## 1. Rules (same as the rest of the repo)

- Code style: match the existing code (no tiny one-use helpers, no `_` on module names, no defensive try/except, no `Any`, no getattr/hasattr, physical names, every `if` has an `else`). Comments signed `# note (Wilson ...): ...`.
- Every new or changed experiment script gets a separate review agent (correctness + style) **before** its numbers go into FINDINGS.md.
- One commit per finished step, push to `main` right away. Check secrets before every push (`git diff --cached` must hold no keys / tokens); never `--no-verify`.
- Do not delete or rewrite existing results or figures; write new outputs next to them.
- Compare methods **within a split**, relative to `random` and the noise ceiling (ROADMAP §5). Weak→strong is read only relative to random.

## 2. Tasks, in priority order

Each task lists its output. Put every new number into the matching FINDINGS.md section (with the command that made it) and every figure under `figures/`.

### T1. Reproduce the core results (must do; ~2-4 h CPU, run in background)

```bash
for b in swe_bench_verified swe_bench_lite multi_swe_bench; do
  uv run python experiments/run_core_loop.py --benchmark $b --subset-sizes 25 50 100 200; done
for b in terminal_bench terminal_bench_4_1_highest_effort metr_1_0 metr_1_1; do
  uv run python experiments/run_core_loop.py --benchmark $b --subset-sizes 10 20 40; done
uv run python experiments/summarize_core_loop.py --benchmarks swe_bench_verified swe_bench_lite terminal_bench terminal_bench_4_1_highest_effort metr_1_0 metr_1_1 multi_swe_bench > results/summary.md
```

Check: the C1 and X1 tables in `results/summary.md` match FINDINGS.md §2-3 (same seed → same numbers). Report any mismatch to Haoling before going on.

### T2. Main figures for the report (must do)

1. **C1 figure**: per benchmark, random-split vs date-split tau of plain random subsets at each k, with the noise ceiling. New script `experiments/plot_c1.py` reading `results/<benchmark>_core_loop.csv` → `figures/c1/c1_random_vs_date.png`.
2. **X1/X5 figure**: per benchmark, (method − random) on the weak→strong split for `irt_frontier`, `irt_max_information`, `stratified`, with 95 % intervals (reuse the bootstrap in `summarize_core_loop.py`) → `figures/x1/method_minus_random_weak_to_strong.png`.
3. **Lifecycle figure**: share of used-up tasks per later window for every-task / irt_max_information / irt_frontier (FINDINGS §5). Run
   `uv run python experiments/run_task_lifecycle.py --benchmark swe_bench_verified --cutoff-date 2024-12-31 --subset-sizes 25 100` (and `--benchmark metr_1_0 --subset-sizes 10`), then a small `experiments/plot_task_lifecycle.py` → `figures/lifecycle/`.
4. Existing figures to regenerate only if T1 changed numbers: `figures/c2/`, `figures/c3/`, `figures/cost/` (commands in FINDINGS §9).

### T3. Multi-SWE-bench counterexample (should do)

X1 loses to random on Multi-SWE-bench weak→strong (−0.15 to −0.26). Hypothesis (FINDINGS §3): the weak selection agents solve only 3.5 % of tasks, so IRT can only pick tasks they solved, which are easy for the strong test agents.

Test it: rerun with stronger selection groups and see whether X1 − random turns positive as the selection agents get stronger.

```bash
for f in 0.5 0.6 0.8 0.85; do
  uv run python experiments/run_core_loop.py --benchmark multi_swe_bench --subset-sizes 25 50 100 \
    --selection-fraction $f --output-dir results/mswe_selection_fraction_$f; done
```

Output: one table (selection fraction × k → X1 − random and irt_max_information − random on weak→strong, plus the selection agents' mean solve rate) in FINDINGS §3. Note: a higher fraction leaves fewer test agents (36 agents total); report the test-agent count per row.

### T4. X3 model vs scaffold (should do)

Multi-SWE-bench is a full grid: 3 scaffolds × 12 models. A quick unreviewed check gave: model explains 79 % of score variance, scaffold ~0 %, interaction 21 %; model rankings agree across scaffolds only at Kendall tau 0.43-0.68. Make it a real script `experiments/run_model_vs_scaffold.py`:

- grid = mean solve rate per (model, scaffold) from `outcome_matrix(load_benchmark("multi_swe_bench", ...))` and `benchmark.agents[["scaffold", "model"]]`;
- two-way variance shares (model, scaffold, interaction) and Kendall tau of the model ranking between each scaffold pair;
- **subset question**: select k tasks with each method using only one scaffold's 12 agents (random split inside that scaffold), then score how well the subset ranks the 12 models under each *other* scaffold. Does a subset chosen on one scaffold transfer?
- output `results/multi_swe_bench_model_vs_scaffold.csv` + a FINDINGS section "X3".

### T5. Only if time remains

- C2 on Terminal-Bench 4.1 (`run_decay.py --benchmark terminal_bench_4_1_highest_effort`, monthly windows); FINDINGS §4 says Lite and METR were inconclusive, so a null result is fine to report.
- Cost on SWE-bench Verified (`run_cost.py --benchmark swe_bench_verified`; only mini-SWE-agent runs have costs, say so).

## 3. When you finish each task

1. Review agent on any new script → fix → commit + push.
2. Add the numbers to FINDINGS.md (keep the existing style: table + 2-4 bullets saying what it shows and what it does not).
3. Message Haoling: which task, the headline number, the figure path.
