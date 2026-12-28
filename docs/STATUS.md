# Status

Where things stand. Update it when any of these change.

- **Code:** `main`, in both repos, holds the memory arm and the engine's public game record: the branch
  `memory-record` was merged into it on 2026-12-26 by fast-forward, while the arm's runs went on. The runs used harness
  `57ad7ee` and engine `6478183`.
- **Mulligan learner** (owner, 2026-12-27): `main` now trains the mulligan net by value regression with 10%
  exploration, not REINFORCE (`src/rl/model/mulligan.py`). Every earlier net still loads and plays greedy games as
  before, but a run launched from `main` trains its mulligan differently from `small_v2` and `small_v2_b`, so the
  next experiment needs new baselines (`ROADMAP.md`, the deviation batch).
- **P7, throughput** (owner, 2026-12-27): done on 2026-12-27, all seven steps. Training collection plays several
  games in flight per worker (`collect_in_flight`). Every run from the next batch on uses 12 workers with 8 games in
  flight (step 5's calibration, fixed for the batch: set it in each new config; `small_v2.json` keeps the 6 workers
  its runs used). A 5k-games-per-deck run trained 1.69 times faster than one game at a time, at SS 53.5% between the
  two (step 6). Record: `experiments/2026-12-27_p7_throughput.md`.
- **Where the record fails** (owner, 2026-12-27): tests A and B of
  `experiments/2026-12-27_record_interpretation.md` ran on 2026-12-27 and 28. A fresh reader of the arm's design
  learns the record's facts (B, a complete success by the owner's ruling); the trained arm's reader holds none of them
  (A). So the record fails at interpretation, by training.
- **Test C, the facts handed over** (owner, 2026-12-28): `experiments/2026-12-28_injected_facts.md`. On today's
  engine, before the deviation batch: the facts arm (`small_c_facts`, `small_c_facts_b`) is handed three of the
  record's facts, and two new baselines (`small_c`, `small_c_b`) and two memory runs (`small_c_mem`, `small_c_mem_b`)
  are trained beside it, all at 12 workers with 8 games in flight, then all six compared each against each (owner,
  2026-12-28). They wait for the deviation batch, so all six play the fixed engine. Its code, and tests A and B's,
  is committed only on the side branch `injected-facts` (8ecdb02, owner 2026-12-28), off `main`; the batch's
  branches build on it.
- **Next:** the deviation batch, under way since 2026-12-28 (`ROADMAP.md`;
  `experiments/2026-12-28_deviation_batch.md`). Then test C's six runs, after the steps the plan lists between the
  batch and the launch. Later, with the owner, which parts of the tests' code to keep (on `injected-facts` only, not
  yet on `main`). The memory arm's write-up, the behavior probes on the leagues and the
  auxiliary targets' design wait.
- **Running:** nothing. Test C's queue (`logs/facts_2026-12-28/queue.sh`, `queue.log`) was stopped by the owner
  on 2026-12-28 at 11:52. `small_c_facts` had passed its health gate (KL 0.0076, explained variance 0.743, no NaN
  rows, no inactive feed-forward or saturated trunk units) and stands at 110 of 520 iterations (10,560 games per
  deck), its checkpoints intact. `small_c`, `small_c_b` and `small_c_facts_b` had not started.
- **Replay site** (owner, 2026-12-26; a lean run publishes nothing itself): round robins of 20 games each, on the same
  seeds, so every set deals the same hands and only the agents' play differs. The two baselines' since 2026-12-26; the
  memory arm's run 1 (`small_v2_mem`), with its training stats, since it ended (webapp `fc05cae`, by
  `logs/memory_2026-12-25/publish_replays.py`).
- **Scope:** the 4-deck small league (`training_configs/small_league.json`: rakdos_madness, dmir_terror, elves,
  mono_red_rally).
- **Recipe:** v2 (`training_configs/small_v2.json`). The learning rate falls linearly from 2e-4 to 2e-5 over the run
  (applied by `src/analysis/eval/run_lr_decay.py`). It uses gamma 1, lambda 0.97 and 96 games per deck per iteration.
  The fine-resolution life columns (P1) are standard in every deck network.
- **Probe suite:** `data/probe_states/small_league`, recorded again on 2026-12-24 from the retrained
  `small_probe_seed` (since moved to `archive/checkpoints/`). The 2026-12-23 suite stopped loading when every table
  gained a `Choose: Undercity` row (D-59), and was deleted with the agents it was recorded from.
- **Baselines:** `small_v2` and `small_v2_b`, frozen in `reference_agents/small_v2_2026-12-25/` and
  `reference_agents/small_v2_b_2026-12-25/` (each deck's snapshots 104 and 259). Their own gap, N, is 1.2 points.
  How they were made and what they show: `experiments/2026-12-24_v2_baselines.md`.
- **Rules deviations:** every one found, D-01 onward, is a row of `engine/tests/oracle/REPORT.md`: fixed,
  authorized, unauthorized or open. The unauthorized and open ones wait for one batch of fixes (`ROADMAP.md`).
