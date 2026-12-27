# Status

Where things stand. Update it when any of these change.

- **Code:** `main`, in both repos, holds the memory arm and the engine's public game record: the branch
  `memory-record` was merged into it on 2026-12-26 by fast-forward, while the arm's runs went on. The runs used harness
  `57ad7ee` and engine `6478183`.
- **Mulligan learner** (owner, 2026-12-27): `main` now trains the mulligan net by value regression with 10%
  exploration, not REINFORCE (`src/rl/model/mulligan.py`). Every earlier net still loads and plays greedy games as
  before, but a run launched from `main` trains its mulligan differently from `small_v2` and `small_v2_b`, so the
  next experiment needs new baselines (`ROADMAP.md`, the deviation batch).
- **Running:** the memory arm's runs (`experiments/2026-12-24_memory_record.md`), from 2026-12-26 13:51: run 1 to
  49,920 games per deck, then run 2 from scratch, each followed by its quality probes. Queued by
  `logs/memory_2026-12-25/run_memory.ps1 -Stage rest`; each step is logged in `logs/memory_2026-12-25/queue.log`. Due
  about 10:00 to 11:00 on 2026-12-27 (run 2 on 10 workers, run 1 on 6; the CPU has 6 cores, 12 threads). Run
  nothing heavy until it ends.
- **Replay site** (owner, 2026-12-26; a lean run publishes nothing itself): the two baselines' round robins, 20 games
  each, since 2026-12-26. When run 1 ends, `logs/memory_2026-12-25/publish_replays.py` adds its own and its stats, on
  the same seeds: every set deals the same hands, so only the agents' play differs.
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
