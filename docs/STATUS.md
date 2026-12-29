# Status

Where things stand. Update it when any of these change.

- **Code:** `main`, in both repos, holds the deviation batch (engine `90d6358`: every unauthorized and open
  deviation fixed) and test C's facts arm, merged from the side branch `injected-facts` on 2026-12-28 by
  fast-forward. Every agent trained before the batch was void (the card features changed) and was deleted that day
  (owner): `small_v2*`, `small_v2_mem*`, the stopped `small_c_facts`, the frozen `reference_agents/small_v2*` and the
  archived leagues.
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
  (A). So the record fails at interpretation, by training. Their code (`memory_probe.py`, `record_trace.py`, their
  tests) was removed on 2026-12-28 (owner); it stays in history at `8ecdb02`.
- **Test C, the facts handed over** (owner, 2026-12-28): `experiments/2026-12-28_injected_facts.md`. The facts arm
  (`small_c_facts`, `small_c_facts_b`) is handed three of the record's facts; two new baselines (`small_c`,
  `small_c_b`) and two memory runs (`small_c_mem`, `small_c_mem_b`) train beside it, all six on the fixed engine at 12
  workers with 8 games in flight, then all six are compared each against each.
- **Next:** test C's readouts and write-up, then new reference agents frozen from `small_c` and `small_c_b`. Later:
  the memory arm's write-up, the behavior probes on the leagues and the auxiliary targets' design.
- **Running:** test C's six runs (`logs/test_c_2026-12-28/`: `queue_gate.sh`, then `queue_rest.sh`, both logging
  to `queue.log`): the two arms' first parts and their health gates, then the rest, about 43 h in all.
- **Replay site** (owner, 2026-12-26; a lean run publishes nothing itself): round robins of 20 games each, on the same
  seeds, so every set deals the same hands and only the agents' play differs. The two baselines' since 2026-12-26; the
  memory arm's run 1 (`small_v2_mem`), with its training stats, since it ended (webapp `fc05cae`, by
  `logs/memory_2026-12-25/publish_replays.py`).
- **Scope:** the 4-deck small league (`training_configs/small_league.json`: rakdos_madness, dmir_terror, elves,
  mono_red_rally).
- **Recipe:** v2 (`training_configs/small_v2.json`). The learning rate falls linearly from 2e-4 to 2e-5 over the run
  (applied by `src/analysis/eval/run_lr_decay.py`). It uses gamma 1, lambda 0.97 and 96 games per deck per iteration.
  The fine-resolution life columns (P1) are standard in every deck network.
- **Probe suite:** `data/probe_states/small_league`, recorded on 2026-12-24 from the retrained `small_probe_seed`
  (deleted 2026-12-28), is stale: its token rows are 352 wide and the deviation batch's encoder takes 354. It feeds
  only the policy-movement check, which no planned run uses; record it again from a new probe seed before one does.
- **Baselines:** none at present. `small_c` and `small_c_b` become the frozen reference agents when they finish (the
  v2 set's record: `experiments/2026-12-24_v2_baselines.md`).
- **Rules deviations:** every one found, D-01 onward, is a row of `engine/tests/oracle/REPORT.md`: fixed,
  authorized, unauthorized or open. None is unauthorized or open since the deviation batch (2026-12-28,
  `experiments/2026-12-28_deviation_batch.md`).
