# Status

Where things stand. Update it when any of these change.

- **Code:** `main`, in both repos, holds the deviation batch (engine `90d6358`: every unauthorized and open
  deviation fixed) and test C's facts arm, merged from the side branch `injected-facts` on 2026-12-28 by
  fast-forward. Every agent trained before the batch was void (the card features changed) and was deleted that day
  (owner): `small_v2*`, `small_v2_mem*`, the stopped `small_c_facts`, the frozen `reference_agents/small_v2*` and the
  archived leagues.
- **Engine review, 2027-01-01:** all 25 items of `reviews/2027-01-01-engine.md` are fixed (engine `f744fc3`). The card
  feature columns moved, so every agent trained before it is void. All eight leagues (`small_c*`, `small_hold*`) were
  deleted that day (owner), with their replays and stats in the webapp. **No trained agent exists now**; the results
  below are the record of what they did, and the next run needs new baselines.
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
  workers with 8 games in flight, then all six are compared each against each. Trained and read out by 2026-12-30:
  the facts arm neither uses the top card (flips 0.69% of decisions) nor pays (SS 50.1% [49.3, 50.9] against the
  baselines); the memory arm pays by the rule's letter (52.9% [52.1, 53.8]), on one of its two runs, and loses on
  `dmir_terror`. Each kind's two runs differ by as much as the arms do. The owner's reading (2026-12-30): no clear
  indicator of strength in any direction; before deciding, a look at how all six play (the plan's Results).
- **Next:** holds, the next planned improvement (owner, 2026-12-30; `ROADMAP.md` item 3,
  `experiments/2026-12-30_holds.md`): the agent passes with a plan instead of deciding at every priority window.
  Agent-side, off by default, so every existing agent stays valid (owner). Both runs, `small_hold` and
  `small_hold_b`, trained and read out by 2026-12-31 10:28 (the plan's Results): the mechanism works as built (the
  upkeep habit gone, those plays moved to the main phase, 41 to 56% of priority windows asked), and strength is level
  with the baselines (pooled SS 49.4% [48.5, 50.2]), except `dmir_terror`, which loses (45.3% [43.7, 47.0]), as test
  C's arms did there. **The owner's verdict (2026-12-31): the design was wrong.** It woke the agent at every window
  of its own main phases, so a hold never covered its own turn. Holds v2, a hold that passes every window until the
  agent must decide or the opponent acts, was specified and agreed the same day, and its plan approved
  (`experiments/2026-12-31_holds_v2.md`). v2 was built and checked on 2026-12-31:
  - two hold rows, "Hold until my main phase" and "Hold until the opponent's end step";
  - a hold passes every window, its own main phases included, and lifts at anything new on the stack, at its target
    or at its own next turn;
  - one combat check-in;
  - 25 of 25 planted bugs caught;
  - every baseline bit-identical to before (the parity snapshot of test C's six agents: transitions, outcomes and one
    PPO update).

  v1's two agents are deleted, and the v2 runs reuse their names, `small_hold` and `small_hold_b`. Still open: the owner's decision on the record after test C; new baselines. Later: the memory arm's write-up, the behavior probes on the leagues
  and the auxiliary targets' design.
- **Running:** nothing. The first run, `small_hold`, trained 12:45 to 18:24 on 2026-12-31 (v2 committed as
  `11573e3`; the gate passed at 13:29), and its readouts ran to 18:51 (`experiments/2026-12-31_holds_v2.md`,
  Results):
  - SS 54.1% [52.5, 55.7] against `small_c` and 54.1% [52.4, 55.7] against `small_c_b`, the largest margin of any
    arm so far; `dmir_terror` is level;
  - its holds are short: 96.5 to 98.8% of priority windows still asked;
  - dmir's removal moved into the opponent's turn;
  - no cost in land drops.

  The second run, **`small_hold_b`**, was deferred on 2026-12-31 (owner) and launched on 2027-01-01 at 8 workers with
  12 games in flight (owner: at most 8, so the PC stays usable). A VS Code restart stopped it at 17:23, after 456 of
  520 iterations; it was resumed, then **stopped for good by the owner at about 17:50**, at 460 iterations (44,160 games per deck) ("kill this training run;
  we're going to blow away these agents anyways"). It has no readouts, so `small_hold`'s result stays one run's. The deferred eval cleanup (owner, 2026-12-31: one subagent; a refactor that changes no
  behavior) was done on 2026-12-31:
  - three stale comments;
  - `evaluation.play.load`, `pool` and `load_live` made public, with `validation/_common.load_deck_net` folded into
    `load_live` (A5);
  - one score formatter, `evaluation.stats.format_score` (A6);
  - one recorded game loop, `analysis/eval/profile_games.play_pairings` (A7);
  - `rl.training.train.constant_pairing` made public (B2).

  A8 was dropped as moot, and so was the seed-scheme unification; B4 waits for the config-key fix. Checks:
  `unit_health`, `compare_arms` and the defer probe reproduce byte for byte, and `profile_games` matches on every key
  but timing. The same commit fixes the encoder suite's corpus wrapper: the holds commit (`f28fba3`) broke it, and 42
  encoder tests had errored since 2026-12-30. The holds runs trained 2026-12-30 22:10 to 2026-12-31 09:43 (`small_hold` in two
  parts, the health gate passed between them: KL 0.0081, EV 0.745, no NaN rows, no inactive or saturated units, 0.89 x
  the baselines' iteration time), their readouts to 10:28. The holds plan's step 1, the defer-upkeep probe on test C's six agents, ran 20:47 to 21:22
  on 2026-12-30: no measurable cost of the upkeep habit (+0.6 points, 95% −0.4 to +1.6). Test C's training ran from 20:10 on 2026-12-28 to 12:29 on 2026-12-30, its readouts to 14:32,
  and the play analysis (`logs/test_c_2026-12-28/play_patterns.py`, 24,000 games) on 2026-12-30.
- **Replay site** (owner; a lean run publishes nothing itself): round robins of 20 games each, on the same seeds, so
  every set deals the same hands and only the agents' play differs. Test C's six agents, with their training stats,
  were up from 2026-12-30 (webapp `c7aac28`, by `logs/test_c_2026-12-28/publish_replays.py`) to 2027-01-01, when they
  were deleted as void. The site is empty until the next publish.
- **Scope:** the 4-deck small league (`training_configs/small_league.json`: rakdos_madness, dmir_terror, elves,
  mono_red_rally).
- **Recipe:** v2 (`training_configs/small_v2.json`). The learning rate falls linearly from 2e-4 to 2e-5 over the run
  (applied by `src/analysis/eval/run_lr_decay.py`). It uses gamma 1, lambda 0.97 and 96 games per deck per iteration.
  The fine-resolution life columns (P1) are standard in every deck network.
- **Probe suite:** `data/probe_states/small_league`, recorded again on 2026-12-28 (owner) from a retrained
  `small_probe_seed` (void, its networks deleted 2027-01-01), on the deviation batch's engine: the 2026-12-24 suite's token
  rows were 352 wide and the new encoder takes 354. 80 games a deck, 1,475 to 2,914 probe decisions each.
- **Baselines:** none. `small_c` and `small_c_b` (finished 2026-12-29) were to become the frozen reference agents, but
  were deleted as void on 2027-01-01; new baselines must be trained (the v2 set's record: `experiments/2026-12-24_v2_baselines.md`).
- **Rules deviations:** every one found, D-01 onward, is a row of `engine/tests/oracle/REPORT.md`: fixed,
  authorized, unauthorized or open. None is unauthorized or open since the deviation batch (2026-12-28,
  `experiments/2026-12-28_deviation_batch.md`).
