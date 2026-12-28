# P7: throughput (batched inference over interleaved games, exact observation shortcuts)

**Status:** planned 2026-12-27; the owner answered all ten questions the same day (at the end). The owner, 2026-12-27:
P7 is the next item to implement, all of it (steps 0 to 6), before any other work; it applies from the next batch of
training runs. The plan is final: its one condition, the broader bitwise check of the row memo (question 5), passed
on 2026-12-27 (2,064 games, every one identical). **Done 2026-12-27**, all seven steps (results under Steps): step 5
chose 12 workers with 8 games in flight, and step 6 passed (SS 53.5%, the run 1.69 times faster).

## Goal and constraint

More games per hour of training, with nothing else changed. Specifically:
- the rules engine is not touched;
- every existing agent loads and plays as before;
- evaluation, probes and replays are unchanged;
- the games training sees come from the same distribution as today.

## Evidence (measured 2026-12-27, live networks of `small_v2` and `small_v2_mem`)

Run conditions for every measurement below: one process, one thread, while the other session's memory probe held about
half the CPU. Absolute times are inflated by that load; the shares are what the plan uses.

**Where a game's time goes.** Wall-clock timings, without cProfile, over 32 games of every pairing (each deck against
each deck), sampled play:

| Part | baseline nets | memory nets |
|---|---|---|
| Decision step, total | 95.5% | 93.2% |
| Network forward at batch size 1 (with tensor building and sampling) | 54.4% | 50.5% |
| Observation: token sets, scalars | 25.4% | 20.7% |
| of which token rows not on the battlefield (graveyard, hand, exile, stack) | 8.4% | 7.6% |
| Legal-action and pointer masks (the engine's `drl_env`) | 9.4% | 7.3% |
| Mulligan decisions (5 to 6 calls a game, 5 to 6 ms each) | 4.6% | 3.6% |
| Reading the game record (`_RecordCache.read`) | none | 9.6% |
| Engine and harness outside the decision step | 4.5% | 6.8% |

R11 (2026-11, under cProfile) had the network at 40% and observations at 43%. cProfile inflates Python-heavy code, so
the wall-clock split is the one to use.

The decision mix:
- 67% of decisions are forced. A forced decision is skipped without a forward pass, but its legal mask and a cheap token
  set are still built.
- About 145 decisions a game run the network.

**The batching curve.** Real decisions of one deck's net, inputs assembled with numpy:

| Rows per forward | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| ms per decision | 1.74 | 1.05 | 0.71 | 0.53 | 0.47 | 0.49 |

**A batch-of-1 forward has no single dominant cost:**
- self-attention layers 27%;
- the two attention pools 21%;
- the deck net (FiLM, trunk, GRU, heads) 20%;
- the distribution, sampling and `.item()` calls 11%;
- the rest under 10% each.

Same-math tweaks (pools with `need_weights=False`, sampling without a `Categorical` object) save about 6% of the forward.
A leaner runtime is not a cheap lever.

**A batched forward is the same function up to rounding.** Every captured decision was forwarded inside random batches
of 16 and compared with the batch-of-1 forward `_seat_step` runs:

| Measure | baseline nets (2,870 decisions) | memory nets (2,486 decisions) |
|---|---|---|
| Largest change in any logit | 3.8e-6 | 4.8e-6 |
| Largest change in any probability | 8.3e-7 | 5.2e-7 |
| Largest change in the value | 3.1e-7 | 3.6e-7 |
| Largest change in the hidden state | 1.5e-6 | 1.2e-6 |
| Greedy choice flipped | 0 | 1 |
| Decisions whose top two logits are within 1e-4 | 79 | 87 |

The mask was always identical, and padded pointer slots always stayed masked. The memory nets' record windows were
padded to a common length and masked by `lo`/`hi`. Bitwise identity is not available from batching, even unpadded
(measured; see "The equivalence allowance" below). The PPO update already relies on this standard: it recomputes the policy
batched and padded, and `test_rollout_update_equivalence.py` holds it to an approx_kl under 1e-6.

**What batching buys on real rounds.** Half a real round was played per training deck: 48 games, opponents drawn by
PFSP with checkpoint rate 0.15 from the league's own pool. Each game's sequence of deciding networks was recorded. The
rounds were then replayed in simulation with the measured costs, at 16 games per worker, the ratio that 96 games on 6
workers gives.

Two facts limit batching:
- **Many networks.** A deck's 48 games met 9 to 14 distinct networks, because every frozen snapshot is its own network.
- **Long-tailed game lengths.** Decisions that ran the network, mean and maximum per game: `dmir_terror` 181 (653),
  `elves` 160 (305), `rakdos_madness` 118 (202), `mono_red_rally` 98 (259).

| Policy | Rows per forward call | Forward work vs today | Round wall vs today |
|---|---|---|---|
| Today (serial; slowest worker 13.5% over the mean) | 1.00 | 100% | 1.000 |
| All 16 of a worker's games in flight, as sampled | 2.54 | 52% | 0.735 |
| The same, games grouped by opponent across workers | 3.12 | 46% | not simulated |
| A shared queue, 8 games in flight per worker, refilled as games end | — | — | 0.710 |

**Training's critical path.** The collection rounds overlap with the PPO update (`overlap_collect`):

| Run | collect wait | update | wall clock |
|---|---|---|---|
| `small_v2` (6 workers) | 66% | 34% | 8.75 h |
| `small_v2_mem_b` (10 workers) | 46% | 54% | 8.67 h |

Under overlap, collection takes the whole wall clock and the update hides behind it. The update becomes the bound once
collection is faster by 1/0.34 = 2.9 (baseline) or 1.85 (memory nets on 10 workers).

**An earlier attempt.** A single-process `collect_rollout_batched` existed from 2026-07-27 (`7678619`). It overrode
`n_workers` and was removed the next day in a cleanup (`0ebd4ba`), with no recorded measurement. This plan keeps the
worker pool and batches inside each worker.

## Two hazards found in the code

Each would silently corrupt an interleaved run.

1. **The snapshot opponent's agent is shared across games.** `LeaguePool.load_snapshot_agent` caches one `SeatAgent`
   per snapshot file, and that agent holds its GRU state, previous action, previous pointer and record caches keyed
   only by seat. Two in-flight games against the same snapshot would share that state. The `reset()` at one game's start
   would also wipe the other's. A constant pairing (`_constant_pairing`) reuses its agents the same way. Fix: in the
   batched path every game gets its own `SeatAgent` objects over the shared networks. A mirror keeps one agent for both
   seats within its game.
2. **The pairing reports its opponent through one shared dict.** `_make_league_pairing` overwrites `choice_sink` on
   every call, and `collect_rollout_league`'s `on_game_end` reads it when the game ends. Interleaved, a game would be
   credited to whichever opponent was sampled last, corrupting the PFSP statistics. Fix: stamp each game's choice onto
   its own state at pairing time, as `state.mulligan_stratified` is stamped today, and read it from there.

## Design

**Scope.** Only training's collection uses the new path. Everything else keeps the sequential path: evaluation
(`compare_arms`, the round robin), the probes, replay logging, `--matchup`, P4. Those run with code whose behavior is
unchanged.

1. **One game loop, split in two.** The body of `collect_rollout`'s per-game loop moves into a `_GameRun` object. That
   is the setup, the `choose_action` attribution, the mana-burn hooks with their deferred winner-only charges, and the
   terminal flush. `choose_action` becomes `pre(state)`, `agent decision`, `post(state, result)`.
   - `collect_rollout` keeps its signature, its random-number order (pairing, seat, starting player, stratify roll,
     game) and its output.
   - The batched collector drives the same `_GameRun`. The attribution code then exists once, which matters: training's
     reward `deploy_reward_v6` uses the winner-only mana-burn charges.
2. **The decision split in two.**
   - `_seat_step` becomes three pieces: prepare (build the decision; forced moves return here), forward (any number of
     prepared rows of one network), and finish (buffer entry, previous action and pointer, executor).
   - `SeatAgent.decide` keeps its contract and is `begin` plus a one-row forward plus `complete`.
   - With one row, the forward builds exactly today's tensors: the same shapes, values and operations. `prev_pointer`
     stays `None` when no row has one.
3. **`collect_rollout_batched`** (new module `rl/training/batched.py`), training only.
   - It keeps K games in flight. Each game advances through `game.game_coroutine`, which the engine already exposes for
     this purpose ("so the batched rollout collector can interleave many games over it"). Forced moves and mulligan
     decisions are handled inline.
   - When every live game is waiting on a network, the pending decisions are grouped by network: one forward each, then
     finish and resume.
   - Setup is `game.new_multiplayer_game_state` plus the two hooks, the same steps `run_multiplayer_game` takes. No
     engine change.
   - **Per-game random streams.** All n games' seeds are drawn from the worker's `rng` up front. Each game gets its own
     `random.Random` (pairing, seat, shuffles, engine) and its own torch generator state, swapped in around everything
     the game does (its sampling and its mulligan sampling). A game is then the same game whatever else is in flight:
     that is what makes the equivalence tests possible.
     - Measured: about 45 to 50 µs a sample.
     - A per-game generator seeded s draws exactly the stream the global generator seeded s draws (checked).
   - Memory networks: each row's `RecordMemory` (S = 1) is padded to the batch's longest window and stacked, as measured
     above.
   - Event logging (`game_logs`) is refused. A logged run uses the sequential path.
4. **Plumbing.** A run setting `collect_in_flight` (default 1, which means today's path, bit for bit) travels this
   route:
   - config, the launchers (`run_league.py`, `run_training_pipeline.py`, `run_lr_decay.py`), `league_cli_spec.py`;
   - `_run_session`, then the session context (ctx);
   - `submit_league_rollout`, `_league_rollout_worker`, `collect_rollout_league`.

   `session_start` records it.
5. **Exact observation shortcut.** A token row that is not on the battlefield is a pure function of a small key: name,
   zone, side, the two targeted-by flags, the cost-reduction delta and the three revealed flags. `_token_row` memoizes
   such rows (returning copies, since the multiplicity and link passes write into rows). Battlefield rows are not
   memoized: they read power and toughness through continuous effects.
   - Measured with a prototype (2026-12-27, `small_v2`, 32 seeded games run 3 times with the memo and 3 times without,
     alternating, under the other session's load): 8.6% less game time (per pair 10.1%, 11.0%, 4.4%). Every buffer
     field and mulligan transition was bitwise identical in all 6 runs. Of the rows looked up, 99.5% were served from the
     memo, which held 361 rows per run.
   - The broader check the owner asked for (2026-12-27, quiet machine): 2,064 seeded games, each played once with the
     memo and once without: all 66 pairings of the 11 roster decks on untrained networks (528 games), and 384 games in
     each of `small_v2`, `small_v2_b`, `small_v2_mem` and `small_v2_mem_b`. 388 of the games were greedy. Every
     buffer field and mulligan transition hashed identically in all 2,064 games (396k transitions). Every row served
     from the memo, 9.48 million of them, was also rebuilt from scratch and compared byte for byte: 0 mismatches. The
     rows covered: hand, graveyard, exile, stack and revealed zones, cost-reduction deltas 0.125 to 0.875, both
     targeted flags and all three revealed flags.
6. **Deferred, measured first:**
   - opponent-grouped dispatch: the main process pre-samples a round's opponents from the same on-disk pool the workers
     read, then hands each worker games against as few networks as possible. Forward work goes from 52% to 46% of
     today's;
   - a shared refill queue (round wall 0.735 to 0.710);
   - batching the mulligan net and the record embedding;
   - a numpy assembly of battlefield rows (about 2.5%).

**Not in P7:**
- the engine's legal mask (9%; an engine change under the rules mandate);
- the PPO update (the next bound, for memory networks first);
- a central inference process batching across all workers (likely the main route much past 1.5 on this machine short
  of D4, at a much larger build cost; not measured).

## Files

| File | Change |
|---|---|
| `src/rl/decision/agent.py` | `_seat_step` split into prepare, forward and finish; `SeatAgent.begin` / `complete`; `RecordMemory` stacking |
| `src/rl/training/train.py` | `_GameRun` extracted from `collect_rollout`; `collect_rollout_league` takes `in_flight` and stamps the pairing choice per game |
| `src/rl/training/batched.py` (new) | `collect_rollout_batched`: games in flight, per-game agents and random streams, grouping by network |
| `src/rl/training/rollout_parallel.py` | `in_flight` through submit and the worker |
| `src/rl/league/league_runner.py` | `collect_in_flight` in `_run_session` and the session context; `session_start` field |
| `src/rl/league/metrics.py`, `tests/component/agent_pipeline/pins.json` | the new `session_start` field (pin regeneration: owner's sign-off) |
| `src/run_league.py`, `src/run_training_pipeline.py`, `src/analysis/eval/run_lr_decay.py`, `src/rl/league_cli_spec.py` | the setting and its CLI flag |
| `src/rl/model/features.py` | the memo of off-battlefield rows |
| `src/analysis/eval/profile_games.py` | `--in-flight K`, to measure the batched path the same way |
| `training_configs/` | the next baselines set `collect_in_flight` (and `n_workers`, once calibrated) |
| `README.md`, `docs/ROADMAP.md`, `docs/STATUS.md`, `docs/LEDGER.md`, `tests/component/agent_pipeline/README.md` | documentation in step with the code |
| tests | below |

## Guarantees and how each is shown

| Claim | Evidence |
|---|---|
| G1. Game rules unchanged | No file under `engine/` changes; the submodule pointer stays. The batched path drives the engine's own coroutine. |
| G2. Every sequential path (evaluation, probes, replays) is unchanged | Before any P7 code, record seeded sequential games: the tracked `reference_agents` (frozen v2 snapshots) and a memory net, every pairing, greedy and sampled, with event logging on. Record every buffer field, mulligan transition, event and outcome. After every P7 step: identical, compared on this machine. These recordings are a step gate, not a committed golden: any rules fix changes games (question 10). The committed regression is G5's, on networks built from seeds. |
| G3. Existing agents load and play as before | No parameter changes: `pins.json` unchanged apart from the one metrics field. G2 covers play. |
| G4. The batched path computes the same decision function | Shadow mode in the batched collector: every batched decision is recomputed through the sequential batch-of-1 path. Tokens, scalars and masks must be bitwise equal and logits within 1e-5. The greedy choice must match unless the top two logits are within 1e-5. A small version runs as a test; a validation script runs it over thousands of games per league. |
| G5. A game played in a batch is the game played alone | The same per-game seeds, through the sequential path one game at a time and through the batched path at K = 1, 4 and 16. Cases: greedy and sampled, baseline and memory networks, league pairings with live and snapshot opponents, `deploy_reward_v6` with its mana-burn charges. Required: actions, events, rewards and done flags identical, logp and values within 1e-5. Any divergence must start at a decision whose top two logits are within 1e-5, and divergences are counted. Plus the two hazards above: two concurrent games against one snapshot, and outcomes credited to the right opponent. |
| G6. The worker records what the in-process batched path records | `test_worker_equivalence.py` extended to `in_flight` > 1. `test_rollout_parallel_boundary.py` already checks that every keyword reaches every worker. |
| G7. The memo changes no token | Before the plan is final: a broader bitwise check than the prototype's 32 games (question 5); passed 2026-12-27, 2,064 games (design item 5). Committed: the encoder corpus's real decisions (about 10k) built with the memo on and off, using the current code (not a frozen copy, which would go stale at the first intended feature change); every row bitwise equal. G2 also covers it. |
| G8. Training sees the same distribution | By construction: the same pool weights (read from disk, as today), the same 96 games a round, the same weights a round, the same attribution code. Checked by an A/B pair (below). |
| Planted bugs | `mutations.py` entries, each of which a test must catch: rows misaligned after grouping; a shared agent across games; one game's random stream used for another; an unpadded record window; the pairing choice read from the shared dict; a row-memo key missing one argument (question 5). |

## Steps

| # | Step | Gate |
|---|---|---|
| 0 | Record G2's games; re-run `profile_games.py` three times on a quiet machine (today's numbers were taken under load) | records saved |
| 1 | Refactor only: `_GameRun`, the decision split, the per-game pairing choice | G2 identical; agent-pipeline and training components pass; pins unchanged |
| 2 | The batched collector, the memory stacking, shadow mode | G4, G5, G6, the mutations |
| 3 | Plumbing, metrics field, README | `test_training_configs.py`, `test_rollout_parallel_boundary.py`, pins (sign-off) |
| 4 | The off-battlefield row memo | G7, G2 still identical, encoder suite |
| 5 | Calibrate `n_workers` x `collect_in_flight` (6x16, 8x12, 10x10, 12x8) on throwaway leagues in `archive/`, 20 iterations each, once with baseline networks and once with memory networks (question 9) | the lowest summed time across both kinds, with CPU and memory headroom; fixed for the whole next batch |
| 6 | A/B: two 5k-games-per-deck runs of the v2 recipe, `collect_in_flight` 1 against the calibrated value, otherwise identical | The strength score (SS, `compare_arms.py`'s head-to-head score) between the two at 5k within 46 to 54%; a failure triggers one rerun of the pair before anything is concluded (question 8). Training metrics (KL, entropy, explained variance, episode lengths, buffer sizes) compared between the two arms, iteration by iteration, not against the v2 baselines (the mulligan fix changed the code since). This catches a gross error; G4 and G5 are the proof. |

**Cost.** Steps 0 to 4: 2 to 3 days of work. Steps 5 and 6: about 4 hours of machine time (calibration on both
network kinds about 2 hours, the A/B pair about 1.5 hours, its evaluation about 20 minutes; a rerun of the pair if
it fails, question 8, about 2 hours more).

**Step 0 results (2026-12-27, on today's code: the mulligan fix applied, uncommitted).** Kept, gitignored, in
`archive/p7_gates/`.
- **G2's recordings** (`g2_record.py`, `g2_before_a/`): 6 cases, 432 games and 8 collected league rounds of 24 games.
  Recorded twice in separate processes at once: bitwise identical in every field, and every field's hash differs
  from game to game, so a change to any game shows. The first try differed only in event logs, only in games with
  dmir_terror: `_sanitize_events` writes a stack entry's resolve closure as its repr, memory address included, and
  the address differs per process. The gate's event hash now drops the address and keeps the function's name. The
  sanitizer itself is unchanged (it feeds only replays and probes; writing the name instead of the repr is a one-line
  fix for later). A full recording takes about 3 minutes, 12 processes at once.
- **`profile_games.py` on a quiet machine** (`profile_before/`, `--games 3 --seed 0`, 48 seeded games, the same
  games in every run):

  | | baseline nets (`small_v2`) | memory nets (`small_v2_mem`) |
  |---|---|---|
  | wall time per game, 3 runs | 0.615, 0.508, 0.519 s | 0.730, 0.755, 0.753 s |
  | ms per decision | 1.504, 1.245, 1.271 | 1.599, 1.653, 1.648 |
  | decision-step share | 94.5 to 94.7% | 92.2% |
  | decisions a game (forced share) | 386.1 (65.5%) | 421.3 (65.6%) |
  | recorded transitions a game | 133.2 | 145.1 |

  The first baseline run is 19% slower than the other two, with no other process running; its cause is not known
  (it ran first, right after the 12 recording processes ended). The memory runs agree within 3.4%. The shares match
  the under-load ones above to within a point (94.6 against 95.5%, 92.2 against 93.2%). Every gain is to be measured
  against a baseline taken in the same sitting, alternating, not against these absolute times.

**Step 1 results (2026-12-27).** Refactor only, as built:
- `rl/training/train.py`: `_GameRun` holds one game of `collect_rollout`, from its layout to the terminal flush.
  `start(rng, ...)` makes the game's own draws after the pairing's (starting player, then the stratify roll) and
  returns `run_multiplayer_game`'s arguments; `choose_action` is `before_decision` (the turn guard, the pool reading),
  the agent's decision and `after_decision` (its recording); `on_single_pip_burn` and `finish` as before.
  `collect_rollout` keeps its signature, its draw order and its output.
- The per-game pairing choice: `_make_league_pairing` returns the game's choice as the layout's optional fifth
  element, a new dict per game; `_GameRun.finish` stamps it onto the game's state as `state.pairing_choice`, beside
  `state.mulligan_stratified`, and `collect_rollout_league`'s `on_game_end` reads it there. The shared `choice_sink`
  is gone (hazard 2).
- `rl/decision/agent.py`: `_seat_step` is gone. `_build_decision` prepares (a forced move returns there), `_forward`
  runs the network and masks, `_finish` samples or argmaxes and builds the entry. `SeatAgent.decide` is `begin`
  (pregame, forced, or a `PendingDecision` with the seat's recurrent inputs and record read) plus `_forward` plus
  `complete`.
- Gate: G2 identical in every field of all 6 cases; the agent-pipeline component (51 tests, pins included), the
  training component and the training integration tests (61) pass; the unit tests pass but for D-72's test, which
  fails by design. Every planted bug anchored in the two files still matches its text once.

**Step 2 results (2026-12-27).** The batched collector, as built:
- `rl/decision/agent.py`: `_forward(net, steps, device)` runs any number of one network's `PendingDecision`s as one
  batch and returns each row cut back to the width a batch of one has. Helpers stack the rows' recurrent states
  (`None` while every row is fresh), previous pointers (`None` while no row has one) and records (`_stack_records`: k
  and v zero-padded to the longest window, which each row's `hi` masks out). One row builds exactly the tensors it
  built before. `SeatAgent.decide` is `begin`, `_forward(net, [step])`, `complete`.
- `rl/training/batched.py` (new): `collect_rollout_batched`, `Shadow` (G4's check) and `ALLOWANCE` = 1e-5, the one
  place the owner's limit lives. Games are refilled up to `in_flight`, grouped by network, finished in game order
  through `_GameRun.finish`. Each game gets two seeds drawn up front (its `random.Random`, its torch generator state,
  swapped in around everything it does) and its own copies of its agents (hazard 1). A pairing that hands back
  anything but a plain `SeatAgent` is refused. The copies share the mulligan decider: `MulliganNet` and `AlwaysKeep`
  hold no per-game state (`RandomMulligan`'s rng would be shared; training never uses it).
- `collect_rollout_league(..., in_flight=1)`: 1 is `collect_rollout`, unchanged; above 1 the batched collector, and
  `game_logs` is refused. `rollout_parallel` carries `in_flight` through `submit_league_rollout`, the worker and
  `collect_rollout_league_parallel`.
- G2: identical in every field of all 6 cases.
- G4 (`analysis/eval/batched_check.py`, `archive/p7_gates/g4/`): each training deck of `small_v2` and `small_v2_mem`
  collected 500 games as training does (live nets against the league pool, snapshots at rate 0.15 under PFSP,
  `deploy_reward_v6`, sampled, 16 in flight), every batched row recomputed through the batch of one. 4,000 games,
  564,682 decisions, 487,714 of them in batches of 2 or more: 0 problems. Worst differences: logits 8.6e-6, value
  5.8e-7, recurrent state 2.3e-6. 52 near ties: the greedy pick differs, with the top two logits within 1e-5. **The
  worst logit is 86% of the allowance**, above planning's 4.8e-6 (5,356 decisions in batches of 16 only); within the
  limit, and so not brought back to the owner, but the margin is thin: a different CPU or torch build should be
  re-measured with this script before it trains.
- G5 (`tests/component/agent_pipeline/test_batched.py`, 10 tests): on networks built from seeds, the same per-game
  seeds through `collect_rollout` one game at a time and through the batched collector. At K = 1 every buffer field
  and mulligan transition is bitwise equal; at 4 and 16, actions, rewards, done flags, tokens, scalars, masks, record
  tapes and mulligan transitions equal, log-probabilities and values within the allowance. Sampled and greedy,
  baseline and memory networks, `deploy_reward_v6`. No game diverged in these cases. League collection (live and
  snapshot opponents, a fresh pool per round as a worker's, stratified hands): the same buffers and the same
  outcomes, game for game, at K = 2, 4 and 16 (1 is `collect_rollout` itself), which covers both hazards.
- G6: `test_worker_equivalence.py` at 3 games in flight (5 games) and through submit and gather at 2.
- The planted bugs: 9 new ones, all caught. A batch's rows handed back reversed; games sharing one agent; one game
  using another's random stream; a short record window padded in front; every row given the first row's next hidden
  state; the pairing choice one shared dict; games finished out of order; the batched league collection dropping
  the stratified hands; the worker ignoring `in_flight`. Mutation 37's anchor moved with the new keyword and it is
  still caught. They were run on a frozen copy of `src/` against the three test files that guard the batched path,
  so a catch there is a catch by the full sweep too. The row-memo bug is step 4's.
- Tests: the agent-pipeline component (63), the training component and integration tests (61) pass; the unit tests
  pass but for D-72's test, which fails by design.

**Step 3 results (2026-12-27).** The plumbing, as built:
- `collect_in_flight` (default 1): a config key both launchers read (`run_league.py` from its run config,
  `run_training_pipeline.py` from its config; `run_lr_decay.py` hands its config to both, so it needs no change), and
  `--collect-in-flight` on `run_league.py` (`league_cli_spec.py`). `_run_session(collect_in_flight=1)` puts it in
  the session context, and every league collection call takes it: in process, through the worker pool, and the
  overlapped submit. Above 1, `_run_session` refuses a logged session and a matchup (both play one game at a time);
  `run_league.py` turns it back to 1 for `--matchup` and `--log`, with a note. Not wired:
  `analysis/eval/run_best_response.py`, which keeps the default.
- `session_start` records it (`metrics.KINDS`, the README's metrics reference). `pins.json` regenerated under the
  owner's sign-off (question 7): the diff is that one field and nothing else.
- Tests: `test_training_configs.py` (the range, the flag), `test_run_training_pipeline.py` (the default and the
  pass-through), `test_run_session_modes.py` (a session with games in flight trains on all three collection paths
  and records it; every collection call gets the setting; the refusals). Two planted bugs, both caught: the
  in-process path dropping the setting, `session_start` not recording it. `test_run_session_modes.py` is now swept
  with the agent-pipeline component.

**Step 4 results (2026-12-27).** The memo, as built:
- `rl/model/features.py`: `_OFF_BATTLEFIELD_ROWS`, keyed on the name, zone and side and the six flags (both
  targeted-by flags, the cost-reduction delta, the three revealed flags). `_token_row` hands out a copy of the memo's
  row; a battlefield row is always built (`_build_token_row`, the old body). Setting the dict to `None` turns the
  memo off.
- G7, committed: `support/corpus.py` builds every captured decision's token set a second time with the memo off, and
  `test_l1_oracle.py` requires the two bitwise equal (card index, rows, order) on every decision of the corpus. The
  memo then holds rows from the corpus's earlier decisions and games. A unit test in `test_features.py` varies each
  key argument alone after the base row is memoized, and checks that callers get copies.
- G2: identical in every field of all 6 cases. The encoder suite passes (1,027 tests); the encoder golden is
  unchanged.
- The planted bugs: 5, all caught (the key without the revealed-disposed flag, without the cost-reduction delta,
  without the side; the memo's own row handed out; battlefield rows memoized too).
- The sweep harness: `tests/support/mutation_sweep.py` now leaves out deviation tests (`-m "not deviation"`). D-72's
  test sits in `test_features.py`, on the encoder sweep's path, and fails by design, so before this every encoder
  mutation would have counted as caught. With it left out, the encoder sweep's baseline still fails, for a reason that predates
  P7: the sweep's smaller corpus (`ENV`'s five decks, set 2026-11-12 with the coverage gate) no longer reaches
  `revealed_kept`, so `test_l1_oracle.py`'s coverage gate fails on the unmutated code. The owner disabled that gate
  under the sweep's corpus on 2026-12-27, a known deviation of the harness to revisit (`ROADMAP.md`, Not
  scheduled); step 4's planted bugs were caught by named tests in `test_features.py`, which run before that gate.
- Its gain alone was measured with step 5 (below).

**Step 5 results (2026-12-27).** Calibration on fresh leagues of the v2 recipe (`archive/p7_calib/`, gitignored), 20
iterations each, lean (`overlap_collect` on), one cell at a time on an otherwise idle machine. Times in seconds:

| Workers x in flight | Baseline: session (collect, update) | Memory: session (collect, update) | Summed | Least free memory, baseline / memory |
|---|---|---|---|---|
| 6 x 16 | 934 (418, 512) | 1,321 (570, 747) | 2,255 | 10.7 / 11.0 GB |
| 8 x 12 | 885 (310, 572) | 1,302 (443, 855) | 2,187 | 10.2 / 8.0 GB |
| 10 x 10 | 948 (250, 695) | 1,301 (339, 958) | 2,249 | 8.0 / 9.0 GB |
| 12 x 8 | 897 (141, 753) | 1,174 (201, 969) | **2,071** | 10.0 / 9.2 GB |

- **Chosen: 12 workers, 8 games in flight**, the lowest summed time (question 9), fixed for the whole next batch.
  Every cell left at least 7.9 GB free.
- **More workers trade collection for update.** Collection falls from 418 to 141 s (baseline) as workers rise, but the
  update, which overlaps the next collection, slows from 512 to 753 s: the workers and the update share 6 cores (12
  threads). For baseline networks 8 x 12 is 1.3% faster than 12 x 8; for memory networks 12 x 8 is 10% faster than any
  other setting, which decides the sum.
- **A first try was discarded.** It branched the trained leagues; question 9 implies fresh networks, so it was stopped
  and restarted on fresh ones (`leagues/v2_6x16` is the stopped branch, not a result).
- **The memo's gain alone** (the same sitting, memo on and off alternating, 48 seeded games, identical decisions):
  9.4% of game time with baseline networks (0.491 to 0.445 s a game), 6.9% with memory networks (0.707 to 0.658 s).
- The whole speedup over one game at a time is measured by step 6's two arms, which differ only in it.

**Step 6 results (2026-12-27).** Two fresh leagues of the v2 recipe, unseeded like the baselines, 52 iterations
(4,992 games per deck), lean, 12 workers in both, one at a time on an otherwise idle machine: `seq` with 1 game in
flight, `bat` with 8 (`archive/p7_ab/`, gitignored: `ab.py`, the logs, `results.jsonl`, `eval_p1.json`,
`metrics_p1.txt`).
- **SS (bat against seq, ids 23 to 25, 300 games a deck and id): 53.5% [51.8, 55.1], inside 46 to 54%: passed**,
  no rerun. By deck (each a mirror): dmir_terror 73.9%, elves 31.9%, mono_red_rally 54.3%, rakdos_madness 53.8%.
- **Wall time: 2,944 s against 1,743 s, 1.69 times faster.** Collection's exposed time (beyond the update it overlaps)
  fell from 724 to 204 s. The update fell from 2,204 to 1,525 s: it shares the cores with the next round's
  collection, which now ends sooner.
- **Training metrics, bat over seq, means of 208 updates each:** KL 1.07, entropy 0.99, explained variance 1.01, clip
  fraction 1.02, value loss 0.91, transitions per game (episode length, and with it buffer size) 0.91. No gross
  error: no field is off from the first iterations, and the arms are unseeded, so their first rounds differ already
  (dmir_terror's first round, 182 against 110 transitions per game). By deck, episode lengths are 0.92, 0.77, 1.03
  and 0.97. Elves' gap opened during training (about 0.87 in the first 16 iterations, about 0.65 in the last 20) and
  goes with its mirror score: bat's elves learned a different, weaker line. G4 and G5 are the proof of equivalence;
  this pair was a smoke test. The owner, 2026-12-27: resolved; the per-deck gaps are randomness this early in
  training, and the pooled score near 50% is what matters.
- **Extrapolated:** 10 times this run's iterations at its average pace is a 50k-games-per-deck run in about 4.8 h,
  against 8.75 h for `small_v2` (6 workers, one game at a time).

**Expected gain.**
- Batching alone, simulated on real rounds: 1.36 times faster collection.
- With the memo: about 1.5.
- The simulation's cost table does not include per-row Python the real collector keeps (buffer entry, executor, per-row
  sampling), so the projection is 1.4 to 1.55.
- For baseline networks the update stays hidden, so the whole run gains the same: a 50k-games-per-deck run goes from
  8.75 h to about 5.6 to 6.3 h.
- For memory networks on 10 workers the update caps the whole run at 1.85.
- R11's estimate of 1.5 to 2 was a hypothesis; this projection is measured and lower.
- Measured by step 6 (above): the whole run 1.69 times faster, above the projection. The projection took the update
  as hidden and unaffected; measured at 12 workers, it is most of the run's time and slows while collection shares its
  cores, so shorter collection speeds it up too (2,204 to 1,525 s).

## The equivalence allowance (owner, 2026-12-27)

**The batched path is not bitwise identical to the sequential path, and that is allowed, within these limits only.**
This is the standard every P7 test applies and the README will state.

- **Why bitwise is impossible.** A batched forward rounds differently from a batch-of-1 forward, even when no row is
  padded. Measured on `small_v2`'s live nets (this machine, torch 2.11.0):
  - batches of 2 to 8 decisions of the same token count: only 14 of 1,369 rows (1.0%) were bitwise equal to batch-of-1;
  - padded batches of 8: 7 of 1,408 rows (0.5%).
- **Must be exactly equal:** tokens, scalar features, legal masks (fixed and pointer), the legal action set; in a
  game, buffer actions, rewards and done flags.
- **May differ, by at most 1e-5 (absolute):** logits, the value, log-probabilities, each action's probability, the
  recurrent state. The measured worst cases (5,356 real decisions, batches of 16 against batch-of-1) were 4.8e-6,
  3.6e-7, (not measured separately), 8.3e-7 and 1.5e-6.
- **Whole games.** A game played batched must match the same game, on the same seeds, played alone. If it diverges,
  the divergence must start at a decision where it is explained: two top logits within 1e-5 (greedy), or a random draw
  within 1e-5 of a probability boundary (sampled). Every divergence is counted and reported; an unexplained one fails.
- **Where the limits live.** In code, the limits are named constants in one place, with a comment that cites this
  ruling and this section. If a different CPU or torch build moves the worst case past them, they are re-measured and
  brought back to the owner, never widened silently.
- **Considered and not chosen:**
  - a bitwise standard, possible only by not batching, which leaves P7 about 1.08 times faster;
  - a live check that recomputes a sample of real decisions in every run (it can be added later).

## Questions for the owner

1. **Scope.** Answered (owner, 2026-12-27): training's collection only. Evaluation, probes, replays, `--matchup` and P4
   stay on the unchanged sequential path. Evaluation is about 5% of an experiment's machine time, and it seeds one
   stream per chunk of games, so a batched path would deal different hands from the recorded evaluations.
2. **Equivalence standard.** Answered (owner, 2026-12-27): the rounding-level standard. See "The equivalence
   allowance" above.
3. **Per-game random streams.** Answered (owner, 2026-12-27): per-game streams, seeds drawn up front, the torch
   generator state swapped in around each game's work (design item 3). Not chosen: one shared stream per worker (no game
   could be replayed alone, so G5 could not run), and generators passed explicitly into the sampling calls (it edits
   sampling code the sequential path shares, and covers only the call sites changed).
4. **Memory networks.** Answered (owner, 2026-12-27): supported from the first cut. The next experiment on the roadmap
   (auxiliary targets) trains memory networks. The network already reads padded multi-episode records (`arch.py`'s
   per-row `lo`/`hi` mask, as the update does), and the stacking measured inside the allowance. Memory runs' own gain is
   unmeasured until step 5: their batched forward gains less (3.1 times at 16 rows, against 3.7) and their record read
   (9.6% of game time) is not batched. If the auxiliary targets' cheaper record reader changes `RecordMemory`, the
   stacking changes with it.
5. **The off-battlefield row memo.** Answered (owner, 2026-12-27): on every path, **on one condition: before the plan
   is final, a broader test than the prototype's 32 games must show bitwise-identical results** (owner: "do this
   later"). Passed 2026-12-27: 2,064 games identical, 0 mismatches in 9.48 million shadow-checked rows (design item 5). Its guard is a test on the current code, not a frozen copy of today's: the encoder corpus's real
   decisions built with the memo on and off, bitwise equal, plus a planted bug (a key missing one argument). Not chosen:
   the memo in the batched path only (the same change to `features.py`, two row paths to keep in agreement, no gain for
   evaluation), and no memo (it gives up the measured 8.6%).
6. **Opponent-grouped dispatch.** Answered (owner, 2026-12-27): deferred, decided after step 5 measures the real
   collector. Simulated gain about 3% of game time (forward work 52% to 46% at K = 16, 2.54 to 3.12 rows per call). It
   would move PFSP sampling into the main process, so if adopted it needs its own check: that the main process's pool at
   submit time (with `overlap_collect`) matches what the workers read from disk (not checked), and that grouping does not
   widen the load imbalance between workers (not simulated).
7. **The `session_start` field.** Answered (owner, 2026-12-27): add `collect_in_flight` to `session_start`, and the
   owner signs off on regenerating the `metrics_fields` section of `pins.json` when step 3 lands (one added name; no
   checkpoint pin moves; precedent `f871c34`). Readers treat a missing field as 1, today's path. Not chosen: recording
   it only in the config file, which a CLI override would leave disagreeing with what ran.
8. **The A/B check.** Answered (owner, 2026-12-27): a 5k pair from scratch, corrected (step 6 above). Its purpose is a
   smoke test of the whole pipeline; G4 and G5 are the proof. Two corrections to the first draft, both from evidence:
   - The training metrics are compared between the two arms, not against the v2 baselines' band: the mulligan fix
     changed the code since those runs (episode lengths depend on mulligans).
   - The SS band of 46 to 54% is noisy. Five same-recipe pairs from scratch deviated from 50% by a root mean square of
     3.7 points (R11, F8 and F9). At that spread a correct P7 lands outside the band about 28% of the time (arithmetic,
     assuming normal noise; the noise at 5k is not measured), so a failure triggers one rerun of the pair before anything
     is concluded.

   Not chosen: a 20k pair (about 6 hours; its sharper resolution rests on two pairs' gaps of 0.8 and 0.6 points), and
   folding the check into the next baseline pair, one sequential and one batched (a full-length read for 2.5 to 3
   hours more, but only after about 15 hours, and it confounds the pair's noise term N with any P7 effect).
9. **Worker count.** Answered (owner, 2026-12-27): step 5 calibrates on both network kinds, baseline and memory (the
   four settings each), and one setting, the lowest summed time across both kinds, is fixed for the whole next batch:
   both A/B arms, the baselines and the auxiliary-target arm, so iteration times stay comparable within the batch.
   Evidence that it matters: the memory runs averaged 74.7 s an iteration on 6 workers (run 1, iterations 56 to 519)
   and 60.0 s on 10 (run 2, all 520), from the queue log; the machine's other load was not recorded. Caveat: a setting
   chosen on fresh networks may not be the best late in a run (iteration time drifts with age: 80.5 s over run 1's
   first 52 iterations); the next baselines' per-iteration log shows it, and it can be revised between runs. Not
   chosen: baseline networks only (about 1 hour instead of 2, but it does not measure the kind the next experiment
   trains), and keeping 6 workers.
10. **Timing.** Answered (owner, 2026-12-27): all of P7 next, steps 0 to 6; all other work moves to a future session
    (the deviation batch with D-72, D-74, D-78, D-82, D-84, D-88, D-89, D-93 and the open rulings D-92 and D-94; the
    memory arm's write-up; the behavior probes on the leagues; the auxiliary targets' design). Nothing was running when
    it was decided (2026-12-27: the memory queue finished at 08:26, and no other process used the checkout).
    Consequences, recorded so they are not rediscovered:
    - Calibration (step 5) and the A/B (step 6) run on the code before the deviation fixes. They test the collector,
      not the rules.
    - The deviation batch may change card feature widths, after which no existing checkpoint loads (seen twice,
      2026-12-23 and 24), the tracked `reference_agents` included. So the committed P7 tests use networks built from
      seeds, which any engine loads; the trained reference agents are used only in the step gates, run now.
    - Any rules fix changes games, so G2's recorded games are a step gate, re-recorded if needed, not a committed
      golden.
