# Component: agent pipeline (training, league, evaluation numbers, checkpoints)

The non-engine, non-replay code that turns games into a trained policy and judges it. The owner's decisions the tests cite
as Q2 to Q6 are under Method notes.

**Contract.** (A) the PPO update's maths equals an independent reference; (B) what rollouts record is lossless, attributed to the
right seat and bucket, and legal under its own mask, in process and across the worker boundary; (C) the league pool weights and
books opponents correctly; (D) schedules are keyed on cumulative games, so a split run behaves as one (the mulligan nets' cadence is
session-local: Method notes); (E) rollback restores
exactly the named snapshot and a session killed at any checkpoint write resumes; (G) the statistics decisions rest on are right;
(H) configs and entry points are valid; (I) the loop measurably learns on a task with a known optimum.

## Where the tests are

| File | Establishes |
|---|---|
| `tests/unit/rl/training/test_ppo_math.py` | GAE vs the textbook recursion; clipped surrogate, value loss, entropy, k3 KL, clip fraction vs references on constructed batches; grad clipping; `target_kl` early stop; update-wide `*_mean` stats (Q5); an action its own mask forbids raises (Q6) |
| `tests/unit/rl/training/test_ppo_chunking.py` | the chunked update (`max_token_rows`): every episode in exactly one chunk within the budget; the accumulated gradient equals the single-pass gradient at any budget; the knob reaches `ppo_update` |
| `tests/unit/rl/training/test_ppo_padding.py` | padded steps never make an update non-finite (extreme padded logits, with and without chunking), change nothing the update learns, and stay out of the new `max_abs_log_ratio` (which covers every minibatch, epoch and chunk and keeps a collapsed real step finite) |
| `tests/unit/rl/training/test_rollout_parallel_boundary.py` | buffer round trip, identities dropped and only those, `_sanitize_events`, game split across workers, every keyword reaches every worker, `gather` merges nothing lost. |
| `test_worker_equivalence.py` | a game played by the worker equals the in-process game on the same weights and seed (real games, also through submit/gather), one game at a time and with games in flight |
| `test_batched.py` | P7's batched collector: a game played with 1, 4 or 16 in flight is the game played alone on the same per-game seeds (bitwise at 1; actions, rewards, tokens, masks, record tapes and mulligan picks equal and log-probabilities and values within 1e-5 at 4 and 16), sampled and greedy, baseline and memory networks, league collection against live and snapshot opponents with its outcomes; shadow mode finds every batched row within 1e-5; each game gets its own agents; the caller's torch stream is put back |
| `tests/unit/rl/decision/test_holds.py`, `test_holds_agent.py` | holds v2 (docs/experiments/2026-12-31_holds_v2.md): on scenario boards, the rows each window offers (at most one hold row; none in its own draw step or the opponent's end step), a hold passing every window, its main phases included, and lifting at a new stack item (anyone's, never at a resolution or an item it saw), at its target and at its own next turn, the combat check-in (first window of declare blockers, Pass illegal, the hold row keeps the hold), the choices; on real games, a hold network is two rows wider, rebuilds from its state_dict, starts with the hold rows copies of Pass's, plays a baseline's games decision for decision when it never holds, follows an independent restatement of the spec at every window (`tests/support/holds_trace.py`), forces Pass and a hold row only as Pass and a lone check-in hold row as the hold, moves the legal hold rows in one update; one hold per seat; the entropy correction equals log 2 minus the KL to the one-pass-row target |
| `test_rollout_invariants.py` | closed episodes, reward only at the terminal step, each seat paid for its own result, a timeout scores -1 for both seats (Q3), bucket routing, every action legal under its own mask, forced decisions not recorded |
| `test_learning_signal.py` | a bandit written into buffers: the loop finds the rewarded action, the critic learns the return, credit reaches a delayed reward; negative controls |
| `tests/unit/rl/league/test_pfsp_reference.py`, `test_schedules_properties.py`, `test_runner_helpers.py` | exact PFSP weight, sampling frequencies, key round trip, corrupt stats file fails loudly; snapshot cadence over any session split, mulligan flush cadence, schedules, `progress.json` bookkeeping, flush and snapshot helpers |
| `test_resume_rollback.py` | `run_rollback` exactness, reversibility, refusal and dry-run; a session killed at each checkpoint write leaves a resumable directory with `progress.json` never ahead |
| `tests/unit/rl/decision/test_agent_helpers.py`, `tests/unit/rl/model/test_mulligan_update_reference.py` | padded masks, Pass test, all-False failure; the mulligan REINFORCE step vs a reference |
| `tests/unit/evaluation/test_statistics_reference.py`, `test_history_probe.py` | Wilson, z, MDE, trend, verdicts vs scipy and by simulation (coverage, false-positive rate, power); the age ladder |
| `tests/unit/scripts/test_training_configs.py` | every key in every config is one a launcher reads; ranges; distinct leagues; the CLI spec |
| `test_metrics_schema.py` | a real session writes exactly the documented fields |
| `test_probe.py` | the policy-movement probe on real games: well-formed distributions, batching-independent, save/load, refuses a changed table, refuses a memory network (its decisions need the game record) |
| `test_memory_cache.py` | the memory arm's per-seat record cache equals a full recompute at every decision (atol 1e-5); each cache holds only its own seat's view; with an 8-event window, an event older than the window changes nothing and the oldest one inside it does |
| `tests/component/training/test_rollout_update_equivalence.py` (its own component; swept here too) | the update's recomputed policy equals the rollout's, memory networks included; the update reads each step's record window and nothing older |
| `tests/integration/rl_pipeline/test_rollout_parallel.py` (swept here too) | a parallel league rollout runs (a smoke test); a memory network's record tapes cross the worker boundary, one per episode |
| `tests/integration/rl_pipeline/test_run_session_modes.py` (swept here too, for P7's plumbing) | every session mode trains as documented; `collect_in_flight` reaches the collector on the in-process and worker paths, `session_start` records it, and a logged or matchup session refuses it above 1 |
| `test_record_switch.py` | a game keeps the engine's record (`record_log=[]`) exactly when one of its agents has memory; a memory agent given no record raises at its first real decision |
| `test_pins.py` | golden pins: network parameter names/shapes, checkpoint and snapshot keys, every metrics kind's fields (`pins.json`; **regeneration needs the owner's sign-off**) |
| `tests/unit/test_pipeline_ledger.py` | every public function/class of the pipeline is named by a test |

## Findings ledger (both fixed 2026-11-13)

- **AP-1** (fixed) `submit_league_rollout` shipped `v.cpu()`, which on a CPU run returns the SAME tensor, so the dict aliased the
  live weights. `ProcessPoolExecutor` pickles a task on a feeder thread after `submit()` returns, so with `overlap_collect` the
  pickle could see weights the concurrent PPO update had already moved. Now ships `v.detach().cpu().clone()`. Test:
  `test_the_shipped_weights_are_cpu_copies_of_the_live_weights_at_call_time` in `test_rollout_parallel_boundary.py`.
- **AP-2** (fixed) `evaluation.probe.record_probe_set`'s docstring called the set "a pure function of (agents, seed)"; the agents
  sample from torch's global generator, which `seed` does not touch. The docstring now says to seed torch. Test: `test_probe.py`.

## Method notes

Owner decisions of 2026-11-12: (Q2) a resumed run need only restore the saved state exactly (no bit-identical continuation);
(Q3) a horizon timeout scores -1 for both seats and is terminal for GAE (a timeout should never occur: decking is an instant
loss); (Q4) tests may use `scipy`; (Q5) `ppo_update` keeps its last-minibatch numbers and ADDS `*_mean` fields; (Q6) a stored
action its own mask forbids raises. Reference implementations
are written from the maths, not copied from the code under test; the independence limit (same author) is the usual one.
One schedule is session-local (`league_runner._mulligan_flush_due`): the mulligan nets step every `MULLIGAN_UPDATE_EVERY` = 8
iterations of a session and on its last, so nothing is dropped, and a split run has one session's mulligan steps only if each
part but the last is a multiple of 8 iterations long; the memory arm's gate runs 56 for this (coordinator, 2026-12-26, under
the owner's delegation).

**Cost.** ~6 min for the component plus the unit files it lists (`test_batched.py` about 1.5 of them). **Planted bugs.** `mutations.py`
(`python tests/support/mutation_sweep.py agent_pipeline`). **Not built / deferred.** A real `coverage` measurement (the package is
not installed; the ledger gate is a name-level floor), GPU parity, a rigged real-engine learning matchup (bandit only), analysis
scripts (out of scope).
