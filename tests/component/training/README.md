# Component: training (PPO update and rollout collection)

**Contract.** The update must optimise the policy that actually played: replaying a recorded rollout through `ppo_update`
reproduces the rollout's own log-probabilities (importance ratio exactly 1 at lr 0), for any minibatch grouping, including
the recurrent memory and the previous-pointer input, and for a memory encoder the game record: every step reads exactly
the window of its seat's record it read while playing.

Covered today: `test_rollout_update_equivalence.py`, for the baseline encoder and the memory encoder (the default window,
and `memory_events=8`, which slides in these short games), on the mean KL and on the worst single step's log-ratio (a
disagreement confined to a few late steps barely moves the mean). Three negative controls prove the measure notices a perturbed
encoder, a dropped previous-pointer input and a zeroed record. A chunked memory update (`max_token_rows`) pairs each
episode with its own tape. The window test (the update half of the record cache's, on the cached half's case,
`agent_pipeline/test_memory_cache.py`'s `_window_case`): a record event older than a step's window, and later than an
earlier step's decision, leaves the update unchanged to float rounding; one inside the window does not. A memory update
refuses a buffer without each transition's tape, or with two tapes in one episode.

**Cost.** ~70 seconds. **Planted bugs.** The previous-pointer and encoder mutations in `component/encoder/mutations.py` exercise it, and so
do the memory-replay ones (`rl/training/ppo.py`) in `component/agent_pipeline/mutations.py`.

**Gaps.** Closed 2026-11-12: GAE, advantage normalisation, the loss terms, reward attribution and episode segmentation are now
tested in the [`agent_pipeline`](../agent_pipeline/README.md) component and its unit files; this one stays the
rollout/update equivalence check.
