# Methodology Review of the League Training Pipeline

### Findings from the 2026-11 experiment series, a comparison with the literature, and a ranked plan to increase agent playing strength

| | |
|---|---|
| **Status** | Draft for owner review. Nothing in this document authorizes a run; every proposal awaits owner approval. |
| **Date** | 2026-11-18; Phase 1 results (sections 7 and 9.2) the second decay branch (section 9.3) and the launch of Phase 2 (section 9.4) added 2026-11-19, with its early read and its results (9.4), and the registration of Phase 2b (9.5), added 2026-11-20, with its early read and its result (9.5), and the registration of Phase 2c (9.6), added 2026-11-21, with its result (9.6) added 2026-11-22 |
| **Scope** | The PPO self-play league in `src/rl/`, as run on the 4-deck league (`rakdos_madness`, `dmir_terror`, `elves`, `mono_red_rally`) |
| **Prepared by** | Claude (AI assistant), at the owner's request |
| **Companion documents** | [TRAINING_IMPROVEMENT_PLAN.md](TRAINING_IMPROVEMENT_PLAN.md) (plan and arm log; **not yet updated** with the results below), [OVERLAP_AB_RESULTS.md](OVERLAP_AB_RESULTS.md) |
| **Evidence tags** | **[M]** measured in this repository. **[L]** reported in the literature (how each source was read is stated in Appendix H). **[H]** hypothesis, not tested. **[P]** proposal. |

---

## Contents

1. Executive summary
2. Background: the system, the constraints and the evaluation protocol
3. Experiment record, 2026-11-10 to 2026-11-18
4. Diagnostics performed for this review
5. Analysis
6. Comparison with the literature
7. Options catalogue
8. Experimental standards
9. Roadmap
10. Limitations and threats to validity
11. Decisions requested
- Appendices A to H: configuration reference, result tables, unit-health tables, optimization metrics, profile data, reproduction notes, glossary, bibliography

---

## 1. Executive summary

### 1.1 Purpose

In November 2026 the baseline league stopped improving against its own past, and a network five times larger, trained with the baseline's settings, finished far weaker than the baseline. This document records what was run, what was measured in the review that followed, how the pipeline compares with published practice, and which changes are most likely to raise playing strength, together with the experiments that would test each.

### 1.2 Principal findings

| # | Finding | Tag |
|---|---|---|
| F1 | **The larger-network experiment (arm A) did not test capacity.** Arm A (1.745M parameters per deck net, against 0.373M) lost to the baseline at every matched age: 42.5% at 20k, 38.6% at 30k, 37.0% at 40k and 27.9% at 50k games per deck in same-deck mirror matches (22.8% against the baseline's 99.8k snapshot). The run was unstable from its first 5,000 games: update size (mean KL per update) 2 to 3 times the baseline's, 43% of the last encoder layer's feed-forward units already near-inactive (baseline 2%), 17% of trunk units saturated (baseline 1%), explained variance 0.56 against 0.74. It exercised a learning-rate setting on a wider network. Whether capacity limits the agents is still unknown. | [M] |
| F2 | **The baseline has plateaued against its own past.** The second 50k games gained at most 3 points pooled (52.8% for the 99.8k snapshot against the 49.9k snapshot). The gain is concentrated in one deck (`rakdos_madness`, 55% to 64%); `mono_red_rally` stayed below 50%. | [M] |
| F3 | **Three properties of the baseline could each limit it:** a flat learning rate (2e-4), a critic whose explained variance has been flat at about 0.85 since 10k games, and encoder feed-forward units that go inactive with age (last layer: 2% at 5k, 36% at 100k). Only the first has direct experimental support (the from-scratch lr-decay arm scored 57.8% against the control at 50k, one seed; two decay branches from 100k scored 53.2% and 50.4% against one constant-lr control at +20k, sections 9.2 and 9.3). Per-deck inactivity does not line up with per-deck progress (n = 4), so the plasticity explanation is open. | [M], [H] |
| F4 | **Averaging the weights of the last 8 or 24 snapshots gives nothing** (48.9% and 50.2% against the last snapshot). | [M] |
| F5 | **The pipeline works at a small scale.** The 100k run recorded about 6.2 x 10^7 decisions across four networks, with about 2.5k own transitions per update. Published systems used 10^9 steps for one network (PerfectDou) or batches of about 2M frames (OpenAI Five). Each deck's network learns card semantics from only its own quarter of the data. | [M], [L] |
| F6 | **The harness, not the rules engine, limits throughput.** The agent's decision step is 95% of game time (observation building about 43%, network at batch size 1 about 40%, engine under 5%). The 60% of decisions that are forced are already skipped. | [M] |
| F7 | **The literature supports PPO self-play for imperfect-information games** and points to specific gaps here: a critic that uses privileged information, with advantages recomputed in the learner (PerfectDou, Suphx, asymmetric actor-critic theory); width-aware learning rates; plasticity maintenance; parameter sharing across roles (OpenAI Five). | [L] |
| F8 | **Single-seed differences below about 5 points cannot be read.** Three comparisons of identically configured runs against the baseline (two different control runs) gave 45.9%, 49.2% and 45.0%, with per-deck values from 39.7% to 59.2%. | [M] |
| F9 | **Infrastructure changes of this period were validated:** the chunked PPO update (memory bounded at 1.6 GB peak, update at most 54% of iteration time, no loss of strength: 53.3% and 53.8% at 20k), the engine game-end fix, and the CUDA cache release after each update. | [M] |
| F10 | **Phase 1 (branches from the 100k checkpoint, finished 2026-11-19).** Continued constant-lr training gained 2.6 points per 20k games (52.6% [51.0, 54.2] against the 100k snapshot). Learning-rate decay beat that constant-lr control, 53.2% [51.6, 54.8], with all four decks above 50% (one seed: a lead, as registered). A second decay branch did not confirm it: 50.4% [48.7, 52.0] against the same control, which the rule registered for it classes as inconclusive (section 9.3); the two decay branches differ from each other by 2.2 points (47.8% [46.1, 49.4]), the first measurement of branch-to-branch noise. One reset of inactive units did not help (48.1% [46.5, 49.7] against the control). The learned mulligan is worth the same as a fixed rule (50.5% [47.7, 53.3]). Neither wider-network gate passed: lowering the learning rate to 1e-4 or 5e-5 fixed the update size and trunk saturation but not the inactive-unit fraction (19.9%, 16.9%) or explained variance (0.59, 0.58 averaged over 0 to 5k). | [M] |
| F11 | **Phase 2 (combined recipe from scratch, finished 2026-11-20): supported by its registered rule, narrowly.** The v2 recipe (lr decayed 2e-4 to 2e-5, gamma 1 with lambda 0.97, 96 games per deck per iteration) scored S = 54.9% [54.1, 55.7] pooled over two v2 runs against two baseline-recipe runs at 20k games per deck (n = 14,400; the four pairings 54.3% to 55.8%); rakdos_madness 59.7%, elves 57.4%, dmir_terror 53.2%, mono_red_rally 49.4%. Margins were thin (0.9 points over the threshold, three decks of four, two runs per arm). v2 also beat three older baseline-recipe runs (53.3% to 59.6%) and was ahead at 10k (52.3% [50.9, 53.7]); against the old baseline run's later snapshots it closes about 60% of the baseline recipe's gap to the 50k snapshot and about 30% of its gap to the 100k snapshot, reaching neither. The early read against that old run overstated v2 by about 4 points. Which of the three changes carries the gain is unknown. | [M] |
| F12 | **Phase 2b (the v2 recipe at 50k games per deck, finished 2026-11-21): confirmed by its registered rule.** Two new v2 runs from scratch (decay stretched to 50k) against the two Phase 2 baseline-recipe runs continued from 20k to 50k, at matched age: S50 = 56.7% [55.9, 57.5] (n = 14,400; the four pairings 52.9% to 59.0%; elves 62.1%, mono_red_rally 56.7%, rakdos_madness 56.7%, dmir_terror 51.4%, all four decks above 50%). The lead is there at every checkpoint (pooled 56.1% at 20k, 57.7% at 30k, 58.9% at 40k), and the v2 runs at 50k stand level with the old baseline run's 100k snapshot (47.3% and 51.4%) where the continued controls are about 6 points short of it (41.8% and 44.0%). The early read's smaller lead over the old run was that run gaining on the controls (they beat it at 20k, 53.2% and 54.8%, and lose to it at 50k, 45.1% and 49.7%), not v2 losing ground. Limits: the controls are the Phase 2 runs, so the 20k and 50k readings share them; two runs per arm; the bundle is not split; mirror matches only. | [M] |
| F13 | **Phase 2c (one long v2 run to 100k games per deck, finished 2026-11-22): v2 keeps gaining, by its registered rule.** One v2 run from scratch (decay stretched over 100k) against the two Phase 2b v2 runs at 50k: G = 57.5% [56.4, 58.7] (n = 7,200; the two pairings 59.3% and 55.8%; dmir_terror 64.9%, rakdos_madness 56.6%, mono_red_rally 55.4%, elves 53.2%, all four decks above 50%). The same run scores 58.2% against its own 50k snapshots (all four decks above 54%, mono_red_rally included), where the baseline run's second doubling scored 52.8% (F2), and 59.1% against the old baseline run's 100k snapshot, which the 50k v2 runs stood level with (47.3% and 51.4%). Its curve against that snapshot rises from 39% at 30k games to 61% at 80k and shows no gain over the last 20k games (61.5%, 61.3%, 59.1%; learning rate 5.6e-5 falling to 2e-5), which one run cannot read as a plateau or as a slow rise. At 50k, with the learning rate still at 1.1e-4, it stands about level with the two runs that had decayed by then (49.7% and 47.8%), so most of G is the second 50k games, not the end of the decay. Limits: one run (the standard deviation of G from run noise alone is about 3.7 points; a score this high arises with no gain about 1 time in 45), a 50k side of two runs, the bundle not split, mirror matches on four decks only. | [M] |

### 1.3 Principal recommendation

Do not repeat "same settings, larger network". Test, in this order:

1. **Cheap branches from the 100k checkpoint** (Phase 1): a constant-learning-rate control, a learning-rate decay, and a reset of inactive units, 20k games per deck each. Alongside them, 5k-game health gates that look for a learning rate at which the wider network trains healthily. *Update 2026-11-19: done. Learning-rate decay was a lead that a second seed did not confirm (sections 9.2 and 9.3), the reset is not a lead, and neither wider-network gate passed (section 9.2).*
2. **A combined recipe from scratch with two seeds** (Phase 2): learning-rate decay, gamma 1 with lambda 0.97, and a larger games-per-iteration. *Update 2026-11-20: done; supported by its registered rule, narrowly: 54.9% pooled against the baseline recipe at 20k games per deck (section 9.4, F11). Its confirmation at 50k games per deck was registered and launched the same day (section 9.5) and finished on 2026-11-21: confirmed, S50 = 56.7% (F12). A long v2 run to 100k games per deck, to see whether v2 keeps gaining beyond 50k, was registered and launched the same day (section 9.6) and finished on 2026-11-22: v2 keeps gaining, G = 57.5% (F13).*
3. **Two structural projects** (Phase 3): a critic that sees hidden information, with advantages recomputed each pass and a hidden-hand auxiliary head; then one deck-conditioned network shared across the four decks. *Update 2026-11-18: the first failed its step-0 test (O5); the second's step-0 transfer test gave a moderate result that faded by 10k games (O6): neither structural project is supported.*
4. **Capacity, throughput and search** (Phase 4), only once the above have settled what the bottleneck is.

### 1.4 Decisions requested

See section 11.

---

## 2. Background

### 2.1 The system under study

**Game and engine.** A rules-faithful Magic: The Gathering engine (git submodule `engine/`) plays 60-card Pauper decks. Games are capped at 120 turns. The league has four decks and a 155-entry card vocabulary (index 0 is padding). A game ends when the effect that took a life total to 0 finishes; one effect taking both players to 0 or below is a draw (owner-authorized simplification, 2026-11-16).

**Agents.** Each deck owns one network ([deck.py](../src/rl/model/deck.py), [arch.py](../src/rl/model/arch.py)). It consists of:

- a card-identity embedding plus a 300-dimensional per-token feature row (244 static features, the rest dynamic state), over public zones and the agent's own hand; the opponent's hand and both libraries are hidden and appear only as counts;
- a Set Transformer encoder (pre-norm, ReLU feed-forward, no dropout, no final layer norm) with two attention-pooling heads (own side, opposing side) whose outputs are concatenated with a sum-pool;
- a 70-dimensional vector of scalar features (life, turn, phase, exact zone counts and similar);
- a two-layer tanh trunk, with the opposing-side summary conditioning it through FiLM;
- a GRU over the agent's own decisions, with the previous action and the previous pointer pick embedded as input;
- three heads on the GRU output: a critic, a fixed per-deck action table (121 to 126 entries) and a pointer head that scores board tokens. Fixed and pointer actions share one softmax. A decision with a single legal action is taken without a forward pass and is not recorded.

| | Baseline | Arm A (larger) |
|---|---|---|
| d_model / encoder layers / heads / FFN width | 64 / 2 / 4 / 128 | 128 / 4 / 8 / 512 |
| Trunk widths | 128, 128 | 256, 256 |
| Parameters per deck net | 372,298 to 373,023 | 1,744,266 to 1,745,631 |
| of which encoder | 133,632 | 1,000,192 |

A separate mulligan network per deck (keep or mulligan, and which cards to bottom) is trained by REINFORCE on a plus or minus 1 outcome reward. It reads the deck network's encoder without training it, and is updated every 8 iterations.

**Training loop** ([league_runner.py](../src/rl/league/league_runner.py), [ppo.py](../src/rl/training/ppo.py), [train.py](../src/rl/training/train.py)). One iteration runs a round for each of the four decks. A round plays 24 games with that deck as the training deck, so an iteration plays 96 games. In each game the opponent is chosen by prioritized fictitious self-play (PFSP): first a deck, weighted by 0.1 + (1 - win rate)^0.5 from the training deck's own tallies, then with probability 0.15 a frozen past snapshot of that deck instead of its live network. Snapshots are taken every 192 games per deck (snapshot id k is taken at (k + 1) x 192 games), with a window of 32 per deck and the rest archived.

After a round, PPO updates the training deck's network on its own transitions and also every live opponent network on that opponent's transitions ("salvaged" transitions, about 1.2k per round). Frozen snapshots record nothing. Rollouts run on CPU worker processes (6 by the owner's budget); updates run on the GPU, overlapped with the next round's collection, so a round collects from weights one update old.

**PPO settings** (Appendix A has the full list). Adam with a flat learning rate of 2e-4; gamma 0.99, lambda 0.95; clip 0.2; value coefficient 0.5; gradient-norm clip 0.5; 4 epochs with an early stop when the epoch's mean KL exceeds 0.03; minibatches of whole episodes (4, then 8, then 16 episodes, doubling at 8,333 and 16,667 games per deck); entropy coefficient annealed from 0.02 to 0.005 over 50k games and then held. Advantages are normalized over the buffer. There is no value clipping. The critic shares the whole network with the policy. Advantages are computed once per update from the values recorded during the rollout.

**Reward** ([rewards.py](../src/rl/rewards.py), `deploy_reward_v6`). Terminal plus or minus 1 (a no-winner game or a draw scores -1 for each seat) plus a dense "mana burn" penalty charged only to the winning seat (Hill curve, weight 0.5, cap 1.5), so the worst win scores -0.5 and every loss -1.

### 2.2 Constraints and rulings in force

| Constraint | Source |
|---|---|
| Game behavior must be faithful to the real rules; any deviation needs an explicit, marked owner authorization. This covers any engine change that search or state cloning would require. | CLAUDE.md |
| Training uses 6 CPU workers. | Owner, reinstated 2026-11-16 |
| **Auto-payment of mana is not allowed.** Payment choices stay with the agent; options that remove them are excluded. | Owner, 2026-11-18 |
| The webapp repository is not modified or pushed. | Owner (standing instruction) |
| Baseline data trained before the engine game-end fix is not rolled back. | Owner, 2026-11-16 |
| Regenerating a pin or golden file needs sign-off. | Standing |
| Comments and README must match the code after any change. | CLAUDE.md |
| The 11-deck `main_league.json` is left alone until the methodology testing is finished; the larger leagues are looked at again then. | Owner, 2026-11-21 |

### 2.3 Evaluation protocol

Strength is measured by [compare_arms.py](../src/analysis/eval/compare_arms.py). For each deck, arm A's snapshot plays arm B's snapshot **of the same deck** (a mirror match), so the result isolates policy quality from deck strength. Play is greedy (argmax) with paired seeds, so both variants face the same shuffles and coin flips. The score is (wins + 0.5 x ties) / games, with Wilson 95% intervals that treat games as independent. Typical samples are 300 games per deck per snapshot id and three ids per comparison (n = 3,600 pooled). Snapshot id k corresponds to (k + 1) x 192 games per deck.

**Noise.** The Wilson interval ignores run-to-run variation, which dominates (Finding F8). Every comparison in this document should be read with a band of about plus or minus 5 points around 50% for "no difference" unless stated otherwise.

---

## 3. Experiment record, 2026-11-10 to 2026-11-18

### 3.1 Chronology

| Date | Event |
|---|---|
| 2026-11-10 to 11-11 | `small_baseline`: from scratch to 50,016 games per deck. |
| By 2026-11-12 | 25k-game arms `small_control` and `small_lrdecay` (lr 2e-4 to 2e-5 over 25k) read out. |
| 2026-11-13 to 11-15 | 50k-game arms `small_control50k`, `small_gamma1` (gamma 1.0, lambda 0.97), `small_lrdecay50k` (lr 2e-4 to 2e-5 over 50k). Ten workers, unseeded, with a training-league twin and history checks. |
| 2026-11-14 | The CUDA allocator cache is released after every update (iterations had slowed from about 17 s to 140 to 250 s when the Windows driver spilled GPU memory into system RAM). |
| 2026-11-16 | Baseline continuation to 100k begins (6 workers). Engine game-end defect found and fixed (about 14% of games had decisions requested after a life total reached 0, about 0.4% of decisions). Chunked PPO update built and validated (section 3.3). Baseline paused at 56,640 games per deck, resumed after the merge to `main`. |
| 2026-11-17 | Baseline reaches 100,008 games per deck. Plateau ladder measured. Arm A launched at 12:14. |
| 2026-11-18 | Arm A reaches 50,016 games per deck; the readings in section 3.5; this review. |
| 2026-11-18 (afternoon) | Step-0 tests (O5 no-go; O6 moderate, then fading) and the mulligan comparison. Phase 1 branches made at 16:01: three 20k-game continuations of the baseline's 100,008-game state, then the two 5k-game gates (section 9.2). |
| 2026-11-19 | Phase 1 queue finished at 10:44 (about 19 hours of runs, no failed stage). Results in section 9.2. |
| 2026-11-19 (afternoon) | Second decay branch `small_br_decay2` (decision D6): branched 11:38, 20,000 games per deck until 16:22, four evaluations until 16:57. Inconclusive by its registered rule (section 9.3). |
| 2026-11-19 (evening) | Phase 2 approved (decision D7) and launched at 17:33: four 20k-game runs from scratch, two of the combined recipe and two of the baseline recipe, one after the other (section 9.4). |
| 2026-11-20 (01:02) | Phase 2 early read (9.4): both v2 runs finished (3 h 33 min and 3 h 26 min) and beat the old baseline run at matched age, 57.7% and 59.2%; v2a against v2b 50.8%. The early-stop condition was not met; the baseline-recipe runs started at 01:02. |
| 2026-11-20 (11:54) | Phase 2 finished: **supported** by its registered rule (S = 54.9% [54.1, 55.7], n = 14,400; the four pairings 54.3% to 55.8%; three of four decks above 50%). The queue took 18 h 20 min. Eight anchor evaluations added after it finished at 12:21 (9.4). |
| 2026-11-20 (afternoon) | Decision D8 answered; Phase 2b registered (9.5) and launched: `small_v2.json` added as the default recipe for new small-league runs, then two v2 runs from scratch to 50k games per deck, then the two Phase 2 baseline-recipe runs continued from 20k to 50k. |
| 2026-11-21 06:04 | Both v2 runs finished (50,016 games per deck); early read (9.5): 52.8% and 56.2% against `small_baseline`, 47.1% between the two; early stop not triggered; the control continuations started. |
| 2026-11-21 20:41 | Phase 2b queue finished, 32 hours after launch: confirmed by its registered rule (S50 = 56.7% [55.9, 57.5]; the four deciding pairings were done at 19:13); the 26 evaluations and the readings are in 9.5; decision D9 opened. |
| 2026-11-21 (evening) | Decision D9 answered (the long v2 run; the main league stays untouched); Phase 2c registered (9.6) and launched: one v2 run from scratch to 100k games per deck with the decay stretched over 100k. |
| 2026-11-22 14:22 | Phase 2c training finished (1,042 iterations, 100,032 games per deck, 17 h 17 min; from about 10:00 the iterations took 70 to 80 s instead of about 55 s, another program on the machine using the CPU); the evaluations started. |
| 2026-11-22 15:35 | Phase 2c queue finished, 18 h 29 min after launch: **v2 keeps gaining** by its registered rule (G = 57.5% [56.4, 58.7]; the two deciding pairings were done at 14:41); the 14 evaluations and the readings are in 9.6; decision D10 opened. |

### 3.2 The methodology screen (25k and 50k games per deck)

Pooled scores for the arm named first; ids 127 to 129 (about 25k) and 257 to 259 (about 49.5k to 49.9k); n = 3,600; Wilson 95% interval in brackets.

| Comparison | dmir_terror | elves | mono_red_rally | rakdos_madness | **Pooled** |
|---|---|---|---|---|---|
| **25k:** control vs baseline | 48.7 | 45.3 | 44.9 | 44.9 | **45.9** [44.3, 47.6] |
| 25k: lr-decay vs baseline | 52.2 | 52.8 | 50.0 | 52.3 | **51.8** [50.2, 53.5] |
| 25k: lr-decay vs control | 56.1 | 56.8 | 54.1 | 56.8 | **55.9** [54.3, 57.6] |
| **~20k (ids 101 to 103):** control50k vs baseline | 59.2 | 47.8 | 39.7 | 50.3 | **49.2** [47.6, 50.9] |
| **50k:** control50k vs baseline | 47.8 | 44.0 | 40.1 | 48.2 | **45.0** [43.4, 46.7] |
| 50k: gamma1 vs baseline | 48.3 | 48.6 | 44.7 | 56.4 | **49.5** [47.9, 51.1] |
| 50k: lr-decay vs baseline | 53.3 | 53.3 | 51.3 | 57.3 | **53.8** [52.2, 55.5] |
| 50k: gamma1 vs control | 51.2 | 55.7 | 52.3 | 59.2 | **54.6** [53.0, 56.2] |
| 50k: lr-decay vs control | 53.3 | 58.3 | 60.1 | 59.6 | **57.8** [56.2, 59.4] |

**Reading [M].**

- The control runs, identical to the baseline apart from chance, lost to it in all three readings (45.9%, 49.2%, 45.0%; two different control runs), so the baseline is itself a favourable draw and arms should be read against a control as well.
- Against the control, learning-rate decay scored 55.9% (25k) and 57.8% (50k) with all four decks at or above 50% both times. Gamma 1 scored 54.6% at 50k.
- Each arm is a single seed, and the noise band is about 5 points, so these are suggestive, not established.

### 3.3 Validation of the chunked PPO update

A PPO minibatch is whole episodes padded to the longest one, so memory grew with the longest episode (5.2 GB at 335 steps, 10.6 GB at 700 steps, out of memory above 900 on a 13 GB cap). The chunked update ([ppo.py](../src/rl/training/ppo.py), `max_token_rows`) splits a minibatch's episodes into chunks under a padded-size budget and accumulates their gradients, with every chunk's loss divided by the whole minibatch's real-step count, so the accumulated gradient equals the single-pass gradient up to rounding. The owner set three merge criteria and a 20k-game from-scratch run (`small_chunked20k`, `max_token_rows` 40000, 6 workers) was the test.

| Criterion | Result [M] |
|---|---|
| 1. No GPU memory leak | 13,300 updates instrumented. Peak allocation per update never above 1.569 GB (reserved 2.039 GB); memory still allocated after each update never above 0.040 GB; shared-memory spill of the process constant at 0.06 GB; no tracebacks. |
| 2. Update shorter than the next batch's play | Summed update time per iteration was 36% of the iteration's wall time on average, 54% at most (29% in the batch-16 stretch). |
| 3. No degradation in strength | 53.3% [51.7, 55.0] against the baseline and 53.8% [52.1, 55.4] against the control at 20k (n = 3,600 each; per-deck values 44.7% to 65.4%). |

Fifteen unit tests (gradient equivalence at several budgets, a mutation check, plumbing) were added, and the full suite passed (1,505 passed, 2 skipped). The change was merged to `main` on 2026-11-16 and the baseline resumed with `max_token_rows` 40000.

### 3.4 Baseline continuation and the plateau ladder

The baseline's later snapshots against its own 49.9k snapshot (id 259), mirror matches, 300 games per deck per snapshot (n = 1,200):

| Later snapshot (games per deck) | dmir_terror | elves | mono_red_rally | rakdos_madness | **Pooled** |
|---|---|---|---|---|---|
| 61.6k (id 320) | 48.0 | 46.0 | 43.7 | 55.0 | **48.2** [45.3, 51.0] |
| 73.9k (id 384) | 58.3 | 55.3 | 44.0 | 58.3 | **54.0** [51.2, 56.8] |
| 86.4k (id 449) | 49.7 | 53.0 | 44.0 | 59.3 | **51.5** [48.7, 54.3] |
| 99.8k (id 519) | 51.3 | 49.0 | 47.3 | 63.7 | **52.8** [50.0, 55.6] |

**Reading [M].** The path is 48, 54, 51.5, 53: flat from about 74k. Twice the games bought at most 3 points, almost all in `rakdos_madness`; `mono_red_rally` never exceeded 47.3%. This is a measurement of self-improvement only; it does not say how strong the agents are in absolute terms.

### 3.5 Capacity arm A

**Design.** Encoder d_model 128, 4 layers, feed-forward 512, 8 heads, trunk 256 x 256 (1.745M parameters per deck net), everything else as the baseline, including the flat learning rate of 2e-4, the entropy and batch schedules, 6 workers and the chunked update. No twin, no in-run checks, 50k games per deck. It cost about 26 s per iteration against the baseline's 20 s, and about 17 hours of wall time (2026-11-17 12:14 to 2026-11-18 05:32).

**Result** (A against the baseline at matched age; mirror matches):

| Age (games per deck) | n | dmir_terror | elves | mono_red_rally | rakdos_madness | **Pooled** |
|---|---|---|---|---|---|---|
| 20k (id 103) | 800 | 41.5 | 47.5 | 37.5 | 43.5 | **42.5** [39.1, 46.0] |
| 30k (id 155) | 800 | 33.5 | 48.0 | 33.0 | 40.0 | **38.6** [35.3, 42.0] |
| 40k (id 207) | 800 | 37.5 | 32.5 | 33.0 | 45.0 | **37.0** [33.7, 40.4] |
| 50k (id 259) | 1,200 | 32.3 | 24.3 | 15.0 | 40.0 | **27.9** [25.5, 30.5] |
| 50k vs baseline's 99.8k (id 519) | 1,200 | 28.7 | 20.3 | 15.0 | 27.3 | **22.8** [20.5, 25.3] |

The 20k to 40k readings used 200 games per deck, so their intervals are wider than the 50k ones. The gap widened with age.

### 3.6 Reading across the experiments

1. **Learning-rate decay** had the one consistent positive signal among the from-scratch arms (two horizons, four decks each time). **Gamma 1 with lambda 0.97** is suggestive. Neither has a second seed from scratch. *(Update 2026-11-19: two decay branches from 100k gave 53.2% and 50.4% against one constant-lr control, so the effect at that age is probably under 2 points; section 9.3.)*
2. **The chunked update** is neutral to positive and removes the memory limit.
3. **A wider network at the baseline's learning rate is harmful**, and the harm grows with training.
4. **More games at the same settings** pay little: at most 3 points for the second 50k.

---

## 4. Diagnostics performed for this review

Everything in this section was measured on existing checkpoints and logs, with no training. Scripts are described in Appendix F.

### 4.1 Optimization health

From `metrics.jsonl` (per update; Appendix D has the full tables).

**Baseline** (means over the four decks): the critic's explained variance rises from 0.74 (0 to 5k games) to 0.82 (5 to 10k) and then sits at 0.85 from 60k to 100k. Policy entropy falls from 0.62 to 0.24. KL per update is small and stable (0.0066 early, 0.0033 late; limit 0.03), the clip fraction is about 3%, and all four epochs always run. The baseline is **not** in an unstable regime.

**Arm A against baseline** (update-wide means from `metrics.jsonl`; KL is the median over updates of each update's mean KL, because arm A has non-finite KL rows, section 4.6):

| Window | KL (median) A / baseline | Clip fraction A / baseline | Explained variance A / baseline | Epochs run A / baseline |
|---|---|---|---|---|
| 0 to 5k | 0.0129 / 0.0061 | 0.108 / 0.068 | 0.564 / 0.736 | 3.83 / 3.99 |
| 10 to 20k | 0.0092 / 0.0039 | 0.062 / 0.044 | 0.744 / 0.829 | 3.92 / 4.00 |
| 40 to 50k | 0.0091 / 0.0028 | 0.042 / 0.029 | 0.760 / 0.844 | 3.87 / 4.00 |

Arm A's updates are 2 to 3 times larger (the ratio grows from 2.1 at the start to 3.3 at 40 to 50k), it stops early in a minority of updates, and its critic fits worse throughout. Its entropy matches the baseline's (0.29 against 0.28 at 40 to 50k), so the deficit is not exploration.

### 4.2 Unit health: inactive and saturated units

**Method.** States were collected by playing the final baseline networks (sampled play, 846 to 1,273 states per deck), then replayed through each snapshot. For each layer, three measures: the fraction of units whose mean absolute activation is under 2.5% of the layer mean ("low-activity", the dormant-neuron score of Sokar et al.), the fraction of units whose standard deviation across states is under 2.5% of the layer mean ("constant"), and the effective rank (smallest k whose top-k singular values hold 99% of the total singular-value mass of the centred activations, as a fraction of the units). Padding tokens are excluded. Appendix C has the full table.

**Last encoder layer's FFN (ReLU), mean over four decks:**

| Snapshot | Games per deck | Baseline: low-activity / rank ratio | Arm A: low-activity / rank ratio |
|---|---|---|---|
| id 26 | 5.2k | 2.2% / 0.92 | **43.3%** / 0.54 |
| id 51 | 10.0k | 4.3% / 0.91 | not measured |
| id 103 | 20.0k | 11.9% / 0.84 | **66.5%** / 0.31 |
| id 259 | 49.9k | 26.4% / 0.71 | **68.2%** / 0.29 |
| id 519 | 99.8k | **35.8%** / 0.61 | not available |

**Reading [M].**

- The baseline's inactive fraction grows steadily with age; the first FFN layer follows (0.6% at 5k, 15% at 100k). The trunk, GRU and token representations stay healthy.
- Arm A's last-layer FFN was already 43% inactive after 5,200 games, and its trunk had 17% saturated tanh units (baseline 0.8%).
- Per deck at 100k, the last-layer inactive fraction is 39% (`rakdos_madness`), 38% (`dmir_terror`), 45% (`elves`) and 22% (`mono_red_rally`). The deck that stalled has the *fewest* inactive units, and the deck that gained most has a high fraction. With four decks this cannot settle anything, but it does not support a simple "inactive units cause the plateau" reading.

### 4.3 Weight averaging

The mean of the last K snapshots (ids 519-K+1 to 519), with the mulligan network of id 519, against snapshot 519, mirror matches, 300 games per deck:

| K (games spanned) | dmir_terror | elves | mono_red_rally | rakdos_madness | **Pooled** |
|---|---|---|---|---|---|
| 8 (1.5k) | 50.7 | 49.7 | 46.0 | 49.3 | **48.9** [46.1, 51.7] |
| 24 (4.6k) | 55.0 | 46.3 | 50.3 | 49.0 | **50.2** [47.3, 53.0] |

No gain. Consecutive snapshots are close, so there is little iterate noise for averaging to remove. The learning-rate-decay advantage therefore does not come from short-window iterate noise.

### 4.4 Throughput and decision composition

Forty-eight real games (all 16 deck pairings, three games each), sampled play with the final baseline networks, one process, one CPU thread:

| Quantity | Value |
|---|---|
| Wall time per game | 0.634 s |
| Share of wall time in the agent's decision step | 94.9% (1.42 ms per decision on average) |
| Decisions per game | 423, of which 60% are forced (skipped without a forward pass) |
| Recorded decisions per game | 169 (about 85 per seat); recorded episode length: mean 85, median 77, 90th percentile 142, maximum 276 in this sample (583 to 835 seen in training updates) |
| Game length | 14.5 turns on average (both players' turns counted) |
| Mean recorded episode length by deck | `rakdos_madness` 66, `mono_red_rally` 61, `elves` 96, `dmir_terror` 117 |

A cProfile run over 18 games attributes the decision step as follows (profiling inflates interpreter overhead, so shares are indicative):

| Component | Time (of 18.4 s) | Share |
|---|---|---|
| Building the decision (token set and features 4.4 s, legal-action mask 2.6 s) | 7.9 s | 43% |
| Network forward at batch size 1 (encoder 5.7 s, deck net 1.5 s) | 7.3 s | 40% |
| Rules engine | about 0.9 s | under 5% |

**Recorded-decision mix:** Pass 36.3%, pointer picks 15.9%, Spend 12.2%, Tap 11.1%, Cast 9.7%, Play 5.4%, Choose 3.6%, Activate 1.7%, targeting 1.3%, other 2.8%. Mana payment (Spend plus Tap) is 23% of recorded decisions; it is a real choice and stays with the agent.

At the recorded scale, the whole 100k baseline run produced 4.18 x 10^7 own and 2.00 x 10^7 salvaged transitions, 6.19 x 10^7 in total across four networks.

### 4.5 League composition

Opponent shares for each training deck are 22% to 31% for each of the four decks, with no matchup starved or dominant. Win rates: `mono_red_rally` wins 73% against each other deck and 50% in the mirror; each other deck wins 27% against `mono_red_rally`, and between 41% and 59% against the remaining decks. The metagame is imbalanced but no matchup is so lopsided that it yields no signal, so PFSP is not distorting the data.

### 4.6 Non-finite KL values

Arm A's metrics contain 76 updates (0.9% of 8,336, from 24,288 games per deck on; 53 on `dmir_terror`, 21 on `rakdos_madness`, 2 on `elves`) whose `approx_kl_mean` is NaN, and 2 more (both `dmir_terror`, from 44,544 games) where it is `+inf`. The baseline has none of either. Losses, entropy and the clip fraction stay finite.

Reading [ppo.py](../src/rl/training/ppo.py): ragged episodes are padded by repeating the last real transition, so padded positions carry meaningless probability ratios, and the KL estimator hides them by multiplying by zero. A ratio that underflows to zero at a padded position gives infinity times zero, which is NaN. A replay of 12 random 8-episode chunks drawn from 24 collected episodes confirmed that padded positions carry large ratios (mean absolute log-ratio 0.65 for arm A, 0.14 for the baseline; real positions 0.00), but did not reproduce a non-finite value in that short-episode sample. **[M] for the padded-ratio size, [H] for the NaN mechanism.**

The two `+inf` rows are different: infinity times zero is NaN, so a `+inf` mean needs a *real* position whose probability ratio collapsed to zero, a probability fall of more than e^104 for the action taken. That is an extreme policy change on real data, rare (2 of 8,336) but absent from the baseline. **[M] that it occurred, [H] that it is a symptom of the instability in 5.1.**

Padded terms are multiplied by zero, so gradients are unaffected, but a NaN mean KL silently disables the early stop for that epoch. The remedy for the padded terms is to set their log-ratio to exactly 0 before it is exponentiated (option O12); masking the outputs afterwards, by multiplication or with `torch.where`, does not remove the NaN. The real-position collapse is a reason to log the largest absolute log-ratio per update as a health signal.

---

## 5. Analysis

### 5.1 Why arm A failed

| Step | Evidence | Tag |
|---|---|---|
| The wider network took larger effective steps at the baseline's learning rate. | Mean KL per update 2.1 to 3.3 times the baseline's from the first 5k games; clip fraction 0.108 against 0.068; more early stops; two real-position probability collapses. | [M] |
| Early large updates killed feed-forward units. | 43% of the last-layer FFN near-inactive at 5.2k games, 66 to 68% from 20k on. | [M] |
| Trunk units saturated. | 17 to 27% of tanh units saturated (baseline 1 to 4%). | [M] |
| The critic fit worse and the policy ended far weaker. | Explained variance 0.56 to 0.76 against 0.74 to 0.84; strength results in 3.5. | [M] |
| The root cause is a learning rate too high for the width. | Consistent with maximal-update parametrization, under which Adam's learning rate for hidden weights should shrink in proportion to width. Not isolated by a learning-rate ablation. | [H], [L] |
| Contributing design factors. | The encoder has **no final layer norm** (pre-norm stacks normally end with one), the trunk has no normalization before the tanh, there is no learning-rate warmup, and embeddings use PyTorch's default initialization. All are more exposed in a deeper, wider network. | [H] |

**What remains unknown:** whether a healthy wider network would beat the baseline. The 5k-game health gate (section 8.3) is the cheap way to find a stable setting before spending a full run; this run's failure was visible after about one hour of the 17 it consumed.

### 5.2 What limits the baseline: candidate explanations

| ID | Hypothesis | Evidence for | Evidence against or missing | Decisive test |
|---|---|---|---|---|
| H1 | A constant learning rate leaves the policy noise-limited. | The lr-decay arm scored 55.9% (25k) and 57.8% (50k) against the control, above 50% in all decks both times. | One seed per arm. Weight averaging over 1.5k to 4.6k games gave nothing, so the effect is not simple short-window noise. Two decay branches from 100k gave 53.2% and 50.4% against one constant-lr control (O1, section 9.3). | O1 |
| H2 | The critic is the ceiling. | Explained variance flat at 0.85 from 10k to 100k; the credit horizon of gamma x lambda = 0.94 is about 17 decisions of about 85, so the critic carries most credit; the critic shares every layer with the policy. | How much of the remaining 15% is irreducible hidden-information variance is unknown. | O5 diagnostic, then O5 |
| H3 | Plasticity loss: the encoder's usable capacity shrinks with age. | Last-layer FFN inactivity 2% to 36%; effective rank 0.92 to 0.61. | Per-deck inactivity does not track per-deck progress (n = 4). Inactivity may be harmless pruning. | O2 |
| H4 | Data and batch scale. | About 2.5k transitions per update; 6 x 10^7 decisions in a whole run; four networks each seeing a quarter of the data. | The small Big 2 study (section 6.2) worked at a similar scale against weak opponents. | O4, O6, O8 |
| H5 | Network capacity. | None direct. | Arm A is uninformative (5.1). | O7, after O6 |
| H6 | League non-transitivity and cycling. | Earlier work (August 2026) found cycling on top of a rising population; per-deck trends diverge (`rakdos_madness` up, `mono_red_rally` flat). | A best-response test for `elves` found parity with the league agent (TRAINING_IMPROVEMENT_PLAN.md 2.1). Mirror measures partly control for cycling. | External yardstick; exploiters (not proposed yet) |
| H7 | Entropy has fallen too far (0.24). | None specific. | An earlier check found low entropy alone is not collapse. | Low priority |
| H8 | Hidden-information handling: the recurrent state must infer the opponent's hand from sparse reward. | Hidden-hand features are free to obtain in simulation; literature (6.3). | Not measured. | O5 auxiliary head |

### 5.3 What the evidence does not support

1. That a larger network is not worth trying (confounded, section 5.1).
2. That weight averaging is a free improvement (section 4.3).
3. That PFSP starves the networks of signal (section 4.5).
4. That the baseline is unstable (section 4.1).
5. That the plateau is a hard ceiling: the 99.8k snapshot is still 2.8 points ahead, and one deck gained 9 points between 61.6k and 99.8k.

---

## 6. Comparison with the literature

Evidence in this section is **[L]**. Most sources were read at abstract or summary level, and two (2026 preprints) are recent and unreplicated; Appendix H states how each was read. Several results come from other domains (continuous control, Atari, Procgen), so transfer to this game is a judgment, not a finding.

### 6.1 Algorithm family

A 2025 study of tuned generic policy-gradient methods (PPO, PPG, MMD) found them roughly on par with each other and competitive with fictitious-play, double-oracle and CFR-based deep methods across five large imperfect-information games and more than 7,000 runs. A 2026 study of Big 2 (a four-player hidden-information card game, trained on a 6-core laptop) found PPO ahead of Monte Carlo Q-learning, SARSA and Q-learning against random, greedy and heuristic opponents (single seed). **Assessment:** keep PPO self-play; change details.

### 6.2 Scale and batch

OpenAI Five learned from batches of about 2 million frames. PerfectDou's early version trained for 10^9 steps already beat DouZero trained for 10^10. The large-scale PPO study (Andrychowicz et al.) advises going over experience several times, tuning the number of transitions per iteration, and using larger batches mainly for wall-clock speed. The Big 2 study used 64 episodes per batch and 5,000 batches (7 to 13 hours on a 6-core laptop). **Assessment:** we are far below industrial scale but in the range of small academic studies; the gap is real for the large systems, so larger batches (O4) and more data per parameter (O6) are plausible levers, but this is not proof.

### 6.3 The critic and privileged information

- Andrychowicz et al. (MuJoCo): use a wide value network with no layers shared with the policy; recompute advantages once per pass over the data; do not use value-loss clipping.
- Phasic Policy Gradient: sharing a network between policy and value causes interference; separating the phases improves sample efficiency (Procgen).
- PerfectDou: a critic that sees perfect information while the actor sees only its own information, trained with PPO and GAE; the early version needed an order of magnitude fewer samples than the previous state of the art.
- Suphx: "oracle guiding" trains with an agent that sees hidden information and gradually removes it; global reward prediction supplies a finer signal.
- Asymmetric actor-critic theory: a common variant with a critic that conditions only on the full state is shown to undermine the validity of the gradient under partial observability, and an unbiased variant is proposed (Baisero and Amato). As I understand that variant, its critic also conditions on the agent's history; I read only the abstract, so the mechanism is not verified here. A 2026 paper (Informed Asymmetric Actor-Critic) reports that any state-dependent privileged signal yields unbiased policy-gradient estimates under its conditions, with a test to check them.

**Assessment:** the strongest literature-backed gap. Our critic sees only what the actor sees and shares the whole network. A privileged critic with advantages recomputed in the learner has no rollout-time cost.

### 6.4 Advantage estimation

A 2026 preprint argues that GAE adds variance in stochastic-equilibrium self-play even with an exact critic, and proposes a Q-critic with an expected-SARSA trace (VRPO), reporting state-of-the-art Dou Dizhu and a positive win rate against Slumbot. It uses gamma = 1 and lambda = 0.95, with a critic that sees full information. **Assessment:** exploratory; revisit after the privileged critic.

### 6.5 Optimization and plasticity

- Andrychowicz et al.: Adam with a tuned learning rate (3e-4 a safe default); linear decay is secondary; gradient clipping is secondary. The Big 2 study used 3e-5 with warmup and cosine decay.
- Maximal-update parametrization (µP): the optimal Adam learning rate for hidden weights shrinks with width; the reference implementation divides it by the width multiplier. A network twice as wide, at the same learning rate, takes effectively larger steps.
- Plasticity: dormant units grow with non-stationary training (ReDo). In PPO, regenerative methods (L2 toward initialization, ReDo, shrink-and-perturb) mitigate plasticity loss, with soft shrink-and-perturb best in one study; ReDo is less effective in some newer architectures.
- Scaling networks in RL often degrades performance without architectural support (normalization, mixtures of experts, sparsity); classification-style value losses (HL-Gauss) scale better with parameters in the studies reviewed (mainly Atari, value-based).

### 6.6 Parameter sharing

OpenAI Five controlled all five heroes with replicas of one network, identified by an input embedding, drawing from a pool of 17 heroes. Our four per-deck networks each learn card semantics from scratch and see a quarter of the data. **Assessment:** a structural inefficiency with precedent for the remedy, and a prerequisite for a larger network to be fed enough data.

### 6.7 League design

AlphaStar combined PFSP with exploiter agents. The Big 2 study found training against the current policy better than against checkpoint pools or fixed opponents (single seed). Our league uses PFSP with 15% frozen snapshots and no exploiters. **Assessment:** no change proposed now; the closed four-deck metagame limits the value of exploiters, and a best-response test found parity for one deck.

### 6.8 Search

- Cowling, Ward and Powley (2012): ensemble determinization in Monte Carlo tree search for Magic: The Gathering with fixed decks gave significant playing-strength improvements over basic MCTS.
- MageZero (2025 to 2026, self-reported): AlphaZero-style search for Magic, 300 simulations per move, about 800 games per hour on 16 threads, reported win rates against minimax bots; hidden information listed as unresolved.
- Suphx judged tree search impractical for Mahjong and used run-time policy adaptation instead.

**Engine constraint:** the engine runs games as generator coroutines, so a game cannot be forked or copied mid-decision. A search must replay from the game's start with a recorded action list, or the engine must be refactored (subject to the rules-faithfulness mandate). **Assessment:** a headroom pilot is feasible; training with search is not at the current speed.

### 6.9 Human data

Metamon trained transformers (up to 200M parameters) on 3.5 million reconstructed human Pokémon trajectories with offline reinforcement learning, reaching the top 10% of the live ladder. No comparable Pauper corpus is known to exist in this project; if one is available, supervised or offline pretraining becomes a major option.

---

## 7. Options catalogue

Ordered by expected value per unit of cost. Costs are estimates: a 20k-game run is about 833 iterations at roughly 22 s each, about 5 hours on 6 workers without in-run checks. Option numbers are used in sections 5, 8 and 9.

### O1. Learning-rate decay, branched from the 100k checkpoint [P]

- **Evidence:** H1.
- **Method:** copy the 100,008-game checkpoint into two leagues and continue each for 20k games per deck: a constant 2e-4 control, and a linear decay from 2e-4 to 2e-5. The decay uses the [run_lr_decay.py](../src/analysis/eval/run_lr_decay.py) wrapper with one small addition: the wrapper sets the learning rate from the league's *cumulative* games per deck, so from a 100k checkpoint it would start already at 2e-5 and needs a start offset. No twin, no in-run checks.
- **Read:** each arm against the 100k snapshot and against each other, at +10k and +20k.
- **Success rule (fixed in advance):** decay against control with a pooled lower bound above 50%, a pooled score of at least 53%, and at least three of four decks above 50%.
- **Cost:** about 11 hours for both arms, plus evaluation.
- **Risks:** a single seed; the branch begins from a state shaped by constant-lr training.
- **Result (2026-11-19): success by the registered rule, as a lead.** One run per arm, 20,000 more games per deck from the 100,008-game state. The constant-lr control against the baseline's 100k snapshot (id 519, n = 3,600): **52.6% [51.0, 54.2]** (`dmir_terror` 49.7, `elves` 56.2, `mono_red_rally` 53.0, `rakdos_madness` 51.6), so continued training alone is worth about 2.6 points per 20k games. Decay against the control at +20k (ids 622 to 624, n = 3,600): **53.2% [51.6, 54.8]** (`dmir_terror` 57.6, `elves` 52.3, `mono_red_rally` 50.7, `rakdos_madness` 52.3): lower bound above 50, pooled score at least 53 (by 0.2), four of four decks above 50. Caveats: at +10k (id 572, n = 1,200) the decay arm was level with the control (49.5% [46.7, 52.3]), so the gain appears only once the rate is small; against the 100k snapshot the decay arm scored 53.4% [51.8, 55.1], close to the control's 52.6%, so its head-to-head edge (3.2 points) is larger than its edge over the common opponent (0.8): consistent with noise, but not tidy. The direction agrees with the from-scratch decay arm (55.9% at 25k and 57.8% at 50k against its control). A second decay branch did not confirm it (50.4% [48.7, 52.0] against the same control; inconclusive by the rule registered for it, section 9.3).

### O2. Reset of inactive units, branched from the 100k checkpoint [P]

- **Evidence:** H3.
- **Method:** on the same branch point, reinitialize the incoming weights of encoder FFN units whose normalized activation is at most 0.025 on a held-out state set, zero their outgoing weights, and reset their Adam moments (about 30 to 60 lines plus a test); continue 20k games at constant lr. A combined reset-and-decay arm if both help.
- **Success rule:** as O1, against the constant-lr control.
- **Risks:** the effect on strength is unknown; some newer architectures respond poorly to ReDo.
- **Result (2026-11-19): not a success.** The reset hit 12 to 29 first-layer and 32 to 51 last-layer units per deck (threshold 0.025, states from 4 games per pairing), then 20k games at constant lr. Against the control at +20k (n = 3,600): **48.1% [46.5, 49.7]** (`dmir_terror` 50.0, `elves` 48.8, `mono_red_rally` 46.7, `rakdos_madness` 46.9; no deck above 50); at +10k 49.9% [47.1, 52.7]; against the 100k snapshot 49.5% [47.9, 51.1]. The arm gained nothing in 20k games while the control gained 2.6, and its point estimate sits below the control's with the upper bound just under 50. Reading: the roughly 36% of last-layer units that are inactive at 100k games are not what limits the baseline, at least not in a way that one reset followed by 20k games repairs. Caveats: one run, one threshold (0.025), one reset at the branch point; the combined reset-and-decay arm was not run (the reset gave no sign of a gain to combine).

### O3. Fixed mulligan rule against the learned mulligan [P]

- **Evidence:** the learned mulligan mulligans 0 to 10% of hands.
- **Method:** evaluation only; play the final baseline with its learned mulligan against the same agents using a fixed rule (keep any 2 to 5 land hand of seven; fixed bottoming), same seeds. A fixed rule is not proposed as a training policy (open question in TRAINING_IMPROVEMENT_PLAN.md 2.2).
- **Cost:** under an hour of games. **Expected effect:** small.
- **Result (2026-11-18): no measurable difference.** The baseline's final live networks, mirror matches against themselves (greedy, same in-game policy on both sides), 300 games per deck: the learned mulligan scored **50.5% [47.7, 53.3]** (n = 1,200) against the fixed rule; `elves` 55.0, `mono_red_rally` 51.7, `rakdos_madness` 48.3, `dmir_terror` 47.0. The learned mulligan is worth about what the trivial rule is worth, so the mulligan is not where strength is being lost (a gain from it would have to be well under 3 points); no mulligan work is proposed.

### O4. Gamma 1 with lambda 0.97, and a larger games-per-iteration [P]

- **Evidence:** the gamma-1 arm scored 54.6% against the control (one seed); a larger batch is the biggest scale gap (6.2). At gamma 0.99 x lambda 0.95, a decision 100 steps before the end keeps about 0.2% of the terminal signal; at 0.97 it keeps about 4.8%.
- **Method:** configuration only (`games_per_iteration` 24 to 96). Run from scratch, two seeds, as part of the combined recipe in Phase 2.
- **Risks:** the two changes are untested together; a larger batch means fewer updates for the same games.
- **Result (2026-11-20): supported, as part of the combined recipe (section 9.4).** The v2 recipe (O1's decay, gamma 1 with lambda 0.97 and 96 games per deck per iteration, together) scored S = 54.9% [54.1, 55.7] against the baseline recipe at 20k games per deck (n = 14,400; two runs per arm). The part due to gamma 1 with lambda 0.97 and to the larger iteration was not separated from the decay's. *Update 2026-11-21: confirmed at 50k games per deck, S50 = 56.7% (section 9.5); the bundle is still not split.*

### O5. Privileged critic, recomputed advantages, hidden-hand auxiliary head [P]

- **Evidence:** H2, H8; 6.3.
- **Step 0 (go or no-go diagnostic):** log the hidden information (opponent hand and both libraries as card counts) in about 5,000 games played by the 100k agents, then fit a model of the final outcome from the agent's observation with and without the hidden information on held-out games. If the hidden information adds under 0.03 explained variance, deprioritize.
- **Step 0 result (2026-11-18): no-go for the hidden-information inputs.** 4,800 games between the 100k baseline's live networks gave 401,446 decision rows (every second recorded decision of every seat: the critic's recurrent features h, its stored value, and card-count vectors for the opponent's hand, the opponent's library and the seat's own library). Held-out games, split by game (about 420 per deck): (1) An MLP on h plus the counts did *worse* than on h alone (pooled -0.047), while shuffled counts changed nothing (-0.002): the counts change smoothly within a game, so a flexible model uses them as a game fingerprint and memorizes games; that test cannot separate "no information" from "overfitting". (2) Post-hoc, with a rule fixed before the run (go if the pooled gain of the best real model is at least 0.02 with a lower bound above 0; no-go if every real model's upper bound is below 0.01), models too constrained to memorize were fitted to the existing critic's residual (the recalibrated stored value, pooled EV 0.44 against the outcome): ridge on the counts +0.0013 [-0.003, +0.005]; the counts crossed with [value, decision index, turn] +0.0003 [-0.004, +0.005]; gradient-boosted trees +0.0016 [-0.006, +0.009]; the own library alone +0.0001 [-0.001, +0.002]; every shuffled control within 0.005 of zero. All upper bounds are under 0.01: no-go by the pre-stated rule. A first run of (2) included `progress = t / n_rec`, which uses the game's eventual length; the leak was found in review and removed before the numbers above. What is left unexplained is mostly future draws and play, not hidden cards. Power: about 420 test games per deck resolves a gain of about 0.01, not smaller; a larger dataset or a different model class could still find a small effect. This also finds no support for explicit own-library features as a *value* input; their effect on the policy is not measured by this test. Not covered: the hidden-hand auxiliary head (a representation aid, not an outcome predictor), recomputed advantages, and a separate critic network, which are independent of this finding and untested.
- **Design:** (a) store per-step privileged features in the buffer; (b) a critic that takes the actor's recurrent features *and* the privileged encoding, so it conditions on history and state; (c) compute values for the whole buffer in the learner before every epoch and recompute advantages then, so the rollout workers need no critic; (d) an auxiliary head predicting the opponent's hand composition from the recurrent state; (e) the privileged branch and auxiliary head exist only in the learner, so snapshots and rollouts are unchanged.
- **Tests:** a no-leak test (actor logits invariant to privileged inputs), gradient-equivalence tests in the style of [test_ppo_chunking.py](../tests/unit/rl/training/test_ppo_chunking.py).
- **Evaluation:** 20k games from scratch, two seeds, against the baseline recipe at matched age.
- **Cost:** development of several days, then about 20 hours of runs. **Risks:** bias if built naively (the history must be in the critic); a checkpoint-format change and a pin regeneration needing sign-off.

### O6. One deck-conditioned shared network [P]

- **Evidence:** H4; 6.6.
- **Design:** one encoder, trunk and recurrent core with a deck embedding as input; the fixed action table is deck-specific (121 to 126 entries), so output heads stay per deck. Snapshots hold the shared weights at the time. A single optimizer should combine the four decks' gradients per iteration to limit interference.
- **Benefit:** four times the data per parameter for card semantics; a path to onboarding new decks (the "deck drop-in" item in TODO.md); makes a larger network affordable.
- **Evaluation:** 20k games from scratch, two seeds, against the baseline at matched age, with the health gate.
- **Cost:** a large refactor of the league code (about a week) and about 20 hours of runs. **Risk:** gradient interference between decks.
- **Step 0 result (2026-11-18): moderate transfer, not the registered "strong".** Test: `small_transfer5k` (every deck's network starts from the encoder, FiLM trunk, GRU, critic head and pointer query of a trained network of *another* deck, 354,721 of about 373,000 parameters, with only the deck-specific action head and previous-action embedding fresh) against `small_transferctl5k` (random init), both 5,000 games per deck with the baseline's settings, one run each, mirror matches at matched age. Registered rule (fixed in advance): strong if the pooled score is at least 60% with Wilson lower bound at least 55% and at least 3 of 4 decks above 50%. **Result at ids 23 to 25 (4.6k to 5.0k games), n = 3,600: 59.4% [57.8, 61.0]**; `dmir_terror` 78.2, `elves` 56.1, `rakdos_madness` 54.1, `mono_red_rally` 49.1. Three of four decks are above 50% and the lower bound clears 55%, but the pooled score is 0.6 points under the line, and 60% is inside the interval. The effect is real and concentrated: without `dmir_terror` the other three average 53%. Trajectory against the control (200 games per deck per point): 51.2% (1.2k), 52.1% (2.1k), 55.6% (3.1k), 63.1% (4.0k), 59.4% (4.6k to 5.0k): no advantage in the first 2k games, growing afterwards, not fading. Calibration: the control against the baseline at 5k scored 50.7% [47.3, 54.2] (no run bias); the warm-started league scored 59.1% against the baseline at 5k, 49.1% [45.7, 52.6] against the baseline at 10k and 43.4% [40.0, 46.8] against it at 20k: the warm start was worth about twice the data at this age. Training metrics: the transferred critic explained 0.77 of the return variance in the first 500 games against 0.41 from scratch, and the scratch run caught up by about 4k; entropy and clip fraction were the same. Reading: roughly 95% of the parameters are reusable and buy about a 2x head start, so a large part of what a deck learns is generic, but the decks still need their own learning; it does not show that continuous sharing would beat separate networks at 100k, and 5k games cannot say whether the gap persists. Caveats: one run per arm, a 5k-game window, and a gap concentrated in one deck.
- **Persistence check (2026-11-18): fading.** The warm-started league was continued to 10,008 games/deck and read at ids 49 to 51 (9.6k to 10.0k games) against the baseline's own snapshots at the same ages (300 games per deck per id, n = 3,600): **51.8% [50.2, 53.5]**; `rakdos_madness` 57.2, `elves` 54.6, `dmir_terror` 53.8, `mono_red_rally` 41.8. Against the baseline at ~20k (id 103, 200 games per deck): 46.2% [42.8, 49.7] (43.4% at 5k). By the rule registered in 9.1 (persistent at 57% or more with a lower bound above 54%; fading at 53% or less) this is **fading**: the head start (59% at 5k, worth about twice the data) has largely closed by 10k, and the scratch baseline is ahead in `mono_red_rally`. Reading: what a deck borrows from another deck's network is learned quickly by every deck anyway, so more data on the generic part would not pay later; the lasting work is deck-specific. A one-time warm start is a real but transient gain (useful for onboarding a new deck, the "deck drop-in" item), and this result **removes the case for the continuous-sharing refactor** (O6) as a way to raise the plateau. It does not test joint training itself. Caveats: one warm-started run, the baseline's own run is the reference at 10k (it has sometimes been a favourable draw, which makes the reading conservative), and one deck-cycle of donors.

### O7. A properly set-up wider network [P]

- **Step 1 (cheap):** a 5k-game gate at learning rates 1e-4 and 5e-5 for the arm A shape, with GELU in the feed-forward layers, a final layer norm on the encoder, and warmup (about 1.2 hours per rate). Proceed only for a setting that passes the gate in section 8.3.
- **Step 2:** run the passing setting to 20k and compare at matched age. Prefer to run after O6, since a larger network is data-hungry.
- **Success rule:** beats the baseline at matched age by more than the noise band, or shows a visibly steeper slope.
- **Step 1 result (2026-11-19): both gates failed (tables in 9.2).** Arm A's shape from random weights, learning-rate-only changes plus a 576-game warmup, 5,000 games per deck, one run per setting. At lr 1e-4: mean KL 0.0081 (pass), last-layer inactive units 19.9% (fail), saturated trunk units 6.1% (pass), explained variance averaged over 0 to 5k 0.59 (fail), no non-finite rows. At lr 5e-5: 0.0037 (pass), 16.9% (fail), 9.2% (pass), 0.58 (fail), none. Update size scales with the learning rate; the inactive-unit fraction does not (19.9% to 16.9% for a halving). Explained variance starts slowly (0.23 to 0.29 in the first 1k games against 0.56) and reaches 0.74 to 0.75 by 4k to 5k against the baseline's 0.83 (arm A stalled at 0.65). No setting goes on to a 20k run, so capacity is still untested. GELU and the final layer norm were not tried (a checkpoint-format change, see 9.1).

### O8. Faster data: batched inference, faster observation building, more cores [P]

- **Evidence:** section 4.4.
- **Method:** (a) run many games per worker as interleaved coroutines (the engine supports it) and evaluate pending decisions in one batched forward pass; (b) cache or incrementally update token rows and masks; (c) consider a leaner inference runtime for the small network.
- **Expected effect:** 1.5 to 2 times by (a) and (b) **[H]**. Moving to a many-core machine is an alternative of about 10 times at the same budget.
- **Tests:** batched and unbatched greedy play must agree decision for decision; sampled play must keep the same distribution.

### O9. Search headroom pilot [P]

- **Method:** at sampled decision points, evaluate each legal action by determinized rollouts (hidden information resampled from the decklist minus known cards), using the policy as the rollout policy; play "policy plus search" against the policy in mirror matches. Each rollout replays the game prefix from its start (the engine cannot fork), an estimated 0.3 to 0.6 s per rollout.
- **Decision rule:** a win rate of at least 60% means large headroom and justifies an engine state-cloning project and search-based training; near 50% means the policy is near what this kind of search finds.
- **Constraint:** any engine change must remain rules-faithful.

### O10. Q-critic with an expected-SARSA trace (VRPO-style) [P]

Exploratory; depends on O5. A Q head over legal actions, the same shape as the policy logits, and the estimator in 6.4. A single recent preprint; unreplicated.

### O11. Alternative value losses [P]

Exploratory; depends on O5. Classification-style (HL-Gauss) or normalized value targets. The returns here are bounded in [-1, 1], so scale is not the issue; the possible gain is robustness to noisy targets.

### O12. Neutralize padded steps before the exponential [P]

A robustness fix to [ppo.py](../src/rl/training/ppo.py): set the log-ratio of padded positions to exactly 0 (`masked_fill`) before taking the exponential, so the ratio, the clipped objective, the KL estimator and the clip fraction are finite at every padded position. Masking after the fact, by multiplying with the validity mask or with `torch.where` on the outputs, is not enough: a non-finite value times zero is NaN, in the forward pass for the KL estimator and in the backward pass through the exponential. Values at real positions are unchanged, so no learning effect is expected on a healthy run. It removes the NaN KL and the silent disabling of the early stop. Tests: a regression test that fails today (extreme log-ratios at padded positions give a non-finite KL) and passes after, plus the existing 44 training tests and 15 chunking tests.

A separate step: log the per-update maximum absolute log-ratio over real positions, so collapses like the two `+inf` rows (4.6) are visible. That adds a field to the `ppo` metrics record, which changes the pinned metrics schema and needs the owner's sign-off to regenerate the pin.

**Status: done 2026-11-18, uncommitted.** `rl.training.ppo._ratio_terms` pins padded steps' log-ratio to 0 before the exponential and computes the KL term as expm1(x) - x of the log-ratio x (a real step whose ratio underflows is now a large finite KL, not `inf`). A first version used (ratio - 1) - x, which loses float32 precision when the policy has barely moved and produced a slightly negative mean KL (-2.7e-9); the full suite's metrics-schema test caught it, and the fix has its own test and a planted-bug guard. `ppo_update` fills `stats_out["max_abs_log_ratio"]` (real steps only, every minibatch, epoch and chunk), which reaches each `ppo` metrics record; the owner approved the pin regeneration, which added one line (`max_abs_log_ratio`) to `tests/component/agent_pipeline/pins.json`. New tests: `tests/unit/rl/training/test_ppo_padding.py` (21; the end-to-end regression test failed on the old code with the arm A symptom, a NaN KL with finite losses). While adding the planted-bug guards, six entries of the agent-pipeline mutation list were found to no longer match the code (four since the chunked update renamed the variables); they were repaired, five guards were added, and all 26 PPO mutations are caught.

### Excluded or not recommended

| Item | Reason |
|---|---|
| Auto-payment of mana | **Excluded by owner ruling, 2026-11-18.** |
| A larger network at the baseline's learning rate | Tested; failed (3.5, 5.1). |
| Replacing PPO with CFR or NFSP-style methods | Tuned PPO is competitive (6.1); high cost. |
| More self-play at unchanged settings | At most 3 points per doubling (3.4). |
| Reward reshaping | No evidence of need; the terminal reward is already flat plus or minus 1. |

---

## 8. Experimental standards

### 8.1 Noise and sample size

At n = 1,200 pooled mirror games the Wilson interval is about plus or minus 2.8 points; at n = 3,600, about plus or minus 1.6. The dominant uncertainty is run-to-run variation (about 5 points between identical configurations, F8). Branches from one checkpoint share their history, so their noise is probably smaller than that of runs from scratch. First measurement (section 9.3): two identically configured decay branches of the same 100,008-game state met at 47.8% [46.1, 49.4] (n = 3,600): 2.2 points from 50, with 50 outside the sampling interval. One pair gives only a rough size, probably 1 to 2 points per branch; at that size, two branches per arm resolve effects of about 3 to 4 points, and a 2-point effect would need on the order of ten branches per arm. Second measurement (section 9.4): two pairs of identically configured from-scratch runs on the same code met at 50.8% (v2a against v2b) and 49.4% (basea against baseb), n = 3,600 each, gaps of 0.8 and 0.6 points; per-deck values within a pair still differed by up to 5.4 points, and two pairs do not revise the figure above. Run strength also depends on age: the old baseline run beat its controls in the screen (3.2) and lost to the three newest baseline-recipe runs at 20k by about 4 points.

### 8.2 Design rules

1. Use **branches from one checkpoint** for tweaks and **two or more seeds** for structural changes.
2. State the **success rule before looking** (examples in O1).
3. Read every arm against **both the baseline and a control**, per deck and pooled, and report the sign agreement across decks.
4. Use **mirror comparisons** for policy quality and add a **fixed external yardstick** (a frozen strong agent, later a search-based agent) so progress can be read in absolute terms.
5. Keep analysis jobs short and off the training window, within the 6-core budget.
6. Record the commit, configuration and seed in the run's `session_start` record (hyperparameters are already logged there).

### 8.3 Health gate for new architectures

Read at 5k games per deck (about 1.2 hours). Thresholds are derived from the baseline's measured values at the same age and are proposals:

| Check | Baseline at 5k | Gate |
|---|---|---|
| Update size (mean KL per update) | 0.0066 | at most 0.010 |
| Last-encoder-layer FFN near-inactive units | 2.2% | at most 10% |
| Saturated trunk tanh units | 0.8% | at most 10% |
| Critic explained variance | 0.74 | at least 0.69 |
| NaN metric rows | 0 | 0 |

Arm A at 5k: mean KL 0.0148, 43% inactive, 17% saturated, explained variance 0.56, no NaN rows yet; it would have failed four of five checks.

---

## 9. Roadmap

Compute estimates assume 6 workers and the chunked update. Nothing starts without owner approval.

| Phase | Work | Compute | Development | Decision it feeds |
|---|---|---|---|---|
| **0. Preparation** | Done 2026-11-18 (uncommitted): the O12 padded-step fix and tests, the `max_abs_log_ratio` metric with its pin, the unit-health and profiling tools in `src/analysis/eval/`. Still open: update TRAINING_IMPROVEMENT_PLAN.md | none | under 1 day | none |
| **1. Branches from 100k** | O1 (constant-lr control, decay), O2 (reset), O3 (mulligan comparison), O7 step 1 (5k gates at two learning rates) | about 16 hours of runs plus about 4 hours of gates and evaluation | O2 about 0.5 day | D1: adopt decay and/or reset in the default recipe; which wider-network setting is healthy |
| **2. Recipe consolidation** | Combined recipe (decay, gamma 1 / lambda 0.97, games-per-iteration 96; O4) against the baseline recipe, two seeds each, 20k from scratch. *Done 2026-11-19 to 11-20: supported (9.4).* | estimated about 22 hours of runs plus about 2 hours of evaluation; measured 18 hours 20 minutes in all | none | D2: the new default recipe (D8) |
| **2b. Confirmation at 50k** | Two v2 runs from scratch to 50k (decay over 50k) against the two Phase 2 baseline-recipe runs continued from 20k to 50k, read at matched age. *Done 2026-11-20 to 11-21: confirmed (9.5).* | estimated about 31 hours of runs plus about 3 hours of evaluation; measured 32 hours in all | none | D8 and D9: v2 as the recipe of the next long run |
| **2c. The long v2 run** | One v2 run from scratch to 100k (decay over 100k), read against the two Phase 2b v2 runs at 50k, the old baseline run's 100k snapshot and its own 50k snapshot. *Done 2026-11-21 to 11-22: v2 keeps gaining (9.6).* | estimated about 16 hours of training plus about 1.5 hours of evaluation; measured 18 hours 29 minutes in all | none | D9 and D10: whether longer v2 runs pay, and what follows |
| **3. Structural** | O5 diagnostic, then O5; then O6 | O5 about 20 hours; O6 about 20 hours | O5 several days; O6 about a week | D3: which structural change pays |
| **4. Capacity, scale, search** | O7 step 2; O8; O9 pilot | O7 about 20 hours; O9 about a day | O8 and O9 several days each | D4: scale-up investment |

**Conditional logic.**

- If O1 is positive, every later arm uses decay and is compared with a decay baseline. *Update 2026-11-19: O1 came out inconclusive (9.3). The Phase 2 recipe carries decay as one of its three changes, and its comparison arm stays the constant-lr baseline recipe.*
- If O2 is positive and the decay arm is also positive, test the combination before adopting both.
- If the O5 diagnostic shows little hidden-information variance, skip O5 and move O6 up.
- If a wider network passes the gate in Phase 1, run it at once as a 20k arm instead of waiting for O6.

### 9.1 Phase 1 as launched (2026-11-18)

The owner approved the persistence check and then Phase 1 ("both, in that order"). The queue runs unattended, one stage after another, each leaving a marker so a restart resumes; any failure stops it.

| Stage | What | Compute |
|---|---|---|
| 0 | **Persistence check** (O6): the warm-started league `small_transfer5k` continues from 5,016 to 10,008 games/deck | about 1.5 h |
| 1 | Full test suite in the clean window before the long runs; the queue stops if it is red | 15 min |
| 2 | Persistence evaluation: the warm-started league at ~10k against the baseline's 10k snapshots (ids 49 to 51, 300 games per deck per id), and at id 51 against the baseline's id 103 (~20k) | 15 min |
| 3 | **O3** mulligan comparison: the baseline's learned mulligan against the fixed rule, 300 games per deck | 6 min |
| 4 | Three branches of the baseline's 100,008-game state, made with `branch_league.py` (the baseline is never touched): `small_br_const` (constant 2e-4), `small_br_decay` (2e-4 to 2e-5 over 20k games from the branch point), `small_br_reset` (inactive encoder units reset, then constant 2e-4); 20,000 more games each through the same launcher (`run_lr_decay.py --lean`) | about 4.5 h each |
| 5 | Evaluations after each arm: each against the baseline's 100k snapshot (id 519), the decay and reset arms against the constant arm at +20k (ids 622 to 624) and +10k (id 572) | about 25 min per arm |
| 6 | **O7 step 1** gates: arm A's shape from random weights for 5,000 games/deck at lr 1e-4 and at lr 5e-5, each with a 576-game warmup, read with `unit_health.py` and the metrics against the gate of 8.3 | about 1.5 h each |

**Decision rules, fixed before any result of stages 0 to 6 exists.**

- **Persistence.** The warm-started league at ~10k against the baseline at ~10k: *persistent* if the pooled score is at least 57% with a lower bound above 54%; *fading* if it is 53% or less; *partial* in between. (At 5k it scored 59.1% against the baseline and 59.4% against the control; the control matched the baseline, 50.7%, so the baseline is a fair stand-in. The baseline's own runs have sometimes been a favourable draw, which makes this reading conservative.)
- **O1 (decay) and O2 (reset).** Success if the arm against the constant arm at +20k scores a pooled lower bound above 50%, a pooled score of at least 53%, and more than 50% in at least three of four decks. The +10k reading and each arm against the 100k snapshot are reported but do not decide. One run per arm: a success is a lead, to be confirmed with a second seed before it becomes a default.
- **O3.** Reported, not decided: the learned mulligan is worth less than the trivial rule if the rule scores above 50% with its interval clear of 50%.
- **O7 step 1.** A gate passes only if all five checks of 8.3 pass; a setting that passes goes on to a 20k run.

**Deviations from the plan above, and why.**

- The gates change only the learning rate and add a warmup. The plan also listed GELU and a final layer norm. A GELU feed-forward layer cannot be recovered from a checkpoint (an activation has no parameters, so `encoder_kwargs_from_state_dict` could not tell it from ReLU, and every snapshot loader would silently rebuild ReLU); supporting it needs a checkpoint-format change and a pin regeneration. A final layer norm is recoverable (it adds parameters) but is a second change at once. Both wait for the outcome of the learning-rate-only gates.
- **A bug found while preparing the gates:** `run_league.py` read the config's `trunk_hidden` but not its `encoder` key, so a wide-encoder config run through it trained the default 64-wide encoder under its wide trunk, silently. Arm A went through `run_training_pipeline.py`, which reads both, so its results stand. Fixed (the key is passed to the session) with two tests; the README says so.

**New and changed tools** (all tested): `analysis/eval/branch_league.py` (branch a league, optionally reset inactive units); `analysis/eval/run_lr_decay.py` (a warmup, a decay start offset, `--lean`); the `encoder` pass-through in `run_league.py`.

### 9.2 Phase 1 results (2026-11-18 to 2026-11-19)

Every stage of 9.1 completed; the queue finished at 10:44 on 11-19, about 19 hours after the first branch was made, with no failed stage. Every arm is a single run. Scores are mirror matches (greedy, paired seeds) with Wilson 95% intervals; per-deck columns are `dmir_terror` / `elves` / `mono_red_rally` / `rakdos_madness`.

| Stage | Comparison | Pooled | Per deck | Registered rule |
|---|---|---|---|---|
| 0 | Warm-started league at ~10k against the baseline at ~10k (n = 3,600) | 51.8% [50.2, 53.5] | 53.8 / 54.6 / 41.8 / 57.2 | fading |
| 3 | Learned mulligan against the fixed rule, same network (n = 1,200) | 50.5% [47.7, 53.3] | 47.0 / 55.0 / 51.7 / 48.3 | the rule scores 49.5% [46.7, 52.3], not above 50% with its interval clear: the learned mulligan is not worth less than the trivial rule |
| 5 | Constant-lr arm at +20k against the baseline's 100k snapshot (n = 3,600) | 52.6% [51.0, 54.2] | 49.7 / 56.2 / 53.0 / 51.6 | the control |
| 5 | **Decay** against the constant-lr arm at +20k (n = 3,600) | **53.2% [51.6, 54.8]** | 57.6 / 52.3 / 50.7 / 52.3 | **success, as a lead:** lower bound above 50, pooled at least 53, four of four decks above 50 |
| 5 | Decay against the constant-lr arm at +10k (n = 1,200) | 49.5% [46.7, 52.3] | 46.0 / 51.7 / 50.0 / 50.3 | reported |
| 5 | Decay against the 100k snapshot (n = 3,600) | 53.4% [51.8, 55.1] | 52.0 / 57.6 / 51.1 / 53.1 | reported |
| 5 | **Reset** against the constant-lr arm at +20k (n = 3,600) | **48.1% [46.5, 49.7]** | 50.0 / 48.8 / 46.7 / 46.9 | **not a success:** no deck above 50 |
| 5 | Reset against the constant-lr arm at +10k (n = 1,200) | 49.9% [47.1, 52.7] | 47.3 / 47.3 / 54.0 / 51.0 | reported |
| 5 | Reset against the 100k snapshot (n = 3,600) | 49.5% [47.9, 51.1] | 45.4 / 52.6 / 49.8 / 50.2 | reported |
| 6 | Wider-network gates at lr 1e-4 and 5e-5 | both failed | see below | no setting goes on to a 20k run |

**The wider-network gates.** Arm A's shape (d_model 128, 4 layers, feed-forward 512, trunk 256 x 256, ReLU) from random weights, 5,000 games per deck, a 576-game warmup, one run per setting, read with `unit_health.py` and the metrics against the gate of 8.3.

| Check (gate) | Arm A, lr 2e-4 | lr 1e-4 | lr 5e-5 | Baseline |
|---|---|---|---|---|
| Mean KL per update (at most 0.010) | 0.0148 | 0.0081, pass | 0.0037, pass | 0.0066 |
| Last-encoder-layer FFN near-inactive units (at most 10%) | 43% | 19.9%, fail | 16.9%, fail | 2.2% |
| Saturated trunk tanh units (at most 10%) | 17% | 6.1%, pass | 9.2%, pass | 0.8% |
| Critic explained variance, mean over 0 to 5k (at least 0.69) | 0.56 | 0.59, fail | 0.58, fail | 0.74 |
| Update rows with a non-finite KL or loss (none) | none yet | 0, pass | 0, pass | 0 |

Explained variance by 1,000-game bin, and mean KL per update by bin (games per deck):

| | EV 0-1k | 1-2k | 2-3k | 3-4k | 4-5k | KL 0-1k | 1-2k | 2-3k | 3-4k | 4-5k |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 0.56 | 0.74 | 0.76 | 0.79 | 0.83 | 0.0063 | 0.0065 | 0.0069 | 0.0069 | 0.0063 |
| Arm A, lr 2e-4 | 0.37 | 0.55 | 0.62 | 0.63 | 0.65 | 0.0127 | 0.0143 | 0.0170 | 0.0150 | 0.0160 |
| lr 1e-4 | 0.29 | 0.60 | 0.64 | 0.69 | 0.75 | 0.0055 | 0.0081 | 0.0090 | 0.0096 | 0.0084 |
| lr 5e-5 | 0.23 | 0.55 | 0.64 | 0.72 | 0.74 | 0.0027 | 0.0041 | 0.0036 | 0.0039 | 0.0041 |

**What Phase 1 established.**

1. **Training at the unchanged setting still pays at 100k games:** 20k more games gained 2.6 points against the 100k snapshot. The plateau of F2 is a slow slope, not a ceiling (single run; the two windows are not strictly comparable).
2. **Learning-rate decay is the one positive lead.** It beat the constant-lr arm by 3.2 points with all four decks above 50, in the same direction as the earlier from-scratch arm. It is one seed, it clears the registered pooled line by 0.2, it was level at +10k, and its edge over the common opponent (0.8 points) is smaller than its head-to-head edge: a lead, not a result. (A second decay branch did not confirm it: 50.4% against the same control; section 9.3.)
3. **One reset of inactive units does not help.** The arm gained nothing against the 100k snapshot and finished below the control.
4. **The mulligan is not a lever.** The learned mulligan matches a fixed rule.
5. **A lower learning rate makes the wider network stable but not healthy by this gate.** The update size follows the rate (KL 0.0148, 0.0081, 0.0037) and trunk saturation falls, but the inactive-unit fraction barely moves below 1e-4 (19.9% to 16.9% for a halving), so it is mostly not a step-size effect. The explained-variance miss is mostly a slow start, yet both settings were still about 0.09 under the baseline at 4k to 5k.

**Cautions on the gate.** The gate compares fractions across layers of different width: 16.9% to 19.9% of 512 units is 87 to 102 idle units, but 410 to 425 units stay active, more than three times the baseline's whole layer of 128 (of which 2.2% was idle at 5k). The 5k reading cannot tell idle capacity from the start of plasticity loss, which in arm A reached 66% to 68% of the last layer by 20k to 50k. The thresholds were proposals derived from the baseline (8.3). The registered rule stands: no setting passed, so none goes on to a 20k run.

**Still open.** Whether decay beats a constant rate at all (the second seed scored 50.4% against the control; section 9.3); whether capacity limits the agents (untested); whether decay combines with gamma 1 / lambda 0.97 and a larger batch (O4); the critic's flat explained variance (F3). The queue, monitor and report scripts of this phase were session-local scratch files; the commands and ids are those of the stage table in 9.1, and the raw results are in `logs/compare_*.txt`, `logs/gate_*.txt`, `logs/unit_health_small_gate_*.json` and `logs/mulligan_eval.txt`.

### 9.3 Second decay branch (launched 2026-11-19, decision D6)

The owner approved a second decay branch ("A second decay branch seems good"). The second constant-lr branch that D6 recommended with it was not part of the approval and was not launched.

**Run.** `small_br_decay2`: a new branch of the baseline's 100,008-game state (the state of the first three branches), the same schedule (lr 2e-4 to 2e-5 over 20,000 games from the branch point), launcher and settings, a fresh unseeded run (`training_configs/small_br_decay2_20k.json`), 20,000 more games per deck (about 4.85 hours), then four evaluations of 300 games per deck per id (about 35 minutes): against the constant-lr arm at +20k (ids 622 to 624) and at +10k (id 572), against the first decay branch at +20k (ids 622 to 624), and against the baseline's 100k snapshot (id 519).

**Decision rule, fixed before any result of this run exists.** *Confirmed* if the second decay branch against the constant-lr arm at +20k scores a pooled lower bound above 50%, a pooled score of at least 52%, and more than 50% in at least three of four decks. *Contradicted* if the pooled score is at most 50.0%. *Inconclusive* otherwise. The pooled bar is one point under the 53% of O1 on purpose: a real 3.2-point edge would clear 53% in only about half of all replications, and the lower bound and the deck count still guard against a chance result. (An illustration, not a measurement: assuming 2 points of run-to-run noise between branches, which has not been measured, about 60% of replications of a true 3.2-point edge would be confirmed, and about 15% of replications of no edge.)

**What each outcome means.** Confirmed: decay becomes the default of the baseline recipe for Phase 2 (D2). Inconclusive: the edge is probably under 2 points; decay can stay as a cheap default, but the plan should not rest on it, and the second constant-lr branch (about 5 hours) is the next step. Contradicted: the first branch's 3.2 points was a draw, and decay is dropped as a lead.

**Also reported, not deciding.** The second decay branch against the first at +20k (two identically configured arms: the distance from 50% is the branch-to-branch noise, which had never been measured); against the 100k snapshot (the first decay branch scored 53.4% and the constant-lr arm 52.6%); and the +10k reading. **A limit that remains:** both decay branches are read against the same single constant-lr arm, so a lucky or unlucky control would carry into both; the second constant-lr branch removes that.

**Result (2026-11-19, queue finished 16:57): inconclusive by the registered rule.** Training ran from 11:38 to 16:22 (20,000 games per deck, about 20 s per iteration, no failed stage), then the four evaluations. Mirror matches, greedy, paired seeds, Wilson 95% intervals; per-deck columns are `dmir_terror` / `elves` / `mono_red_rally` / `rakdos_madness`.

| Comparison | Pooled | Per deck | Reading |
|---|---|---|---|
| **Second decay branch against the constant-lr arm at +20k** (ids 622 to 624, n = 3,600) | **50.4% [48.7, 52.0]** | 55.0 / 47.1 / 49.7 / 49.7 | **inconclusive:** lower bound under 50, pooled under 52, one of four decks above 50; not contradicted, since 50.4 is above 50.0 |
| Second decay branch against the first decay branch at +20k (n = 3,600) | 47.8% [46.1, 49.4] | 50.4 / 45.6 / 47.0 / 48.1 | reported: the branch-to-branch gap |
| Second decay branch against the 100k snapshot (id 519, n = 3,600) | 52.6% [51.0, 54.2] | 53.9 / 52.2 / 51.1 / 53.2 | reported |
| Second decay branch against the constant-lr arm at +10k (id 572, n = 1,200) | 49.1% [46.3, 51.9] | 48.7 / 49.7 / 48.3 / 49.7 | reported |

1. **The first branch's 3.2 points did not replicate.** The second decay branch beat the same control by 0.4 points. The two branches average 1.8 points over the control (53.2% and 50.4%). That average is descriptive, not registered, and its sampling interval (about plus or minus 1.2) understates the uncertainty: it ignores the run-to-run noise in point 2, and both branches face one control.
2. **Branch-to-branch noise is real and about the size of the effect sought.** Two identically configured decay branches of the same state differ by 2.2 points head to head (47.8% [46.1, 49.4]; the interval excludes 50, and sampling alone gives about plus or minus 1.6). That matches the 2 points assumed in the illustration under the rule above; one pair gives a rough figure only (section 8.1).
3. **Against the common opponent the three arms look alike.** The constant-lr arm (52.6%), the first decay branch (53.4%) and the second (52.6%) each gained 2.6 to 3.4 points over the 100k snapshot in 20k games, whatever the schedule. The first decay branch's head-to-head margins (3.2 over the control, 2.2 over the second branch) are each larger than the 0.8 that its scores against the snapshot imply; the second branch's margin over the control (0.4) agrees with what its snapshot score implies (0).
4. **Both decay branches were level with the control at +10k** (49.5% and 49.1%): any gain appears only late, if at all. Post hoc, and one deck of four: `dmir_terror` was the only deck above 50 in both branches (57.6 and 55.0 against the control, n = 900 each); worth a look only if decay is studied further.

**What it means.** By the meaning registered above, the edge is probably under 2 points: decay can stay as a cheap default (at +20k neither branch scored below the control, and both are within a point of it against the 100k snapshot), but the plan should not rest on it. The registered next step, a second constant-lr branch (about 5 hours), was not launched: D6 was answered for the decay branch only, so it awaits the owner (D7). Its value is limited: with two branches per arm and branch noise of 1 to 2 points, the comparison would resolve only effects of about 3 to 4 points, so it would probably leave a 2-point effect where it is.


### 9.4 Phase 2: the combined recipe against the baseline recipe (launched 2026-11-19, decision D7)

The owner approved Phase 2 on 2026-11-19 ("Let's go with phase 2") as described in D7: the combined recipe against the baseline recipe, two seeds each, 20k games per deck from scratch, about 20 hours. This section was written within the first hour of the first run (started 17:33); no run of Phase 2 can produce a result before about 23:00. **No code changed**; the four runs are configurations of the existing loop.

**Arms.** All four are new leagues, trained from random weights, unseeded (each is an independent draw), through the launcher of 9.1 (`run_lr_decay.py --lean`: no twin, no in-run checks, overlap_collect on, 6 workers, the chunked update).

| League | Recipe | Launcher arguments | Iterations (games per deck) |
|---|---|---|---|
| `small_p2_v2a`, `small_p2_v2b` | **v2:** lr decays linearly 2e-4 to 2e-5 over the 20,000 games; gamma 1.0, lambda 0.97; 96 games per deck per iteration | `--lr-start 2e-4 --lr-end 2e-5 --decay-games 20000` | 209 (20,064) |
| `small_p2_basea`, `small_p2_baseb` | **baseline recipe:** constant lr 2e-4; gamma 0.99, lambda 0.95; 24 games per deck per iteration | `--lr-start 2e-4 --lr-end 2e-4 --decay-games 1` | 834 (20,016) |

Configurations: `training_configs/small_p2_v2a_20k.json`, `small_p2_v2b_20k.json`, `small_p2_basea_20k.json`, `small_p2_baseb_20k.json`. The baseline-recipe arms repeat `small_chunked_20k.json` under new names; they are run again, on today's code and launcher, so that the comparison differs only in the recipe (the older baseline-recipe runs were made at different times on earlier code, two of them with 10 workers and a twin league). Order of the runs: both v2 arms, an early read of them (below), then both baseline-recipe arms, then the remaining evaluations.

**What the v2 recipe changes, including what comes with the larger iteration.** Three settings change on purpose: the learning-rate decay, gamma and lambda, and games per iteration. Four things follow from the last one, and are recorded here so that they are not mistaken for something else. (1) A PPO round sees 96 episodes of a deck instead of 24; the minibatch ramp (4 to 16 episodes) is unchanged, so the number of gradient steps per game is the same, but there are four times fewer rounds, all of a round's games are collected from one policy version, and the KL early stop (checked once per epoch) may cut more epochs in a larger round (the metrics record the epochs run). (2) The mulligan network steps every 8 iterations (`MULLIGAN_UPDATE_EVERY`), so every 768 games per deck instead of every 192; it is not decayed either. (3) Snapshots are unchanged, every 192 games per deck (200 // 96 = 2 iterations), so snapshot id k is the same age in every arm, (k + 1) x 192 games per deck, and the opponent pool refreshes at the same game cadence. (4) An iteration takes about five times as long (98 to 110 s in its first two iterations, against about 21 s), and its wall-clock per game was about 20% higher in those two iterations (256 ms against about 211 ms); a v2 run is expected to take about 6 hours, a baseline-recipe run about 4.8 hours.

**Evaluations (the full list is in the queue; all are mirror matches, greedy, paired seeds, Wilson 95% intervals).** Matched age means snapshot ids 101 to 103 (19,584 to 19,968 games per deck); n = 3,600 per pairing (300 games per deck per id) unless stated.

- *Decides:* each v2 run against each new baseline-recipe run (four pairings).
- *Early read, after the two v2 runs:* each v2 run against the old baseline run (`small_baseline`), and the two v2 runs against each other.
- *Reported:* the new baseline-recipe runs against `small_baseline` and against each other (does the same recipe on today's code behave like the old one?); the four v2-against-control pairings at about 10k games per deck (ids 50 to 52, 100 games per deck per id, n = 1,200 each: the trajectory); each v2 run against `small_control50k` and `small_chunked20k` at matched age (n = 1,200 each); the training diagnostics (explained variance, KL, entropy, clip fraction, epochs run) of all four runs.

**Decision rule, fixed before any result exists.** Let S be the pooled score of the four deciding pairings (v2a and v2b against basea and baseb, n = 14,400 games). *Supported* if S is at least 54.0%, each of the four pairings is above 50% (both v2 runs beat both control runs), and at least three of four decks are above 50% in the pooled per-deck scores. *Contradicted* if S is at most 50.0%. *Inconclusive* otherwise. The Wilson interval of S (about plus or minus 0.8) is not used: the run-to-run noise (F8 and F9: five same-recipe comparisons deviated from 50% by -4.1, -0.8, -5.0, +3.3 and +3.8 points, a root mean square of 3.7, so roughly 2.6 points per run if the two runs of a pair are equally noisy) is several times larger, and the rule's 4-point margin is what guards against it.

*An illustration of the rule, not a measurement* (simulated: run strengths normally distributed with 3 points of standard deviation, each pairing's score the difference of the two runs plus its sampling noise; the deck condition is left out, so the true rates are slightly lower):

| True advantage of v2 (points) | 0 | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|
| Supported | 8% | 21% | 44% | 68% | 86% | 95% |
| Contradicted | 50% | 25% | 9% | 2% | 0.4% | 0.1% |

At 2 points of run noise the supported row is 2%, 16%, 48%, 82%, 97%, 100%; at 4 points, 11%, 23%, 39%, 58%, 74%, 86%. Two runs per arm resolve an advantage of about 6 points or more with fair power; nothing smaller can be read, which is why the rule is built around a large margin. Because a no-effect result lands on either side of 50%, *contradicted* means "no advantage seen" (about half of all no-effect replications land there), not "v2 is worse".

**What each outcome means.** *Supported:* v2 becomes the default recipe for new league runs, to be confirmed at a longer horizon before the main league is restarted with it (D2). *Inconclusive:* the bundle's advantage is probably under 4 points; decay stays as a free default, the plan does not rest on v2, and the options are splitting the bundle or a many-core machine for more seeds (D4). *Contradicted:* no advantage at 20k; the baseline recipe stays the default and the three changes are dropped as a bundle.

**Limits, stated in advance.** (1) The horizon is 20k games per deck: a recipe that is slower early and better late (or the reverse) is not separated from one that is simply better; the 10k reading shows the trajectory only. (2) The bundle cannot say which of its three changes matters. (3) Two runs per arm, see the table above. (4) The mulligan change in (2) above is part of what is tested. (5) Mirror matches measure policy quality, not play against other decks. (6) The early read compares against one old run, which has been a favourable draw before, so it is conservative for v2 *[wrong at this age: see the Result below, reading 1]*. **Early stop:** if, at the early read, both v2 runs score at or below 50% against `small_baseline`, I will tell the owner and offer to skip the two control runs (about 10 hours); nothing is skipped without the owner's say-so.

**Early read (2026-11-20, 01:02; reported, not part of the rule).** Both v2 runs finished without errors: `small_p2_v2a` in 3 h 33 min and `small_p2_v2b` in 3 h 26 min. The time estimates under (4) above were too high: the iterations fell from about 100 s to about 60 s within the first 20 and stayed there. At matched age (ids 101 to 103, n = 3,600 each) against `small_baseline`: v2a 57.7% [56.1, 59.3] (dmir_terror 65.2, elves 54.3, mono_red_rally 48.9, rakdos_madness 62.3) and v2b 59.2% [57.6, 60.8] (64.8, 57.2, 52.7, 62.0); v2a against v2b 50.8% [49.1, 52.4] (53.2, 46.4, 51.2, 52.2). The early-stop condition (both at or below 50%) was not met, so the baseline-recipe runs went ahead. Nothing here decides the question: `small_baseline` is one older run, made at a different time on earlier code, and the rule rests on the four pairings against the new controls. Observations recorded before the controls exist: the gain over the old run sits mostly in two decks (dmir_terror and rakdos_madness, 62 to 65%) while mono_red_rally is at 49 to 53%; the v2 seed-to-seed gap is small, but it is one pair, so it does not show that v2 is less noisy than the baseline recipe. Training diagnostics of the two v2 runs are nearly identical to each other and differ from the older baseline-recipe run `small_chunked20k` in the same way: all 4 epochs ran in every round (no KL early stop); entropy stayed higher (0.63 and 0.65 at 15 to 20k games per deck, against 0.41); explained variance is lower (0.77 against 0.82); the mean KL and clip fraction end lower (0.0015 against 0.0037, and 0.014 against 0.037), consistent with the decayed learning rate.

**Result (2026-11-20; the queue finished at 11:54, 18 h 20 min after launch).** *Outcome under the registered rule: supported.*

| v2 run against baseline-recipe run (ids 101 to 103, n = 3,600) | Score | dmir_terror | elves | mono_red_rally | rakdos_madness |
|---|---|---|---|---|---|
| v2a against basea | 54.3% [52.6, 55.9] | 56.8 | 59.1 | 44.7 | 56.6 |
| v2a against baseb | 55.8% [54.2, 57.4] | 54.3 | 52.6 | 54.8 | 61.7 |
| v2b against basea | 54.4% [52.8, 56.1] | 51.8 | 61.6 | 45.0 | 59.4 |
| v2b against baseb | 55.2% [53.5, 56.8] | 49.9 | 56.6 | 53.1 | 61.1 |
| **S, pooled (n = 14,400)** | **54.9% [54.1, 55.7]** | 53.2 | 57.4 | 49.4 | 59.7 |

S is at least 54.0% (it is 54.9%), all four pairings are above 50%, and three of four decks are above 50%; the fourth, mono_red_rally at 49.4%, leaves the deck condition with no room to spare. The interval of S plays no part in the rule. S clears its threshold by 0.9 points; the illustration above puts the chance of "supported" at 8% with no effect and 44% with a true advantage of 4 points.

*Reported readings (none enters the rule).*

1. **The early read overstated v2, and limit (6) above was wrong at this age.** Both new baseline-recipe runs beat the old `small_baseline` at matched age: basea 53.2% [51.6, 54.9] and baseb 54.8% [53.1, 56.4] (n = 3,600 each). That run had beaten two control runs in the screen (3.2: the controls scored 45.9%, 49.2% and 45.0% against it) but is the weak one at 20k (3.3: a chunked run scored 53.3% against it), so it was not a conservative yardstick: of the 8.5 points by which the v2 runs beat it (57.7% and 59.2%), about 4 belong to the controls' own lead over it and about 5 to v2. Single runs overtake one another with age, which is the run-to-run noise of F8 seen from the other side. The same may hold for the 10k persistence reading of O6 (section 7), which would make its verdict of fading stronger, not weaker.
2. **Same-recipe pairs agree closely.** v2a against v2b 50.8% [49.1, 52.4] and basea against baseb 49.4% [47.8, 51.0], gaps of 0.8 and 0.6 points; per-deck values within a pair still differ by up to 5.4 points (elves, 44.6%, basea against baseb). Two pairs do not revise the earlier noise figure (a root mean square of 3.7 over five pairs, F8 and F9).
3. **v2 beat every baseline-recipe run available at matched age:** ten pairings, 53.3% to 59.6%. Against `small_baseline` 57.7% and 59.2%; against `small_control50k` 59.6% and 57.8% and against `small_chunked20k` 54.6% and 53.3% (n = 1,200 each, interval about plus or minus 2.8); against basea and baseb as above. The two oldest runs (`small_baseline` and `small_control50k`) are about 4 points weaker than the three most recent. The ten pairings share the same two v2 runs, so they say nothing about v2's own run-to-run noise beyond the agreement of those two.
4. **The advantage grew between 10k and 20k.** At about 10k games per deck the four pairings pooled to 52.3% [50.9, 53.7] (n = 4,800; 55.2%, 51.4%, 53.7% and 48.9% singly, none readable alone); at 20k they pool to 54.9%. v2 was not slower early. The learning rate reaches 2e-5 at the evaluation age, and a decayed run is expected to be at a local best there, so part of the 20k edge may be the end of the decay; the 10k reading, taken at a learning rate of about 1.1e-4, is some evidence against that being all of it.
5. **Anchors (added after the registered queue; not part of the rule): the four 20k runs against the old baseline run's later snapshots** (fixed opponents at about 49.9k games per deck, id 259, and about 99.8k, id 519; ids 101 to 103 of each run; n = 1,200 per reading). Against the 50k snapshot: v2a 44.4% [41.6, 47.2], v2b 48.9% [46.1, 51.7], basea 42.2% [39.5, 45.1], baseb 41.3% [38.6, 44.1]. Against the 100k snapshot: v2a 38.6% [35.9, 41.4], v2b 44.2% [41.5, 47.1], basea 37.1% [34.4, 39.9], baseb 37.9% [35.2, 40.7]. The v2 pair is ahead of the baseline-recipe pair by 4.9 points against the 50k snapshot (46.7% against 41.8%) and by 3.9 points against the 100k snapshot (41.4% against 37.5%), in line with the head-to-head 4.9. At 20k the baseline recipe stands about 8 points short of the 50k snapshot and about 12 short of the 100k snapshot; v2 closes about 60% and about 30% of those gaps and reaches neither (v2b, 48.9% against the 50k snapshot, is level within sampling error; v2a is not). If the baseline recipe's gain from 20k to 50k were spread evenly, v2 at 20k would stand at roughly 30 to 40k games per deck of the baseline recipe; this translation is rough, not a measurement. The two v2 runs differ by 4.5 and 5.6 points against these anchors although v2a won the head-to-head (50.8%): a fixed opponent adds matchup noise of its own.
6. **Training diagnostics** (four runs; all 4 epochs ran in every round of every run, so the KL early stop never fired): explained variance after 5k games per deck 0.77 (v2) against 0.83 (baseline recipe); entropy at 15 to 20k 0.63 and 0.65 against 0.40; mean KL 0.0015 against 0.0039 and clip fraction 0.014 against 0.038 over the same span. Within a recipe the two runs are close in every column. The v2 critic explains less variance (gamma 1 returns are noisier), and its policy stays more random in training while scoring higher in greedy play.
7. **Time.** v2: 3 h 33 min and 3 h 26 min (about 60 s per iteration of 384 games after the first twenty); baseline recipe: 4 h 31 min and 4 h 43 min (about 19 s per iteration of 96 games; the second run slowed to about 30 s per iteration for its last hour because other programs on the machine were using the CPU). For the same games v2 takes about 20% less time. The 18 registered evaluations took about 2 hours; the 8 anchor evaluations 26 minutes.

**What it means.** The bundle of three changes is worth about 5 points (S = 54.9%) at 20k games per deck in same-deck mirror matches, and the registered rule calls that supported, with thin margins: 0.9 points over the threshold, three decks of four, two runs per arm. The edge sits in rakdos_madness (59.7%) and elves (57.4%), not in mono_red_rally (49.4%), a deck whose scores against single baseline-recipe runs range from 44.7% to 54.8%. It is far from "20k games equal 50k": against the old run's 50k snapshot v2 is still at 44% to 49%. Not known: which of the three changes carries it (decay alone gave about 2 points from 100k, so the other two probably carry most); whether the edge holds at longer horizons; how much of it is the end of the decay.

**Next.** Decision D8 (section 11; answered the same day, see 9.5). When this result was written no default had been changed. The anchors and the readings above were added to this section after the queue finished; the registered rule and the registered list of evaluations were not changed.

### 9.5 Phase 2b: the v2 recipe at 50k games per deck (launched 2026-11-20, decision D8)

The owner answered D8 on 2026-11-20: "go ahead and make the config change then queue up 2 v2 runs as indicated". Read as: the configuration change of the recommended option (v2 as the default recipe for new runs) and the two v2 runs of the cleaner design, with that design's control continuations, which run last and can be dropped without losing the v2 runs. This section was written before the first of these runs started; nothing in it can have been influenced by a result. **No code changed.**

**The configuration change.** One new file, `training_configs/small_v2.json`: the 4-deck small league under the v2 recipe, the default base for new small-league runs. It extends `small_league.json` and sets `games_per_iteration` 96, `ppo.gamma` 1.0, `ppo.gae_lambda` 0.97 and `ppo.max_token_rows` 40000 (league `small_v2`, `total_games` 100000). The learning-rate decay is not a configuration key; it is applied by `analysis/eval/run_lr_decay.py`, so a run of the default recipe is launched as `python analysis/eval/run_lr_decay.py --config ../training_configs/<config extending small_v2.json> --lean <ceil(total_games / 96)> --lr-start 2e-4 --lr-end 2e-5 --decay-games <total_games>`. Deliberately not changed: `baseline_settings.json`, `PPO_DEFAULTS` and the earlier configs (editing them would silently change what every existing config means, the Phase 2 controls included, and the tests pin them; they keep describing the baseline recipe), and `main_league.json` (the 11-deck league keeps its own 60-game iteration; v2 was tested on four decks only). A config that extends `small_v2.json` must not define its own `ppo` object, because a child's replaces the parent's.

**Arms.**

| League | Recipe | How it is made | Total |
|---|---|---|---|
| `small_p2b_v2a`, `small_p2b_v2b` | **v2:** lr decays linearly 2e-4 to 2e-5 over 50,000 games; gamma 1.0, lambda 0.97; 96 games per deck per iteration | From scratch, unseeded (independent draws): `run_lr_decay.py --lean 521 --lr-start 2e-4 --lr-end 2e-5 --decay-games 50000` | 521 iterations, 50,016 games per deck |
| `small_p2b_basea`, `small_p2b_baseb` | **baseline recipe:** constant lr 2e-4; gamma 0.99, lambda 0.95; 24 games per deck per iteration | Branches of `small_p2_basea` and `small_p2_baseb` at 20,016 games per deck (`branch_league.py`), continued with `--lean 1250 --lr-start 2e-4 --lr-end 2e-4 --decay-games 1` | 1,250 more iterations, 50,016 games per deck |

Configurations: `small_p2b_v2a_50k.json`, `small_p2b_v2b_50k.json`, `small_p2b_basea_50k.json`, `small_p2b_baseb_50k.json`. The controls are branches, not in-place continuations, so the Phase 2 leagues stay exactly as they were evaluated. A branch carries the live networks with their Adam state, the mulligan networks, the opponent statistics, the snapshot window and the progress count; the entropy coefficient and the minibatch ramp follow cumulative games, so they continue where they were. Order of the runs: both v2 runs, an early read of them, both control continuations, then the remaining evaluations. Expected: about 8.7 hours per v2 run (521 iterations at the 60 s seen in Phase 2) and about 6.8 hours per continuation (1,250 iterations at about 19 s): about 31 hours of runs and about 3 hours of evaluation.

**Evaluations** (as in Phase 2: mirror matches, greedy, paired seeds, Wilson 95% intervals). Matched age means snapshot ids 257 to 259, 49,536 to 49,920 games per deck (the last id of a 50,016-game run is 259); 300 games per deck per id, n = 3,600 per pairing, unless stated.

- *Decides:* each v2 run against each control continuation (four pairings, n = 14,400 pooled).
- *Early read, after the two v2 runs:* each v2 run against `small_baseline` at matched age, and the two v2 runs against each other.
- *Reported:* the two continuations against `small_baseline` at matched age and against each other; each of the four 50k runs against `small_baseline` at about 100k games per deck (fixed snapshot id 519: the v2 runs at n = 3,600, the continuations at n = 1,200; does v2 at half the games reach the old 100k run?); the trajectory at about 20k, 30k and 40k games per deck (ids 101 to 103, 154 to 156 and 206 to 208; the four v2-against-control pairings each, 100 games per deck per id, n = 1,200 each); the training diagnostics (explained variance, KL, entropy, clip fraction, epochs run) of all four runs.

**Decision rule, fixed before any result exists.** Let S50 be the pooled score of the four deciding pairings (n = 14,400). *Confirmed* if S50 is at least 52.0%, each of the four pairings is above 50%, and at least three of four decks are above 50% in the pooled per-deck scores. *Contradicted* if S50 is at most 50.0%. *Inconclusive* otherwise. The margin is lower than Phase 2's 54.0% because this asks whether an effect already supported at 20k (S = 54.9%) is still there, not whether there is one: at least 2 points, in every pairing. *An illustration of the rule, not a measurement* (simulated as in 9.4: run strengths with 3 points of standard deviation, sampling noise of 0.8 points per pairing, the deck condition left out, so the true rates are slightly lower):

| True advantage of v2 (points) | 0 | 2 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|
| Confirmed | 14% | 32% | 55% | 66% | 75% | 89% |
| Contradicted | 50% | 25% | 9% | 5% | 2% | 0% |

At 2 points of run noise the confirmed row is 11%, 38%, 72%, 84%, 92%, 99%; at 4 points, 15%, 28%, 45%, 53%, 62%, 76%. So an advantage of 5 points (the Phase 2 estimate) is confirmed about two times in three, and none about one time in seven; two runs per arm cannot do better.

**What each outcome means.** *Confirmed:* the advantage is seen at 20k and at 50k, with different runs on the v2 side; v2 is the recipe of the next long run. *Inconclusive:* the advantage at 50k is probably under 4 points; v2 stays the default (nothing argues against it), and the 50k readings are reported with the trajectory. *Contradicted:* the advantage seen at 20k is not seen at 50k; the default is reconsidered before a long run is started (decay with the baseline's other settings, or the baseline recipe).

**Limits, stated in advance.** (1) Two runs per arm, see the illustration. (2) The controls are the Phase 2 controls continued, not new draws: if basea and baseb were both stronger or weaker than a typical baseline-recipe run, the 20k and 50k readings share that error. (3) The v2 runs of this block decay over 50,000 games, so at 20k their learning rate is about 1.3e-4, not 2e-5: their 20k readings are not a repeat of Phase 2's, and the end of the decay now falls at the 50k evaluation age, as it did at 20k in Phase 2. (4) The bundle is still not split. (5) Mirror matches measure policy quality, not play against other decks. (6) `small_baseline` has been strong in some readings and weak in others (9.4, reading 1): the early read and the 100k anchor are not the decision. **Early stop:** if, at the early read, both v2 runs score below 47.5% against `small_baseline`, I will tell the owner and offer to skip the two continuations (about 13 hours); nothing is skipped without the owner's say-so. Under the simulation's assumptions (the old run standing 2.5 points above a typical control at 50k, as in the screen) that happens in one replication in three with no advantage and in about 4% with an advantage of 5 points.

**Early read (2026-11-21 06:04).** Both v2 runs finished: `small_p2b_v2a` in 8 h 52 min (slowed for part of that time by other programs on the machine), `small_p2b_v2b` in 8 h 02 min; 521 iterations each, no errors. Their diagnostics keep the Phase 2 shape (last 5,000 games, v2a / v2b: explained variance 0.78 / 0.79, entropy 0.48 / 0.51, KL 0.0007 and clip fraction 0.006 in both, all four PPO epochs run in every iteration). The registered early read, at matched age (ids 257 to 259, n = 3,600 per pairing):

| Pairing | Score of the first run | dmir_terror | elves | mono_red_rally | rakdos_madness |
|---|---|---|---|---|---|
| `small_p2b_v2a` against `small_baseline` | 52.8% [51.2, 54.5] | 46.2 | 57.1 | 51.7 | 56.3 |
| `small_p2b_v2b` against `small_baseline` | 56.2% [54.6, 57.9] | 51.8 | 60.2 | 50.4 | 62.6 |
| `small_p2b_v2a` against `small_p2b_v2b` | 47.1% [45.4, 48.7] | 46.8 | 45.1 | 48.8 | 47.6 |

The early-stop condition (both v2 runs below 47.5% against `small_baseline`) was not met, so the continuations were not put to the owner and went ahead. Two readings, neither of them the decision. (1) The v2 lead over the old baseline run is smaller than at 20k: in Phase 2 the same two recipes scored 57.7% and 59.2% against it at matched age (9.4), now 52.8% and 56.2%. Either the old run gained on the typical baseline-recipe run between 20k and 50k (it was the weak one at 20k, 9.4 reading 1), or the v2 advantage shrank; the continuations against the same run, reported below once they exist, separate the two. (2) The two v2 runs differ by 2.9 points (the second ahead in all four decks), against 0.8 points the other way at 20k. A gap of this size between two runs of one recipe is inside the 3 points of standard deviation per run that the simulation of the rule assumes (about 4 points for the gap between two runs). The decision is the four pairings against the control continuations, which come after the continuations have run (about 14 hours).

**Result (2026-11-21; the queue finished at 20:41, 32 hours after launch).** *Outcome under the registered rule: confirmed.*

| v2 run against control continuation (ids 257 to 259, n = 3,600) | Score | dmir_terror | elves | mono_red_rally | rakdos_madness |
|---|---|---|---|---|---|
| v2a against basea | 57.4% [55.8, 59.0] | 53.9 | 61.9 | 58.0 | 55.9 |
| v2a against baseb | 52.9% [51.3, 54.5] | 48.7 | 56.4 | 53.1 | 53.3 |
| v2b against basea | 59.0% [57.4, 60.6] | 54.1 | 63.6 | 58.3 | 59.9 |
| v2b against baseb | 57.6% [56.0, 59.2] | 49.0 | 66.4 | 57.3 | 57.6 |
| **S50, pooled (n = 14,400)** | **56.7% [55.9, 57.5]** | 51.4 | 62.1 | 56.7 | 56.7 |

S50 is at least 52.0% (it is 56.7%, 4.7 points over the threshold; Phase 2 cleared its threshold by 0.9), each of the four pairings is above 50% (the lowest is 52.9%) and all four decks are above 50% (the rule needs three; the weakest is dmir_terror at 51.4%, which is below 50% against baseb in both pairings). The interval of S50 plays no part in the rule, and it counts games, not runs: each v2 run and each control run sits in two pairings, so the four are not four confirmations. By the illustration above, a score of 56.7% or more arises with no advantage at all about 1 time in 60 at 3 points of run noise (1 in 1,000 at 2 points, 1 in 20 at 4).

*Reported readings (none enters the rule).*

1. **The old baseline run gained on the controls; v2's lead over them did not shrink.** This answers the question left open by the early read. At 20k the two controls beat `small_baseline` at matched age (53.2% and 54.8%, 9.4 reading 1); at 50k they lose to it: basea 45.1% [43.4, 46.7] (46.2 / 46.6 / 37.2 / 50.2 in the order of the table's deck columns) and baseb 49.7% [48.1, 51.3] (54.4 / 52.1 / 39.1 / 53.1), n = 3,600 each. The old run gained about 6.6 points on the pair (the mean 54.0% became 47.4%) while v2's score against the pair went from 54.9% to 56.7%, which accounts for v2's score against the old run falling from 58.5% to 54.5% (mean of the two runs). Single runs overtake one another with age (F8; 9.4 reading 1), and the old run is again no stable yardstick. The controls are furthest behind it in mono_red_rally (37.2% and 39.1%). They do not look unusually weak: 45.1% and 49.7% sit close to the 45.0% to 49.2% that the screen's control runs scored against it (3.2, F8).
2. **At half the games v2 stands level with the old run at 100k.** Against its 100k snapshot (fixed id 519) v2a scores 47.3% [45.7, 49.0] and v2b 51.4% [49.8, 53.0] (n = 3,600 each); the controls 41.8% [39.1, 44.6] and 44.0% [41.2, 46.8] (n = 1,200 each). The means are 49.4% for v2 and 42.9% for the controls, a gap of 6.5 points where the same two pairs at 20k were 3.9 apart (9.4 reading 5). The old run is one run, and it gained on the controls between 20k and 50k (reading 1): this is level with one fixed yardstick, not a general equivalence of 50k and 100k games.
3. **The lead is present at every checkpoint.** The four v2-against-control pairings pooled (100 games per deck and id, n = 4,800 each): 56.1% [54.7, 57.5] at about 20k, 57.7% [56.3, 59.1] at 30k and 58.9% [57.5, 60.3] at 40k, then 56.7% [55.9, 57.5] at 50k (300 games per deck and id, n = 14,400). The 20k reading repeats Phase 2's comparison (54.9%) with two new v2 runs against the same controls at the same state; these runs were at a learning rate of about 1.3e-4 then, far from the end of their decay, so the edge is not just the end of the decay. Of the sixteen pairings one is not above 50% (v2a against basea at 20k, 49.5% [46.7, 52.3]); the highest is 63.3% (v2b against basea at 40k). The four pooled readings differ by 2.8 points at most, which shows no trend.
4. **Two same-recipe pairs differ more at 50k than at 20k.** v2a against v2b 47.1% [45.4, 48.7] (v2b ahead in all four decks), basea against baseb 46.8% [45.1, 48.4] (baseb ahead in three decks, level in dmir_terror at 50.1%): gaps of 2.9 and 3.2 points against 0.8 and 0.6 at 20k. They are of the order of the root mean square of 3.7 over five pairs (F8, F9), which stays the working figure. The lowest pairing of the rule, v2a against baseb (52.9%), pairs the weaker v2 run with the stronger control; the highest, v2b against basea (59.0%), the reverse.
5. **Training diagnostics** (the last 5,000 games; v2a / v2b / basea / baseb): explained variance 0.78 / 0.79 / 0.85 / 0.83; mean KL 0.0007 / 0.0007 / 0.0031 / 0.0033; clip fraction 0.006 / 0.006 / 0.029 / 0.031; entropy 0.48 / 0.51 / 0.28 / 0.27. All four epochs ran in every round except in 0.12% of the rounds of one 5,000-game bin in each control (20 to 25k in basea, 25 to 30k in baseb), where the KL early stop fired; it never fired in the v2 runs. The v2 runs end with a settled update (learning rate 2e-5) and about twice the policy entropy of the baseline recipe, while playing stronger in greedy mirrors; their critic explains less variance, as at 20k.
6. **Time.** `small_p2b_v2a` 8 h 52 min (about an hour and a quarter of it at 90 to 110 s per iteration instead of about 55 s, because other programs on the machine were using the CPU), `small_p2b_v2b` 8 h 02 min (521 iterations of 384 games); the continuations 6 h 18 min and 6 h 14 min for 30,000 games per deck (1,250 iterations of 96 games, about 18 s each). Per game v2 is again about 20% faster. The 26 evaluations took 2 h 33 min; the whole queue 32 hours (estimated about 34).

**What it means.** The v2 recipe's lead over the baseline recipe is not a feature of the 20k horizon. With two new v2 runs it is 56.7% at 50k (every pairing and every deck above 50%), it was already there at 20k (56.1% against the same controls) and at 30k and 40k, and at 50k the v2 runs stand level with the old run's 100k snapshot where the controls are about 6 points short of it. The registered rule calls it confirmed, by 4.7 points where Phase 2 cleared its threshold by 0.9. Not shown: which of the three changes carries it (the bundle is not split); that v2 keeps gaining beyond 50k (its decay ends there, and the baseline's own gain from 50k to 100k was at most 3 points, F2); that the lead holds outside mirror matches; and a fresh draw of the control side (the controls are the Phase 2 runs continued, so the 20k and 50k readings share them, and two runs per arm leave the rule's own caveat standing).

**Next.** Decision D9 (section 11). This result changed nothing: `small_v2.json` is already the default for new small-league runs, and `main_league.json` and the pinned baseline settings are as they were. The registered rule and the registered list of evaluations were not changed; the readings above were added after the queue finished and none enters the rule.

### 9.6 Phase 2c: the long v2 run (launched 2026-11-21, decision D9)

The owner answered D9 on 2026-11-21: "go ahead and start the long v2 run from scratch with decay stretch as indicated; for now main league should be left alone. When we finish testing our methodology, we can look at the larger leagues again". Read as: the run recommended in D9, and a ruling that `main_league.json` stays as it is until the methodology testing is finished (added to 2.2). This section was written before the run started; nothing in it can have been influenced by a result. **No code changed.**

**The question.** v2 beats the baseline recipe at matched age from 20k to 50k games per deck (9.4, 9.5). It has not been shown to keep gaining beyond 50k, where the baseline run gained at most 3 points (F2: 52.8% for its 99.8k snapshot against its 49.9k snapshot). Phase 2c asks what a v2 run gains from doubling its games.

**The run.** One league, `small_p2c_v2long` (`training_configs/small_p2c_v2long_100k.json`, extends `small_v2.json`), from scratch and unseeded (an independent draw): `run_lr_decay.py --lean 1042 --lr-start 2e-4 --lr-end 2e-5 --decay-games 100000`, 1,042 iterations of 96 games per deck, 100,032 games per deck, the learning rate decaying linearly over the whole run (about 1.1e-4 at 50k). The last snapshot id is 520. Expected: about 16 hours at the 55 s per iteration of the Phase 2b v2 runs, plus about 1.5 hours of evaluation. Every evaluation runs after the training, so the six workers are never shared; mid-run, only the training diagnostics (explained variance, KL, entropy, clip fraction, epochs run, learning rate) are read.

**Evaluations** (mirror matches, greedy, paired seeds, Wilson 95% intervals; 300 games per deck and id unless stated; the 100k read is ids 518 to 520, 99,648 to 100,032 games per deck; the 50k read of a run is ids 257 to 259).

- *Decides:* the long run at 100k against each of the two Phase 2b v2 runs at 50k (`small_p2b_v2a`, `small_p2b_v2b`; both decayed to 2e-5 at 50k, as the long run does at 100k): two pairings, n = 3,600 each.
- *Reported:* (R1) the long run at 100k against the old baseline run's 100k snapshot (id 519), n = 3,600; (R2) the long run at 100k against its own 50k snapshots (the comparison of F2), n = 3,600; (R3) the long run at 50k against each Phase 2b v2 run at 50k (the cost of stretching the decay: the long run is at about 1.1e-4 there, the others at 2e-5), n = 3,600 each; (R4) its learning curve, the long run at about 20k, 30k, ..., 90k (ids 101 to 103, 154 to 156, 206 to 208, 257 to 259, 311 to 313, 363 to 365, 415 to 417 and 467 to 469) against the old baseline run's 100k snapshot (id 519), 100 games per deck and id, n = 1,200 each, next to the Phase 2b runs' readings against it at 50k (v2a 47.3%, v2b 51.4%; the controls 41.8% and 44.0%); (R5) the training diagnostics and the time.

**Decision rule, fixed before any result exists.** Let G be the pooled score of the two deciding pairings (n = 7,200): the gain from doubling the games, each end of it at the end of a decay. *Keeps gaining* if G is at least 55.0%, both pairings are above 50%, and at least three of four decks are above 50% in the pooled per-deck scores. *Plateau* if G is at most 53.0% (the baseline recipe's own gain from 50k to 100k was 52.8%, F2: no better than that). *Inconclusive* otherwise. *An illustration of the rule, not a measurement* (simulated as in 9.5: run strengths with 3 points of standard deviation, sampling noise of 0.83 points per pairing, the deck condition left out, so the true rates are slightly lower):

| True gain of doubling (points) | 0 | 2 | 3 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|
| Keeps gaining | 9% | 21% | 29% | 50% | 60% | 79% |
| Plateau | 79% | 61% | 50% | 30% | 21% | 9% |
| Inconclusive | 12% | 18% | 21% | 21% | 19% | 12% |

At 2 points of run noise the keeps-gaining row is 2%, 12%, 21%, 50%, 65%, 88% and the plateau row 88%, 66%, 50%, 21%, 12%, 2%; at 4 points, 15%, 27%, 34%, 49%, 57%, 72% and 73%, 58%, 50%, 34%, 27%, 15%. The standard deviation of G is about 3.7 points at 3 points of run noise (2.5 at 2, 4.9 at 4). So one long run cannot tell a gain of 3 points from a gain of 5; the registered thresholds mainly protect against calling a plateau a gain (9% with no gain at all) and a real gain of 8 points a plateau (9%).

**What each outcome means.** *Keeps gaining:* the second 50k games pay more than under the baseline recipe; longer v2 runs are worth their cost, and the next long run goes beyond 100k or takes v2's 100k as its reference. *Plateau:* the second 50k pay no more than under the baseline recipe; the levers are elsewhere (data rate, structure, capacity: Phases 3 and 4), and this run is the reference for what v2 reaches. *Inconclusive:* a second seed (another 16 hours) is the registered next step, decided by the owner.

**Limits, stated in advance.** (1) One run: G has a standard deviation of about 3.7 points from run noise alone; the Wilson interval of G counts games, not runs. (2) The 50k side is the two Phase 2b runs, so G also carries their draw (v2b stands 2.9 points above v2a at 50k, 9.5 reading 4). (3) The long run's decay is stretched, so its 50k reading is not a repeat of the Phase 2b runs' (R3 measures the difference); G compares two ends of decays. (4) The bundle is not split; mirror matches only; the old baseline run is an imperfect yardstick (it changed rank against the controls between 20k and 50k, 9.5 reading 1), so R1 and R4 show levels against one fixed run, not the size of a gain. (5) No stop on strength is registered: a stretched decay is expected to lag at the midpoint, so a weak mid-run reading would not justify stopping; the run is stopped early only for a failure (a crash the launcher cannot recover, non-finite losses, a collapse of entropy or of the update).

**Result (2026-11-22; the queue finished at 15:35, 18 hours 29 minutes after launch).** *Outcome under the registered rule: keeps gaining.*

| Long run at 100k (ids 518 to 520) against a Phase 2b v2 run at 50k (ids 257 to 259), n = 3,600 | Score | dmir_terror | elves | mono_red_rally | rakdos_madness |
|---|---|---|---|---|---|
| against `small_p2b_v2a` | 59.3% [57.7, 60.9] | 65.7 | 57.4 | 55.8 | 58.2 |
| against `small_p2b_v2b` | 55.8% [54.2, 57.4] | 64.2 | 48.9 | 55.1 | 54.9 |
| **G, pooled (n = 7,200)** | **57.5% [56.4, 58.7]** | 64.9 | 53.2 | 55.4 | 56.6 |

G is at least 55.0% (it is 57.5%, 2.5 points over the threshold), both pairings are above 50% (the lower is 55.8%) and all four decks are above 50% in the pooled scores (the rule needs three; the weakest is elves at 53.2%, which is below 50% against v2b alone, 48.9%); G is not at most 53.0%. The interval of G plays no part in the rule and counts games, not runs: the long run sits in both pairings, so they are not two confirmations. In the simulation of the rule above, a score of 57.5% or more arises with no gain at all about 1 time in 45 at 3 points of run noise (1 in 1,000 at 2 points, 1 in 16 at 4), and with a true gain of 3, 5 and 8 points in 11%, 25% and 55% of replications (at 3 points of run noise). So no gain is unlikely, and the data lean towards a gain larger than 3 points, but one run cannot pin the size.

*Reported readings (none enters the rule).*

1. **The second doubling paid about 8 points, where the baseline recipe's paid about 3.** The long run at 100k (ids 518 to 520) against its own 50k snapshots (ids 257 to 259) scores 58.2% [56.6, 59.8] (n = 3,600; dmir_terror 66.3, rakdos_madness 56.6, elves 55.1, mono_red_rally 54.8), against 52.8% for the baseline run's doubling (F2), whose gain sat in one deck (rakdos_madness) with mono_red_rally below 50%. All four decks are above 54% here. These are two single runs, so their 5.4-point difference is about one standard deviation of the difference between two single-run gains (roughly 5 points at 3 points of run noise): a lead, not a measured ratio. This reading and G share the long run, so they do not confirm each other.
2. **Against the old baseline run's 100k snapshot (id 519) the long run scores 59.1% [57.5, 60.7]** (n = 3,600; dmir_terror 57.6, elves 60.6, mono_red_rally 60.0, rakdos_madness 58.4). The two 50k v2 runs scored 47.3% and 51.4% against it and the continued controls 41.8% and 44.0% (9.5, reading 2): the second 50k games take v2 from level with that run to about 10 points above it (59.1% against the mean 49.4%). That run has been strong at some ages and weak at others (9.5, reading 1), so this is a level against one fixed run, not a general size.
3. **The learning curve flattens over the last 20k games.** The long run against the same snapshot (n = 1,200 per point, an interval of about plus or minus 2.8 points; the 100k point is the n = 3,600 reading above, plus or minus 1.6):

| Games per deck (about) | 20k | 30k | 40k | 50k | 60k | 70k | 80k | 90k | 100k |
|---|---|---|---|---|---|---|---|---|---|
| Score | 38.4 | 39.3 | 49.4 | 51.1 | 52.2 | 58.2 | 61.5 | 61.3 | 59.1 |
| Learning rate (units of 1e-5) | 16.4 | 14.6 | 12.8 | 11.0 | 9.2 | 7.4 | 5.6 | 3.8 | 2.0 |

   The 20k reading is in line with the Phase 2 v2 runs at 20k against the same snapshot (38.6% and 44.2%, 9.4). The curve crosses level with the snapshot between 40k and 50k (the Phase 2b v2 runs stood at 47.3% and 51.4% at 50k), rises about 10 points between 60k and 80k, and shows no further gain over the last 20k games (61.5, 61.3, 59.1). With one run and an interval of 2.8 points, the last three readings are indistinguishable from each other and from a slow rise of 1 to 2 points per 10k games; a plateau at this level, the small learning rate of those games (5.6e-5 falling to 2e-5) and noise are not separable from this run.
4. **Stretching the decay cost little at the midpoint.** At 50k the long run (learning rate 1.1e-4) scores 49.7% [48.1, 51.3] against v2a and 47.8% [46.2, 49.4] against v2b, which had decayed to 2e-5 by then (pooled 48.8% [47.6, 49.9], n = 7,200; dmir_terror 49.8, elves 47.9, mono_red_rally 46.1, rakdos_madness 51.3). Where the three decays differ most, a fivefold difference in learning rate, the strengths differ by about 1.2 points, inside the run noise (three runs). So the end of a decay is not worth much by itself, and most of G is the second 50k games.
5. **The three 100k snapshots agree, and the pairings differ as the two 50k runs do.** Pooled over the two pairings, ids 518, 519 and 520 score 58.5%, 56.8% and 57.3%: no snapshot drives G. The pairing against v2b (55.8%) is 3.5 points below the one against v2a (59.3%), as v2b stands 2.9 points above v2a at 50k (9.5, reading 4) and the long run at 50k scores 1.9 points lower against v2b than against v2a.
6. **Training diagnostics** (the last 5,000 games): explained variance 0.804, mean KL 0.0006, clip fraction 0.0046, entropy 0.392. All four PPO epochs ran in every round, the KL early stop never fired (zero in all 20 bins of 5,000 games) and no non-finite value appears in the log. Entropy fell from 0.82 in the first 5,000 games to 0.39 and has been flat since 75k (0.389 to 0.398); explained variance rose slowly, from 0.76 at 5 to 10k to 0.80. At 45 to 50k, with the learning rate near 1.1e-4, KL was 0.0032 and clip fraction 0.033, against 0.0007 and 0.006 for the Phase 2b v2 runs at that age (rate 2e-5 to 3e-5): a larger update at the larger rate. At 100k the run still has higher entropy and lower explained variance than the baseline recipe had at 50k (0.39 against 0.27 to 0.28; 0.80 against 0.83 to 0.85, 9.5 reading 5).
7. **Time.** Training took 17 h 17 min (1,042 iterations of 384 games; 155.4 ms per game over the run, collection 67% and update 33% of the time; the Phase 2b v2b run, uncontended, 144.4 ms per game). The pace was 51 to 59 s per iteration until about 09:40 on 11-22 and 69 to 80 s from about 10:00 to the end, because another program on the machine was using the CPU (a sample around midday showed a game at about a third of the machine and the six workers at about 60%); that cost about 1.2 hours. The 14 evaluations took 1 h 12 min (estimated 1.5 hours); the whole queue 18 h 29 min (estimated about 17.5 hours).

**What it means.** Under the registered rule v2 keeps gaining from 50k to 100k games per deck: the long run beats two v2 runs of half the games by 57.5% (both pairings and all four decks above 50%), beats its own 50k snapshots by 58.2%, and stands about 10 points above the old run's 100k snapshot where the 50k v2 runs stood level with it. The second doubling paid about 8 points where the baseline recipe's paid about 3 (F2), and the gain is spread over all four decks, mono_red_rally included. A score this high is rare with no gain at all (1 in 45), common for a gain of about 8 points (55% of replications) and uncommon for 3 (11%). Not shown: that the gain continues past 100k (the curve is flat within noise over the last 20k games, where the learning rate is falling from 5.6e-5; a plateau at this level, a small learning rate and noise are not separable from this run); the size of the gain (one run: the standard deviation of G from run noise alone is about 3.7 points); which of the three changes carries it (the bundle is not split); that it holds outside mirror matches; and anything about the 11-deck league.

**Next.** Decision D10 (section 11). This result changed nothing: `small_v2.json` stays the default for new small-league runs, and `main_league.json` and the pinned baseline settings are as they were (2.2). The registered rule and the registered list of evaluations were not changed; the readings above were added after the queue finished and none enters the rule.


---

## 10. Limitations and threats to validity

1. **Single seeds** everywhere in 3.2 to 3.5, and Wilson intervals that ignore run-level variance. The one measurement of it among branches of one checkpoint: two identical decay branches differ by 2.2 points (9.3).
2. **Evaluation is greedy and in mirrors.** Training samples from the policy, and cross-deck play is not measured by these comparisons.
3. **Most training data predates the engine game-end fix** (about 0.4% of decisions were affected); no rollback was made, by owner ruling.
4. **The baseline run was paused and resumed** and changed configuration: the first 56,640 games per deck used 10 workers and a twin, the rest 6 workers and the chunked update.
5. **Unit-health states come from the final networks' play**, a distribution shift for early snapshots; the thresholds are conventional, not calibrated.
6. **The throughput profile is one process, 48 sampled games**, and cProfile inflates interpreter overhead.
7. **The literature transfers imperfectly** (continuous control, Atari, Procgen, other card games). Two 2026 preprints are recent and unreplicated.
8. **Estimates are labelled estimates** (the speed-up in O8, the search cost in O9, the run durations).
9. **The review changed no code or configuration.** The new files are logs and this document.
10. **Phase 2 rests on two runs per arm** and passed its rule narrowly (S = 54.9% against a threshold of 54.0%, three decks of four, mono_red_rally at 49.4%). Its four pairings share the same four runs, so they are not four confirmations; it tests a bundle at one horizon (20k games per deck), where the decay ends at the evaluation age; and the older yardsticks differ from the newer runs by about 4 points and by age (9.4, readings 1 and 3).
11. **Phase 2b rests on two v2 runs and the two Phase 2 controls continued.** Its four pairings share those four runs, so S50 = 56.7% is not four confirmations; the 20k and 50k readings share the controls' draw; the bundle is still not split; v2 has no reading beyond 50k games per deck in Phase 2b, where its decay ends (Phase 2c reads it to 100k, 9.6); and the old baseline run changed rank against the controls between 20k and 50k (9.5, reading 1), so it stays an unstable yardstick.
12. **Phase 2c rests on one long v2 run.** G = 57.5% compares it with two other runs, and its Wilson interval counts games, not runs: the standard deviation of G from run noise alone is about 3.7 points (3 points per run), so the size of the gain is poorly pinned; the 50k side is the two Phase 2b runs, whose own gap is 2.9 points; the curve is read against one old run at 100 games per deck and id, so its last 20k games can be called neither a plateau nor a slow rise; the bundle is still not split; and mirror matches on four decks say nothing about the 11-deck league (9.6).

---

## 11. Decisions requested

| # | Decision | Recommendation |
|---|---|---|
| D1 | Start Phase 1 (three branch arms, the mulligan comparison and the 5k gates at two learning rates)? | Yes; about 20 hours of compute, all within the 6-core budget. **Approved and run 2026-11-18 to 11-19 (about 19 hours); results in 9.2.** |
| D2 | Which structural project comes first, the privileged critic (O5) or the shared network (O6)? | O5 first: smaller, contained, best literature support, and its diagnostic can stop it early. **Update 2026-11-18: the diagnostic stopped it (O5 step 0: no detectable gain from hidden information); O6's transfer test gave 59.4% at 5k but only 51.8% at 10k (fading; see O6), so neither structural project is recommended now.** |
| D3 | Approve (a) the padded-step fix (O12), (b) promoting the unit-health and profiling scripts into the repository, and (c) separately, the new max log-ratio metric, which needs a pin regeneration? | **Approved and implemented 2026-11-18 (all three); uncommitted.** |
| D4 | Is a many-core machine acceptable as a way to a roughly 10 times higher data rate? | Open; useful mainly for seeded experiments and for O6 and O7. |
| D5 | Update TRAINING_IMPROVEMENT_PLAN.md with the results in section 3, and commit this document? | Yes. |
| D6 | What is the next compute block after Phase 1? | Confirm the one positive lead before building on it: a second decay branch and a second constant-lr branch from the same 100,008-game state (about 11 hours with evaluations; decay against control in a 2 x 2 reading, and branch-to-branch noise measured directly). Then Phase 2 with decay in the baseline recipe. Alternative: go straight to Phase 2 (decay, gamma 1 / lambda 0.97, 96 games per iteration, two seeds each, 20k from scratch, about 20 hours), which tests decay again but confounded with the other changes. Not recommended now: a 20k run of the wider network (neither gate passed). **Owner's answer 2026-11-19: the second decay branch only. Result 2026-11-19: inconclusive by its registered rule (50.4% [48.7, 52.0] against the control; see 9.3).** |
| D7 | What is the next compute block after the second decay branch? | Do not spend the second constant-lr branch (about 5 hours; the registered next step for an inconclusive result): at the measured branch noise it would not resolve a 2-point effect and would not change the plan. Keep decay as a free default and run Phase 2 (decay, gamma 1 / lambda 0.97, 96 games per iteration; two seeds each, 20k from scratch, about 20 hours), whose expected effect is the largest left (the from-scratch arms: decay 55.9% and 57.8%, gamma 1 54.6%, one seed each). D4 gains weight: a many-core machine is the only affordable way to resolve effects under 3 points. If the owner prefers the registered step, it is a 5-hour run on 6 workers. **Owner's answer 2026-11-19: Phase 2 ("Let's go with phase 2"); finished 2026-11-20, supported by its registered rule (S = 54.9% [54.1, 55.7]; see 9.4).** |
| D8 | What follows Phase 2 (supported, narrowly: 54.9% at 20k)? | Adopt v2 as the default recipe for new runs: lr decayed linearly to 10% over the planned run length, gamma 1 with lambda 0.97, 96 games per deck per iteration. This is a configuration change only; nothing has been changed yet. Then make the next long run a v2 league and read it at matched ages (20k, 50k, 100k) against the old baseline run, with a rule registered before it starts; its 50k reading, about 9 hours in, is the longer-horizon confirmation. The old run is an imperfect yardstick (strong in some readings, weak at 20k), so that reading can show a gross failure but not the size of the gain. Cleaner and dearer (about 31 hours): two v2 runs from scratch to 50k with the decay stretched to 50k, and basea and baseb continued from 20k to 50k at constant lr, read as in Phase 2. Not recommended now: splitting the bundle (three arms of two runs each could not resolve effects under about 4 points, and the decay-only branches of Phase 1 already gave about 2). **Owner's answer 2026-11-20: "go ahead and make the config change then queue up 2 v2 runs as indicated". Done: `training_configs/small_v2.json` added as the default recipe for new small-league runs (additive: no existing config, `baseline_settings.json` or `PPO_DEFAULTS` changed), and Phase 2b queued: two v2 runs from scratch to 50k, then the two baseline-recipe runs continued from 20k to 50k as the controls of the cleaner design, which can be dropped (9.5).** **Result 2026-11-21: confirmed by its registered rule (S50 = 56.7% [55.9, 57.5]; see 9.5).** |
| D9 | What is the next compute block after Phase 2b (confirmed)? | A long v2 run: one new league from scratch with the decay stretched over 100k games per deck (1,042 iterations, about 16 hours at about 55 s per iteration), read at 20k, 50k and 100k against the Phase 2b v2 runs and the old baseline run, with a rule registered before it starts. It answers what v2 has not shown, whether it keeps gaining beyond 50k, where the baseline gained at most 3 points (F2); a second seed (another 16 hours) only if the first reading is ambiguous. Whether `main_league.json` (11 decks, 60 games per deck per iteration) should adopt v2 is a separate question for the owner: v2 was tested on four decks only, and 96 games per deck per iteration would make an 11-deck iteration 1,056 games, 2.75 times the 384 of a four-deck one. Not recommended now: splitting the bundle (three arms of two runs each cannot resolve effects under about 4 points) and the structural or capacity projects (O5 failed its step-0 test, O6's transfer result faded by 10k games, neither wider-network gate passed). **Owner's answer 2026-11-21: "go ahead and start the long v2 run from scratch with decay stretch as indicated; for now main league should be left alone. When we finish testing our methodology, we can look at the larger leagues again". Done: Phase 2c registered and launched (9.6); `main_league.json` untouched, as ruled (2.2).** **Result 2026-11-22: v2 keeps gaining, by its registered rule (G = 57.5% [56.4, 58.7]; see 9.6).** |
| D10 | What is the next block after Phase 2c (v2 keeps gaining)? | The recipe question is answered for four decks: v2 beats the baseline recipe at 20k and 50k and keeps gaining to 100k (G = 57.5%). Recommended: (a) one more cheap methodology test before the larger leagues, the two 5k-game health gates of the wider network (O7 step 1) re-run with the v2 recipe's gamma 1, lambda 0.97 and 96 games per iteration (about 1.2 hours per gate). Arm A's shape failed both gates at two lower learning rates under the baseline recipe's settings (17% to 20% inactive units, explained variance 0.58 to 0.59), and the v2 value targets and batch, which the gates did not vary, are new since. A passing gate leads to a wider v2 run at 20k against the v2 runs at matched age; two failures close the capacity question for now. (b) Then the larger leagues, which is the owner's call (2.2): `main_league.json` has 11 decks and 60 games per deck per iteration, and v2's 96 would make an iteration 1,056 games, 2.75 times a four-deck iteration's 384. Not recommended now: a second seed of the long run (the rule is met; a second seed would sharpen the size of the gain, not change the next step); a run beyond 100k before the faster-data options (O8, D4) are decided (about 32 hours for the next doubling, and the curve's last 20k games show no gain within noise); splitting the bundle (three arms of two runs each cannot resolve effects under about 4 points). |

---

## Appendix A. Configuration reference

| Setting | Value |
|---|---|
| Roster | `rakdos_madness`, `dmir_terror`, `elves`, `mono_red_rally` |
| Games per deck per iteration | 24 (96 per iteration) |
| Workers / device | 6 CPU workers / GPU for updates, collection overlapped |
| Snapshot cadence / window | every 192 games per deck / 32 (older archived) |
| Opponent selection | PFSP; weight 0.1 + (1 - win rate)^0.5; frozen-snapshot probability 0.15 |
| Horizon | 120 turns |
| Optimizer | Adam (fused), lr 2e-4 flat |
| gamma / lambda | 0.99 / 0.95 |
| Clip / value coefficient / gradient clip | 0.2 / 0.5 / 0.5 |
| Epochs / KL stop | 4 / mean epoch KL above 0.03 |
| Minibatch | whole episodes: 4, 8 (from 8,333 games), 16 (from 16,667 games) |
| Entropy coefficient | 0.02 to 0.005 linearly over 50k games, then 0.005 |
| Advantage normalization | over the whole buffer; no floor |
| Value clipping | none |
| `max_token_rows` | none (default); 40000 in chunked runs |
| Mulligan network | REINFORCE, lr 1e-3, updated every 8 iterations, entropy coefficient 1.0 |
| Reward | `deploy_reward_v6` (section 2.1) |
| Vocabulary / token features / scalar features | 155 / 300 / 70 |
| Arms | `small_gamma1`: gamma 1.0, lambda 0.97. `small_lrdecay50k`: lr 2e-4 to 2e-5 over 50k (wrapper). `small_chunked20k`: `max_token_rows` 40000, 20k games. `small_bigA`: section 2.1 shape, 50k games. Phase 2 (9.4): `small_p2_v2a`, `small_p2_v2b` (lr 2e-4 to 2e-5 over 20k games by the launcher, gamma 1.0, lambda 0.97, 96 games per deck per iteration, `max_token_rows` 40000) and `small_p2_basea`, `small_p2_baseb` (the baseline recipe, 20k games, launcher with a constant rate). Phase 2b (9.5): `small_p2b_v2a`, `small_p2b_v2b` (`small_v2.json`, decay over 50k games) and `small_p2b_basea`, `small_p2b_baseb` (branches of the Phase 2 controls, continued to 50k). Phase 2c (9.6): `small_p2c_v2long` (`small_v2.json`, one run from scratch to 100k, decay over 100k games). |
| Default recipe for new small-league runs | `small_v2.json` (2026-11-20, D8): lr 2e-4 to 2e-5 over the run (applied by `run_lr_decay.py`), gamma 1.0 / lambda 0.97, 96 games per deck per iteration, `max_token_rows` 40000. The rows above describe the baseline recipe, which the tests pin. |

## Appendix B. Result tables

The tables are in sections 3.2 (screen arms), 3.3 (chunked validation), 3.4 (plateau ladder), 3.5 (arm A) and 4.3 (weight averaging). Raw outputs are in `logs/`: `compare_final_*`, `compare_anchor_*`, `compare_chunked_*`, `compare_bigA*`, `compare_p2c_*` (Phase 2c, section 9.6), `compare_p2b_*` (Phase 2b, section 9.5), `compare_p2_*` (Phase 2, section 9.4; the anchor readings are `compare_p2_*_vs_baseline50k` and `*_vs_baseline100k`), `avg_eval.json`.

## Appendix C. Unit-health tables

Mean over four decks. "Low" is the low-activity fraction, "Const" the constant-unit fraction, "Rank" the effective rank over units, "Sat" the saturated fraction (tanh and GRU units only).

**Baseline**

| Snapshot (games per deck) | Layer | Const | Low | Rank | Sat |
|---|---|---|---|---|---|
| id 26 (5.2k) | trunk output | 0.000 | 0.000 | 0.840 | 0.008 |
| | GRU output | 0.000 | 0.000 | 0.867 | 0.067 |
| | FFN, first layer | 0.002 | 0.006 | 0.936 | |
| | FFN, last layer | 0.006 | 0.022 | 0.924 | |
| | token representations | 0.000 | 0.000 | 0.871 | |
| id 51 (10.0k) | trunk output | 0.000 | 0.000 | 0.863 | 0.015 |
| | GRU output | 0.000 | 0.000 | 0.887 | 0.072 |
| | FFN, first layer | 0.000 | 0.004 | 0.928 | |
| | FFN, last layer | 0.014 | 0.043 | 0.905 | |
| | token representations | 0.000 | 0.000 | 0.875 | |
| id 103 (20.0k) | trunk output | 0.000 | 0.000 | 0.891 | 0.006 |
| | GRU output | 0.002 | 0.000 | 0.902 | 0.047 |
| | FFN, first layer | 0.008 | 0.024 | 0.904 | |
| | FFN, last layer | 0.043 | 0.119 | 0.842 | |
| | token representations | 0.000 | 0.000 | 0.879 | |
| id 259 (49.9k) | trunk output | 0.000 | 0.000 | 0.918 | 0.015 |
| | GRU output | 0.006 | 0.000 | 0.914 | 0.072 |
| | FFN, first layer | 0.041 | 0.078 | 0.836 | |
| | FFN, last layer | 0.186 | 0.264 | 0.709 | |
| | token representations | 0.000 | 0.000 | 0.887 | |
| id 519 (99.8k) | trunk output | 0.000 | 0.000 | 0.947 | 0.041 |
| | GRU output | 0.004 | 0.000 | 0.938 | 0.049 |
| | FFN, first layer | 0.111 | 0.150 | 0.732 | |
| | FFN, last layer | 0.266 | 0.358 | 0.609 | |
| | token representations | 0.000 | 0.000 | 0.891 | |

**Arm A**

| Snapshot (games per deck) | Layer | Const | Low | Rank | Sat |
|---|---|---|---|---|---|
| id 26 (5.2k) | trunk output | 0.068 | 0.000 | 0.660 | 0.165 |
| | GRU output | 0.021 | 0.024 | 0.684 | 0.082 |
| | FFN, first layer | 0.000 | 0.010 | 0.864 | |
| | FFN, last layer | 0.344 | 0.433 | 0.535 | |
| | token representations | 0.000 | 0.000 | 0.647 | |
| id 103 (20.0k) | trunk output | 0.058 | 0.000 | 0.793 | 0.169 |
| | GRU output | 0.055 | 0.064 | 0.723 | 0.054 |
| | FFN, first layer | 0.037 | 0.120 | 0.785 | |
| | FFN, last layer | 0.598 | 0.665 | 0.306 | |
| | token representations | 0.000 | 0.000 | 0.715 | |
| id 259 (49.9k) | trunk output | 0.034 | 0.000 | 0.825 | 0.265 |
| | GRU output | 0.039 | 0.053 | 0.782 | 0.077 |
| | FFN, first layer | 0.011 | 0.067 | 0.827 | |
| | FFN, last layer | 0.632 | 0.682 | 0.288 | |
| | token representations | 0.000 | 0.000 | 0.695 | |

Per deck, baseline last-layer low-activity fraction: id 103: 11.7% `rakdos_madness`, 9.4% `dmir_terror`, 21.1% `elves`, 5.5% `mono_red_rally`; id 259: 21.9, 26.6, 32.0, 25.0; id 519: 39.1, 37.5, 44.5, 21.9. The raw output is in `logs/plasticity_small_baseline_fixed.json` and `logs/plasticity_small_bigA.json`.

## Appendix D. Optimization metrics

**Baseline by age** (means of per-update means; explained variance by deck):

| Games per deck | Entropy | KL | Clip fraction | Raw advantage std | Epochs run | Own / salvaged transitions per round | Batch (episodes) |
|---|---|---|---|---|---|---|---|
| 0 to 5k | 0.615 | 0.0066 | 0.068 | 0.245 | 3.99 | 2,335 / 1,155 | 4.0 |
| 5 to 10k | 0.479 | 0.0063 | 0.062 | 0.221 | 4.00 | 2,431 / 1,187 | 5.3 |
| 10 to 20k | 0.414 | 0.0045 | 0.044 | 0.218 | 4.00 | 2,465 / 1,174 | 10.7 |
| 20 to 40k | 0.342 | 0.0032 | 0.031 | 0.216 | 4.00 | 2,480 / 1,173 | 16.0 |
| 40 to 60k | 0.275 | 0.0033 | 0.030 | 0.213 | 4.00 | 2,471 / 1,177 | 16.0 |
| 60 to 80k | 0.248 | 0.0033 | 0.029 | 0.206 | 4.00 | 2,552 / 1,238 | 16.0 |
| 80 to 100k | 0.237 | 0.0034 | 0.030 | 0.208 | 4.00 | 2,549 / 1,217 | 16.0 |

| Games per deck | `dmir_terror` | `elves` | `mono_red_rally` | `rakdos_madness` | All |
|---|---|---|---|---|---|
| 0 to 5k | 0.753 | 0.770 | 0.708 | 0.711 | 0.736 |
| 5 to 10k | 0.846 | 0.855 | 0.787 | 0.803 | 0.823 |
| 10 to 20k | 0.849 | 0.866 | 0.790 | 0.812 | 0.829 |
| 20 to 40k | 0.852 | 0.872 | 0.801 | 0.814 | 0.835 |
| 40 to 60k | 0.855 | 0.874 | 0.807 | 0.833 | 0.842 |
| 60 to 80k | 0.858 | 0.881 | 0.817 | 0.851 | 0.852 |
| 80 to 100k | 0.864 | 0.876 | 0.817 | 0.840 | 0.849 |

**Arm A (A) against baseline (B)**, update-wide means per window (all four decks); KL is the median over updates of each update's mean KL, because arm A has non-finite KL rows (4.6):

| Window | KL (median) A / B | Entropy A / B | Explained variance A / B | Value loss A / B | Clip fraction A / B | Epochs A / B |
|---|---|---|---|---|---|---|
| 0 to 5k | 0.0129 / 0.0061 | 0.633 / 0.615 | 0.564 / 0.736 | 0.083 / 0.059 | 0.108 / 0.068 | 3.83 / 3.99 |
| 5 to 10k | 0.0131 / 0.0057 | 0.533 / 0.479 | 0.681 / 0.823 | 0.075 / 0.046 | 0.091 / 0.062 | 3.75 / 4.00 |
| 10 to 20k | 0.0092 / 0.0039 | 0.438 / 0.414 | 0.744 / 0.829 | 0.064 / 0.047 | 0.062 / 0.044 | 3.92 / 4.00 |
| 20 to 30k | 0.0073 / 0.0029 | 0.349 / 0.366 | 0.762 / 0.830 | 0.061 / 0.050 | 0.046 / 0.032 | 3.97 / 4.00 |
| 30 to 40k | 0.0076 / 0.0028 | 0.323 / 0.318 | 0.762 / 0.840 | 0.061 / 0.047 | 0.045 / 0.030 | 3.94 / 4.00 |
| 40 to 50k | 0.0091 / 0.0028 | 0.290 / 0.280 | 0.760 / 0.844 | 0.061 / 0.046 | 0.042 / 0.029 | 3.87 / 4.00 |

Means of the per-update mean KL (arm A / baseline): 0.0148 / 0.0066 (0 to 5k), 0.0148 / 0.0063 (5 to 10k), 0.0105 / 0.0045 (10 to 20k). Arm A's mean from 20k on is not finite (4.6).

## Appendix E. Profile data

Decision mix and episode lengths: section 4.4. cProfile summary over 18 games (3 pairings, 6 games each, 8,287 decisions), cumulative seconds:

| Function | Calls | Cumulative s |
|---|---|---|
| `agent.decide` | 8,287 | 16.9 |
| `agent._seat_step` | 8,179 | 15.9 |
| `agent._build_decision` | 8,179 | 7.9 |
| `arch.SetTransformer.forward` | 2,996 | 5.7 |
| `features.build_token_set` | 11,175 | 4.4 |
| `features._token_row` | 87,553 | 2.9 |
| `legal_action_mask` | 8,179 | 2.6 |
| `deck.DeckNetwork.forward` | 2,888 | 1.5 |
| `mulligan.decide` | 108 | 1.0 |
| engine turn loop (`_run_turn_gen`) | 8,479 | 0.9 |

## Appendix F. Reproduction notes

Evaluation commands (from `src/`):

- `python analysis/eval/compare_arms.py --a <arm> --b <arm> --ids <ids> [--b-ids <ids>] --games 300 --workers 6 --out <json>`
- Plateau ladder: `--a small_baseline --b small_baseline --ids 320,384,449,519 --b-ids 259` (run one id at a time for per-snapshot rows).

Diagnostic tools, in the repository since 2026-11-18 (run from `src/`; both play games, so keep them off a training window):

| Tool | Purpose | Reproduces |
|---|---|---|
| `python analysis/eval/unit_health.py --league <name> --ids 26,103,259,519,live [--out <json>]` | Inactive, constant and saturated units and effective rank per layer, on states shared by every id | Section 4.2, Appendix C; the 5k-game health gate of 8.3 |
| `python analysis/eval/profile_games.py --league <name> [--games 3] [--cprofile 25] [--out <json>]` | Wall time per game, the decision step's share, forced share, episode lengths, recorded-decision mix, and the costliest functions | Section 4.4, Appendix E |
| `python analysis/eval/branch_league.py --src <league> --dst <new league> [--reset-dormant]` | A new league that resumes from an existing one's state; optionally resets the inactive encoder feed-forward units | Section 9.1 (Phase 1 arms) |
| `python analysis/eval/run_lr_decay.py --config <cfg> --lean N [--lr-start --lr-end --decay-games --decay-start-games --warmup-games]` | Training only, with a learning-rate schedule | Section 9.1 |

Both were checked against the review's numbers on the baseline checkpoints (last-layer inactive units 2.0% at id 26 and 35.4% at id 519, against 2.2% and 35.8%; decision step 95.4% of game time, against 94.9%; the small differences are different game seeds). Tests: `tests/unit/scripts/test_unit_health.py`, `test_profile_games.py`.

Two one-off scripts stayed out of the repository: the weight-averaging test (4.3, a null result) and the padded-ratio replay (4.6, now covered by `tests/unit/rl/training/test_ppo_padding.py`). They live in the session scratch directory.

Result files are in `logs/`: `profile_games.json`, `plasticity_small_baseline_fixed.json`, `plasticity_small_bigA.json`, `avg_eval.json`, `unit_health_check.json`.

## Appendix G. Glossary

| Term | Meaning |
|---|---|
| Games per deck | Games played with a given deck as the training deck. Snapshot id k is taken at (k + 1) x 192. |
| Iteration | One round of 24 games for each of the four decks (96 games). |
| Mirror match | Two networks of the same deck playing each other; isolates policy quality from deck strength. |
| PFSP | Prioritized fictitious self-play: opponents weighted by how often the training deck loses to them. |
| Salvaged transitions | Transitions of the live opponent in a round, used to update the opponent's network as well. |
| Twin | A second, independently trained league used as an external reference in earlier runs; not used in the 2026-11-16 and later runs. |
| Explained variance | 1 - Var(return - value) / Var(return), measured before the update. |
| KL (approx_kl) | Estimate of how far one update moved the policy, from the probability ratios. |
| Low-activity / dormant unit | A unit whose mean absolute activation is under 2.5% of its layer's mean. |
| Effective rank | Fraction of a layer's units needed to hold 99% of the singular-value mass of its activations. |
| Privileged critic | A critic that sees hidden information during training; the actor never does. |
| µP | Maximal-update parametrization; prescribes how learning rates scale with width. |
| Health gate | A set of early-training checks that a new architecture must pass before a full run. |

## Appendix H. Bibliography and how each source was read

"Read" states what was actually consulted in this review.

| Topic | Source | Read |
|---|---|---|
| Generic policy gradient for imperfect-information games | [Reevaluating Policy Gradient Methods for Imperfect-Information Games](https://arxiv.org/abs/2502.08938) | Abstract and the part of the text available |
| Card-game PPO study | [Self-Play Reinforcement Learning under Imperfect Information in Big 2](https://arxiv.org/html/2605.28863) (2026) | Full text (HTML); single seed |
| Advantage estimation in self-play | [GAE Falls Short in Imperfect-Information Self-Play Reinforcement Learning](https://arxiv.org/abs/2605.19235) (2026) | Abstract and the first 100k characters of the text; recent, unreplicated |
| PPO practice | Andrychowicz et al., [What Matters in On-Policy Reinforcement Learning?](https://arxiv.org/abs/2006.05990) | Recommendations in the first 100k characters (MuJoCo) |
| Policy and value interference | Cobbe, Hilton, Klimov and Schulman, [Phasic Policy Gradient](https://arxiv.org/abs/2009.04416) | Summaries |
| Asymmetric critics | Baisero and Amato, [Unbiased Asymmetric Reinforcement Learning under Partial Observability](https://arxiv.org/abs/2105.11674); Ebi et al., [Informed Asymmetric Actor-Critic](https://proceedings.mlr.press/v306/ebi26a.html) (ICML 2026) | Abstracts |
| Privileged information in card and tile games | [PerfectDou](https://arxiv.org/abs/2203.16406); Li et al., [Suphx](https://arxiv.org/abs/2003.13590) | Abstracts and summaries |
| Plasticity | Sokar et al., [The Dormant Neuron Phenomenon](https://arxiv.org/abs/2302.12902); Juliani and Ash, [A Study of Plasticity Loss in On-Policy Deep RL](https://arxiv.org/abs/2405.19153) | Summaries |
| Scaling networks in RL | Obando-Ceron et al., [Mixtures of Experts Unlock Parameter Scaling for Deep RL](https://arxiv.org/html/2402.08609v3); Farebrother et al., [Stop Regressing](https://arxiv.org/abs/2403.03950); Simba and BRO results as summarized in search results | Summaries |
| Width scaling | Yang et al., [Tensor Programs V (µP)](https://arxiv.org/abs/2203.03466) | Summaries |
| Parameter sharing and scale | OpenAI, [Dota 2 with Large Scale Deep RL](https://arxiv.org/abs/1912.06680) | Abstract and summaries |
| League training | AlphaStar league structure (DeepMind, 2019) | Search summaries only |
| Search for Magic | Cowling, Ward and Powley, [Ensemble Determinization in MCTS for Magic: The Gathering](https://eprints.whiterose.ac.uk/75050/) (2012); [MageZero](https://github.com/WillWroble/MageZero) | Abstract; repository page (self-reported results) |
| Human-data pretraining | Grigsby et al., [Human-Level Competitive Pokémon via Scalable Offline RL with Transformers](https://arxiv.org/html/2504.04395v2) | Summaries |

Earlier internal notes this document builds on: the project memory entries on the 2026-08 plateau diagnosis, the baseline continuation, and the engine fixes; and TRAINING_IMPROVEMENT_PLAN.md sections 1 to 3.
