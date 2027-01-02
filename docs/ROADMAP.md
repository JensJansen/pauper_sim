# Roadmap

What comes next, in order, and what waits on a decision. When an item ends, its record stays in `experiments/` and
its result becomes a line in `LEDGER.md`. Citations such as R12 G5 are the documents listed in `LEDGER.md`.

## Open work, in order

1. **Memory: a public record of the whole game** (owner, 2026-12-24). Runs ended 2026-12-27: a fail. Strength score
   (SS) = 48.7% [47.9, 49.5] and the record not credited. The arm doesn't read its record (items 2 and 3). Results
   still to be written into `experiments/2026-12-24_memory_record.md`.
2. **Where the record fails: interpretation or use** (owner, 2026-12-27). Tests A and B ran on 2026-12-27 and 28: a
   fresh reader of the arm's design learns the record's facts (B, a complete success by the owner's ruling), and the
   trained arm's reader holds none of them (A). So the record fails at interpretation, by training, not by design.
   Test C asked whether an agent handed the facts already interpreted uses them and gains SS
   (`experiments/2026-12-28_injected_facts.md`): six runs, two baselines, two facts runs and two memory runs, all
   compared each against each, on the engine after the deviation batch, trained and read out by 2026-12-30. The facts
   arm neither uses the top card nor pays (SS 50.1% [49.3, 50.9]); the memory arm pays by the rule's letter (52.9%
   [52.1, 53.8]) on one of its two runs, and loses on `dmir_terror`; each kind's two runs differ by as much. The
   owner's reading (2026-12-30): no clear indicator of strength in any direction. **Waiting on the owner's decision,**
   after a look at how all six play (the plan's Results, How the six play); that look led to item 3. Record of A and
   B: `experiments/2026-12-27_record_interpretation.md` (their code removed 2026-12-28, owner; in history at
   `8ecdb02`).
3. **Holds: the agent passes with a plan** (owner, 2026-12-30: the next planned improvement). The agents cast
   instant-speed cards at the first window where they're legal (`rakdos_madness` casts 40% of its Bolts in its own
   upkeep, before its draw, and 1% on the opponent's turn): each priority window is its own decision, and the reward
   can't tell the windows apart. A hold network isn't asked where nothing happened: only in its own main phases, when
   the opponent puts a spell or ability on the stack or attacks, on each resolution, when blockers are declared, and
   at the opponent's
   end step if it asked for it (the one new action). Agent-side only, nothing in `engine/` changes; holds are a
   network option, off by default, so every existing agent loads and plays as before (owner, 2026-12-30).
   - **Step 1** (done 2026-12-30): what the upkeep habit alone costs, `quality_probe.py --suite defer` on test C's
     six agents. No measurable cost: passing in its own upkeep moves the pooled score +0.6 points (95% −0.4 to
     +1.6) on the same deals.
   - **Then:** the build (the design accepted by the owner; built and checked 2026-12-30), and two runs, `small_hold` and
     `small_hold_b`, against `small_c` and `small_c_b`; the owner judges the result. Plan:
     `experiments/2026-12-30_holds.md`.
   - **Done 2026-12-31:** both runs and the readouts. The upkeep habit is gone and those plays moved to the main
     phase; pooled SS 49.4% [48.5, 50.2], `dmir_terror` 45.3% [43.7, 47.0]. The owner's verdict (2026-12-31): the
     design was wrong, since a hold never covered the agent's own turn.
   - **Next: holds v2** (specified and agreed 2026-12-31). The agent can choose to pass every window until it must
     decide (a trigger, its attack) or the opponent does something. It has two holds: until its own main phase, or
     until the opponent's end step. Its plan (`experiments/2026-12-31_holds_v2.md`) was approved and built on
     2026-12-31, over v1's code, and v1's two agents are deleted. The first run, `small_hold`, scores SS 54.1%
     against both baselines, with short holds. The second, `small_hold_b`, was stopped by the owner at 460 of 520
     iterations, with no readouts. All of these agents were void after the engine review's fixes and were deleted
     on 2027-01-01 (owner).
   - Cost: two to three days of work; about 14 hours of training.
4. **Teach the agent to read its record: auxiliary targets** (owner, 2026-12-24: the opponent's hand, the experiment
   after the memory record; owner, 2026-12-27: widened to a training mechanism for reading the record). The true
   hand, and every other label below, is a training label only, never an input.
   - **Why.** The memory arm's record holds exact answers that the board doesn't, and the arm reads none of them. The
     probes ran on the vector before the GRU, which reads only the current decision (owner, 2026-12-27, unregistered:
     `memory_probe.py --layer trunk_out`, since removed). Each figure is the mean of the two runs on that side.

     | Fact | Baselines (board only) | Arm (board + record) |
     |---|---|---|
     | Revealed card still in the opponent's hand (AUROC) | 0.84 | 0.84 |
     | Opponent's casts last turn (mean AUROC) | 0.85 | 0.83 |
     | Top card after Brainstorm (accuracy) | 29% | 29% |

     The record answers all three almost exactly. Win/loss reward over 50k games per deck taught the arm none of it,
     so the record needs a direct training signal. Test B (item 2) showed the arm's design can learn them that way: a
     fresh reader trained on the labels reached 0.913, 0.9997 and 76.8% (still climbing with data).
   - **The mechanism.** Small prediction heads, trained by their own losses beside PPO in the same update. They read
     the record's path into the network: the record query's row, or the trunk output it feeds. Their gradient then
     reaches the record reader directly, instead of only through the policy's win/loss signal. Targets, each a label
     computed from the engine's state at the decision:
     - **the opponent's hand**, by name (the original item);
     - **the three facts the probes test:** revealed cards still in hand, the top of the seat's library after a
       put-back, and the opponent's casts in its last turn.
   - **What to settle before building.** How much each auxiliary loss counts against PPO (a short screen). And
     whether to train on the probes' own facts: if so, the probes stop being an independent test and only check that
     the heads trained, which leaves SS as the deciding test.
   - **The test.** As the memory arm's: the gate, then two runs, SS against the baselines, plus the probes, trunk
     output included.
   - **Open with it.** A cheaper record reader, so the next runs cost less. For example: only the record query reads
     the record, not every card token; a shorter window; fewer kinds. And whether the GRU earns its place (Not
     scheduled, drop the GRU).
5. **P5, explicit decision context.** Add a one-hot of the pending decision's kind to the scalars, and a token flag for
   the object it concerns. The agents currently infer the decision from their previous action: removing it drops
   `dmir_terror` to 4.3% (R12 G5).
   - Cost: about a day of work plus pin sign-off; about 15 hours to test.
6. **P6, search headroom pilot.** A value-guided search needs a critic that reads life, which P1 gave it.
   - Cost: 3 to 5 days of work; about 7 hours for 200 games.

## Open decisions

| # | Question | Recommendation |
|---|---|---|
| D4 | A many-core machine, for about 10 times the data rate? | Not available for now (owner, 2026-12-24). It's the only affordable way to resolve effects under about 3 points. |

## The deviation batch

**Done 2026-12-28** (plan, rulings and outcome: `docs/experiments/2026-12-28_deviation_batch.md`; the ledger:
`engine/tests/oracle/REPORT.md`, History). Every unauthorized deviation is fixed: D-72 (its siblings included), D-74,
D-78, D-82, D-84, D-88, D-89 and D-93. So are the open D-92 and, on the owner's word, the authorized D-80, with the new
D-95, D-96, D-97 and D-99, found during the batch, D-100, found while fixing D-82 (a Wall of Roots its own counter
kills mid-payment now stays until the payment is over, the owner choosing the real rule), and D-101, found by the
closing soak (an Urza's land tapped "for B" made {C}). The owner authorized D-94 and the new D-98. Also found while
fixing D-82, and fixed: a mana filter's gate that didn't hold a sacrifice cost's only fodder back. Every checkpoint
is void (the phase input, the action table and the encoder all changed); the old agents were deleted on 2026-12-28,
and test C's six runs started after that (`experiments/2026-12-28_injected_facts.md`, Between the batch and the
launch).

## Not scheduled

Deferred by the owner, or with nothing measured pointing at them yet:

- **Drop the GRU** (owner, 2026-12-27: explore further at a future date). The agents don't seem to read the GRU's
  carried memory; only their previous move matters. In the full quality probes, each against the unchanged network:
  - **The GRU's state zeroed at every decision:** no loss. 50 to 51% at 20k games (Phase 3a,
    `logs/phase3a/probe_*_103_full.json`); at 50k, 47% [42, 52] for `small_v2` and 50% [45, 55] for `small_v2_b`
    (snapshot 259, `logs/memory_2026-12-25/gru_ablation_*_259_full.json`).
  - **The previous-action input removed:** 44% and 41% at 50k (9 to 13 points lost at 20k). Removing both scores 31%
    and 41%: in `small_v2` the state stands in for the previous action when that input is gone.
  - **The memory probes** read the record facts less well after the GRU than before it.
  - **The likely change:** a model without the GRU feeds the previous-action and pointer inputs to the trunk, and its
    heads read the trunk output. Make it with a baseline retrain, so that arm and baselines change together; the
    check is the retrained baselines at about 50% against today's. Little compute is saved: the GRU is small.
  - **To look at first:** `dmir_terror` and `rakdos_madness` lean down by about 5 points when the state is zeroed
    (both leagues pooled, within noise); about 500 games per deck would settle it.
- **Adaptive entropy.** A per-deck entropy coefficient steered toward a target entropy. Against it: the optimization
  is healthy. For it: exploration is narrow, with sampled play only about 4 points weaker than greedy (R12 G6). Entropy
  varies 14 to 29% from one iteration to the next, so a controller needs a smoothed input.
- **Critic variants:** a Q-critic with an expected-SARSA trace (R11 O10), and alternative value losses (O11).
- **Unit plasticity.** Inactive encoder units grow with age, from 2% at 5k games to 36% at 100k (R11 F3). A reset
  didn't help (O2).
- **A fixed mulligan rule in early training**, to cut outcome noise (TP 2.2, step 3). Owner, 2026-12-24: to be
  tested, later on.
- **Stopping detectors:** a continue-versus-stop gate, and a stagnation rule (the rule was deferred by the owner).
- **The encoder sweep's coverage checks** (owner, 2026-12-27: known deviations of the test harness, disabled, to
  revisit). The mutation sweep's 5-deck corpus never reaches `revealed_kept` (only Ponder sets it there, by luck),
  an Ancient Stirrings decision or a surveil (no deck of the five holds their cards). So `test_l1_oracle.py`'s
  coverage gate and the `ancient_stirrings` and `surveil` cases of `test_l2_hidden_symmetry.py`'s library-decision
  check are skipped under that corpus; the full suite still runs them. Fix: a corpus that reaches them (more sweep
  games, a deck with those cards, or scripted frames).
- **Train on the CPU and the GPU together** (owner, 2026-12-28). Training uses the CPU alone: 12 collection workers
  with 8 games in flight each, and the PPO update, share its 6 cores (12 threads), fully loaded. The GPU (an RTX 5060
  Ti, 16 GB) is concretely slower for this work, but it adds volume: some workers on the CPU and some on the GPU
  would raise the total. Not yet designed; a change of collection would need P7's kind of A/B check (SS against an
  unchanged run) before a batch uses it.
- **Owner's wishlist, not yet designed:** sideboarding managed by the agent; a protocol for dropping a new deck into a
  trained league; a harness for playing against the agents.

## Engine

- **Action-space test layers L7–L13** (`engine/tests/component/action_space/`). These are: a per-card scenario matrix,
  metamorphic permutations, the pointer bridge checked against the full table, a liveness fuzz, cross-path mask
  consistency, more golden pins, and scripted winning lines per deck. None was ever built. The oracle suite now covers
  much of L7's per-card ground, so re-scope them before building.
