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
   Still to run: test C, whether an agent handed the facts already interpreted uses them and gains SS. Designed and
   built 2026-12-28 (`experiments/2026-12-28_injected_facts.md`): six runs, two baselines, two facts runs and two
   memory runs, all compared each against each. They train after the deviation batch (owner, 2026-12-28). Record of
   A and B: `experiments/2026-12-27_record_interpretation.md`.
3. **Teach the agent to read its record: auxiliary targets** (owner, 2026-12-24: the opponent's hand, the experiment
   after the memory record; owner, 2026-12-27: widened to a training mechanism for reading the record). The true
   hand, and every other label below, is a training label only, never an input.
   - **Why.** The memory arm's record holds exact answers that the board doesn't, and the arm reads none of them. The
     probes ran on the vector before the GRU, which reads only the current decision (owner, 2026-12-27, unregistered:
     `memory_probe.py --layer trunk_out`). Each figure is the mean of the two runs on that side.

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
4. **P5, explicit decision context.** Add a one-hot of the pending decision's kind to the scalars, and a token flag for
   the object it concerns. The agents currently infer the decision from their previous action: removing it drops
   `dmir_terror` to 4.3% (R12 G5).
   - Cost: about a day of work plus pin sign-off; about 15 hours to test.
5. **P6, search headroom pilot.** A value-guided search needs a critic that reads life, which P1 gave it.
   - Cost: 3 to 5 days of work; about 7 hours for 200 games.

## Open decisions

| # | Question | Recommendation |
|---|---|---|
| D4 | A many-core machine, for about 10 times the data rate? | Not available for now (owner, 2026-12-24). It's the only affordable way to resolve effects under about 3 points. |

## The deviation batch

**Under way since 2026-12-28** (plan, rulings and progress: `docs/experiments/2026-12-28_deviation_batch.md`). Fixed
so far: D-72 (its siblings included), D-74, D-78, D-80, D-82, D-84, D-88, D-89, D-92 and D-93, and the new D-95, D-96,
D-97 and D-99; D-94 and the new D-98 authorized by the owner. Found while fixing D-82: a mana filter's gate that didn't
hold a sacrifice cost's only fodder back (fixed), and D-100, open for the owner's ruling (a Wall of Roots its own
counter kills mid-payment is judged gone at once, though it stays until the payment is over). The table below is as it
stood before the batch.

**Unauthorized deviations** (owner's definition, 2026-12-24, in CLAUDE.md): known and highly unimpactful, but fixing
one would make the active agents' training stale. They stay for now; at a point the owner chooses, all are fixed
together, accepting the cost to prior agents: between experiments (owner, 2026-12-24), since an experiment's arms and
baselines must play the same game. Each one's rule, its test (which fails by design), the code that carries its
comment and a proposed fix are in its row of `engine/tests/oracle/REPORT.md`.

| Id | What | League decks it reaches |
|---|---|---|
| D-72 | The agent never sees the five cards Lead the Stampede shows its caster; a memory network sees them in its record | `elves` |
| D-74 | A combat damage step checks the defender's life after each part of it, not once after the whole | `dmir_terror` (Unexpected Fangs) |
| D-78 | Rooftop Percher gains its 3 life even when every card it targeted has left the graveyard | none (`monster_tron`) |
| D-82 | Saruli Caretaker is never counted as mana when the engine judges whether a cost is payable | none (`spy_combo`) |
| D-84 | Masked Vandal's enters trigger resolves when its target has left the battlefield | `elves` |
| D-88 | With a first striker in combat, all combat damage is dealt in one step, where 510.4 has two | `mono_red_rally` (Reckless Lackey) |
| D-89 | Lead the Stampede and Ancient Stirrings put the chosen cards into the hand only once the rest are ordered | `elves` |
| D-93 | Throne of the Dead Three leaves out every revealed copy of the chosen creature's name, not only the one it puts onto the battlefield | `elves` (Avenging Hunter), long games only |

- **D-88, D-89 and D-93** were classed by the coordinator under the owner's delegation, for the owner's review. The
  owner, 2026-12-26: not fixed now, kept on record for later work, with the batch.
- **Pairings:** fix D-72 with D-89 (both Lead the Stampede) and D-74 with D-88 (both `combat_damage_step`). D-88 is
  the largest, since its added priority window likely needs a new step in the agents' phase input.
- **D-82: extremely high risk, fix it with extreme caution** (owner), since that exclusion is what keeps the supply
  count from overcounting, and an overcount strands a payment the engine cannot rewind.
- **Open, for the owner's ruling:** D-92, cascade can't cast a prototype card prototyped (`monster_tron` only), and
  D-94, since D-85 a bestowed Nyxborn Hydra whose host a resolving spell destroys becomes a creature only at the next
  state-based check (`elves`; the order of events only). The owner, 2026-12-26: neither is fixed now, and both stay
  recorded for later work.
- **The owner, 2026-12-26, once the memory arm's runs had started:** every deviation waits, the rulings above
  included, until those runs resolve.
- **The mulligan learner** (changed 2026-12-27, `STATUS.md`) also needs new baselines. Proposed: retrain them once,
  with this batch, so its cost is paid once.
- **The owner, 2026-12-28: the batch now,** before test C's six runs, since they are new baselines anyway. The owner is
  resolving the unauthorized deviations; the runs wait for them (`experiments/2026-12-28_injected_facts.md`,
  Between the batch and the launch). Every deviation is in it, D-92 and D-94 included, resolved by a different agent
  (owner, 2026-12-28).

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
- **Owner's wishlist, not yet designed:** sideboarding managed by the agent; a protocol for dropping a new deck into a
  trained league; a harness for playing against the agents.

## Engine

- **Action-space test layers L7–L13** (`engine/tests/component/action_space/`). These are: a per-card scenario matrix,
  metamorphic permutations, the pointer bridge checked against the full table, a liveness fuzz, cross-path mask
  consistency, more golden pins, and scripted winning lines per deck. None was ever built. The oracle suite now covers
  much of L7's per-card ground, so re-scope them before building.
