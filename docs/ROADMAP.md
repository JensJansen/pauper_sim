# Roadmap

What comes next, in order, and what waits on a decision. When an item ends, its record stays in `experiments/` and
its result becomes a line in `LEDGER.md`. Citations such as R12 G5 are the documents listed in `LEDGER.md`.

## Open work, in order

1. **Memory: a public record of the whole game** (owner, 2026-12-24). In training since 2026-12-26:
   `experiments/2026-12-24_memory_record.md`.
2. **The opponent's hand as an auxiliary target** (owner, 2026-12-24: the experiment after the memory record). A head
   predicts the opponent's hand from the record; the true hand is a training label only, never an input.
3. **P5, explicit decision context.** Add a one-hot of the pending decision's kind to the scalars, and a token flag for
   the object it concerns. The agents currently infer the decision from their previous action: removing it drops
   `dmir_terror` to 4.3% (R12 G5).
   - Cost: about a day of work plus pin sign-off; about 15 hours to test.
4. **P7, throughput.** Batch inference across interleaved games and build observations incrementally. The agent's
   decision step takes 95% of game time (R11 F6).
   - Cost: 2 to 4 days of work. Estimated 1.5 to 2 times faster, which makes every other item cheaper.
5. **P6, search headroom pilot.** A value-guided search needs a critic that reads life, which P1 gave it.
   - Cost: 3 to 5 days of work; about 7 hours for 200 games.

## Open decisions

| # | Question | Recommendation |
|---|---|---|
| D4 | A many-core machine, for about 10 times the data rate? | Not available for now (owner, 2026-12-24). It's the only affordable way to resolve effects under about 3 points. |

## The deviation batch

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

## Not scheduled

Nothing measured points at these yet:

- **Adaptive entropy.** A per-deck entropy coefficient steered toward a target entropy. Against it: the optimization
  is healthy. For it: exploration is narrow, with sampled play only about 4 points weaker than greedy (R12 G6). Entropy
  varies 14 to 29% from one iteration to the next, so a controller needs a smoothed input.
- **Critic variants:** a Q-critic with an expected-SARSA trace (R11 O10), and alternative value losses (O11).
- **Unit plasticity.** Inactive encoder units grow with age, from 2% at 5k games to 36% at 100k (R11 F3). A reset
  didn't help (O2).
- **A fixed mulligan rule in early training**, to cut outcome noise (TP 2.2, step 3). Owner, 2026-12-24: to be
  tested, later on.
- **Stopping detectors:** a continue-versus-stop gate, and a stagnation rule (the rule was deferred by the owner).
- **Owner's wishlist, not yet designed:** sideboarding managed by the agent; a protocol for dropping a new deck into a
  trained league; a harness for playing against the agents.

## Engine

- **Action-space test layers L7–L13** (`engine/tests/component/action_space/`). These are: a per-card scenario matrix,
  metamorphic permutations, the pointer bridge checked against the full table, a liveness fuzz, cross-path mask
  consistency, more golden pins, and scripted winning lines per deck. None was ever built. The oracle suite now covers
  much of L7's per-card ground, so re-scope them before building.
