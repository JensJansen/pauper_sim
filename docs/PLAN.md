# Plan

The one place for what comes next: where things stand, how to read an experiment, the open decisions, the open work,
and a ledger of everything already tried. A settled idea is one line in the ledger. The documents its evidence came
from were removed from the tree on 2026-12-23. Read any of them with `git show 1002d60:<path>`:

- **R11:** `docs/METHODOLOGY_REVIEW_2026-11.md`, the first methodology review (findings F1–F13, options O1–O12, decisions D1–D10).
- **R12:** `docs/METHODOLOGY_REVIEW_2026-12.md`, the second (findings G1–G8, options P0–P8, decisions D11–D14, Phase 3a in section 8).
- **TP:** `docs/TRAINING_IMPROVEMENT_PLAN.md`.
- **OA:** `docs/OVERLAP_AB_RESULTS.md`, the overlapped-collection A/B, with its pre-registered rules in `docs/OVERLAP_AB_ASSUMPTIONS.md`.
- **CL:** `docs/DRL_ANALYSIS_CLEANUP.md`, the 2026-08 code cull (all 42 items done).
- `docs/TODO.md`: its one open item is under "Not scheduled" below.

Two engine documents went at the same time. Read them with `git -C engine show 2d37f86:<path>`: `docs/SAC_FIZZLE_HYPOTHESES.md`
and `tests/component/action_space/PLAN.md`.

## 1. Where things stand

- **Engine:** `190c5c5`. The per-card oracle-conformance suite found deviations D-01 to D-71. Each is fixed or
  authorized; D-50 was closed by the memory record (section 4) on 2026-12-25, on `memory-record`. D-73 is the id the game-end
  simplification got on 2026-12-24 (authorized 2026-11-16); the engine's other authorized simplifications got D-75
  to D-82 the same day (D-79 since retired: the owner ruled it no deviation; D-80 widened to the whole damage-split
  model, authorized for now). D-72, in this repo's encoder, D-74, in the engine's combat damage, D-78, Rooftop Percher's
  life gain, and D-82, Saruli Caretaker left out of affordability (both ruled unauthorized the same day), are
  unauthorized deviations (section 4). On the branch `memory-record` (2026-12-25 and 26), with the memory record: D-83 (stack
  targets), D-85 to D-87 (state-based actions, cascade, Chromatic Star), D-90 (cascade's exile) and D-91 (Malevolent
  Rumble's order) are fixed. D-84, Masked Vandal's trigger resolving with its target gone, is unauthorized, and so,
  classed by the coordinator for the owner's review, are D-88 (one combat damage step for first strike), D-89
  (Lead the Stampede's and Ancient Stirrings' hand moves) and D-93 (the Undercity's Throne losing a revealed copy of
  the creature it puts onto the battlefield). D-92, found by the branch's review and older than it, is
  open for the owner's ruling: cascade can't cast a prototype card prototyped (`monster_tron` only). So is D-94, found
  by the same review: since D-85, a bestowed Nyxborn Hydra whose host a resolving spell destroys becomes a creature
  only at the next state-based check (`elves`; the order of events only). The owner, 2026-12-26: none of D-88, D-89,
  D-92, D-93 and D-94 is fixed now, so long as each stays clearly recorded for later work; the REPORT's row of each
  gives a proposed fix. Every kind is listed in `engine/tests/oracle/REPORT.md`.
- **Scope:** the 4-deck small league (`training_configs/small_league.json`: rakdos_madness, dmir_terror, elves,
  mono_red_rally). Expand to more decks only once an improvement is proven on four (owner, 2026-12-23).
- **Recipe:** v2 (`training_configs/small_v2.json`). The learning rate falls linearly from 2e-4 to 2e-5 over the run
  (applied by `src/analysis/eval/run_lr_decay.py`). It uses gamma 1, lambda 0.97 and 96 games per deck per iteration.
  The fine-resolution life columns (P1) are standard in every deck network.
- **Probe suite:** `data/probe_states/small_league`, recorded again on 2026-12-24 from the retrained
  `small_probe_seed` (since moved to `archive/checkpoints/`). The 2026-12-23 suite stopped loading when every table
  gained a `Choose: Undercity` row (D-59), and was deleted with the agents it was recorded from.
- **Baselines:** `small_v2` and `small_v2_b`, the v2 recipe from scratch, one after the other on 2026-12-24 and 25,
  each to 49,920 games per deck (520 iterations of 96, about 9 hours each). The owner capped them at 50k and asked
  for two: identical runs differ by 4 to 5 points (section 2), and the v2 recipe still gains past 50k (the 100k run
  beat two 50k runs 57.5%, R11 F13), so every later arm is read against both at matched ages. They play the same
  game: their engines, `c733cc2` and `109005e`, differ only in comments, and the harness only in comments and
  Delver of Secrets' reveal choice, which no four-deck game reaches. Frozen in `reference_agents/small_v2_2026-12-25/`
  and `reference_agents/small_v2_b_2026-12-25/`: each deck's snapshot 104 (20,160 games) and its final one, 259,
  with a MANIFEST.json of ages and sha256 hashes. Their other snapshots stay in `checkpoints/` (gitignored).
  - **Their own gap:** `small_v2` scores 48.8% [47.2, 50.4] against `small_v2_b` at ids 257 to 259 (3,600 mirror
    games; per deck 47.1% to 52.2%), so N, the memory rule's noise term, is 1.2 points: under 5, so the bar stays
    at 55%.
  - **Quality probes against the old engine's v2 agents** at the ages both have (R12 3.8, 5k to 40k): the critic's
    response to the opponent's life is 4 to 41 times the old one (median 15), already at 5k: the fine life columns.
    Unlike the old one it doesn't grow with age: from 10k to 50k it falls in `dmir_terror` and `elves` in both runs.
    The policy still barely reads life: the attack response is at most 0.05, and about 0.01 by 40k (old: 0.001 to
    0.003). Blocking is as before (`dmir_terror` 18 to 23% of attackers from 10k on, `elves` 32 to 50%), free lethal
    is taken in at least 93% of chances from 10k on, and `mono_red_rally`'s mirror games stay at about 9.5 turns,
    where the old ones lengthened to 13.2 by 40k.

## 2. How to read an experiment

What the runs so far have shown about measurement:

- Identical configurations differ by about 4 to 5 points from run to run (R11 F8). That is larger than most effects:
  a single-seed difference below it can't be read. Use two runs per arm from scratch, or branches from one checkpoint
  for small tweaks.
- Register the decision rule before looking. Read every arm against a control at matched ages, per deck and pooled,
  and report how many decks agree in sign.
- Relative strength can't see a blind spot the whole population shares (R12 G1). Read
  `src/analysis/eval/quality_probe.py` beside every strength reading.
- Never read one snapshot: neighbouring snapshots differ by several points. Pool adjacent ids.
- A new architecture passes the 5k-game health gate before a full run. `src/analysis/eval/unit_health.py` measures
  the unit fractions; `src/analysis/eval/report_metrics.py --gate` reads KL, explained variance and NaN rows from
  `metrics.jsonl`, pooled over the decks, before 4,992 games a deck (explained variance over the last 768: the value
  at about 5k). Per deck it is shown, not ruled on: the baselines' own `mono_red_rally` sits at 0.65 to 0.69 there
  (coordinator, 2026-12-26):
  - mean KL per update at most 0.010;
  - near-inactive feed-forward units in the last encoder layer at most 10% (for a memory network, in the memory
    block's feed-forward too: `unit_health.py`'s `ffn_memory`);
  - saturated trunk units at most 10%;
  - critic explained variance at least 0.69;
  - no NaN metric rows.
- Keep evaluation out of the training window: training uses all 6 workers of this 6-core machine.

## 3. Open decisions

| # | Question | Recommendation |
|---|---|---|
| D4 | A many-core machine, for about 10 times the data rate? | Not available for now (owner, 2026-12-24). It's the only affordable way to resolve effects under about 3 points. |

## 4. Open work, in order

1. **Memory: a public record of the whole game** (owner, 2026-12-24). Today the agent remembers only what its GRU
   keeps: 128 numbers, stepped at its own real decisions, so not at all on more than half of the opponent's turns.
   - The engine keeps a public record per player: casts and activations with targets, modes and X, and exactly
     what paid for them, tapped, sacrificed or neither (owner, 2026-12-25: folded into the cast, not an event per mana
     source; coordinator, 2026-12-26: a permanent that another's cost taps also gets its own tap event; and, after
     the engine review, only mana the payment spent counts, a source whose mana floats unspent keeping its own mana
     event, and a permanent returned or exiled as a cost is in it as a sacrificed one is),
     triggers, resolutions, counters, zone moves, draws, reveals, looks, attacks, blocks, damage, life, mulligans,
     shuffles.
     Each event carries only what that player may see: a draw's card only to the drawer, a reveal's to both. The
     reveals that did nothing became events, which closed D-50 (2026-12-25) and covers the other cards that reveal
     into a hand (Winding Way, Lead the Stampede, typecycling). Who sees what is game behaviour under the mandate; the owner
     settled it on 2026-12-24, after a survey of every hand and library move:
     - A card is known only as it enters a hand in view; tracking it from there is the agent's job. A card that
       leaves a hand face down tells the opponent only how many went, and where: after an Island is found and then
       Brainstormed back, the opponent's record holds the Island found, the Brainstorm cast, and two cards put on
       top, not which (the paper model).
     - A search shows the record only the card found, not the library the searcher looks through.
     - Leak tests: no record names a card its player couldn't have seen.
   - The attention arm: event tokens (kind, actor, cards, targets, zones, amounts, turn and phase stamps), each
     embedded once; the card tokens attend over the record, and a 128-wide summary of it joins the trunk input (113,152 more
     parameters, about 30%). The GRU stays.
     The window is the newest 512 events (configurable; passes and phase changes are recorded but left out of it).
     Measured on the baselines' own play at 50k (1,600 games, payments folded): a median game holds 230 events, p90
     348, p99 547, max 877, and 1.6% of games pass 512. Keeping the record adds about 6% to a rollout's wall time (the
     engine's own time grows 2.4 times, but the networks' forwards dominate). With the arm's reads a game takes about
     28% longer and a PPO update 26 to 42% longer (measured); the gate times the whole iteration.
   - No ready-made inputs for what the record lets the agent work out: which revealed cards are still in a hand, the
     top of a library, the stack's order (owner). The baseline can't see stack order, but only 0.5% of real decisions
     face two or more stack items.
   - Fifteen cards never put their target into the stack entry, so the observation never showed what they target
     there, though targets are public: Masked Vandal's enters trigger (`elves`), Pulse of Murasa, Dread Return and the
     Map token's ability, and eleven whose target is a player: Vampire's Kiss, Bojuka Bog, Alms of the Vein and Jagged
     Barrens (`rakdos_madness`), Thought Scour and Deep Analysis (`dmir_terror`), Balustrade Spy, Mesmeric Fiend,
     Lotleth Giant, Nihil Spellbomb and Relic of Progenitus (Lotleth Giant also chose its opponent only as it resolved,
     where 603.3d chooses it as the trigger goes on the stack). Fixed with the record (owner, 2026-12-25: now, not
     between experiments; the last four the same evening), so the arm's `elves`, `rakdos_madness` and `dmir_terror`
     agents see what the baselines' never did. The baselines see it too in the games that measure S, inputs they never
     trained on, which may tilt S toward the arm (owner: accepted). The engine's REPORT records it as D-83. Lotleth Giant's fix
     and D-90 change those two cards' own features, which no league deck plays, so the encoder golden's hash of every
     card's static vector was regenerated (coordinator, 2026-12-26, under the owner's delegation).
   - Rules bugs the record's tests found are fixed with it (owner, 2026-12-25: fix them now). State-based
     actions were checked partway through a resolution, so a burn spell's creature died before the spell reached its
     graveyard; under 704.3 they wait until a player would get priority (D-85: Lightning Bolt, Chain Lightning,
     Galvanic Blast, Fiery Temper, End the Festivities and Agony Warp, in `rakdos_madness`, `mono_red_rally` and
     `dmir_terror`, and Cast Down and Snuff Out through an Aura's timing, `elves`' bestowed Nyxborn Hydra). There the arm plays a slightly different game from the one the baselines trained on: mostly the
     order of events, but Chain Lightning's copy may now target the creature the original has just dealt lethal
     damage, which is still on the battlefield. Cascade now casts its hit before it bottoms the rest (D-86) and keeps
     the cards it exiles in exile until then (D-90), Chromatic Star's draw trigger waits until its mana ability is done
     (D-87), and Malevolent Rumble makes its Spawn last, after its hand and graveyard moves (D-91; D-90 and D-91 by the
     same rule, coordinator, 2026-12-26). No league deck plays these cards.
   - Test: the 5k-game health gate (section 2), then two runs per arm to 49,920 games per deck, read against the
     two baseline runs at matched ages, by the rule below. The gate is run 1's first 52 iterations (about 5k games a
     deck), resumed if it passes; its unit check covers both the last self-attention layer and the memory block's
     feed-forward, each at most 10%. It also times a training iteration: past 1.5 times the baselines' (62.3 s, so
     93.4 s, by `report_metrics.py --timing`), the full runs wait for the owner (all owner, 2026-12-25). The first part
     runs 56 iterations and the gate reads its first 52: the mulligan nets update every 8 iterations of a session and
     at its end, so a first part of 56 keeps their updates where one 520-iteration run has them (coordinator,
     2026-12-26). Memory probes on both arms (`src/analysis/eval/memory_probe.py`) decode revealed hand cards, the top
     card after Brainstorm, and the opponent's casts from the network's state.
   - **Rule, registered 2026-12-24 before any result** (owner: a gain above the noise, about 5 points, is a pass):
     - S is the pooled mirror score of the memory arm against the baselines at 50k: `compare_arms.py` over the four
       arm-by-baseline pairings, snapshot ids 257 to 259, 300 games each (3,600 games per pairing, 14,400 pooled).
     - N is the baselines' own gap from 50% when `small_v2` plays `small_v2_b` the same way (section 1: 1.2 points).
     - **Pass:** S at least 55% (50% plus N, if N is over 5 points), all four pairings above 50%, and at least 3 of 4
       decks above 50%.
     - A pass is credited to the record only if the memory probes decode what only the record holds better from the
       arm's networks than from the baselines'. Otherwise the gain may come from the added parameters, and the owner
       decides.
     - **Memory probes, registered 2026-12-25 before any result.** In arm-by-baseline games at ids 257 to 259, played
       as for S, all four networks of a seat's deck (both arm runs, both baselines) are run at every decision of that
       seat, so each is probed on the same decisions. A logistic regression (L2 strength by cross-validation, a 70/30
       split by game) reads the GRU output, the vector every head reads. The targets, each held only by the record:
       - revealed hand cards: for each name that entered the opponent's hand in view, is it still there (AUROC);
       - the top card after Brainstorm (`dmir_terror`): the card the seat put on top, while it stays there
         (accuracy);
       - the opponent's casts: which names it cast in its last turn, read during the seat's own turn (mean AUROC).
       The arm decodes a target better when its mean minus the baselines' has a 95% bootstrap interval over games
       above zero, and worse when below. The record is credited if the arm decodes at least two targets better and
       none worse. Details, registered the same day:
       - revealed hand cards are judged by name (a card of that name is in the hand);
       - the AUROC is pooled for revealed hand cards and averaged per name for the casts, with one regression per
         deck, pooled over decks;
       - a name counts only with at least 20 examples of each class in training and 5 in test, the same names for
         all four networks;
       - the Brainstorm target includes the second card put back, once it reaches the top;
       - the L2 strength runs from 1e-3 to 1e2, chosen by 5-fold cross-validation grouped by game, on log-loss;
       - the interval comes from 2,000 bootstrap resamples of the test games.
     - Anything else is a fail. Item 3 builds on the record either way.
     - Reported, not ruled on: the same reading at 20k (ids 102 to 104), and the quality probes.
   - Built in the main checkout (owner, 2026-12-24: no worktrees where avoidable), on a branch `memory-record` in both
     repos, from 2026-12-25, after both baselines and P4. A GRU reading the record is the fallback, only if attention
     trains badly: recurrent recall fades past about 250 steps (Ni et al. 2023).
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

**Unauthorized deviations** (owner's definition, 2026-12-24, in CLAUDE.md): known and highly unimpactful, but fixing
one would make the active agents' training stale. They stay for now; at a point the owner chooses, all are fixed
together, accepting the cost to prior agents: between experiments (owner, 2026-12-24), since an experiment's arms and
baselines must play the same game. They are listed in `engine/tests/oracle/REPORT.md`.

- **D-72:** a baseline agent never sees the five cards Lead the Stampede shows its caster, only whether the card on
  offer is a creature (a memory network sees them in its record, as a look event). Its test fails by design, and the encoder carries its comment.
- **D-74:** a combat damage step checks the defender's life after each part of it, not once after the whole
  simultaneous event (510.2, 702.15b), so a lifelink blocker's gain from the same step can come after the defender
  has already lost. `dmir_terror`'s Unexpected Fangs reaches it, so the baseline runs play with it. Its test fails by
  design, and `combat_damage_step` carries its comment.
- **D-78:** Rooftop Percher's enters trigger gains its 3 life even when every card it targeted has left the
  graveyard, where 608.2b has the ability not resolve, so no life. Authorized 2026-07-29; the owner ruled it a rules
  violation on 2026-12-24. `monster_tron` only, so no four-deck game reaches it. Its test fails by design, and
  `rooftop_percher_etb` carries its comment.
- **D-82:** Saruli Caretaker is never counted as mana when the engine judges whether a cost is payable, so a spell
  castable only through it is not offered. Authorized 2026-08-17; the owner ruled it a strict failure on 2026-12-24.
  **Extremely high risk: fix it with extreme caution** (owner), since that exclusion is what keeps the supply count
  from overcounting, and an overcount strands a payment the engine cannot rewind. `spy_combo` only, so no four-deck
  game reaches it. Its test fails by design, and `game/mana.py::source_mana_units` carries its comment.
- **D-84:** Masked Vandal's enters trigger still resolves when the artifact or enchantment it targeted has left the
  battlefield, where 608.2b has an ability whose only target is gone not resolve at all. Found 2026-12-25 while
  building the memory record; owner, 2026-12-25: unauthorized. `elves` plays it, so the baseline runs do. Its test
  fails by design, and `masked_vandal_etb` carries its comment.
- **D-88:** with a first striker in combat, the engine deals all combat damage in one step, with no triggers or
  priority between first-strike and regular damage, where 510.4 has two combat damage steps. `mono_red_rally`'s
  Reckless Lackey reaches it, so the baseline runs play with it. Found 2026-12-26 while building the memory record;
  classed by the coordinator under the owner's delegation, for the owner's review. Its test fails by design, and
  `combat_damage_step` carries its comment.
- **D-89:** Lead the Stampede and Ancient Stirrings put the chosen cards into the hand only once the order of the rest
  is chosen; in the text's order they are in the hand by then (608.2c). `elves` plays Lead the Stampede, so the
  baseline runs do. Found and classed the same way, the same day. Its two tests fail by design, and
  `_finish_select_to_hand` and `cast_ancient_stirrings` carry the comments.
- **D-93:** Throne of the Dead Three, the Undercity's last room, returns the revealed cards it doesn't put onto the
  battlefield but leaves out every other copy of the chosen creature's name, which so leaves the game. `elves`'
  Avenging Hunter takes the initiative, so the baseline runs play with it, in long games only. Found 2026-12-26 by a
  long-game run of the record suite's checks and classed the same way. Its test fails by design, and
  `undercity.py::_finish_throne` carries its comment.
- **The owner on D-88, D-89 and D-93** (2026-12-26): not fixed now, kept on record for later work, with the batch. Fix
  D-72 with D-89 (both Lead the Stampede) and D-74 with D-88 (both `combat_damage_step`); D-88 is the largest, since
  its added priority window likely needs a new step in the agents' phase input.
- **Not one:** Delver of Secrets' reveal choice was made without seeing the top card (`mono_blue_terror`). No active
  agent plays that deck, so the fix staled nothing: an ordinary bug, fixed 2026-12-24. No four-deck game reaches it,
  so the baseline runs play exactly as before.

**Not scheduled.** Nothing measured points at these yet:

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

**Engine:**

- **Action-space test layers L7–L13** (`engine/tests/component/action_space/`). These are: a per-card scenario matrix,
  metamorphic permutations, the pointer bridge checked against the full table, a liveness fuzz, cross-path mask
  consistency, more golden pins, and scripted winning lines per deck. None was ever built. The oracle suite now covers
  much of L7's per-card ground, so re-scope them before building.

## 5. Settled

| Idea | Result | Evidence |
|---|---|---|
| Overlapped collection: workers collect the next round on weights one update old (`overlap_collect`) | Not harmful (+0.10 points [-1.05, +1.25]) and 24% faster. Adopted. | OA |
| Best response for elves: a fresh agent trained against the frozen field | Ties the league agent against the field (47.6% against 47.8%). Its +4 points head-to-head are mirror specialization. The other decks were not run (owner's stop rule). | TP 2.1 |
| P4, exploitability (D14): from each deck's final `small_v2` agent, a learner trained 19,968 games against the frozen agents, its own mirror included, at a flat 2e-4, read at 8 ages with 300 games per frozen opponent | No exploit found. Pooled over the 8 ages, `rakdos_madness`'s learner scored 38.7% against the other three decks (the frozen agent 43.2%) and 47.9% head-to-head, an exploitability of -3.9 points; `dmir_terror`'s scored 38.1% (the frozen agent 38.1%) and 49.8%, -0.1 points. Whether the learning rate, ten times the decay's end, is what weakened the `rakdos_madness` learner is untested. `elves` and `mono_red_rally` were not run (owner's rule, 2026-12-25: skip P4 if `dmir_terror` shows no progress). Exploiters as league members were skipped (owner, 2026-12-24). | `logs/p4_2026-12-25/` (local); tooling da15863 |
| Learning-rate decay | From scratch, 55.9% against a control at 25k and 57.8% at 50k (one seed each). As a branch from 100k, a lead (53.2%) that a second branch did not confirm (50.4%). Kept, inside v2. | TP 2.3a; R11 O1, F10 |
| The v2 recipe: decay, gamma 1 with lambda 0.97, 96 games per iteration | 54.9% against the baseline recipe at 20k and 56.7% at 50k; still gaining to 100k (57.5% against the 50k v2 runs). It's the default. Which of the three changes carries the gain is unknown. | R11 F11–F13 |
| Chunked PPO update | Memory bounded at a 1.6 GB peak, no loss of strength (53.3% and 53.8% at 20k). Adopted. | R11 F9 |
| Padded steps before the ratio's exponential | Fixed 2026-11-18. | R11 O12 |
| A config's `encoder` key under `run_league.py` | Ignored until 2026-11-18: a wide-encoder config run through `run_league.py` trained the default encoder under its wide trunk. Both entry points read it now. | `git show 1002d60:README.md` |
| `vs_history`, a two-anchor "current against old self" check | Retired 2026-11-10 for `strength_history`'s ladder of ages. `report_metrics.py` still reads its old metrics lines. | `git show 1002d60:README.md` |
| A network five times wider, on the baseline settings (arm A) | Unstable from the start, and lost at every age (27.9% at 50k). Lower learning rates fixed the update size, but not the inactive units or the critic. Capacity itself was never tested; the owner closed D10 (P8) on 2026-12-24: wider networks showed no gain. | R11 F1, F10 |
| Averaging the weights of the last 8 or 24 snapshots | No gain (48.9% and 50.2%). | R11 F4 |
| Resetting inactive units | No gain (48.1% against the control). | R11 O2 |
| Learned mulligan against a fixed rule | No difference at convergence (50.5% [47.7, 53.3]). | R11 O3 |
| A critic that sees hidden information | No detectable gain in the step-0 test. | R11 O5 |
| One deck-conditioned network shared by all decks | Transfer of 59.4% at 5k games, fading to 51.8% by 10k. | R11 O6 |
| One-turn tactical overrides: take free lethal, chump-block a lethal attack, attack with everything | No change in score: one-turn tactics are not where the agents lose. | R12 G2 |
| P0, an absolute-quality suite | Built: `src/analysis/eval/quality_probe.py`. | R12 P0 |
| P1, fine-resolution life columns (Phase 3a) | The critic learned life, at 8.5 to 19 times the control's response, but the policy did not, and strength did not move (S = 50.1% [49.3, 50.9]). Kept as standard (owner, 2026-12-23). | R12 8.1 |
| P3, a life-difference prior in the critic | Skipped (owner, 2026-12-24): P1 already made the critic respond to damage. | R12 8.1 |
| P2, auxiliary heads predicting life swings and the game's end | Skipped (owner, 2026-12-24): like P3 it works on the critic, and Phase 3a showed the critic isn't what keeps play naive. | R12 8.1 |
| More screens of PPO settings: entropy, clipping, epochs | Not pursued: the optimization is healthy, and the evidence points to representation and signal. | R12 6 |
| Curricula that start from altered states, such as low life | Excluded: they would change game behavior (rules mandate), and the engine can't start mid-game. | R12 6 |
| Merging identical mana-payment choices | Excluded by the owner's 2026-11-18 ruling: payment choices stay with the agent. | R12 6 |
| Sac-cost fizzle crash (engine) | Fixed 2026-11-13. The sacrifice is chosen after the mana is paid, and tapping Lotus Petal or a Treasure that was the spell's only fodder left nothing to sacrifice. Such a tap, or a cast payable only that way, is now refused. The forensic dump added to find it was removed on 2026-12-23. | engine `docs/SAC_FIZZLE_HYPOTHESES.md` |
| Oracle conformance (engine) | 141 cards checked against Scryfall's oracle text; deviations D-01 to D-71 fixed or authorized, except D-50 (section 4, the memory record). The authorized ones stay recorded in `engine/tests/oracle/REPORT.md`. | engine `tests/oracle/` |
| The 2026-08 code cull, the agent-pipeline test plan, the engine split | Done. The test plan's owner decisions are in `tests/component/agent_pipeline/README.md`. | CL |
