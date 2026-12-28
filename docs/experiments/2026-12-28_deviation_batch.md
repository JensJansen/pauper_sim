# The deviation batch (2026-12-28)

All of the baseline agents are being regenerated, so this is the point the owner chose (CLAUDE.md, "unauthorized
deviation") to fix every known unauthorized deviation together. The open D-92 and D-94 and the deviations this survey
found are included. The ledger is `engine/tests/oracle/REPORT.md`. Once the batch lands, every old agent is deleted
(small_v2*, small_v2_mem*, reference_agents/small_v2*, the stopped small_c_facts), and test C's six runs start
(`2026-12-28_injected_facts.md`, "Between the batch and the launch").

Rules text is quoted from the Comprehensive Rules effective 2026-11-06 (media.wizards.com, "MagicCompRules
20261106.txt"), and the card rulings from Scryfall.

## Scope

| ID | What | Class before the batch |
|---|---|---|
| D-72 | Looked-at and revealed cards of a pick are missing from the decider's input | unauthorized |
| D-74 | Combat damage reaches the end-of-game check in parts; the lifelink gain comes too late | unauthorized |
| D-78 | Rooftop Percher gains 3 life with every target gone | unauthorized |
| D-82 | Saruli Caretaker is never counted as mana supply | unauthorized |
| D-84 | Masked Vandal offers its graveyard exile with its target gone | unauthorized |
| D-88 | There is no separate first-strike combat damage step | unauthorized |
| D-89 | Lead the Stampede and Ancient Stirrings put their cards into the hand only after ordering | unauthorized |
| D-92 | A cascaded prototype card can't be cast prototyped | open |
| D-93 | The Throne drops the second copy of the chosen creature | unauthorized |
| D-80 | The lethal-first damage split model | authorized; owner, third round: fix it |
| D-95 (new) | A multi-block's damage split is chosen in the declare blockers step, not the combat damage step (510.1) | found 2026-12-28, fix now (with D-80) |
| D-96 (new) | There is no beginning of combat step (507) and no end of combat step (511) | found 2026-12-28, fix now |
| D-97 (new) | With no attackers, the declare blockers and combat damage steps still run (508.8 skips them) | found 2026-12-28, fix now |
| D-99 (new) | Attackers are declared inside the declare attackers step's priority round, not before it (508.1, 508.2) | found 2026-12-28 while adding the beginning of combat step; fixed with D-96 |
| D-100 (new) | A Wall of Roots that its own counter kills mid-payment is judged gone at once, though state-based actions wait until the payment is over (704.3); plotting's payment checked them | found 2026-12-28 while fixing D-82; owner: the real rule; fixed |
| D-101 (new) | An Urza's land tapped "for B" (an Abundant Growth on another) made {C} | found 2026-12-28 by the closing self-play soak; fixed |

Recorded, not fixed (owner, second round): D-94, a bestowed Aura that becomes a creature again only after the spell
has resolved, becomes authorized; so does the new D-98, a library search that shows the searcher only the cards it
can pick (701.23a shows them all).

Out of scope, all authorized: D-41, D-51, D-62, D-63, D-71, D-73, D-75, D-76, D-77, D-81, D-94, D-98, and I-05 (the
engine's law, never revisited).

## The plan, one commit per item

Engine work goes to engine `main` one item at a time, each commit with its tests, through a short-lived branch that is
merged and deleted (planned as one `deviation-batch` branch; changed to per-item merges as the work went). In this repo,
a commit on `injected-facts` bumps the pointer after an item or a group of items, with the docs, the regenerated pins,
golden and action snapshot it needs; D-72's encoder change is its own. Both repos are pushed after each.

1. **D-93**, `engine/src/game/effects/undercity.py::_finish_throne`. Replace
   `rest = [c for c in revealed if c is not chosen] ...` with `rest = list(revealed)` and `rest.remove(chosen)` when
   one was chosen. Remove the D-93 note from the `begin_throne_reveal` docstring.
2. **D-78**, `engine/src/game/catalog/colorless_cards.py::rooftop_percher_etb`. Move `gain_life(state, 3)` below the
   fizzle return, after the exile loop (the printed order). Invert
   `test_colorless_cards::test_rooftop_percher_etb_all_targets_gone_life_still_gained`.
3. **D-84**, `engine/src/game/catalog/green_cards.py::masked_vandal_etb`. `_resolve` checks first that its target is
   still legal (`target_still_legal`, as Pinnacle Kill-Ship does), and fizzles before the graveyard choice. The inner
   fizzle branch in `_after_gy` can no longer run and is removed.
4. **D-94, recorded only** (owner, second round). Its REPORT row moves to the authorized table, and
   `engine/src/game/effects/state_based.py::orphan_unattached_auras` gets an `AUTHORIZED SIMPLIFICATION (D-94)` mark.
   Its test stays, failing by design.
5. **D-89**, `green_cards.py`.
   - Lead the Stampede: the reveal choice, `hand.extend(kept)` and its move event take place as the keep/bottom walk
     ends, before ordering. `_finish_select_to_hand` keeps only the bottoming.
   - Ancient Stirrings: `execute_ancient_stirrings_option` puts the chosen card into the hand at once, and
     `cast_ancient_stirrings`' `_on_chosen` hand-append goes.
   - Update `engine/tests/component/record/test_r7_reveals.py`, which pins the old event order.
6. **D-72**, this repo, `src/rl/model/features.py::build_token_set`. A pick shows its decider every card the pick
   shows them (owner, 2026-12-28).
   - `select_to_hand` (Lead the Stampede): during the walk, scry's four groups; while ordering, the cards still to
     place carry the disposed bit. After D-89 the kept cards are already in hand.
   - `ancient_stirrings` (5 looked at), `malevolent_rumble` (4 revealed) and `throne_reveal` (10 revealed): every card
     held, not only the eligible names the "Choose: X" rows show.
   - A library search (701.23a) does not change: the agent sees only the names it can pick (owner, second round).
     It is recorded as the authorized D-98, marked at the revealed groups.
7. **D-92**.
   - `execute_may_cast` takes a `prototyped` flag, which `_resolve_hit` passes through so the cast uses the hit's
     `"prototype"` spec.
   - A new row, `Cast (may, prototyped)`, comes after `Decline (may)` in `engine/src/drl_env/_actions_table.py`, in
     tables whose deck has the may-cast (Maelstrom Colossus: `monster_tron`). It is legal only for a prototype hit
     whose prototype spell's mana value is under 8 (702.85a); `Cast (may)` is legal only when the plain cast is.
   - This repo's action-table snapshot, `test_action_table_order` and the README's row list change with it.
8. **Combat: D-96 and D-97, then D-88, then D-80 with D-95, then D-74**. These are separate commits in
   `engine/src/game/turn.py` and `engine/src/game/effects/combat.py`.
   - New `Phase` members: `BEGINNING_OF_COMBAT` before `DECLARE_ATTACKERS`, and `END_OF_COMBAT` after
     `COMBAT_DAMAGE`. Each has a normal priority round with every action the other combat steps allow (owner,
     2026-12-28).
   - 508.8: with no attackers, `DECLARE_BLOCKERS` and both combat damage steps are skipped (500.11: no phase event, no
     mana emptying, no priority). `END_OF_COMBAT` is not skipped.
   - 511.3: `state.attackers` and `state.blocked_by` are cleared as `END_OF_COMBAT` ends, no longer in the damage
     step.
   - D-99 (found while adding `BEGINNING_OF_COMBAT`): attackers were declared inside the declare attackers step's
     priority round, so a player could act between declarations, and declare more after the opponent answered. The
     declaration is now a decision of its own before that priority (508.1, 508.2), pending kind `declare_attackers`,
     closed by a new row, `Done attacking`, after the Attack rows; goad gates it instead of `Pass`.
   - D-88: a new `FIRST_STRIKE_DAMAGE` member before `COMBAT_DAMAGE`. It is entered only if an attacking or blocking
     creature has first strike as combat damage begins (510.4), and the engine records which creatures those are.
     Each step deals its own damage, checks state-based actions, puts triggers on the stack and gives priority
     (510.3). The Initiative transfer runs per step.
   - D-95: the attacking player's split (`_assign_combat_damage_gen`) moves from the declare blockers step to the start
     of each damage step (510.1), among the blockers then blocking. `_damage_assignment_for`'s orphaned-share code is
     deleted.
   - D-80 (owner, third round): free assignment.
     - Every point may go to any blocker still blocking, so overkill is legal, until all points are assigned.
     - A trampler's existing "Assign combat damage to opponent" row becomes legal once every blocker has lethal
       damage assigned (702.19b). That check counts damage already marked, and a deathtouch point counts as lethal
       (702.2c).
     - A lone-blocked trampler with power above lethal also chooses.
     - The rules leave no choice in three cases. A lone non-trampler puts everything on its blocker (510.1c), a
       non-trampler with no blockers left deals nothing (510.1c), and a trampler with no blockers left deals
       everything to the player (702.19d).
     - Both leftover rules go.
     - In this repo the encoder gets two features: the damage assigned so far on each blocker, and the points left on
       the attacker. The mask no longer conveys them.
   - D-74: each step applies all its life changes, lifelink included, then makes one end-of-game check.
   - `len(Phase)` grows from 9 to 12: it is the width of the scalar block's phase one-hot (`src/rl/model/deck.py`) and
     the record tokenizer's phase vocabulary, so every checkpoint is void. That is already the case for this batch.
9. **D-82, last**, `engine/src/game/mana.py`. A `Convert` supply unit for each usable Saruli, following the `Filter`
   precedent.
   - `can_pay` resolves each Saruli as unused or as one fodder choice. A choice taps the fodder, removing its units
     (none for a mana_no_tap fodder such as Wall of Roots), adds one any-colour unit, and takes that fodder away from
     the other Sarulis.
   - `units_after` drops tapped permanents as fodder.
   - The two Saruli-cost gates in `engine/src/drl_env/_actions_mana.py` pass Saruli itself in `tapped`. Without that
     the supply is overcounted, and the payment strands (D-77).
10. **Wrap-up.**
    - REPORT: every row moves to History, the status line is redone, and the new ids are recorded.
    - The engine README, `tests/README.md` and `tests/component/action_space/README.md` (the goaded-creature
      "observed, not a finding" note goes).
    - This repo: the README, the encoder golden, `tests/component/agent_pipeline/pins.json` and the action snapshot.
    - The pointer bump, then the push.

## Guarantees

- **Each item:** its fail-by-design test passes with its `deviation` mark gone, every pin of the old behavior is
  inverted, and edge tests are added.
- **D-80.** D-80's fail-by-design test passes. The pins of lethal-first in `test_combat_damage_detail.py` are
  rewritten. New tests:
  - Overkill is legal.
  - The trample row is illegal until every blocker has lethal assigned.
  - A lone-blocked trampler may keep its excess on the blocker.
  - Deathtouch with trample needs only 1 per blocker.
- **D-88, D-95, D-96 and D-97.** New tests:
  - A blocking first striker kills its attacker before the attacker deals damage.
  - A Bolt between the two steps kills the regular attacker.
  - Armadillo Cloak's trigger resolves between the steps.
  - With no first striker there is no first-strike step.
  - With no attackers, the turn goes from declare attackers to end of combat.
  - An instant can be cast in the beginning of combat and end of combat steps.
  - A multi-block with one blocker killed before damage puts all the damage on the survivor.
- **D-82.**
  - The action oracle gets an independent brute-force model of Saruli, which replaces
    `ASSUMPTIONS["saruli-supply-excluded"]`. The mask-vs-oracle check (A2) then compares two implementations over
    self-play.
  - A table of hand-built cases with known answers.
  - A `spy_combo` self-play soak: a stranded payment raises, as an all-False mask.
- **End state.**
  - `grep "UNAUTHORIZED DEVIATION"` finds nothing in either repo.
  - The REPORT's open and unauthorized tables are empty.
  - `-m deviation --run-oracle` fails only the authorized ids.
  - The full engine, oracle, record and action-space suites and this repo's suite are run (owner, 2026-12-28), plus a
    self-play soak over all ten decks.
- **Test C's uncommitted work is left alone.**
  - Only the batch's files are staged. `README.md` holds test C's edits too, so its batch hunks are staged alone
    (`git apply --cached` of a patch of only those hunks).
  - The regenerated pins are checked to make sure they don't capture test C's `arch.py` and `deck.py` changes.

## Owner's answers, 2026-12-28

1. **D-72's siblings:** "Yes, all information from the pick should be visible and you should fold all of these into
   72." Ancient Stirrings, Malevolent Rumble and the Throne join Lead the Stampede in D-72's fix.
2. **The damage-split timing (D-95):** the owner asked for it to be rephrased and discussed further. It stays open
   until then.
3. **Combat steps (D-96, D-97):** "Let's add the before attackers and the after damage steps in; don't include these as
   forced skips for the agents, allow them the same actions they have during the other portions of combat in their
   priority windows (IE cast instants, etc). We should also add the skipping of any steps that are typically skipped if
   attackers are not declared; find specific rules text to indicate which of these phases are skipped." The rules text
   (506.1, 508.8): with no attackers, only the declare blockers and combat damage steps are skipped; end of combat
   still happens.
4. **D-92 and D-94:** the owner asked for both to be explained before confirming. They stay open until then.
5. **Process:** one commit per item: yes. The full suite at the end: yes. Push and merge: yes, "making sure not to step
   on the current changes already in this branch that are unrelated to each individual fix."

## Owner's answers, 2026-12-28, second round

1. **The damage split (D-80, D-95):** the owner asked how much effort it would take to let agents assign combat damage
   freely, "even if that means sending all damage into a single target, needlessly". That would drop D-80's lethal-first
   model. Made at each damage step, a free split also resolves D-95: a non-trampler whose other blocker was Bolted puts
   all its damage on the survivor. The estimate is in the reply; this waits on the owner's go-ahead.
2. **The combat steps (D-96, D-97):** "This sounds great."
3. **D-92:** "Yes, let's fix this as well."
4. **D-94:** not fixed. "This one is functionally no different; state based actions aren't checked until the current
   spell resolution finalizes ... we can leave this as a known deviation and revisit it should the hydra issue have
   specific interactions with other cards at a later date." It is recorded as an authorized simplification until a card
   in the pool reads a bestowed Aura's state during a resolution: an `AUTHORIZED SIMPLIFICATION (D-94)` mark at the
   code, its test still failing by design, and its row moved to the authorized table. Item 4 of the plan is dropped.
5. **Library searches:** "show the agent only cards that they can select when searching their entire library." The
   input does not change. It is recorded as the authorized D-98, with a mark at `build_token_set`'s revealed groups,
   since 701.23a shows the searcher the whole library. The record's rule ("a search shows only the card found") stays.

## Owner's answers, 2026-12-28, third round

1. **D-80:** yes, free damage assignment, added to the plan.
2. **The work:** for each entry, write out the changes file by file, review them, consider the tests needed beyond
   those above, and change the plan as needed. Then implement it, run the tests, and commit and push each change.
   Finish with the entire test suite and a report of the results.

## Owner's answers, 2026-12-28, fourth round

1. **D-100** (found while fixing D-82: a Wall of Roots its own -0/-1 counter kills mid-payment was judged gone at once):
   "it should be gone the moment the mana enters your mana pool, IE allowing the legal tap that kills it as a result of
   a statebased check; resolve this like all the other deviations." Asked whether the Wall should leave the moment its
   mana is made, or stay until the payment is over and die at the next state-based check (704.3, 117.5, 601.2g-i), the
   owner chose the real rule: it stays until the payment is over.

## Outcome, 2026-12-28

Done. Every unauthorized deviation is fixed (the REPORT's unauthorized and open tables are empty), and so is everything
found on the way. One commit per item, each pushed:

| Item | Engine (pauper-sim-engine, main) | pauper_sim (`injected-facts`) |
|---|---|---|
| D-93 | d945fb5 | with D-72 (6142f6f) |
| D-78 | 5cca10c | with D-72 |
| D-84 | 69e16c6 | with D-72 |
| D-94, D-98 recorded as authorized | bdf10a9 | with D-72 |
| D-89 | 6748aeb | with D-72 |
| D-72, its siblings included | 5b00cbe (REPORT) | 6142f6f (the encoder) |
| D-92 | c7eb41e | 5e30cf5 |
| D-96, D-97, D-99 | 20e71df | 2b73516 |
| D-88 | c862f6a | 2b73516 |
| D-80, D-95 | 9ba9c18 | 24f723e (the encoder shows the division in progress) |
| D-74 | e0c2aed | 13fe52a |
| the mana-filter strand gap | 36bce37 | with D-82 |
| D-82 | 650dfbc | e3049ad |
| REPORT status | 36a0745 | with the wrap-up |
| D-101 | 80106ca | with the wrap-up |
| D-100 and its plotting sibling | 90d6358 | the wrap-up |

Found during the batch: D-95 (a non-trampler's damage after a blocker left), D-96 and D-97 (the beginning and end of
combat steps), D-99 (attackers declared inside the step's priority round), the strand gap (a mana filter's gate didn't
hold a sacrifice cost's only fodder back), D-100 (a Wall of Roots its own counter kills mid-payment was judged gone at
once; plotting's payment checked state-based actions) and D-101 (an Urza's land tapped "for B" made {C}, found by the
closing soak). All fixed. The owner authorized D-94 and D-98.

Results on the final trees (engine 90d6358):

- **Engine, the whole suite with the oracle:** 2825 passed, 12 failed by design: the authorized D-41, D-63 and D-71 (8
  tests), D-75, D-76, D-77 and D-94 (one each). `-m deviation` selects exactly these. The oracle tier alone: 1445
  passed, the same 12 failed.
- **pauper_sim, `-m "not deviation"`:** 1825 passed, 17 failed, all the old agents': the 16 `test_memory_arch` reference snapshots and
  `test_head_size_of_saved_checkpoints_matches_the_table` (every checkpoint is void; their deletion is the other
  agent's job). The one deselected test is D-98's. Two fewer tests than at D-82: `test_l5_sensitivity` runs one per
  feature column, and D-100 dropped one.
- **Planted bugs:** every new or touched one caught: action_space 21, 29, 66 and 77-81, state_integrity 9 (new:
  the plot payment's state-based check).
- **Self-play soaks** (random legal play over the real decks, the oracle's mask compared at every decision): all 11
  decks, 2,420 games and 858,959 decisions; `spy_combo`, 5,040 games and 1,706,845 decisions (5,315 Saruli Caretaker
  taps mid-payment). 0 errors (an all-False mask raises), 0 mask differences.
- **The encoder golden, `pins.json` and the action-table snapshot** regenerated (owner's go-ahead). D-100 drops one
  card-feature column (Wall of Roots was the only card in the golden's pool declaring `mana_tap_removes_self`): card
  features 297 to 296, the deck net 371,013 to 370,917 parameters.

Follow-ups, none blocking:

- The webapp: done 2026-12-28 (pauper-sim-replay `e29818e`, owner's go-ahead). The replay viewer knows the new
  combat steps and keeps creatures in combat until the end of combat step is over; the Methodology page matches
  engine `90d6358`; every void agent's replays and stats are deleted.
- The policy-movement probe suite (`data/probe_states/small_league/`) no longer loads: the batch changed all four
  decks' action tables, so `load_probe` refuses every file. Until it is recorded again, no run's policy movement
  can be read.
- `test_l9_probes` is close to its floor: on seed 0 "my hand size" reads 0.899 held-out R^2 against a 0.9 floor; the
  other seeds pass (0.93 and up). Not a regression of the batch; a seed or floor change is the owner's call.
