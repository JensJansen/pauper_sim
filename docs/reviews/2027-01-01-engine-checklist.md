# Engine review: checklist

Works through the defects in [2027-01-01-engine.md](2027-01-01-engine.md), one at a time. Letters are that review's.

**For each issue:** discuss it, agree the smallest fix (line by line) and its unit tests, then write the tests, show them
failing, apply the fix, and show them passing. Only that issue's tests are run.

**Columns:** *Plan* agreed by the owner · *Red* new tests shown failing · *Green* fix in, same tests passing ·
*Features* whether the fix changes the card feature vector (if it does, existing checkpoints stop loading).

## Fixes

| # | Issue | Decks | Plan | Red | Green | Features |
|---|---|---|---|---|---|---|
| 1 | **A** Negative power deals negative combat damage | Dimir | [x] | [x] | [x] | unchanged |
| 2 | **D** Draws from the previous turn count towards Sneaky Snacker's third draw | Dimir, Rakdos | [x] | [x] | [x] | unchanged |
| 3 | **B** A prototyped Boulderbranch Golem keeps its 3/3 version outside play, and can duplicate | Tron | [x] | [x] | [x] | unchanged |
| 4 | **C1** Wrong player gets priority after a resolution that needed a choice | Mostly Dimir | [x] | [x] | [x] | unchanged |
| 5 | **C2** Simultaneous triggers are stacked from the acting player, not the turn player | Any | [x] | [x] | [x] | unchanged |
| 6 | **F** State-based actions are checked once, not until stable | Boggles | [x] | [x] | [x] | unchanged |
| 7 | **G** No choice between identical mana sources when the stack targets one of them | Elves | [x] | [x] | [x] | unchanged |
| 8 | **H1** Spell Pierce can't target a bestowed Nyxborn Hydra | Dimir against Elves | [x] | [x] | [x] | same size; one value changed on 5 auras (none in the league) |
| 9 | **I** Clockwork Percussionist's card stays playable a turn too long | Rally | [x] | [x] | [x] | unchanged |
| 10 | **J1** Unkicked Goblin Bushwhacker and tapped Gingerbread Cabin put a trigger on the stack | Rally, Elves | [x] | [x] | [x] | unchanged |
| 11 | **J2** The initiative trigger belongs to the attacker, not the holder | Elves | [x] | [x] | [x] | unchanged |
| 12 | **J3** Abundant Growth's draw and Cartouche of Solidarity's Warrior don't use the stack | Boggles | [x] | [x] | [x] | same size; values changed on these 2 cards (none in the league) |
| 13 | **K1** Mulligan decisions don't alternate between the players | All | [x] | [x] | [x] | unchanged |
| 14 | **K2** The skipped first draw step still gives priority | All | [x] | [x] | [x] | unchanged |
| 15 | **E** Countering one of two identical spells removes the lower one | Dimir, Mono-Blue | [x] | [x] | [x] | unchanged |
| 16 | **L** Sleep of the Dead taps a creature that was already untapped | Mono-Blue | [x] | [x] | [x] | unchanged |
| 17 | **M** Exploring with an empty library gives no +1/+1 counter | Jund | [x] | [x] | [x] | unchanged |

## Smaller items

| # | Issue | Plan | Red | Green |
|---|---|---|---|---|
| 18 | `plan_payment` can answer from a stale cache when called outside a mask | [x] | [x] | [x] |
| 19 | Cleanup clears damage before the hand-size discard (514.1 comes first), and its comments are wrong | [x] | [x] | [x] |
| 20 | The engine offers an eighth mulligan (103.5) | [x] | [x] | [x] |
| 21 | `run_multiplayer_game` leaves combat off by default | [x] | [x] | [x] |
| 22 | Outdated rule numbers in the README and comments (no test) | [x] | n/a | [x] |

## Needs an owner ruling first

| # | Issue | The choice | Ruling |
|---|---|---|---|
| 23 | **H2** Nyxborn Hydra's X stops at 10 | Fix (new action rows) or authorize | Fixed without new rows: after X=10, asks for the rest |
| 24 | **N** Token creation fails at 20 tokens; a flipped Delver counts as one | Fix (new action rows) or authorize | Limit deleted, no new rows; card feature columns reorder, so agents trained before this are void |
| 25 | Vampire's Kiss on yourself at 2 life: you end at 2 life and lose | Covered by D-73, or a bug | A bug, fixed: D-73 is about a later trigger, not a gain within the same resolution |
