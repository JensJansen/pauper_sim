# Memory: a public record of the whole game

**Status:** in training (since 2026-12-26). The rule was registered 2026-12-24 and the memory probes 2026-12-25, both
before any result. Owner's go-ahead: 2026-12-24.

## Question

Today the agent remembers only what its GRU keeps: 128 numbers, stepped at its own real decisions, so not at all on
more than half of the opponent's turns. Does a network that reads a public record of the whole game play better, and
is it the record that makes the difference?

## The record (engine)

- The engine keeps a public record per player: casts and activations with targets, modes and X, and exactly
  what paid for them, tapped, sacrificed or neither (owner, 2026-12-25: folded into the cast, not an event per mana
  source; coordinator, 2026-12-26: a permanent that another's cost taps also gets its own tap event; and, after
  the engine review, only mana the payment spent counts, a source whose mana floats unspent keeping its own mana
  event, and a permanent returned or exiled as a cost is in it as a sacrificed one is),
  triggers, resolutions, counters, zone moves, draws, reveals, looks, attacks, blocks, damage, life, mulligans,
  shuffles.
- Each event carries only what that player may see: a draw's card only to the drawer, a reveal's to both. The
  reveals that did nothing became events, which closed D-50 (2026-12-25) and covers the other cards that reveal
  into a hand (Winding Way, Lead the Stampede, typecycling). Who sees what is game behaviour under the mandate; the
  owner settled it on 2026-12-24, after a survey of every hand and library move:
  - A card is known only as it enters a hand in view; tracking it from there is the agent's job. A card that
    leaves a hand face down tells the opponent only how many went, and where: after an Island is found and then
    Brainstormed back, the opponent's record holds the Island found, the Brainstorm cast, and two cards put on
    top, not which (the paper model).
  - A search shows the record only the card found, not the library the searcher looks through.
  - Leak tests: no record names a card its player couldn't have seen.

## The arm

- Event tokens (kind, actor, cards, targets, zones, amounts, turn and phase stamps), each embedded once; the card
  tokens attend over the record, and a 128-wide summary of it joins the trunk input (113,152 more parameters, about
  30%). The GRU stays.
- The window is the newest 512 events (configurable; passes and phase changes are recorded but left out of it).
  Measured on the baselines' own play at 50k (1,600 games, payments folded): a median game holds 230 events, p90
  348, p99 547, max 877, and 1.6% of games pass 512. Keeping the record adds about 6% to a rollout's wall time (the
  engine's own time grows 2.4 times, but the networks' forwards dominate). With the arm's reads a game takes about
  28% longer and a PPO update 26 to 42% longer (measured); the gate times the whole iteration.
- No ready-made inputs for what the record lets the agent work out: which revealed cards are still in a hand, the
  top of a library, the stack's order (owner). The baseline can't see stack order, but only 0.5% of real decisions
  face two or more stack items.
- The fallback, only if attention trains badly, is a GRU reading the record: recurrent recall fades past about 250
  steps (Ni et al. 2023).

## How the arm's game differs from the baselines'

Rules fixes made with the record (owner, 2026-12-25: fix them now, not between experiments). Each is a row of
`engine/tests/oracle/REPORT.md`.

- **D-83, what the observation shows.** Fifteen cards never put their target into the stack entry, so the
  observation never showed what they target there, though targets are public. In the league: Masked Vandal's enters
  trigger (`elves`), Vampire's Kiss, Bojuka Bog, Alms of the Vein and Jagged Barrens (`rakdos_madness`), Thought
  Scour and Deep Analysis (`dmir_terror`). So the arm's `elves`, `rakdos_madness` and `dmir_terror` agents see what
  the baselines' never did. The baselines see it too in the games that measure S, inputs they never trained on,
  which may tilt S toward the arm (owner: accepted).
- **D-85, the game itself.** State-based actions were checked partway through a resolution, so a burn spell's
  creature died before the spell reached its graveyard; under 704.3 they wait until a player would get priority. It
  reaches Lightning Bolt, Chain Lightning, Galvanic Blast, Fiery Temper, End the Festivities and Agony Warp, in
  `rakdos_madness`, `mono_red_rally` and `dmir_terror`, and Cast Down and Snuff Out through an Aura's timing,
  `elves`' bestowed Nyxborn Hydra. There the arm plays a slightly different game from the one the baselines trained
  on: mostly the order of events, but Chain Lightning's copy may now target the creature the original has just dealt
  lethal damage, which is still on the battlefield.
- **D-94, open:** since D-85, a bestowed Nyxborn Hydra whose host a resolving spell destroys becomes a creature only
  at the next state-based check (`elves`; the order of events only). Not fixed now (owner, 2026-12-26).
- **D-86, D-87, D-90 and D-91.** Cascade now casts its hit before it bottoms the rest (D-86) and keeps the cards it
  exiles in exile until then (D-90), Chromatic Star's draw trigger waits until its mana ability is done (D-87), and
  Malevolent Rumble makes its Spawn last, after its hand and graveyard moves (D-91; D-90 and D-91 by the same rule,
  coordinator, 2026-12-26). No league deck plays these cards.
- **The encoder golden.** Lotleth Giant's fix (in D-83) and D-90 change those two cards' own features, which no league
  deck plays, so the encoder golden's hash of every card's static vector was regenerated (coordinator, 2026-12-26,
  under the owner's delegation).
- Arm and baselines alike play the unauthorized deviations (`../ROADMAP.md`, the batch), but D-72's is narrower
  for the arm: a memory network sees Lead the Stampede's five cards in its record, as a look event.

## Test

- The 5k-game health gate (`../METHODOLOGY.md`), then two runs per arm to 49,920 games per deck, read against the
  two baseline runs at matched ages, by the rule below. The gate is run 1's first 52 iterations (about 5k games a
  deck), resumed if it passes; its unit check covers both the last self-attention layer and the memory block's
  feed-forward, each at most 10%. It also times a training iteration: past 1.5 times the baselines' (62.3 s, so
  93.4 s, by `report_metrics.py --timing`), the full runs wait for the owner (all owner, 2026-12-25). The first part
  runs 56 iterations and the gate reads its first 52: the mulligan nets update every 8 iterations of a session and
  at its end, so a first part of 56 keeps their updates where one 520-iteration run has them (coordinator,
  2026-12-26).
- Memory probes on both arms (`src/analysis/eval/memory_probe.py`) decode revealed hand cards, the top card after
  Brainstorm, and the opponent's casts from the network's state.

## Decision rule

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

The rule is copied word for word from `docs/PLAN.md`, where it was registered (`0dd9da3`); since then only N's
measured value joined it (`4241245`), and the memory probes, registered 2026-12-25, were committed with the arm
(`c680307`). `src/analysis/eval/memory_probe.py` quotes the probes' part. Two of its references are to the plan as
it stood then: "section 1" is now `2026-12-24_v2_baselines.md` (N's measurement), and "Item 3" is the next
experiment, the opponent's hand as an auxiliary target (`../ROADMAP.md`).

## Setup

- Built in the main checkout (owner, 2026-12-24: no worktrees where avoidable), on a branch `memory-record` in both
  repos, from 2026-12-25, after both baselines and P4. Merged into `main` by fast-forward on 2026-12-26, during the
  runs (owner: the branch also carries rules fixes, which `main` wants whatever the arm shows), so every commit named
  here is on `main`.
- Engine `4a64bd5` (the record and its rules fixes), then `6478183` (D-94 recorded; no change to play);
  harness `c680307`, then `57ad7ee`.
- Configs: `training_configs/small_v2_mem.json` and `small_v2_mem_b.json`, the baselines' `small_v2.json` and
  `small_v2_b.json` with one encoder key, `memory: true` (`memory_events` 512 and `memory_kinds` at their defaults).
  The same learning-rate decay as the baselines, 2e-4 to 2e-5 over 49,920 games per deck.
- Workers: run 2 plays on 10, not 6 like run 1 and the baselines (owner, 2026-12-26, so it ends sooner). Only the
  wall clock changes: each game draws its opponent from the pool as the round found it, outcomes are recorded once
  every worker has returned, and the runs are unseeded. Its iteration times are not comparable with the gate's.
- Launch: `logs/memory_2026-12-25/run_memory.ps1` (gitignored), `-Stage gate` (run 1's first 56 iterations), then
  `-Stage rest`: run 1's remaining 464 iterations and its quality probes (snapshot ids 26, 52, 104, 208, 259 and the
  live networks), then run 2 from scratch (520 iterations) and its quality probes. No policy movement: probe sets
  store no game record, and `evaluation.probe` refuses memory networks.

## Runs

- **Gate,** 2026-12-26, 12:01 to 13:17: passed. An iteration took 80.5 s, 1.29 times the baselines' 62.27 s (the stop:
  93.4 s). Pooled over the decks, KL 0.0087 and explained variance 0.754, no NaN rows (per deck: KL 0.0074 to 0.0104,
  explained variance 0.712 to 0.807). Units at snapshot 25 (iteration 51): near-inactive feed-forward units 0.2% in
  the last self-attention layer and 1.2% in the memory block, saturated trunk units 0.0%.
- **The rest,** from 2026-12-26 13:51: run 1's 464 iterations to 49,920 games per deck, then run 2. About 22
  hours in all, to about midday on 2026-12-27.

## Results

Pending. Next: S by `compare_arms.py`, and the memory probes by
`python analysis/eval/memory_probe.py --arms small_v2_mem,small_v2_mem_b --baselines small_v2,small_v2_b --ids 257,258,259`.
