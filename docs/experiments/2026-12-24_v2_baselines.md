# The v2 baselines: `small_v2` and `small_v2_b`

**Status:** done 2026-12-25, frozen. Every later arm on the 4-deck small league is read against both, at matched ages.

## Design

- The v2 recipe from scratch (`training_configs/small_v2.json`, `small_v2_b.json`), one after the other on 2026-12-24
  and 25, each to 49,920 games per deck (520 iterations of 96, about 9 hours each).
- The owner capped them at 50k and asked for two: identical runs differ by 4 to 5 points (`../METHODOLOGY.md`), and
  the v2 recipe still gains past 50k (the 100k run beat two 50k runs 57.5%, R11 F13), so every later arm is read
  against both at matched ages.
- They play the same game: their engines, `c733cc2` and `109005e`, differ only in comments, and the harness only in
  comments and Delver of Secrets' reveal choice, which no four-deck game reaches.
- Launched by `logs/restart_2026-12-24/run_restart.ps1`; its logs, the quality probes' output and N's reading are in
  that folder (local, gitignored).

## Frozen agents

`reference_agents/small_v2_2026-12-25/` and `reference_agents/small_v2_b_2026-12-25/`: each deck's snapshot 104
(20,160 games) and its final one, 259, with a MANIFEST.json of ages and sha256 hashes. Their other snapshots stay in
`checkpoints/` (gitignored).

## Results

- **Their own gap:** `small_v2` scores 48.8% [47.2, 50.4] against `small_v2_b` at ids 257 to 259 (3,600 mirror
  games; per deck 47.1% to 52.2%), so N, the memory rule's noise term, is 1.2 points: under 5, so the bar stays at
  55%.
- **Quality probes against the old engine's v2 agents** at the ages both have (R12 3.8, 5k to 40k): the critic's
  response to the opponent's life is 4 to 41 times the old one (median 15), already at 5k: the fine life columns.
  Unlike the old one it doesn't grow with age: from 10k to 50k it falls in `dmir_terror` and `elves` in both runs.
  The policy still barely reads life: the attack response is at most 0.05, and about 0.01 by 40k (old: 0.001 to
  0.003). Blocking is as before (`dmir_terror` 18 to 23% of attackers from 10k on, `elves` 32 to 50%), free lethal is
  taken in at least 93% of chances from 10k on, and `mono_red_rally`'s mirror games stay at about 9.5 turns, where
  the old ones lengthened to 13.2 by 40k.
