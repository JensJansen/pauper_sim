# Ledger

Everything already tried, one line each: what the idea was, what it did, and where the evidence is. A finished
experiment's full record is in `experiments/`.

Evidence from before 2026-12-23 is in documents removed from the tree that day. Read any of them with
`git show 1002d60:<path>`:

- **R11:** `docs/METHODOLOGY_REVIEW_2026-11.md`, the first methodology review (findings F1–F13, options O1–O12, decisions D1–D10).
- **R12:** `docs/METHODOLOGY_REVIEW_2026-12.md`, the second (findings G1–G8, options P0–P8, decisions D11–D14, Phase 3a in section 8).
- **TP:** `docs/TRAINING_IMPROVEMENT_PLAN.md`.
- **OA:** `docs/OVERLAP_AB_RESULTS.md`, the overlapped-collection A/B, with its pre-registered rules in `docs/OVERLAP_AB_ASSUMPTIONS.md`.
- **CL:** `docs/DRL_ANALYSIS_CLEANUP.md`, the 2026-08 code cull (all 42 items done).
- `docs/TODO.md`: its one open item is under "Not scheduled" in `ROADMAP.md`.

Two engine documents went at the same time. Read them with `git -C engine show 2d37f86:<path>`: `docs/SAC_FIZZLE_HYPOTHESES.md`
and `tests/component/action_space/PLAN.md`.

| Idea | Result | Evidence |
|---|---|---|
| Overlapped collection: workers collect the next round on weights one update old (`overlap_collect`) | Not harmful (+0.10 points [-1.05, +1.25]) and 24% faster. Adopted. | OA |
| P7, throughput: several games in flight per collection worker, one forward per network, plus a memo of off-battlefield card rows | Logits within 1e-5 of one game at a time over 564,682 decisions (G4), the same games game for game (G5). A 5k-games-per-deck pair: SS 53.5% [51.8, 55.1] between the arms, the run 1.69 times faster (12 workers, 8 games in flight, calibrated). Adopted from the next batch (2026-12-27). | `experiments/2026-12-27_p7_throughput.md` |
| Test A, the record trace: the memory arm's networks, with an edit of the record (the top card after Brainstorm) and linear probes at every stage | Their reader holds nothing the board doesn't (the top card 29%, the opponent's casts 0.85 to 0.86 AUROC), and the edit moves no stage's probe and 0.02 to 0.04% of greedy actions. A1's positive control was 55.8% against its 90% bar; the owner judged settling it unnecessary (2026-12-28). | `experiments/2026-12-27_record_interpretation.md` |
| Test B, record capability: a fresh reader of the arm's design, trained supervised on each fact | Reads the opponent's casts (0.9997 AUROC), revealed cards still in hand (0.913) and the top card (76.8%, still climbing with data), far above any trained agent (0.855, 0.849, 29.6%). A complete success (owner, 2026-12-28): the record fails at interpretation, by training, not by design. | `experiments/2026-12-27_record_interpretation.md` |
| Test C, the facts handed over: an agent given three of the record's facts already interpreted (the top card, the opponent's casts, revealed cards in hand), against two new baselines and two memory runs, all on the engine after the deviation batch | The facts arm neither uses the top card (the swap flips 0.69% [0.56, 0.83] of greedy actions, under the 1% bar) nor pays (SS 50.1% [49.3, 50.9]; 44.6% on `dmir_terror`). The memory arm pays by the rule's letter (52.9% [52.1, 53.8], above 50% + N = 51.1%) on one of its two runs (55.2% and 50.7%), and loses on `dmir_terror` (46.2%). Each kind's two runs differ by as much (55.4% between the facts runs). The owner (2026-12-30): no clear indicator of strength in any direction; decision pending. | `experiments/2026-12-28_injected_facts.md` |
| Holds: the agent passes priority with a plan (asked only in its own main phases, when the opponent adds to the stack or attacks, on each resolution, when blockers are declared, and at the opponent's end step if it chose the one new row), two runs against test C's baselines | The mechanism works as built: the upkeep habit gone in three decks, those plays moved to the main phase at sorcery speed, 41 to 56% of priority windows asked, the new row used. No strength gain: pooled SS 49.4% [48.5, 50.2]; `dmir_terror` 45.3% [43.7, 47.0], as test C's arms lost there. The opponent's end step takes under 1% of plays, counters are held no better, and a game costs about 5% less to train (within the run-to-run spread). Owner's verdict (2026-12-31): the design was wrong, since a hold never covered the agent's own turn, so these runs did not test the mechanism meant; holds v2 replaces it. | `experiments/2026-12-30_holds.md` |
| Best response for elves: a fresh agent trained against the frozen field | Ties the league agent against the field (47.6% against 47.8%). Its +4 points head-to-head are mirror specialization. The other decks were not run (owner's stop rule). | TP 2.1 |
| P4, exploitability (D14): from each deck's final `small_v2` agent, a learner trained 19,968 games against the frozen agents | No exploit found: `rakdos_madness` -3.9 points, `dmir_terror` -0.1. `elves` and `mono_red_rally` were not run (owner's rule, 2026-12-25: skip P4 if `dmir_terror` shows no progress). | `experiments/2026-12-25_p4_exploitability.md` |
| Learning-rate decay | From scratch, 55.9% against a control at 25k and 57.8% at 50k (one seed each). As a branch from 100k, a lead (53.2%) that a second branch did not confirm (50.4%). Kept, inside v2. | TP 2.3a; R11 O1, F10 |
| The v2 recipe: decay, gamma 1 with lambda 0.97, 96 games per iteration | 54.9% against the baseline recipe at 20k and 56.7% at 50k; still gaining to 100k (57.5% against the 50k v2 runs). It's the default. Which of the three changes carries the gain is unknown. | R11 F11–F13 |
| Chunked PPO update | Memory bounded at a 1.6 GB peak, no loss of strength (53.3% and 53.8% at 20k). Adopted. | R11 F9 |
| Padded steps before the ratio's exponential | Fixed 2026-11-18. | R11 O12 |
| A config's `encoder` key under `run_league.py` | Ignored until 2026-11-18: a wide-encoder config run through `run_league.py` trained the default encoder under its wide trunk. Both entry points read it now. | `git show 1002d60:README.md` |
| `vs_history`, a two-anchor "current against old self" check | Retired 2026-11-10 for `strength_history`'s ladder of ages. `report_metrics.py` still reads its old metrics lines. | `git show 1002d60:README.md` |
| A network five times wider, on the baseline settings (arm A) | Unstable from the start, and lost at every age (27.9% at 50k). Lower learning rates fixed the update size, but not the inactive units or the critic. Capacity itself was never tested; the owner closed D10 (P8) on 2026-12-24: wider networks showed no gain. | R11 F1, F10 |
| Averaging the weights of the last 8 or 24 snapshots | No gain (48.9% and 50.2%). | R11 F4 |
| Resetting inactive units | No gain (48.1% against the control). | R11 O2 |
| Learned mulligan against a fixed rule | No difference at convergence (50.5% [47.7, 53.3]). Read in greedy play only, where the net kept nearly every hand; it said nothing of the policy in training (next line). | R11 O3 |
| The mulligan learner: REINFORCE with an entropy bonus of 1.0 (2026-08 to 2026-12) | A near coin flip at every land count in all four leagues (P(mulligan) 0.24 to 0.58 on sculpted hands, 2026-12-27): against a ±1 reward the bonus settles it at π ∝ exp(Q). Greedy play kept dmir_terror's 0-landers; training mulliganed about 40% of good hands. Replaced 2026-12-27 by value regression with 10% exploration; its effect on strength is not yet measured. | `src/rl/model/mulligan.py` |
| A critic that sees hidden information | No detectable gain in the step-0 test. | R11 O5 |
| One deck-conditioned network shared by all decks | Transfer of 59.4% at 5k games, fading to 51.8% by 10k. | R11 O6 |
| One-turn tactical overrides: take free lethal, chump-block a lethal attack, attack with everything | No change in score: one-turn tactics are not where the agents lose. | R12 G2 |
| P0, an absolute-quality suite | Built: `src/analysis/eval/quality_probe.py`. Behavior probes added 2026-12-27 (owner): mulligan by land count, counters held with no mana up, instant timing, unspent mana, Cleansing Wildfire's targets. | R12 P0 |
| P1, fine-resolution life columns (Phase 3a) | The critic learned life, at 8.5 to 19 times the control's response, but the policy did not, and strength did not move (SS = 50.1% [49.3, 50.9]). Kept as standard (owner, 2026-12-23). | R12 8.1 |
| P3, a life-difference prior in the critic | Skipped (owner, 2026-12-24): P1 already made the critic respond to damage. | R12 8.1 |
| P2, auxiliary heads predicting life swings and the game's end | Skipped (owner, 2026-12-24): like P3 it works on the critic, and Phase 3a showed the critic isn't what keeps play naive. | R12 8.1 |
| More screens of PPO settings: entropy, clipping, epochs | Not pursued: the optimization is healthy, and the evidence points to representation and signal. | R12 6 |
| Curricula that start from altered states, such as low life | Excluded: they would change game behavior (rules mandate), and the engine can't start mid-game. | R12 6 |
| Merging identical mana-payment choices | Excluded by the owner's 2026-11-18 ruling: payment choices stay with the agent. | R12 6 |
| Sac-cost fizzle crash (engine) | Fixed 2026-11-13. The sacrifice is chosen after the mana is paid, and tapping Lotus Petal or a Treasure that was the spell's only fodder left nothing to sacrifice. Such a tap, or a cast payable only that way, is now refused. The forensic dump added to find it was removed on 2026-12-23. | engine `docs/SAC_FIZZLE_HYPOTHESES.md` |
| Oracle conformance (engine) | 141 cards checked against Scryfall's oracle text; deviations D-01 to D-71 fixed or authorized, except D-50, closed by the memory record on 2026-12-25 (`experiments/2026-12-24_memory_record.md`). The authorized ones stay recorded in `engine/tests/oracle/REPORT.md`. | engine `tests/oracle/` |
| The 2026-08 code cull, the agent-pipeline test plan, the engine split | Done. The test plan's owner decisions are in `tests/component/agent_pipeline/README.md`. | CL |
| Delver of Secrets' reveal choice, made without seeing the top card (`mono_blue_terror`) | No active agent plays that deck, so the fix staled nothing: an ordinary bug, fixed 2026-12-24. No four-deck game reaches it, so the baseline runs play exactly as before. | `c1d8ac0` |
