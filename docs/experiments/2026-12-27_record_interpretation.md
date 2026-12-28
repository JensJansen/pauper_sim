# Where does the record fail: interpretation or use? (tests A and B; C in the next batch)

**Status:** planned 2026-12-27, while P7's calibration and A/B runs held the machine; the owner answered all six
questions the same day (at the end). P7 finished the same day; implementation began then. Tests A and B ran on
2026-12-27 and 28: the results are under Results. Once the implementation and its tests are final, this document is
cleaned up (owner, 2026-12-27): the planning scaffolding goes, the results stay.
It replaces an earlier draft of the same day, which tested only B (owner: less targeted).

## The question (owner, 2026-12-27)

The memory arm read the whole public record and won no more (SS 48.7% [47.9, 49.5],
`2026-12-24_memory_record.md`). The owner's concern is one of two failures:

1. **Interpretation.** The agents cannot interpret the record's information: it never reaches their decisions in a
   correct form.
2. **Use.** The agents interpret it but cannot turn it into success.

The tests should show which one, and where.

## The pipeline, and what is already known

The record's information has to pass these stages to matter:

| Stage | What | Network part |
|---|---|---|
| 0 | the record's tokens | `record_tokens.tokenize`, through `seat_view` |
| 1 | the reader's output | `SetTransformer._read_record` (`src/rl/model/arch.py:259`): the direct route (record query row and window sum, 128 columns) and the board route (card rows into both pools, so `mine` and `theirs`) |
| 2 | the decision's representation | the trunk output (`deck.py:156-159`), then the GRU output |
| 3 | the decision | the policy and the value |
| 4 | success | SS |

- **Stage 0 holds the facts.** T2 (the seat's top card after Brainstorm) and T3 (the opponent's casts in its last turn)
  are fixed exactly by the seat's view (`engine/src/game/record.py:438`). T1 (a revealed card still in the opponent's
  hand) is not quite: hidden draws of second copies and the opponent's hidden put-backs blur it.
- **By stage 2 the facts are gone, in today's agents.** The memory probes (`logs/memory_2026-12-25/`, 14,400 games,
  4,320 test games), trunk output:

  | Fact | Memory runs | Baselines (no record) |
  |---|---|---|
  | T1 (pooled AUROC) | 0.840, 0.834 | 0.836, 0.849 |
  | T2 (accuracy, 17 classes, `dmir_terror`) | 29.3%, 28.9% | 29.6%, 29.2% |
  | T3 (mean AUROC) | 0.826, 0.830 | 0.848, 0.855 |

  The GRU output is no better.
- **The wiring does carry the record past the board encoder.** The direct route goes straight into the trunk input
  (`arch.py:348`). It is a function of the record window and the event count only, not of the board, since each query
  row attends on its own and the norms and FFN act row by row.
- **So use cannot be tested on today's agents.** Their decisions never receive a correct interpretation. Testing use
  needs an agent handed the interpretation: test C.
- **Under PPO, interpretation is learned only where it pays.** A failure of interpretation in today's agents may
  therefore be caused by a failure of use. B and C separate the two.

## Test A: the trace (today's agents; no training)

**Where does the information stop?** It runs on the networks the probe used (owner, 2026-12-27): both memory runs,
`small_v2_mem` and `small_v2_mem_b`, and both baselines, `small_v2` and `small_v2_b`, at ids 257 to 259. Each network
replays its own deck's games, the probe's own games (below). A1 needs a record, so it runs on the memory networks only.

**A1, the record edit.** This is causal, and it detects any dependence, linear or not.
- **The edit.** At a Brainstorm, the seat puts two cards back (`handlers_library.py:352`). The two put-back tokens
  have their card names swapped, in a copy of the seat's tape (`RecordTape._tok["card"]`). The record then says the
  other card is on top.
  - The edit is consistent with everything else the agent sees. Both cards were in the seat's hand, earlier events are
    untouched, and nothing on the board shows the library's order.
  - It applies only where the two names differ, and only while the top card is still there, i.e. while the probe's T2
    label holds.
- **The rerun.** The episode is replayed teacher-forced, as `unit_health.replay_activations` does (same actions,
  recurrent state restarted per episode), once with the true tape and once with the edited one. The replay is
  deterministic, so any difference comes from the edit.
- **Measured at every decision the fact covers, at each stage:**
  - stage 1: the direct route, `mine` and `theirs`;
  - stage 2: the trunk output and the GRU output;
  - stage 3: the policy (KL between the two distributions, and how often the greedy action changes) and the value.
- **Each change is scaled** by that stage's typical change from one decision to the next within an episode, so stages
  compare.
- **Whether each stage follows the edit.** A probe for T2, fitted at that stage on unedited decisions, is applied to
  the edited ones. How often does its prediction switch to the new top card? A stage that follows the edit represents
  the top card; one that moves but doesn't follow has changed without representing it.

**A2, probes at every stage.**
- The probe's registered protocol: logistic regression, the 70/30 split by deal, the same names and metrics, the same
  bootstrap. It now covers stage 1 (the direct route, `mine`, `theirs`) as well as the existing trunk and GRU outputs,
  for all three facts.
- Both memory runs and both baselines are probed, the baselines at the stages they have.
- **Linear probes only** (owner, 2026-12-27): the questions are simple, and a fact the agent holds in a simple form is
  enough to prove the point. A stage whose linear probe finds nothing does not hold the fact in a usable simple form.
- This is weaker than A1, which catches any dependence on the top card. But it covers T1 and T3, which A1 does not
  edit (owner, 2026-12-27: the top card only, for now).
- **Kept for later:** a T1 edit, renaming a card seen entering the opponent's hand to another the same effect could
  have found (forestcycling: a Forest; Lead the Stampede: a creature), about half a day more. Built only if A's
  results call for causal evidence on a second fact. T3 can't be edited cleanly: the board shows what was cast.

**The rule for A1** (owner, 2026-12-27; registered before any result). The follow rate of a stage is the share of
edited decisions at which its T2 probe's prediction switches to the new top card.
- A stage **follows** the edit at a follow rate of 50% or more, and **does not** at 10% or less. Between is partial.
- **The check on the test itself:** B's T2 reader, put through the same edit, must follow at 90% or more. Below that
  the edit test is suspect, and nothing about the agents is concluded until that is resolved.
- **The policy and the value are reported, not judged:** how often the greedy action changes, the KL between the two
  distributions and the change in value, each with its interval. A correct reaction has no clear standard, since the
  top card bears on some decisions and not others, so they are read beside the stages' verdicts.
- The thresholds 50%, 10% and 90% are judgment, not derived (owner accepted them).
- **Two readouts added beside the rule** (owner, 2026-12-27, after the pilot, before any full result). A stage's
  probe that can't read the top card still "follows" as often as it happens to name the new card, so a weak probe
  lands between 10% and 50% by construction. Reported per stage with intervals:
  - **the chance line:** how often the probe's prediction on the true record is already the new card, the follow
    rate of a probe that ignores the edit;
  - **the follow rate where right:** the follow rate counted only at decisions where the probe named the true top
    card before the edit.
  A "partial" means something only above the chance line.

**What A says.**
- **Stage 1 doesn't follow the edit:** the reader never picks up the top card.
- **Stage 1 follows and stage 2 doesn't:** the reader picks it up and the trunk drops it.
- **The policy moves:** today's agents do use it, at least in part. That would be a finding against the stage-2
  probes, and A would show where.

## Test B: capability (fresh readers; supervised; no agent trained)

**Could a reader of this design interpret the facts at all?**
- **The reader.** A fresh one, trained from random weights, with its own fresh card-name table, by plain supervised
  learning on each fact's labels. The supervision is a measuring instrument only: nothing goes into any agent.
- **The input.** The reader reads the seat's record tape and the event count, and its head reads only the direct
  route. `_read_record` is called with zero card rows, so `arch.py` is untouched.
- **One reader per fact, and one per deck trained on all its facts together.** In an agent, one reader carries
  everything through those 128 columns:
  - fails alone: the design cannot carry the fact;
  - passes alone but fails together: the route is too narrow, which is a design-level reason it would not get through
    in an agent;
  - passes both: the design is not the obstacle.
- **The head:** Linear 128 to 128, ReLU, Linear to the fact's outputs. BCE per name for T1 and T3, cross-entropy for T2.
- **Training:**
  - Adam, the learning rate chosen from 3e-4, 1e-3 and 3e-3 on a validation fold of the training games;
  - early stopping on validation loss;
  - the probe's split, so the test games are the ones the agents were scored on;
  - a learning curve, at 25% and 50% of the training games as well.
- **The positive control for A1.** B's T2 reader goes through the same edit. Its prediction should follow the swap
  almost every time; that shows the edit test can see a reader that holds the fact.

**The decision rule** (owner, 2026-12-27; registered before any result; on the test games, with intervals from
resampling them). **T2 matters most** (owner: whether the agent can identify its own top card). It rests on
`dmir_terror` alone, the only deck that plays Brainstorm.

| Fact | Pass | Fail | Otherwise |
|---|---|---|---|
| T2, top card (accuracy) | 90% or more | interval reaches down to 29.6%, the best agent | partial |
| T3, opponent's casts (mean AUROC) | 0.95 or more | interval reaches down to 0.855, the best agent | partial |
| T1, still in hand (pooled AUROC) | reported only: a gain when the whole interval is above 0.849 | | |

- **Interpretable by this design:** T2 and T3 both pass (in the one-fact readers). T1 is not required: a result about
  level with the agents is acceptable, since hidden copies limit it (owner).
- **The design is the limit:** T2 or T3 fails.
- **Anything else** goes to the owner with the numbers.
- **The learning-curve guard:** a fact that falls short while still climbing from 50% to 100% of the training games is
  "short of data", not "can't".
- **On a fail:** the failing facts are rerun once with a wider reader, a settings change only (`d_model` 128,
  `dim_feedforward` 256, against 64 and 128), then reported. If the wider reader passes, the encoding is fine and the
  reader is too small. If not, the encoding or the reader's single attention step is the likely limit, and the fix is
  designed with the owner.
- The thresholds 90% and 0.95 are judgment, not derived (owner accepted them).

## Test C: use (the next training batch; to be designed then)

- **The idea.** An agent trained under today's regime is handed the facts already interpreted, as explicit inputs.
  They come from the seat's view only, so nothing hidden leaks:
  - its known top card;
  - the opponent's casts in its last turn;
  - the cards it saw enter the opponent's hand and hasn't seen leave.
- **Two readouts:**
  - **sensitivity:** whether the policy changes when the injected top card is changed;
  - **SS against the batch's own baselines.**
- **The limit of SS.** The league resolves about 3 points, so a small value shows as sensitivity without SS.
- **Cost.** It changes the network's inputs, so it trains with the next batch, after the deviation fixes. About two
  extra runs (two per side, for seed noise); the batch's new baselines are its control.
- **Open until then:** whether to inject the top card alone (`dmir_terror` only, the cleanest attribution) or all
  three facts.

## How A, B and C combine

| A: stage 1 follows the edit? | A: the policy moves? | B: the design can carry it? | C: injected info used, and helps? | Where it fails |
|---|---|---|---|---|
| No | No | No | Yes | Interpretation, by design: change the encoding or the reader |
| No | No | Yes | Yes | Interpretation, by training: the reader can, but PPO never made it |
| Yes | No | (yes) | Yes | Interpretation, after the reader: the trunk drops it |
| any | any | any | No | Use or value: even a perfect interpretation doesn't pay at this level, so reader work won't move SS |
| any | Yes | (yes) | | Use, in today's agents: they act on it, but it doesn't win |

Until C runs, A and B say where interpretation stops and whether the design is to blame. Only C says whether fixing it
would pay.

## Results (2026-12-28)

**In one line:** the design can read the record, and no trained agent's reader does. The record's information fails
at interpretation, by training: the reader can, but PPO never made it (the second row of the table above). Only C can
say whether fixing it would pay.

The four stages ran on the probe's 14,400 games, replayed. Every chunk's labels equal the probe's saved ones, and its
trunk and GRU arrays are bitwise equal. Intervals are 95%, by resampling the test games. The raw outputs are in
`logs/record_trace_2026-12-27/`. The JSON reports are in `2026-12-27_record_interpretation/`: `a1.json`, `a2.json`,
`b.json`, `summary.json` (the verdicts), and the two probe JSONs A2 reuses.

**Test B: the design can read the record.** Fresh readers, 7,200 episodes per deck:

| Fact | One reader per fact | At 25% and 50% of the training games | One reader, all of a deck's facts | Pass | Best agent | Registered verdict |
|---|---|---|---|---|---|---|
| T2, top card (accuracy) | 76.8% [75.0, 78.6] | 58.1% [56.0, 60.1], 63.8% [61.9, 65.7] | 75.7% [74.1, 77.4] | 90% | 29.6% | partial, short of data |
| T3, opponent's casts (mean AUROC) | 0.9997 [0.9997, 0.9998] | 0.9972 [0.9968, 0.9976], 0.9995 [0.9994, 0.9996] | not scored (below) | 0.95 | 0.855 | pass |
| T1, still in hand (pooled AUROC) | 0.913 [0.908, 0.917] | 0.839 [0.833, 0.845], 0.882 [0.876, 0.886] | 0.907 [0.902, 0.911] | reported only | 0.849 | a gain |

- **The owner's ruling** (2026-12-28, after the results): **B is a complete success**: the design can interpret the
  record's facts. By the registered rule, T3 passing with T2 partial fitted neither outcome and went to the owner. No
  fact failed, so the wider-reader rerun, registered for a fail, did not run.
- **T2 is short of data.** It was still climbing at full data, 63.8% at half the training games against 76.8% at all
  of them, which the learning-curve guard reads as "short of data", not "can't".
- **One reader carries a deck's facts together as well as one reader per fact**, so the 128 columns showed no sign of
  being too narrow.
- **T3 has no all-facts score:** `mono_red_rally` has only T3, so it has no all-facts reader, and the code pools a score
  only where every deck has one.

**Test A1: the record edit.** 23,766 edited decisions on the test games, 11,883 per memory network from 971 games, all
inside the 512-event window.
- **The positive control was 55.8% [52.8, 58.8]**, against its 90% bar, so by the registered rule the edit test is
  suspect. The likely cause is the reader itself: at 77% it often names the top card from which two cards were put
  back rather than from their order. The owner judged the checks that would settle it unnecessary (2026-12-28), so
  they did not run. A2 below shows the same thing as A1 without relying on the edit.
- **No stage follows the edit.** Each stage's follow rate equals its chance line, and where its probe named the true
  top card the swap moved it at most 0.7% of the time. The registered rule says "partial" at every stage of both
  networks, since the follow rates fall between 10% and 50%, but that is the chance line, not a partial reading.

  | Stage | Follow rate | Chance line | Follow rate where right | Unedited accuracy | Scaled change, median |
  |---|---|---|---|---|---|
  | `small_v2_mem`, direct route | 18.9% [16.2, 21.9] | 18.7% [16.0, 21.7] | 0.66% [0.21, 1.25] | 28.3% | 0.17 |
  | `mine` | 20.4% [17.8, 23.0] | 20.4% [17.8, 23.0] | 0% [0, 0] | 30.1% | 0.046 |
  | `theirs` | 20.8% [18.2, 23.4] | 20.8% [18.2, 23.5] | 0% [0, 0] | 29.9% | 0.048 |
  | trunk output | 19.8% [17.0, 22.5] | 19.8% [17.0, 22.5] | 0% [0, 0] | 29.6% | 0.015 |
  | GRU output | 22.4% [19.7, 25.3] | 22.4% [19.7, 25.3] | 0.06% [0, 0.16] | 27.8% | 0.0018 |
  | `small_v2_mem_b`, direct route | 20.5% [17.8, 23.5] | 20.6% [17.8, 23.6] | 0.03% [0, 0.09] | 28.4% | 0.21 |
  | `mine` | 20.6% [18.0, 23.2] | 20.6% [18.0, 23.2] | 0.03% [0, 0.09] | 28.7% | 0.035 |
  | `theirs` | 20.0% [17.4, 22.8] | 19.9% [17.4, 22.7] | 0.25% [0, 0.62] | 29.9% | 0.043 |
  | trunk output | 19.4% [16.8, 22.0] | 19.4% [16.8, 21.9] | 0.06% [0, 0.15] | 30.0% | 0.013 |
  | GRU output | 21.4% [18.6, 24.2] | 21.4% [18.6, 24.2] | 0% [0, 0] | 30.1% | 0.0020 |

  The scaled change is the edit's change at that stage over the stage's typical change from one decision to the next.
  The direct route moves the most and the GRU output almost not at all.
- **The decision barely moves.** The greedy action changed at 0.017% [0, 0.043] and 0.042% [0.008, 0.082] of the
  decisions; the KL between the two distributions was 2.3e-7 [1.9e-7, 2.8e-7] and 2.3e-6 [1.7e-6, 2.9e-6]; the value
  changed by 0.00041 [0.00038, 0.00043] and 0.00099 [0.00091, 0.00108].

**Test A2: probes at every stage.** The test games; the direct route exists in the memory networks only. The trunk and
GRU outputs are the probe's own figures, under "what is already known". The board pools' intervals are in `a2.json`.

| Fact | Direct route: `small_v2_mem`, `small_v2_mem_b` | `mine`: memory runs / baselines | `theirs`: memory runs / baselines |
|---|---|---|---|
| T2, top card (accuracy) | 28.8% [26.8, 30.8], 29.2% [27.1, 31.2] | 30.3%, 29.5% / 29.7%, 30.2% | 28.8%, 29.4% / 29.5%, 29.9% |
| T3, opponent's casts (mean AUROC) | 0.850 [0.848, 0.853], 0.861 [0.859, 0.863] | 0.871, 0.877 / 0.882, 0.877 | 0.930, 0.931 / 0.933, 0.934 |
| T1, still in hand (pooled AUROC) | 0.838 [0.832, 0.844], 0.838 [0.832, 0.844] | 0.844, 0.845 / 0.854, 0.852 | 0.890, 0.891 / 0.891, 0.893 |

- **The reader holds nothing the board doesn't.** On T2 the direct route reaches 29%, the level of the baselines,
  which have no record at all. On T3 it reaches 0.85 to 0.86, where B's fresh reader reaches 0.9997.
- **The memory runs' board pools are no better than the baselines', and slightly worse in `mine`.** Memory runs minus
  baselines, each the mean of its two networks:
  - `mine`: T1 -0.0087 [-0.0115, -0.0060], T2 -0.06 points [-0.88, +0.71], T3 -0.0064 [-0.0076, -0.0052];
  - `theirs`: T1 -0.0011 [-0.0027, +0.0005], T2 -0.59 points [-1.38, +0.15], T3 -0.0029 [-0.0037, -0.0022].
- `theirs` holds T3 at 0.93 in all four networks, from the board: the baselines reach it without a record.

**What it means for the next work.** A fresh reader of this design learns the facts from supervision; win/loss reward
over 50k games per deck taught the arm's reader none of them. That is the case for a direct training signal on the
reader (`../ROADMAP.md`'s auxiliary-targets item). Test C, still to be designed for the next batch, says whether an
interpreted record would raise SS at all.

## The data: the probe's games, replayed (owner, 2026-12-27)

- **The games.** The memory probe played 720 tasks: 2 memory runs × 2 baselines × 4 decks × ids 257 to 259 × 15 chunks
  of 20 games, so 14,400 games (`memory_probe.py:354`). It saved only activations and labels, not the records
  (`:325`).
- **Replayed exactly.** The games are seeded and greedy (`matchup_seed`, `collect_rollout`), and two separate play runs
  wrote bit-identical arrays, so a replay gives back the same games. Each chunk's labels are checked against the
  probe's saved label arrays.
- **The time:** about an hour on 6 workers. Before, playing and replaying took 59 to 72 minutes.
- **One replay feeds every part.** A1 and A2 use the trained networks' activations at the stages above, and B uses the
  record tapes and labels.

## Recording (owner, 2026-12-27)

Every result is recorded, whatever it shows: pass, fail, partial or suspect.
- **This document** gets a Results section, with every figure and its interval.
- **`../LEDGER.md`** gets a line for each test.
- **The raw outputs** are kept: the JSON reports, the edit measures per decision, and the probe fits, under
  `logs/record_trace_<date>/`. `logs/` is gitignored, so the bulky arrays stay on this machine.
- **The JSON reports are committed** (owner, 2026-12-27; to be removed later if need be), in
  `2026-12-27_record_interpretation/` beside this document: every stage's report, the summary, and copies of the two
  probe JSONs A2 reuses (`logs/memory_2026-12-25/memory_probe.json`, `memory_probe_floor_trunk_out.json`).

## Implementation, file by file (after P7 is finalized)

Order of work: commit the docs; build and test steps 1 to 5; a pilot; the full run; the report. Every file below was
read for this plan (2026-12-27); nothing is changed before P7 is final.

**1. `src/analysis/eval/memory_probe.py`: one function split, no behavior change.**
- `_play(arm, base, deck, ident, chunk, n_games, networks, dirs)` takes `play_chunk`'s lines 275 to 313 whole. Those
  lines load the four networks, play the chunk with `_Recorder` agents, rebuild every seat's tapes (`_seat_tape`),
  label every decision (`seat_examples`), check the rebuilt tapes against the acting network's own, and choose the kept
  rows. It returns `nets`, `vocab`, `seat_bufs`, `memory` (tapes per `memory_kinds`), `rows`, `keep` and `games` (each
  game's record log and decision lengths).
- `play_chunk` becomes `_play` plus its own replay loop and arrays (lines 314 to 337), unchanged.
- Docstrings: `play_chunk`'s names `_play`, and the module docstring's Play paragraph says `record_trace.py` plays the
  same games through it.
- Guard: `test_one_chunk_is_s_games_replayed_as_played_with_labels_matching_the_live_state`
  (`tests/unit/scripts/test_memory_probe.py:297`) passes unchanged.

**2. `src/analysis/eval/unit_health.py`: the replay's loop body becomes a function, no behavior change.**
- `replay_episode(net, buf, start, end, steps=None)` takes `replay_activations`' per-episode body (lines 131 to 146).
  `steps` is the episode's `(tape, now)` memory, by default `buf.memory[start:end]`; A1 passes the edited one. It
  returns the encoder's `mine`, `theirs` and `reps`, the padding mask, the network's logits and value, and the full
  action mask the logits are read under.
- `replay_activations` keeps its hooks and its outputs and calls it once per episode. It is also used by
  `branch_league.py:108`.
- Guards: the replay tests in `tests/unit/scripts/test_unit_health.py` (`:67`, `:80`, `:131`, `:144`).

**3. `src/analysis/eval/record_trace.py` (new).** The CLI follows `memory_probe.main`: `--arms --baselines --ids
--games --workers`, `--stage play|a1|a2|b|report|all`, `--out` a directory (`../logs/record_trace_<date>/`), and
`--wide` for B's wider reader.
- **The play stage** runs one worker per probe task (the probe's 720, `memory_probe.tasks_of`). Each worker:
  - **Plays:** `memory_probe._play`. Its label arrays must equal the probe's saved chunk
    (`logs/memory_2026-12-25/memory_probe_floor/`), which proves the games are the same games.
  - **Replays** every network with `unit_health.replay_episode`, with two GRU hooks for the trunk and GRU outputs as
    `replay_activations` has. It keeps, at the kept rows, float16, under the keys `memory_probe._load_rows` reads:
    - `direct`, `mine[:, 128:256]` (the memory networks only, so 2 networks);
    - `mine`, `mine[:, :128]` (all 4);
    - `theirs` (all 4);
    - `trunk` and `h`, as the probe saves them (all 4).
  - **Edits (A1)**, for `dmir_terror` chunks, for each memory network and seat-episode:
    - `put_backs(tape)` finds each Brainstorm's two put-back tokens, read from the tape's own fields
      (`record_tokens._COL` and `_INDEX`): kind move, owner me, hand to library, reason `put_on_top`, positions 0 and
      1, two different cards.
    - `swapped(tape, i, j)` is a copy of the tape with those two `card` entries exchanged.
    - The decisions an edit covers are the seat's kept rows after the put-back whose T2 label is the position-0
      card. That holds until the top card leaves, so the edited record never contradicts a later draw.
    - The episode is replayed edited, up to the last such decision.
    - Kept per covered decision: the network, the row, the old and new top card, each stage's change (float32 L2)
      and its edited array (float16), the policy's KL and greedy flip (softmax of the logits under the full mask),
      and the change in value.
    - Also kept, per chunk and stage, a sample of the distances between consecutive decisions, for the scale.
  - **Saves B's data:** each seat-episode's tape (pickled, which trims it), its `now` at the kept decisions, and their
    rows.
- **The a2 stage** runs `memory_probe._load_rows` and `fit_target` at `direct`, `mine` and `theirs`.
  - Each network gets its own bootstrap interval (`memory_probe._resampled` over the probe's resample counts).
  - Where baselines exist (`mine`, `theirs`), `memory_probe.read` gives the memory-minus-baseline difference.
  - The trunk and GRU results are the existing probe JSONs, reused (owner, 2026-12-27): the play stage proves the
    games are the probe's, so a refit would recompute the same numbers.
- **The a1 stage:**
  - Per memory network and stage, the T2 probe is fitted on unedited training rows (`_design`, `choose_c`,
    `fit_logistic`) and applied to the edited arrays of the test-game decisions. Follow means its argmax is the new
    top card. Only swaps whose two cards are both kept classes count.
  - The follow rate has a bootstrap interval over test games.
  - Reported beside it: the scaled changes (median and quartiles), the greedy flip rate, the KL and the value change.
  - The verdict per stage follows the registered rule.
- **The b stage**, per deck and fact, then per deck with all its facts:
  - A seeded fresh `league_runner.build_deck_net(vocab.size, n_fixed, TRUNK_HIDDEN, {**the arm's encoder settings})`;
    only its encoder is used, the record path and the card table trainable. The head is `Linear(128, 128)`, ReLU,
    `Linear(128, outputs)`.
  - A batch of episodes runs `pad_tapes`, `embed_record`, then `record_memory` (with `record_tokens.window`), then
    `_read_record` on zero card rows, and the head reads the query row and the window sum.
  - The labels and names come from `_design`, so the probe's names are used. The loss is BCE under the mask, or
    cross-entropy.
  - Adam, with the learning rate chosen from 3e-4, 1e-3 and 3e-3 on fold 0 of the training games. The full-data
    one-fact run chooses it, and that choice serves its learning curve and the deck's all-facts run.
  - Early stopping: patience 3 epochs, at most 50.
  - The test scores are laid out as `fit_target`'s, so the bootstrap is the probe's.
  - The positive control: the T2 reader on A1's swapped tapes, its follow rate.
- **The report stage** writes `summary.json` and a printed table: every figure, its interval and its verdict under
  the registered rules. It copies every JSON report into `docs/experiments/2026-12-27_record_interpretation/`.

**4. `tests/unit/scripts/test_record_trace.py` (new),** built from `test_memory_probe.py`'s record helpers (`ev`,
`move`) and `test_unit_health.py`'s small memory network (`_memory_net`, `_with_memory`):
- `put_backs` finds exactly a Brainstorm's two put-back tokens on a hand-built tape, and `swapped` changes only their
  two cards;
- an edited replay equals the original at every decision before the put-back, and differs after it;
- the direct route computed alone equals `mine[:, 128:256]` of a full forward;
- a few of B's training steps lower the loss.

**5. Docs.**
- `README.md`: a tree entry for `record_trace.py`, under the analysis scripts (`:186-220`).
- After the runs:
  - this document's Results;
  - a `../LEDGER.md` line per test;
  - `../STATUS.md`;
  - `../ROADMAP.md`'s auxiliary-targets item, which this work informs.

**Tests, by hand** (owner's rule):
- the three test files above;
- the branch-league tests, for `replay_activations`' other caller.

Lint runs on commit.

**Pilot.** One `dmir_terror` chunk at id 259, first. It measures:
- how many swaps there are, which sets A1's sample;
- the size of B's data per game;
- the share of examples beyond the 512-event window;
- the worker's time;
- one epoch of B.

If any of these changes the plan, it goes to the owner before the full run.

**Full run.**
- Play, all 720 tasks on 6 workers: about 1 to 1.5 hours.
- a2: about 2 to 2.5 hours for its three new layers.
- a1: minutes.
- b: 1 to 3 hours, depending on the pilot's epoch time.
- Disk: about 10 GB of arrays, against 93 GB free.
- The base rates (T2's class shares, T1's and T3's per-name rates) come from the saved label arrays.

## The owner's answers

1. A1 edits only T2. Is that acceptable? **Answered (owner, 2026-12-27):** yes, the top card only for now. The T1
   edit is kept for later, if A's results call for it (under Test A).
2. Which trained networks for A? **Answered (owner, 2026-12-27):** the probe's own: both memory runs and both
   baselines, at ids 257 to 259.
3. Should A2's probes be linear only, or linear plus a small non-linear probe? **Answered (owner, 2026-12-27):**
   linear only.
4. What counts, in A1, as a stage that "follows" the edit? **Answered (owner, 2026-12-27):** the rule under Test A;
   every result recorded, whatever it shows (Recording).
5. A2 at the trunk and GRU outputs: reuse the existing probe results, or refit? **Answered (owner, 2026-12-27):**
   reuse them.
6. The raw outputs: `logs/` is gitignored. Commit the JSON reports too? **Answered (owner, 2026-12-27):** yes,
   beside this document; they can be removed later if need be.
