# Test C: would an interpreted record pay? (the facts handed to the agent)

**Status:** planned 2026-12-28; the owner accepted the plan and answered its four questions the same day (at the
end), and implementation began then; built and tested the same day, and `small_c_facts`'s first part started at
10:25 (`logs/facts_2026-12-28/`). It follows tests A and B (`2026-12-27_record_interpretation.md`) and replaces that
document's Test C section in detail. `dmir_terror` is the most important case. Nothing of C is committed for now
(owner, 2026-12-28).

**Revised 2026-12-28 (owner):** the queue was stopped at 11:52, with `small_c_facts` past its health gate at 110 of
520 iterations. The experiment grows to six runs: two memory runs on today's code join the four, so every arm shares
the 2026-12-27 mulligan learner and P7's settings. All six wait for the deviation batch, which the owner is resolving
now: new baselines are being made anyway, so the batch's cost to prior agents is paid once (`../ROADMAP.md`, The
deviation batch). **Waiting for the batch;** then the steps of "Between the batch and the launch" below, then the
runs.

**Launched 2026-12-28, after the batch** (engine `90d6358`): the steps between the batch and the launch are done
(below, with the owner's added step 0), the work is merged into `main`, and the six runs train from it.

**Trained and read out by 2026-12-30** (14:32): Results, below the rule. The facts arm neither uses the top card nor
pays; the memory arm pays by the rule's letter, on one of its two runs. The owner's reading (2026-12-30): no clear
indicator of strength in any direction. Before deciding what follows, a look at how all six agents play: replays on
the replay site, and the mana each has by its own turn and how often it plays instant-speed cards at sorcery speed
(Results, How the six play).

## The question

Tests A and B showed the arm's reader can learn the record's facts, and that win/loss reward never trained it to. C
asks whether the facts are worth anything to strength.
- **The test.** An agent is handed the facts already interpreted, as a perfect reader would deliver them, and trained
  as the baselines are.
  - **If it gains nothing,** no reader would, and the auxiliary targets (`../ROADMAP.md`, Teach the agent to read its record) can't raise strength
    through these facts.
  - **If it gains,** the auxiliary targets are worth building.
- **`dmir_terror` comes first** (owner, 2026-12-28). Its top card after Brainstorm is the cleanest of the facts, and it
  is the only deck that plays Brainstorm. Its readouts are the primary ones below; the other decks' are reported
  beside them.

## The design

### The runs: six, after the deviation batch

| League | What | Config |
|---|---|---|
| `small_c` | baseline: the v2 recipe | `training_configs/small_c.json` |
| `small_c_b` | its second run | `training_configs/small_c_b.json` |
| `small_c_facts` | the facts arm: the v2 recipe plus `encoder: {"facts": true}` | `training_configs/small_c_facts.json` |
| `small_c_facts_b` | its second run | `training_configs/small_c_facts_b.json` |
| `small_c_mem` | the memory arm: the v2 recipe plus `encoder: {"memory": true}`, as `small_v2_mem` | `training_configs/small_c_mem.json` (to write) |
| `small_c_mem_b` | its second run | `training_configs/small_c_mem_b.json` (to write) |

- **New baselines are needed.** An experiment's arms and baselines must play the same game (`../ROADMAP.md`, The
  deviation batch). Since `small_v2` and `small_v2_b` were trained, the mulligan learner changed (2026-12-27) and so
  did the engine (c43572e). The deviation batch lands first, so all six play the fixed engine.
- **The memory runs** are the memory arm exactly as `small_v2_mem` and `small_v2_mem_b` trained it (`memory_events`
  512, `memory_kinds` every kind but pass and phase, the defaults), on today's recipe and settings. The old memory
  runs leave the comparison: they predate the mulligan change and P7, and the batch voids them.
- **Every run:** `small_v2.json`'s recipe, 49,920 games per deck, unseeded, on P7's settings: 12 workers with 8 games
  in flight (`n_workers` 12, `collect_in_flight` 8; P7 fixed these for the next batch). Each is launched as the v2
  baselines were (`run_lr_decay.py`, lr 2e-4 to 2e-5 over 49,920 games).
- **The names** (`small_c...`, for test C): accepted by the owner, 2026-12-28, all six.

### The facts: three, from the seat's own view only

A new module, `src/rl/model/facts.py`, keeps one `FactsTracker` per seat and game. It reads each new record event
as the seat sees it (`game.record.seat_view`, which hides the name of a card moving between hidden zones from anyone
but its owner). The omniscient event never reaches it. The facts:

1. **My known top card.** The tracker keeps my library's known prefix, from the top: a list of names. It follows the
   probe's T2 rules (`memory_probe._Tracker._move`), applied to my own library:
   - a card put into my library at an integer position joins the prefix there, if the position is within it;
   - a card leaving my library from an integer position leaves the prefix;
   - an unknown position (`None`: a search, a mulligan, a scry's kept cards) or a shuffle clears the prefix, and a
     `"bottom"` position doesn't touch it;
   - a multi-card move is one event per card, so the position of the k-th card is corrected by k, as the probe does.

   The fact is the prefix's first name. It is wider than T2, which counts only Brainstorm's put-backs: here any move
   that names a card at a known position counts. In the 4-deck league only Brainstorm puts a known card on top. The
   others, checked against the decklists: Lead the Stampede and Winding Way send what they look at elsewhere; Thought
   Scour and Mental Note mill known cards off the top, which removes them; Generous Ent's forestcycling searches and
   shuffles.
2. **The opponent's casts in its most recent turn.** Every spell the opponent cast, by card name, copies excluded,
   during its most recent turn: the current one while it is the opponent's. T3 is defined only on my turn; this fact
   holds at every decision, so a counterspell decision sees the turn's casts so far.
3. **Cards known in the opponent's hand.** A count per name: +1 when the seat sees a card enter the opponent's hand;
   -1, floored at 0, when it sees one leave (a cast from hand, a discard, a land played, a card put from hand
   anywhere public). A hidden leave (the opponent's Brainstorm, a mulligan) removes nothing, since the seat can't see
   which card left. The fact is every name with a count above 0. This is the view's version of T1, whose omniscient
   label also follows hidden moves.

Not read: `look` and `reveal` events (a scry's kept card, Delver's top card, a card revealed from hand). No league card
leaves a looked-at card on top of its own library or reveals a hand card, so nothing is lost here. That is marked in
the code for any later league.

### The input path: a block after the scalars, through a zero-initialized projection

- **The facts vector:** 3 blocks of `vocab.size` (156 today), each a 0/1 indicator per card index, in the order
  above. Index 0, the unknown sentinel, stays 0. So 468 columns, of which a handful are 1.
- **It is appended to the decision's scalar features**, for a facts network only, by `SeatAgent.begin`. The scalars
  already ride in every buffer entry and every replay (`RolloutBuffer.scalar`, `ppo_update`'s `scalar_all`,
  `unit_health.replay_episode`), so the buffer, PPO, the batched collector and the worker IPC need no change.
- **`DeckNetwork` splits the scalars** into the usual `SCALAR_FEATURE_DIM` columns and the facts block. The block
  reaches the first trunk layer's pre-activation through its own `facts_proj` (a `Linear` with no bias), added before
  FiLM and the tanh.
  - **Zero-initialized**, so a fresh facts network computes exactly the baseline's function, and Adam learns the
    weights from the first update.
  - **Built last** in `DeckNetwork.__init__`, so every other module's initial draw is a baseline's.
  - **The first trunk layer keeps its fan-in**, so the baseline's init scale is untouched. Widening that layer
    instead would shrink every input's initial weights by about 1.8 times, a confound.
- **Why not tokens.**
  - A fact as a card token would need new zone or flag columns in every row. That changes `TOKEN_FEATURE_DIM` for
    every network, the encoder golden and the reference agents.
  - It also breaks the row's tail layout, which `_fill_multiplicity` and `_fill_links` read from the end of the row.
- **Why not the encoder.** A pooled embedding, like the memory arm's direct route, would need a new buffer field and
  replay path. The scalar block carries the same facts losslessly, as indicators the trunk reads linearly, which is
  what a perfect reader's output is.
- **The flag lives on the encoder.** `SetTransformer(facts=True)` builds no module. It holds the flag and
  `facts_dim`, and saves a `facts_on` buffer, because the config's `encoder` key and
  `encoder_kwargs_from_state_dict` are the one path every builder and loader already takes: `league_runner`,
  `league`, `rollout_parallel`, `run_rollback` and `validation`. None of those changes.
- **The record is kept** in every game a facts agent plays (`SeatAgent.uses_record` covers both arms), since the
  tracker reads it. Recording changes no game, as `test_record_switch.py` already holds for the memory arm.

## Readouts and the rule

1. **Sensitivity on `dmir_terror`** (`src/analysis/eval/facts_sensitivity.py`, new).
   - **The games.** Each facts run's `dmir_terror` snapshots at ids 257 to 259 play each baseline's `dmir_terror`
     snapshot of the same id: 300 games each, greedy, seeded as `compare_arms` seeds its games. That makes 3,600 games
     per facts run.
   - **The edit.** At every real decision of the facts seat whose two known top cards are named and differ, the top
     card's indicator moves to the second card: A1's swap, made at the input. One extra forward per such decision;
     the game goes on with the true one.
   - **Reported, per facts run and pooled, with intervals from resampling games:** how often the greedy action
     changes, the KL between the two distributions, and the change in value. The record arm's flip rate is the
     reference: 0.017% and 0.042%.
   - **Reported only, not judged: the ablations.** At every real decision where a fact block is not empty, it is
     zeroed in turn, with the same three measures. These say whether the casts and the hand facts are used too.
2. **SS among the six** (owner, 2026-12-28: a full comparison of all six). The memory arm's protocol:
   `compare_arms.py`, each run's snapshots at ids 257 to 259 against the other run's of the same id, 300 games per deck
   and id, so 3,600 games a pairing. Each group below is pooled over its pairings, with `dmir_terror`'s own score, a
   primary readout, beside the pooled one:
   - **facts against baselines:** four pairings, 14,400 games;
   - **memory against baselines:** four pairings, 14,400 games;
   - **facts against memory:** four pairings, 14,400 games;
   - **each kind against itself:** `small_c` against `small_c_b` (N, the baselines' own gap from 50%), and likewise
     the two facts runs and the two memory runs: the run-to-run spread of each kind.

   Fifteen pairings, 54,000 games.

**The rule** (owner, 2026-12-28: accepted as written; registered before any result):
- **Uses the top card:** pooled over the two facts runs, the flip rate is at least 1%, and its interval's lower end is
  above 0.042%, the record arm's highest.
- **Pays:** the pooled SS interval, or `dmir_terror`'s, lies wholly above 50% plus N.
- **Doesn't pay:** both intervals reach down to 50% or below.
- **Anything else** goes to the owner with the numbers.
- The 1% is judgment, not derived.

**The memory arm against the baselines** (owner, 2026-12-28: accepted as written; registered before any result): the
same rule's strength half. Pays when the pooled interval, or `dmir_terror`'s, lies wholly above 50% plus N; doesn't
pay when both reach down to 50% or below; anything else goes to the owner. **Facts against memory** is reported, not
judged: its pooled and `dmir_terror` intervals, read beside the three kinds' own spreads.

**What C says**, read with A and B:
- **Pays:** reading the record is worth building. The auxiliary targets come next (ROADMAP, Teach the agent to read its record).
- **Uses but doesn't pay:** the agents act on the facts, and the facts don't win at this level.
- **Neither:** the record comes out of the agent. The engine's record stays.
- **The memory runs** say whether the memory arm, retrained on today's recipe, still trails its baselines (it scored
  SS 48.7% [47.9, 49.5] against `small_v2`), and facts against memory says which of the two ways of delivering the
  record is stronger.

## Results (2026-12-30)

Everything is in `logs/test_c_2026-12-28/`: `facts_sensitivity.json`, `SS_<a>_vs_<b>.json` (fifteen) and
`ss_groups.txt`.

**Readout 1, the sensitivity on `dmir_terror`.** The swap of the top card flips the greedy action at 0.916%
[0.718, 1.119] of decisions for `small_c_facts` and 0.385% [0.236, 0.560] for `small_c_facts_b`, 0.691% [0.562,
0.833] pooled. That is 16 times the record arm's 0.042%, but under the rule's 1%. The ablations, pooled (reported,
not judged): zeroing the top card flips 0.441%, the opponent's casts 0.508%, the hand 0.362%.

**Readout 2, SS among the six** (A first, 95% Wilson intervals; `dmir_terror` is a primary readout):

| Group | Pairings | Pooled | `dmir_terror` | `elves` | `mono_red_rally` | `rakdos_madness` |
|---|---|---|---|---|---|---|
| Facts against baselines | 4 | 50.1% [49.3, 50.9] | 44.6% [42.9, 46.2] | 49.6% | 54.7% | 51.6% |
| Memory against baselines | 4 | 52.9% [52.1, 53.8] | 46.2% [44.5, 47.8] | 53.4% | 56.2% | 56.0% |
| Facts against memory | 4 | 48.9% [48.1, 49.7] | 47.6% [45.9, 49.2] | 46.6% | 49.4% | 52.1% |
| `small_c` against `small_c_b` (N) | 1 | 51.1% [49.4, 52.7] | 48.3% | 49.4% | 50.1% | 56.3% |
| `small_c_facts` against `small_c_facts_b` | 1 | 55.4% [53.7, 57.0] | 57.9% | 55.6% | 52.6% | 55.4% |
| `small_c_mem` against `small_c_mem_b` | 1 | 52.9% [51.3, 54.5] | 60.9% | 44.2% | 51.1% | 55.4% |

Each run against the two baselines: `small_c_mem` 55.2%, `small_c_facts` 51.7%, `small_c_mem_b` 50.7%,
`small_c_facts_b` 48.6%. Each run against the other five, as an average of its five pairings: `small_c_mem` 53.5%,
`small_c_facts` 52.5%, `small_c_mem_b` 49.7%, `small_c` 49.2%, `small_c_b` 48.3%, `small_c_facts_b` 46.8%.

**By the rule:**
- **The facts arm: neither.** The flip rate is under 1%, so it doesn't use the top card. Both its intervals reach 50%
  or below (`dmir_terror`'s lies below 50%), so it doesn't pay.
- **The memory arm: pays, by the letter.** Its pooled interval lies wholly above 50% + N (51.1%). But the gain rests
  on one run (55.2% against 50.7%), and on `dmir_terror` it loses to the baselines (46.2%).
- **The spread.** Each kind's two runs differ by more than the arms differ from the baselines (the two facts runs
  55.4%, the two memory runs 52.9%), so a single pair of runs per kind can't separate an arm's effect from the luck of
  one run.

**The owner's reading (2026-12-30):** not a clear indicator of strength in any direction. No decision yet on the
record, the facts arm or the auxiliary targets; first a look at how the six play (below).

**The mulligan probe** (`validation/mulligan_audit.py`'s sampled hands, 200 per land count; `mulligan_probe_<run>.txt`):
every run's `mono_red_rally` and `rakdos_madness` mulligan 80 to 100% of no-land hands on the play, but
`dmir_terror`'s keep most of them (0 to 44%; `small_c_b`'s never mulligans one), and `elves` vary from 36% to 93%.
Counting `elves`' land fetchers (Generous Ent, Sagu Wildling) as lands doesn't explain its keeps
(`mulligan_probe_elves_functional.txt`). Every run mulligans more on the draw than on the play.

### How the six play (owner, 2026-12-30)

Asked before deciding what follows the readouts.
- **Replays:** each agent's round robin of 20 games (each deck plays 8), on the same seeds for every agent, with its
  training stats, on the replay site since 2026-12-30 (webapp `c7aac28`, by `logs/test_c_2026-12-28/publish_replays.py`).
- **Mana and timing** (`logs/test_c_2026-12-28/play_patterns.py`, its output `play_patterns.json` and the page
  `play_patterns.html`): each agent's four decks play every ordered deck pairing within that agent, 250 greedy games
  each, 4,000 games an agent, every agent dealt the same hands. Measured, per deck and agent:
  - **The mana each player could make at the start of the end step of each of its own turns,** every land and mana
    creature counted as if untapped (owner): a land at what its mana ability makes (Rakdos Carnarium 2), Llanowar and
    Fyndhorn Elves 1, Priest of Titania one per Elf on both battlefields, Quirion Ranger +1. A game that ends before a
    turn's end step adds nothing for that turn or later.
  - **Instant-speed plays made at sorcery speed:** every instant cast and every instant-speed activated ability, by
    whether it was played on the controller's own turn, in a main phase, with an empty stack. Madness casts are left
    out (owner). The per-card split is kept in the JSON, not displayed (owner).

  Done on 2026-12-30 (24,000 games, 40 minutes on 12 workers). What it shows:
  - **Mana: the agents hardly differ, but for `elves`.** In `dmir_terror`, `mono_red_rally` and `rakdos_madness`, the
    six agents' means lie within 0.3 mana of each other at every turn (on the play at turn 4: 3.31 to 3.46, 2.80 to
    3.02 and 3.54 to 3.67). `dmir_terror` starts with 0.90 to 0.94 on the play at turn 1: 6 to 10% of its games have
    no land by the first end step, in line with its kept no-land hands. In `elves` the agents part from turn 4: at
    turn 5 on the play, 8.0 to 9.2, `small_c_b` highest (3.6 lands and 3.9 from Priest of Titania against the others'
    3.2 to 3.4 and 3.0 to 3.4).
  - **Instant-speed plays: most come on the player's own turn, before its main phase.** Strict sorcery speed is 8% to
    38% of each deck and agent's instant-speed plays, but on their own turn with an empty stack, in any step, it is 52%
    to 79%. The largest block is their own upkeep or draw step with nothing on the stack: 33% to 49% of each deck's
    plays, pooled over the agents. On the opponent's turn: 21% to 26% of `dmir_terror`'s plays, 5% to 19% of
    `elves`', 0% to 7% of the red decks'. The six agents show the same pattern.

## Between the batch and the launch

Done on 2026-12-28, after the deviation agent's last commit (`1662ec3`, engine `90d6358`):
0. **The memory arm's usefulness tests removed** (owner, 2026-12-28: "they can safely be removed, but leave the data
   arm"): tests A and B's `analysis/eval/memory_probe.py` and `record_trace.py` and their tests, and the
   `unit_health.py` split made for `record_trace` (back to `main`'s). They stay in history at `8ecdb02`; their results
   in `2026-12-27_record_interpretation.md`. The probe's labels were the facts tests' independent check, so they live
   on in `test_facts_agent.py` as `_Labels` (only the parts the check reads).
1. **The void agents, deleted** (owner, 2026-12-28: "delete all old agents"): `small_v2`, `small_v2_b`,
   `small_v2_mem`, `small_v2_mem_b`, the stopped `small_c_facts`, the tracked `reference_agents/small_v2*` and the
   archived leagues (`archive/checkpoints/`, `archive/p7_ab/leagues`, `archive/p7_calib/leagues`). The batch changed
   the card features (296 columns, from 297), so every checkpoint was void. `test_memory_arch.py`'s reference pins are
   empty until `small_c` and `small_c_b` are frozen; the action-table test's live league is `small_c`.
2. **The tests, on the new engine,** after steps 0 and 1: the whole suite (`-m "not deviation"`) 1814 passed, 2
   skipped (the empty reference pins; no `small_c` checkpoint yet for the head-size check), 1 deselected (D-98's),
   none failed; the 14 planted facts bugs (agent_pipeline 96-109) all caught. `test_facts_sensitivity.py` had leaned
   on another test leaving cwd at `src/`; it now takes `support.fixtures._cwd_in_src` itself.
3. **Regenerated:** nothing more. The deviation agent regenerated the encoder golden, `pins.json` and the
   action-table snapshot with the owner's go-ahead.
4. **The record's vocabularies.** The phase field's vocabulary is `game.turn.Phase`'s values, so the batch's new
   steps join it by themselves; only the schema hash changes, and no memory checkpoint remains to refuse.
5. **The two memory configs** (`small_c_mem.json`, `small_c_mem_b.json`), their test in `test_encoder_config.py`,
   and the README's config list.

## Runs, gates and time

1. **Build and test** (below): done on 2026-12-28 for the facts arm.
2. **The deviation batch** (all deviations, by a different agent; owner, 2026-12-28), then the steps above: done
   2026-12-28.
3. **The two arms' first runs, gated:** `small_c_facts`, then `small_c_mem`, each in two parts: `--lean 56` (about
   5k games per deck), then **the health gate** (`../METHODOLOGY.md`: `report_metrics.py --gate` and
   `unit_health.py`), then on a pass `--lean 464`. The facts arm is a new architecture. The memory arm passed its gate
   on 2026-12-26, on older code; gating it again costs only the pause, since its two parts are one run.
   **Both passed on 2026-12-28** (`logs/test_c_2026-12-28/`: `queue.log`, `unit_health_gate_*.json`), pooled over the
   decks at about 5k games a deck:

   | Check | Limit | `small_c_facts` | `small_c_mem` |
   |---|---|---|---|
   | Mean KL per update | at most 0.010 | 0.0079 | 0.0087 |
   | Critic explained variance | at least 0.69 | 0.798 | 0.730 |
   | NaN rows | none | 0 | 0 |
   | Near-inactive last-layer feed-forward units | at most 10% | 0.0% | 0.0% (memory block 0.8%) |
   | Saturated trunk units | at most 10% | 0.0% | 0.2% |

   Per deck, shown and not ruled on: `small_c_mem`'s `mono_red_rally` has KL 0.0104 and explained variance 0.612
   (the baselines' own sat at 0.65 to 0.69 there). The first parts took 44 s an iteration (facts) and 54 s (memory).
   The second parts ended at 03:23 (facts) and 10:08 (memory) on 2026-12-29.
4. **`small_c`**, **`small_c_b`**, **`small_c_facts_b`**, **`small_c_mem_b`** (`--lean 520` each), one at a time; the
   baselines need no gate, being the recipe the v2 baselines trained. **Done:** `small_c` ended at 16:01 on
   2026-12-29, `small_c_b` at 22:13, `small_c_facts_b` at 04:46 on 2026-12-30, `small_c_mem_b` at 12:29.
5. **Readouts:** the sensitivity script (about 1 hour) and the fifteen `compare_arms` pairings (54,000 games, about 7
   to 9 hours on 12 workers). **Done** from 12:29 to 14:32 on 2026-12-30: about 7 minutes a pairing, far under the
   estimate. Every pairing played its 3,600 games, none without a winner.
6. **Write-up:** this document's Results, LEDGER, STATUS, ROADMAP. **Done 2026-12-30.**

- **Time:** a facts run took 47 s an iteration on 2026-12-28, so about 6.8 h a run; a baseline somewhat less; a
  memory run about 8.8 h, if it keeps the 1.29 times the memory arm's gate measured. So about 43 h of training, about
  two days, plus the readouts. It took 40 h 19 min, 20:10 on 2026-12-28 to 12:29 on 2026-12-30.
- **While a run trains,** nothing the runs import changes in the main checkout ([main checkout, not worktrees]).

## Implementation, file by file

Every file below was read for this plan (2026-12-28). The diffs are against `main` at b5cf195. Since 2026-12-28
`memory_probe.py` is removed (step 0 above), so its mentions below are of the code as it was then.

### 1. `src/rl/model/facts.py` (new)

```python
"""The facts a facts network is handed (test C, docs/experiments/2026-12-28_injected_facts.md): three facts of the game
that a perfect reader of the public record would deliver, each kept from the seat's own view of the record
(game.record.seat_view), so nothing hidden reaches the agent.

1. My known top card: the first name of my library's known prefix. A card put into my library at an integer position
   inside the prefix joins it; one leaving my library from an integer position leaves it; an unknown position (None)
   or a shuffle clears it; "bottom" doesn't touch it. The probe's T2 rules (analysis.eval.memory_probe._Tracker), for
   any reason, not only Brainstorm's put_on_top.
2. The opponent's casts in its most recent turn (the current one while it is the opponent's): card names, copies
   excluded.
3. Cards known in the opponent's hand: per name, +1 for each one seen entering it and -1, floored at 0, for each one
   seen leaving it (a cast from hand included). A hidden leave removes nothing.

FactsTracker.read(record_log, vocab) reads the events since its last call and returns the facts vector: FACT_KINDS
blocks of vocab.size, each a 0/1 indicator per card index, in the order above (index 0, the unknown sentinel, stays 0).
rl.decision.agent.SeatAgent appends it to a facts network's scalar features; rl.model.deck.DeckNetwork reads it.

ponytail: look and reveal events are not read (a scry's kept card, Delver of Secrets' top card, a card revealed from
hand). No card of the 4-deck league leaves a looked-at card on top of its own library or reveals a hand card; read them
here if a deck that does joins a facts league."""
import collections

from game.record import seat_view

FACT_KINDS = 3  # my known top card | the opponent's casts in its most recent turn | cards known in the opponent's hand


def _continues(e, prev):
    """Is move `e` the next card of `prev`'s move? A move of several cards is one event per card, its library
    positions rising by one (game.record.append). The same rule as analysis.eval.memory_probe._continues."""
    if prev is None or e["kind"] != "move" or prev["kind"] != "move":
        return False
    if any(e[k] != prev[k] for k in ("owner", "from_zone", "to_zone", "reason", "turn", "phase")):
        return False
    rising = False
    for k in ("from_pos", "to_pos"):
        p, q = e[k], prev[k]
        if isinstance(p, int) and isinstance(q, int):
            if p != q + 1:
                return False
            rising = True
        elif p != q:
            return False
    return rising


class FactsTracker:
    """One seat's facts over one game (SeatAgent keeps one per seat, created at the seat's first real decision and
    dropped by reset()). cursor: the next state.record_log entry to read."""

    def __init__(self, seat):
        self.seat, self.opp = seat, 1 - seat
        self.cursor = 0
        self.library = []                      # my library's known prefix, from the top (None: a name I didn't see)
        self.opp_turn = None                   # the opponent's most recent turn number
        self.opp_casts = set()
        self.opp_hand = collections.Counter()  # card name -> copies known in the opponent's hand
        self._prev, self._card = None, 0       # the previous event; this card's index within its move

    def read(self, record_log, vocab):
        if record_log is None:
            raise RuntimeError("this agent reads the game record: run the game with record_log=[]")
        for e in record_log[self.cursor:]:
            self.see(seat_view(e, self.seat))
        self.cursor = len(record_log)
        return self.vector(vocab)

    def see(self, e):
        """One event, as this seat sees it."""
        self._card = self._card + 1 if _continues(e, self._prev) else 0
        self._prev, kind = e, e["kind"]
        if kind == "move":
            self._move(e)
        elif kind == "cast" and e["controller"] == self.opp and not e["copy"]:
            if e["from_zone"] == "hand":
                self._left_opp_hand(e["card"])
            if e["turn"] == self.opp_turn:
                self.opp_casts.add(e["card"])
        elif kind == "turn" and e["player"] == self.opp:
            self.opp_turn, self.opp_casts = e["turn"], set()
        elif kind == "shuffle" and e["owner"] == self.seat:
            self.library.clear()

    def _left_opp_hand(self, name):
        if self.opp_hand[name] > 0:
            self.opp_hand[name] -= 1

    def _move(self, e):
        name = e["card"]  # None where this seat doesn't see it
        if e["owner"] == self.opp:
            if name is not None:
                if e["from_zone"] == "hand":
                    self._left_opp_hand(name)
                if e["to_zone"] == "hand":
                    self.opp_hand[name] += 1
            return
        lib = self.library
        if e["from_zone"] == "library":
            p = e["from_pos"]
            if p is None:
                lib.clear()
            elif p != "bottom" and p - self._card < len(lib):
                del lib[p - self._card]
        if e["to_zone"] == "library":
            q = e["to_pos"]
            if q is None:
                lib.clear()
            elif q != "bottom" and q <= len(lib):
                lib.insert(q, name)

    def top_two(self):
        """(top, second) of my library when both are named and differ, else None: facts_sensitivity's swap."""
        if len(self.library) >= 2 and None not in self.library[:2] and self.library[0] != self.library[1]:
            return self.library[0], self.library[1]
        return None

    def vector(self, vocab, top=None):
        """The facts vector (module docstring). top: a name to show as my top card instead (facts_sensitivity's swap)."""
        n = vocab.size
        out = [0.0] * (FACT_KINDS * n)
        top = top if top is not None else (self.library[0] if self.library else None)
        if top is not None:
            out[vocab.index(top)] = 1.0
        for name in self.opp_casts:
            out[n + vocab.index(name)] = 1.0
        for name, copies in self.opp_hand.items():
            if copies:
                out[2 * n + vocab.index(name)] = 1.0
        out[0] = out[n] = out[2 * n] = 0.0  # index 0 is the unknown sentinel in every block
        return out
```

### 2. `src/rl/model/arch.py`

```diff
@@ imports
+from rl.model.facts import FACT_KINDS
@@ encoder_kwargs_from_state_dict docstring, after the memory paragraph
+    A facts encoder's state_dict also holds facts_on (SetTransformer's docstring): then the kwargs carry facts=True.
@@ encoder_kwargs_from_state_dict
     kwargs = {"d_model": d_model, "n_layers": n_layers, "n_heads": d_model // HEAD_DIM,
               "dim_feedforward": state_dict["encoder.encoder.layers.0.linear1.weight"].shape[0]}
+    if "encoder.facts_on" in state_dict:
+        kwargs["facts"] = True
     if "encoder.memory_schema" not in state_dict:
         return kwargs
@@ SetTransformer docstring, before "With memory=False (every baseline)"
+    THE FACTS (facts=True, test C: rl.model.facts). No module: the flag tells rl.decision.agent.SeatAgent to append
+    the seat's facts to its scalar features and rl.model.deck.DeckNetwork to read them (facts_dim = FACT_KINDS *
+    vocab_size columns after the scalars). Saved as a buffer (facts_on), so encoder_kwargs_from_state_dict reads it
+    back. With facts=False nothing is registered.
+
@@ SetTransformer.__init__
     def __init__(self, vocab_size, d_model=64, n_heads=4, n_layers=2, dim_feedforward=128, dropout=0.0,
-                 memory=False, memory_events=512, memory_kinds=DEFAULT_MEMORY_KINDS):
+                 memory=False, memory_events=512, memory_kinds=DEFAULT_MEMORY_KINDS, facts=False):
@@
         self.memory_kinds = tuple(k for k in KINDS if k in kinds)
+        self.facts = bool(facts)
+        self.facts_dim = FACT_KINDS * vocab_size if facts else 0
+        if facts:  # a buffer, not a module: no parameter and no RNG draw, so the modules above are a baseline's
+            self.register_buffer("facts_on", torch.tensor(True))
         if not memory:
             return
```

`rl.model.facts` imports only `game.record` and `collections`, so the new import adds no cycle (`rl.decision.agent`
imports `rl.model.arch`, not the other way round).

### 3. `src/rl/model/deck.py`

```diff
@@ DeckNetwork.__init__, after self.d_model = d_model
+        # THE FACTS (a facts encoder, test C: rl.model.facts): the facts block that follows the scalar features
+        # reaches the first trunk layer through its own projection, added to that layer's pre-activation. Built last,
+        # so every module above is initialized as a baseline's, and zero, so a fresh facts network computes the
+        # baseline's function until its first update. The first trunk layer keeps the baseline's fan-in (and init
+        # scale).
+        self.facts_dim = encoder.facts_dim
+        if self.facts_dim:
+            self.facts_proj = nn.Linear(self.facts_dim, trunk_hidden[0], bias=False)
+            nn.init.zeros_(self.facts_proj.weight)
@@ DeckNetwork.forward docstring
-        way and alone conditions FiLM. scalar_features:
-        [B, SCALAR_FEATURE_DIM], the non-tokenized globals (life totals, turn
+        way and alone conditions FiLM. scalar_features:
+        [B, SCALAR_FEATURE_DIM + facts_dim], the non-tokenized globals (life totals, turn
         number, phase one-hot, mana pools, library sizes, opponent hand size,
         stack-targets-me/opponent, initiative and dungeon rooms, exact zone/type counts -- see rl.decision.agent._scalar_features
-        for the exact composition). pointer_token_mask: [B, T] bool, True
+        for the exact composition), then a facts network's facts block (rl.model.facts; facts_dim is 0 for every
+        other network). pointer_token_mask: [B, T] bool, True
@@ DeckNetwork.forward
-        assert scalar_features.shape[-1] == SCALAR_FEATURE_DIM, \
-            f"scalar_features is {scalar_features.shape[-1]} wide, expected SCALAR_FEATURE_DIM={SCALAR_FEATURE_DIM}"
+        width = SCALAR_FEATURE_DIM + self.facts_dim
+        assert scalar_features.shape[-1] == width, \
+            f"scalar_features is {scalar_features.shape[-1]} wide, expected {width} (SCALAR_FEATURE_DIM + facts_dim)"
         assert mine_summary.shape[-1] == self.encoder.summary_dim + self.encoder.memory_dim, \
             "a memory encoder's main-policy forward needs memory="
-        h = torch.cat([mine_summary, scalar_features], dim=-1)
+        facts = scalar_features[:, SCALAR_FEATURE_DIM:]
+        h = torch.cat([mine_summary, scalar_features[:, :SCALAR_FEATURE_DIM]], dim=-1)
         film_params = self.film(theirs_summary)
-        for layer, (gamma, beta) in zip(self.trunk_layers, film_params):
-            h = self.activation(gamma * layer(h) + beta)
+        for i, (layer, (gamma, beta)) in enumerate(zip(self.trunk_layers, film_params)):
+            z = layer(h)
+            if i == 0 and self.facts_dim:
+                z = z + self.facts_proj(facts)
+            h = self.activation(gamma * z + beta)
```

For a baseline, `scalar_features[:, :SCALAR_FEATURE_DIM]` is the whole tensor, so the forward is bitwise unchanged.

### 4. `src/rl/decision/agent.py`

```diff
@@ module docstring, after the memory paragraph
+A facts network (test C: SetTransformer(facts=True)) is handed three facts of the game instead: its SeatAgent keeps
+one rl.model.facts.FactsTracker per seat and game, which reads the seat's own view of the record events since its
+last decision, and appends the facts vector to the decision's scalar features. They ride in the buffer and every
+replay with the scalars.
@@ imports
+from rl.model.facts import FactsTracker
@@ SeatAgent docstring
-    main policy is a memory network (uses_record), each seat's _RecordCache
-    of the game's public record."""
+    main policy is a memory network, each seat's _RecordCache of the game's
+    public record, or for a facts network each seat's FactsTracker (both
+    read the record: uses_record)."""
@@ SeatAgent.__init__
         self.record = {}            # seat -> that seat's _RecordCache this game (a memory network only)
+        self.facts = {}             # seat -> that seat's FactsTracker this game (a facts network only)
@@ SeatAgent.uses_record
     def uses_record(self):
-        """True when the main policy is a memory network, which reads the
-        game record: collect_rollout then plays the game with
-        record_log=[] (else None, as for every baseline)."""
-        return self.main is not None and self.main.encoder.memory
+        """True when the main policy reads the game record: a memory network
+        (its record reader) or a facts network (its facts tracker).
+        collect_rollout then plays the game with record_log=[] (else None,
+        as for every baseline)."""
+        return self.main is not None and (self.main.encoder.memory or self.main.encoder.facts)
@@ new method, after _memory_callable
+    def _with_facts(self, dec, state, seat):
+        """dec, with `seat`'s facts appended to its scalar features for a
+        facts network (through that seat's tracker for this game, created at
+        its first call); dec itself for every other network. A record_log of
+        None raises, as for a memory network."""
+        if not self.main.encoder.facts:
+            return dec
+        tracker = self.facts.get(seat)
+        if tracker is None:
+            tracker = self.facts[seat] = FactsTracker(seat)
+        return dec._replace(scalar=dec.scalar + tracker.read(state.record_log, self.vocab))
@@ SeatAgent.reset (facts first: the agent_pipeline sweep anchors on "self.record = {}\n\n    def decide")
-        """Clears the recurrent state and the record caches. Must be called
+        """Clears the recurrent state, the record caches and the facts trackers. Must be called
@@
         old game's cursor."""
         self.hidden = {}
         self.prev_action = {}
         self.prev_pointer = {}
+        self.facts = {}
         self.record = {}
@@ SeatAgent.begin
         # ppo_update's per-seat episode replay. The record caches likewise:
-        # each seat's holds only that seat's view of the record.
+        # each seat's holds only that seat's view of the record, and so do
+        # the facts trackers.
         record = None
-        if self.uses_record:
+        if self.main.encoder.memory:
             with torch.inference_mode():
                 record = self._memory_callable(state, seat)()
+        dec = self._with_facts(dec, state, seat)
         return PendingDecision(state, seat, dec, self.hidden.get(seat), self.prev_action.get(seat),
                                self.prev_pointer.get(seat), record)
```

### 5. Other callers

- **`src/analysis/eval/quality_probe.py`** (its agent builds decisions itself; reset already calls `super().reset()`):
  ```diff
           dec = A._build_decision(state, seat, self.deck_ctx, horizon)
           if dec.sole_action is not None:
               ...
  +        dec = self._with_facts(dec, state, seat)
           vocab_idx, features, kpm, _ = pad_token_batch([dec.tokens])
  @@
  -            memory = self._memory_callable(state, seat)() if self.uses_record else None
  +            memory = self._memory_callable(state, seat)() if net.encoder.memory else None
  ```
  Its life sensitivity (`_life_set`) writes the life columns at `LIFE_AT`, inside the unchanged scalar prefix.
- **`src/evaluation/probe.py`:** `probe_distributions` refuses a facts network too, since a probe set stores no
  record. Its docstring and module docstring say so:
  ```diff
  -    if net.encoder.memory:
  -        raise ValueError("evaluation.probe: memory networks need each decision's game record, which probe sets do not "
  -                         "store; use analysis/eval/memory_probe.py or quality_probe.py")
  +    if net.encoder.memory or net.encoder.facts:
  +        raise ValueError("evaluation.probe: memory and facts networks need each decision's game record, which probe "
  +                         "sets do not store; use analysis/eval/quality_probe.py")
  ```
- **`src/rl/training/train.py`:** comments only. The record switch's comment and `collect_rollout`'s docstring now
  say "a memory or facts network". The switch's code is unchanged.
- **`src/rl/league/league_runner.py`:** `build_deck_net`'s docstring lists `facts` among the encoder kwargs.
- **Unchanged, with the reason:**
  - `ppo.py`, `batched.py`, `rollout_parallel.py`: the scalars pass through whole;
  - `league.py`, `run_rollback.py`, `validation/`: they load through `encoder_kwargs_from_state_dict`;
  - `mulligan.py`: it reads `encoder.summary_dim` only;
  - `unit_health.py`: it replays `buf.scalar` whole;
  - `memory_probe.py`: it never plays facts networks.

### 6. `training_configs/` (six new files)

- `small_c.json`: `"extends": "small_v2.json"`, `"league_name": "small_c"`, `"n_workers": 12`,
  `"collect_in_flight": 8`, and a `_note` on test C's baselines, today's engine and the P7 settings.
- `small_c_b.json`: `"extends": "small_c.json"`, `"league_name": "small_c_b"`.
- `small_c_facts.json`: `"extends": "small_c.json"`, `"league_name": "small_c_facts"`, `"encoder": {"facts": true}`,
  and a `_note` with the launch in two parts (`--lean 56`, the gate, then `--lean 464`).
- `small_c_facts_b.json`: `"extends": "small_c_b.json"`, `"league_name": "small_c_facts_b"`,
  `"encoder": {"facts": true}`.
- `small_c_mem.json` (written after the batch): `"extends": "small_c.json"`, `"league_name": "small_c_mem"`,
  `"encoder": {"memory": true}`, and a `_note` with the launch in two parts, as `small_c_facts.json`.
- `small_c_mem_b.json` (written after the batch): `"extends": "small_c_b.json"`, `"league_name": "small_c_mem_b"`,
  `"encoder": {"memory": true}`.

`test_training_configs.py` checks them automatically: every key read by a launcher, the extends chain, the ranges.

### 7. `src/analysis/eval/facts_sensitivity.py` (new; readout 1)

- **CLI:** `--arms small_c_facts,small_c_facts_b --baselines small_c,small_c_b --ids 257,258,259 --games 300
  --workers 12 --out ../logs/facts_sensitivity_<date>.json`.
- **One task per (arm, baseline, id),** in a process pool. A task loads both `dmir_terror` snapshots, as
  `memory_probe._play` loads its networks, and plays the games with `collect_rollout` on a `_constant_pairing`,
  greedy, seeded as `compare_arms`' matchup.
- **The facts seat is a `SeatAgent` subclass, `_Swapper`.** Its `decide` runs `begin`, the true forward and
  `complete`, as `SeatAgent.decide` does. In between, at a real decision:
  - when `self.facts[seat].top_two()` is not None, one more forward with the scalars' facts block rebuilt by
    `tracker.vector(vocab, top=second)`;
  - for each non-empty fact block, one more forward with that block zeroed (the ablations).

  Each records the greedy flip, the KL of the true distribution against the edited one, and the change in value,
  with the game's key.
- **Report:** per arm and pooled, with a 2,000-resample game bootstrap (a few lines of numpy), into one JSON.

### 8. Tests

- **New: `tests/unit/rl/model/test_facts.py`,** the tracker on hand-built event sequences (`seat_view` applies to
  them as to real events):
  - a Brainstorm put-back puts the second card back at position 1 and the first card on top;
  - a draw from the top removes it; Thought Scour's two milled cards remove both (the multi-card index);
  - a shuffle, a search (`from_pos` None) and an unknown `to_pos` clear the prefix; `"bottom"` leaves it;
  - the opponent's casts reset at its next turn, copies are left out, and my turn's casts by the opponent don't
    count;
  - known hand: a revealed entry counts, a cast from hand removes it, the floor at 0 holds, and a hidden leave
    removes nothing;
  - the vector's layout: 3 blocks of `vocab.size`, index 0 always 0, and `top=` replaces the top card only.
- **New: `tests/component/agent_pipeline/test_facts_agent.py`,** on seeded games of `dmir_terror` against each other
  league deck (`collect_rollout`, the record on):
  - **No hidden information:** every name the seat can't see is renamed to another card in a copy of the log. At
    every decision of both seats the facts vector is bitwise unchanged. A planted leak (the tracker reading `e`
    instead of `seat_view(e, seat)`) fails it.
  - **Agreement with the probe's labels** (`memory_probe._Tracker` on the omniscient log; since 2026-12-28 its copy
    `_Labels` in the test):
    - wherever T2 is defined, the fact's top card equals it;
    - after every event, the casts fact equals the probe's cast set (T3's, which the probe reads on my turn);
    - the known-hand fact is a subset of T1's revealed names.
  - **The scalars:** a facts agent's buffer entries are `SCALAR_FEATURE_DIM + 3 * vocab.size` wide, and a baseline's
    stay `SCALAR_FEATURE_DIM`.
  - **Mirror and reset:** in a mirror the two seats' trackers are separate objects with their own views, and
    `reset()` drops both.
  - **One `ppo_update`** on a facts buffer runs and moves `facts_proj.weight`.
  - The no-hidden-information check reads through `FactsTracker.read`, as the agent does, so the planted leak in
    `read` fails it.
- **New: `tests/unit/rl/model/test_facts_arch.py`:**
  - with `facts=False`, nothing is added: no module, buffer or state_dict key (`test_memory_arch.py`'s frozen
    reference snapshots, loaded strict, and its pinned outputs guard the rest);
  - with `facts=True` and the same seed, every shared parameter equals the baseline's, `facts_proj` is zero, and the
    outputs equal the baseline's on random inputs with random facts;
  - the scalar-width assert fires on a facts network given baseline-width scalars, and the other way round;
  - exactly where the facts enter: a facts network with projection W, on one row with facts f, equals the baseline
    with W f added to trunk layer 0's bias. A weaker check (the facts move the output) lets the planted layer-1 bug
    through, since with a (16, 16) trunk the shapes still fit;
  - a gradient reaches the projection from zero, only in the columns of active facts.
- **Changed:**
  - `test_encoder_config.py` gets `test_the_facts_configs_are_their_baselines_plus_the_facts_key` and a facts
    checkpoint round trip through the loaders (`facts=True` read back, strict load, equal weights).
  - `test_record_switch.py`: its cases gain a facts agent (the record is on), and its docstring says "a memory or
    facts network".
  - `test_batched.py`: `_nets` and the two `memory` parametrizations become `kind` in baseline, memory, facts.
  - `test_facts_sensitivity.py` (new, `tests/unit/scripts/`): one tiny task end to end. Its swap changes the scalars
    only in the top-card block, and the bootstrap's interval contains the point.
- **Unchanged, and run as the guard:** the encoder suite and its golden, `test_agent.py`'s scalar-width tests
  (`_scalar_features` is unchanged), `test_deck.py`, `test_memory_arch.py`, and the agent pipeline's memory tests.

### 9. Planted bugs (`tests/component/agent_pipeline/mutations.py`, new entries)

Each one must be caught (2026-12-28: all 14 are, entries 96 to 109; the sweep's test list gains `test_facts.py`,
`test_facts_arch.py` and `test_facts_agent.py`, first, so a catch is quick):
- **In `facts.py`:**
  - `seat_view(e, self.seat)` becomes `e` (a leak);
  - a shuffle doesn't clear the prefix;
  - `p - self._card` becomes `p`;
  - the opponent's casts are never reset;
  - a cast from hand doesn't leave the known hand;
  - the floor at 0 is dropped;
  - the top fact reads `self.library[-1]`.
- **In `agent.py`:**
  - `_with_facts` is never called;
  - one tracker is shared across seats;
  - `reset()` keeps the trackers;
  - `uses_record` ignores facts.
- **In `deck.py`:**
  - the facts reach layer 1 instead of layer 0;
  - the scalars are split at `SCALAR_FEATURE_DIM - 1`.
- **In `arch.py`:** `facts_on` is not registered, so a loader rebuilds a facts network without its facts.

### 10. Documentation, in the same change

- **README:**
  - the encoder passage gets a **Facts** paragraph beside **Memory**;
  - the scalar-features passage notes the facts block;
  - the record-switch paragraph says "a memory or facts network";
  - the tree gets `facts.py`, `facts_sensitivity.py` and the four configs.
- **`../STATUS.md`:** C's runs, while they train.

After the results: this document's Results, a LEDGER line, ROADMAP item 2 closed or carried.

## The owner's answers (2026-12-28)

1. **The names:** `small_c`, `small_c_b`, `small_c_facts`, `small_c_facts_b`. Accepted.
2. **The rule:** accepted as written.
3. **The order:** the facts arm's gated first part first, then the three others. Accepted. (Superseded by answer 5:
   six runs, after the batch; the order is in Runs, gates and time.)
4. **Committing:** nothing of C is committed for now; what stays and what goes is decided later (owner). The runs'
   manifests therefore record a tree with uncommitted changes and no commit that holds C's code. (Superseded on
   2026-12-28: the owner had all of it committed, off `main`, on the side branch `injected-facts`, 8ecdb02, which the
   deviation batch builds on; what stays and what goes is still decided later.)
   - **During the experiment, the facts arm must stay in the tree:** training imports it, and so do the evaluation
     and the readouts. A facts checkpoint can't load without it.
   - **After the results, its fate follows them.**
     - **If C pays,** the facts arm is a candidate to keep. It is a far cheaper way to deliver the gain than a
       record reader, much as the exact counts are handed to the agent because the encoder can't count.
     - **If C doesn't pay,** the arm goes, with its agents.
   - **`facts_sensitivity.py` is one-off either way,** like `record_trace.py`.
5. **Six runs, after the deviation batch** (2026-12-28, after the queue was stopped at 11:52): two memory runs join,
   trained on today's recipe like the rest, and all six are compared, each against each. The unauthorized deviations
   are fixed first, since new baselines are being made anyway. The owner resolves them; the runs wait.

6. **The rest** (2026-12-28, the owner's answers to the four open questions):
   - **The memory runs' names:** `small_c_mem` and `small_c_mem_b`. Accepted ("any names are fine so long as they're
     clear").
   - **The memory arm's rule against the baselines:** accepted as written.
   - **The deviations:** all of them, D-92 and D-94 included, are resolved by a different agent.
   - **The old agents:** delete them all once the batch voids them (`small_v2`, `small_v2_b`, `small_v2_mem`,
     `small_v2_mem_b`, the frozen `reference_agents/small_v2*`, the stopped `small_c_facts`), and freeze new reference
     agents from `small_c` and `small_c_b` when they finish.
