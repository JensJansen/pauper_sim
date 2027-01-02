# MTG-Subset Simulator + Attention-based Self-Play RL

A from-scratch **2-player Magic: The Gathering rules engine** for a curated
card subset, plus a **token/attention deep-RL system** that trains a
separate policy per deck by self-play and continuous league play against a
pool of historical opponents. No framework dependencies beyond PyTorch.

---

## What's here

| Piece | Where | What it is |
|-------|-------|------------|
| **Game engine** | `engine/src/game/` (submodule) | Zones, turn/phase loop, priority, the stack, mana, combat, 150+ card/token effects. No ML dependency. |
| **Card catalog** | `engine/src/game/catalog/` | Card definitions by color. Decks are decklists resolved against this shared catalog. |
| **Action space** | `engine/src/drl_env/` | Decklist + `EFFECT_REGISTRY` -> a flat action table with per-action legality, execute closures, and legal masks. Not a gym `Env`. The engine is its own repo, mounted here as a submodule: see "The game engine". |
| **DRL system** | `src/rl/` | Per-deck Set-Transformer + FiLM encoder, trunk/critic/pointer-network action heads, PPO self-play + league training loop. |
| **Decks** | `data/*.txt` + `league_decks.json` | An 11-deck roster (see below). |
| **Training pipeline** | `src/run_training_pipeline.py` | Trains a whole league end to end (encoder + policy together), running the full `validation/` check suite on a cadence. The primary way to train. |
| **Training driver** | `src/run_league.py` | One training session; `--matchup`/one-off debug runs. |
| **Validation checks** | `src/validation/` | Mid-run quality/stats checks (round robins, mulligan quality, strength history, policy movement), run by `run_training_pipeline.py`. |
| **Web app** | `src/webapp/` | React app (replay viewer, validation stats, methodology) plus the small Flask API behind it, with a publicly-hostable entrypoint. |

**Roster** (`data/league_decks.json`): `mono_red_madness`, `rakdos_madness`,
`spy_combo`, `boggles`, `monster_tron`, `dmir_terror`, `elves`,
`grixis_affinity`, `jund_wildfire`, `mono_blue_terror`, `mono_red_rally`.

---

## Goals

- A rules-faithful engine: phases, priority, the stack, combat, and real card
  mechanics (madness, plot, flashback, bestow, scry/surveil, fetch, tokens,
  initiative/Undercity, mulligans, decking, state-based actions). Rules
  fidelity is a standing project mandate — see `CLAUDE.md`.
- A card representation that generalizes across decks: each public-zone card
  becomes a token (learned identity embedding + static features), attended
  over by a Set Transformer so relative valuations are learnable.
- One self-contained policy per deck (encoder included), so any two
  checkpoints can play each other with no compatibility bookkeeping.
- Continuous league training against resampled historical snapshots of every
  deck, so a policy can't quietly forget how to beat an opponent's earlier
  self.

---

## Where measurement code lives

Five packages touch "how good is the agent / how fast is training"; they do
different jobs and are kept apart on purpose:

| Package | Question it answers | Runs | Reads / writes |
|---|---|---|---|
| `rl/league` (`league_runner`) | what is training doing right now? | every iteration, inside training | writes `metrics.jsonl` (`ppo`, `mulligan`, `session_start`) |
| `validation/` | is the league getting stronger? | in-run, every `checks_cadence_pct` of `total_games` (called by `run_training_pipeline.py`) | writes `checks/*.json` + `metrics.jsonl`, mirrors to the web app |
| `evaluation/` | how strong is agent X against agent Y, from ANY checkpoint dirs? | on demand (`python -m evaluation ...`), and as the engine the checks use | reads checkpoints/snapshots; plays games; no training-loop coupling |
| `analysis/` | experiment launchers, probes and one-off research scripts (`report_metrics.py`, `compare_arms.py`, ...) | on demand | read-only over existing leagues |
| `webapp_publish/` | get the data in front of the web app | called by the writers above | writes into the `src/webapp` submodule |

Rule of thumb: `validation/` checks are thin wrappers that call `evaluation/`
and record the result; anything that plays games between agents belongs in
`evaluation/`.
The only files left loose in `src/` are the three training entry points
(`run_training_pipeline.py`, `run_league.py`, `run_rollback.py`) and two shared
helpers (`config_loader.py`, `repo_paths.py`).

## Repository layout

```
src/
  config_loader.py         Shared training-config JSON loader ("extends" merge).
  repo_paths.py             Stdlib-only repo-root path helper.
  webapp_publish/           Publishing to the replay web app: mirror.py copies what a run
                            writes into src/webapp/logs/validation/ as training writes it
                            (best-effort, never raises); sync.py, after each validation
                            tick, prunes each league to its newest 10 sets, commits + pushes
                            the data to the replay repo, bumps this repo's submodule
                            pointer. See "Automatic publishing".
  (engine/                 GIT SUBMODULE (github.com/JensJansen/pauper-sim-engine): the rules
                           engine, installed with `pip install -e engine` (requirements.txt does it)
                           so `import game` / `import drl_env` work from anywhere. Contains:
                             src/game/      the engine (zero ML deps): cards, state, turn loop, mana,
                                            catalog/, effects/, resolution/, scenario.py
                             src/drl_env/   action-table / legal-mask machinery, including
                                            action_bridge.py (fixed-table / pointer split).
                             tests/ docs/   its own unit, component and oracle suites (all three gate its pushes)
                           See engine/README.md. Never edit it as part of a main-repo commit without
                           committing inside the submodule first and bumping the pointer.)

  rl/                      The token/attention DRL system, grouped by dependency:
    model/                   Network/observation shape.
      features.py              CardVocab + static per-token feature vectors + build_token_set
                               (an off-battlefield row is built once per process and copied: P7's memo).
      record_tokens.py         The public game record as token rows for the memory arm: tokenize (one
                               seat's view), RecordTape, window, pad_tapes, SCHEMA_HASH.
      facts.py                 Test C's facts (FactsTracker): three facts the record holds, from one seat's
                               view, as indicator blocks appended to the scalar features.
      arch.py                  SetTransformer (embeddings + self-attention + two PMA
                               pooling heads) and FiLM — the perception encoder; with
                               memory=True, also the game record's memory block; facts=True adds only a flag.
      deck.py                  DeckNetwork: one deck's encoder + trunk + critic +
                               pointer-net action head, trained end to end.
      mulligan.py              Per-deck pregame mulligan model + its value-learning trainer.
    decision/                 Turning an observation into a chosen action.
      action_bridge.py         Re-export of engine drl_env.action_bridge (kept so rl imports are unchanged).
      agent.py                 SeatAgent: per-seat dispatch (pregame -> mulligan
                               model, everything else -> DeckNetwork); a memory
                               network's per-seat record cache; a facts network's
                               per-seat facts trackers; a hold network's per-seat holds.
      holds.py                 Holds v2 (docs/experiments/2026-12-31_holds_v2.md): the two hold rows, which
                               of them a window offers, one seat's hold, when it lifts, and the combat
                               check-in (which priority windows a hold network is asked at).
    training/                 The rollout loop and PPO update math.
      train.py                 collect_rollout + league opponent-pairing orchestration.
      ppo.py                   GAE + ppo_update.
      rollout_parallel.py      ProcessPoolExecutor plumbing for league collection.
      batched.py               Training's collection with several games in flight (P7): one forward
                               per network for every waiting game; shadow mode checks it.
    league/                   Opponent pool + session orchestration.
      league.py                LeaguePool: historical snapshots, PFSP-weighted
                               sampling, eviction/archival, disk persistence.
      league_runner.py         run_league.py's core: _run_session, checkpoint/
                               progress helpers (playing agents against each other
                               lives in evaluation/).
    roster.py                Builds shared vocab + per-deck action tables from
                             data/league_decks.json.
    rewards.py                deploy_reward_v6: win/loss reward + dense mana-burn shaping.
    checkpoint.py             Save/load for live nets + frozen league snapshots
                             (CPU-only on disk).
    league_cli_spec.py        run_league.py's CLI surface, torch-free.

  run_training_pipeline.py Trains a whole league end to end, running the full
                           validation/ check suite on a cadence -- see
                           "Validation checks" above. The primary training entry
                           point.
  run_league.py            One training session; --matchup / one-off debug runs.
  run_rollback.py          Promote a historical snapshot back to live.pt.
  validation/              Every mid-run quality/stats check, one module per
                           check, run through by run_training_pipeline.py.
                           To add a new check: write a module (NAME + run(ctx)),
                           register it in __init__.py's CHECKS list.
    __init__.py              CHECKS registry + run_all(ctx) (log-and-continue on
                             a check that raises).
    _common.py               ValidationContext + shared net-loading/output-
                             writing/metrics.jsonl helpers every check uses.
    round_robin_primary.py   primary_vs_primary_round_robin, and the review replay
                             (2 games/pairing of its own) it writes to the webapp's
                             logs/replays/<league>/.
    round_robin_training.py  primary_vs_training_round_robin (full cross product).
    mulligan_audit.py        mulligan_audit (per-deck + league rollup).
    strength_history.py      strength_history: current agents vs their own and
                             every deck's snapshots at a ladder of ages.
    policy_movement.py       policy_movement: how far the policy has moved on a
                             fixed probe suite (evaluation/probe.py).
    progress_indicator.py    progress_indicator: the report-only label (IMPROVING /
                             CHURNING / STUCK / FLAT / WARMUP) built from the two above.
  evaluation/              Strength evaluation of agents from ANY checkpoint
                           directories (AgentRef = deck + league dir), so the two
                           sides can come from different leagues/training arms:
                           matchups.py (gauntlet / head_to_head / round_robin),
                           play.py (play_matchups), stats.py (Wilson + difference
                           intervals), history.py (a league's archived snapshots
                           addressed by games trained), probe.py (policy-movement
                           probe; refuses memory and facts networks, whose decisions need the
                           game record a probe set doesn't store, and hold networks, whose action
                           head is wider than a probe set's masks), roundrobin.py (run_round_robin: a league's live
                           agents round-robin, used by run_league --eval and the
                           validation round robins), verdicts.py (the shared "is it
                           still improving" rule: series verdicts + the per-tick
                           progress label). CLI: `python -m evaluation history|probe`
                           (cli_history.py: `matrix` and `field` over a league's
                           archived snapshots; cli_probe.py: `record` / `run` the
                           policy-movement probe); see "Evaluating agents" below.
  analysis/                Inspection and experiment tools. None modifies an existing
                           league's live.pt/mulligan.pt; the experiment launchers
                           (run_best_response.py, run_lr_decay.py, branch_league.py) create
                           and train NEW leagues.
                           Run from src/, e.g.
                           `python analysis/eval/report_metrics.py ../checkpoints/<league>`.
    eval/                    Play games / summarize logs.
      report_metrics.py       Plain-text summary of a league's metrics.jsonl; --timing LOG [--baseline-logs
                               ...] [--iterations 0-51] compares a run's iteration times with the
                               baselines' and their 1.5x stop (the 5k-game health gate).
      run_best_response.py     Best-response diagnostic: trains a from-scratch agent for one deck against the
                               other decks' frozen final agents (checkpoints/br_<deck>/). With --exploit, P4's
                               exploitability measurement: the league's own agent trains on against every frozen
                               final agent, itself in the mirror (checkpoints/xp_<source>_<deck>/).
      check_best_response.py   Plays that learner's snapshots (with --exploit, its kept ages) against the frozen
                               agent (head-to-head and vs the frozen field); --exploit adds the exploitability.
      run_lr_decay.py          Runs run_training_pipeline.py unchanged with a linear lr decay on the deck
                               nets (wraps ppo_update in-process; the stock loop has no lr schedule): how
                               the v2 recipe is launched. Also a warmup, a decay start
                               offset (a branch from G games/deck decays from G), and --lean N: run_league.py
                               for N iterations (training only, overlap_collect on) instead of the pipeline.
      branch_league.py         Branches a league: a NEW league directory that resumes from an existing one's
                               live nets, mulligan nets, snapshot window and progress (the source is never
                               touched); --reset-dormant also resets the inactive encoder feed-forward units
                               (ReDo).
      unit_health.py           Unit-level health of a league's networks at chosen snapshot ages (inactive,
                               constant and saturated units, effective rank, per layer) on shared states;
                               the 5k-game health gate (docs/PLAN.md section 2). A memory network adds the
                               memory block's feed-forward (`ffn_memory`), held to the same 10%.
      compare_arms.py          Head-to-head of two training arms at matched snapshot ids (greedy, paired seeds),
                               pooled over decks with per-deck sign agreement; also the continue-vs-stop anchor
                               test (--b-ids).
      profile_games.py         Where a game's wall time goes (decision step vs engine), the forced-decision
                               share, episode lengths and the recorded-decision mix; --cprofile N lists the
                               costliest functions. The baseline for data-throughput work.
      batched_check.py         P7's G4: plays a league's training collection with games in flight and
                               shadow mode on (every batched row recomputed one at a time, within 1e-5).
      quality_probe.py         Absolute-quality probes of one league's agents in mirror games (seat 0 the
                               subject, seat 1 the same net greedy): the critic's and the policy's response
                               to a life total set to 1, value-vs-outcome and calibration, free lethal taken,
                               fatal no-blocks, savable chumps; behavior probes: share mulliganed by land count,
                               a counter held into the opponent's turn with no mana up for it, each instant's
                               cast window, unspent mana per game, Cleansing Wildfire's targets (own or
                               opponent's, indestructible or not); hold readouts (holds_usage, any network:
                               decisions per game, the share of priority windows asked, each hold row's share
                               of passes, combat check-ins and the share kept, holds lifted by reason, the
                               share of its own turns with a land drop missed); --suite full adds the override/ablation modes
                               (lethal, chump, aggro, sampled, nomem, nohidden, noprev) paired with mode none
                               on the same seeds; --suite defer pairs defer_upkeep (pass at every priority
                               decision in its own upkeep with an empty stack) with mode none the same way
                               (docs/experiments/2026-12-30_holds.md, step 1). A memory network reads its game record in every mode, a
                               facts network its facts (nomem removes only the GRU's memory).
      facts_sensitivity.py     Does test C's facts arm use its facts (docs/experiments/2026-12-28_injected_facts.md,
                               readout 1): plays its dmir_terror against the baselines', and at each decision
                               swaps the known top card for the second and zeroes each fact block in turn,
                               recording the greedy flip, the KL and the value's change, with game-bootstrap
                               intervals.
  webapp/                  GIT SUBMODULE (github.com/JensJansen/pauper-sim-replay)
                           — `git submodule update --init` after a plain clone.
                           frontend/ (the React app, built with npm) + app.py
                           (API routes) + replay_engine.py (event-log-to-
                           board-state reducer). app_public.py is a separate
                           deploy-only entrypoint with the same routes. See its
                           own section below.

data/                      Decklists (*.txt) + league_decks.json roster, probe_states/small_league/
                           (the policy-movement check's fixed mid-game decisions, recorded on
                           2026-12-28 from the retrained `small_probe_seed`).
docs/                      STATUS.md: where things stand and what is running. ROADMAP.md: the open
                           work in order, the open decisions and the deviation batch. METHODOLOGY.md:
                           how an experiment is set up and read. experiments/: one record per
                           experiment. LEDGER.md: everything already tried, one line each. PLAN.md
                           maps the old plan's sections to these.
training_configs/          Run-mechanics + league-identity JSON configs: `baseline_settings.json` (run
                           mechanics), `small_league.json` (the 4-deck league, baseline recipe),
                           `small_v2.json` (the default recipe) and `small_v2_b.json` (its second run),
                           `small_v2_mem.json` and `small_v2_mem_b.json` (the memory arm's two runs: the
                           same, with `encoder.memory` on), `small_probe_seed.json` (the throwaway run that
                           seeds the probe suite), and test C's six runs: `small_c.json` and `small_c_b.json`
                           (small_v2 at 12 workers with 8 games in flight), `small_c_facts.json` and
                           `small_c_facts_b.json` (the same, with `encoder.facts` on) and `small_c_mem.json`
                           and `small_c_mem_b.json` (the same, with `encoder.memory` on); the holds test's
                           `small_hold.json` and `small_hold_b.json` (small_c and small_c_b, with
                           `encoder.holds` on).
checkpoints/               Trained weights (gitignored; see below) + vocab.json (tracked).
reference_agents/          Frozen agents, tracked: `<run>_<date>/<deck>/snapshot_<id>.pt` (each the deck
                           net with its mulligan net) and a MANIFEST.json of ages and sha256 hashes.
                           The baselines later arms are read against (docs/PLAN.md section 1). Empty at
                           present: the v2 set was void after the deviation batch and deleted (2026-12-28);
                           its successors, small_c and small_c_b, were void and deleted on 2027-01-01.
logs/                      Game event logs from --log runs (gitignored).
```

**Run scripts from `src/`.** `run_training_pipeline.py`, `run_league.py` and
the `analysis/` scripts use relative paths like `../data`, `../checkpoints`, and
`../training_configs`, and the `rl.*`/`validation.*` modules import each
other by name — resolved by running from `src/`; `game`/`drl_env` come from the installed engine
submodule (`pip install -e engine`).

---

## The game engine (`engine/`, a git submodule)

The rules engine (`game`) and the legal-action table / mask layer (`drl_env`) live in their own repository,
[`pauper-sim-engine`](https://github.com/JensJansen/pauper-sim-engine), mounted at `engine/`. Its README documents the
turn structure, the stack, combat, cast-then-pay mana (CR 601.2) and the authorized deviations; its `CLAUDE.md` carries the
rules-faithfulness mandate that governs every game-behavior change. Clone with `git clone --recursive` (or
`git submodule update --init`) and `pip install -r requirements.txt` installs it in editable mode.

What stays specific to this repo:

- **Hidden information is respected.** Only public zones (battlefield/
  graveyard/stack/exile, impulse-exiled cards included) plus the agent's own
  hand are ever tokenized as state. A memory network also reads its seat's
  view of the game record (`game.record.seat_view`): what that seat saw,
  the cards it looked at and the opponent's revealed cards included. A facts
  network's facts come from the same view (`tests/component/agent_pipeline/
  test_facts_agent.py` renames every card a seat can't see and checks they don't change).
  Opponent hand/library *size* is public knowledge in real Magic, so it's
  surfaced separately as a scalar; contents stay hidden. No input tells an
  agent the order of either library, its own included: shuffling both
  libraries changes no token, scalar or legal action, at every decision kind
  that searches, looks at or puts cards into a library
  (`tests/component/encoder/test_l2_hidden_symmetry.py`, the mulligan net in
  `tests/unit/rl/model/test_mulligan.py`), and the record names a card moving
  within a library only to a seat that looked at it
  (`engine/tests/component/record/test_r2_leak.py`).

  A `revealed` pseudo-zone carries cards a pending decision lets its player
  see but no tokenized zone shows (a scry's revealed cards, a Deem Inferior
  tuck, the top card Delver of Secrets looked at, and every card Lead the
  Stampede, Ancient Stirrings, Malevolent Rumble or the Undercity's Throne
  looks at or reveals, picked or not: D-72, fixed 2026-12-28), tokenized only
  for the deciding seat. A library search shows only the names it can pick
  (D-98, authorized by the owner).

  A GRU carries information across turns instead of a persisted "known"
  zone — the agent observes a card leaving its own tokenized hand one event
  at a time, so the sequence carries the information even though no single
  frame does. The agent's previous action is fed in alongside the
  observation for the same reason. A memory network (the memory arm,
  docs/PLAN.md section 4) also reads the engine's public game record
  (`game.record`), each event only as `game.record.seat_view` shows it to
  that seat: the owner's rule of who sees what (2026-12-24).
- **The pointer half of the action space is observation-indexed.** The engine lists what a pointer can address
  (`drl_env.action_bridge.pointer_identities`); `rl.model.features.build_token_set` is the policy's own token list, and
  `tests/component/action_space/test_engine_contract.py` fails if the two ever disagree.
- **Row order of the fixed action table is load-bearing** (the policy head has one logit per row);
  `tests/component/action_space/test_action_table_order.py` pins it against the real league decks.

---

## The DRL system (`src/rl/`)

Observation has two parts. First, a **variable-length set of card tokens**
(one per public-zone card for both players, plus every card in the agent's
own hand). Each token = a learned **identity embedding** (`CardVocab`) +
**static feature vector** + **dynamic per-instance state**.

Static half: printed stats (cost, type, base P/T, keywords), then what the
card *does* — derived from `EFFECT_REGISTRY`/`CardDef.extra` rather than
hand-authored, so a new card is described the moment it's registered: mana
production, an effect-capability multi-hot over every registry spec key,
pending-resolution kinds the card can create, type flags (artifact, basic,
defender, indestructible, devoid, changeling, enchantment), and every printed
subtype (a Changeling shows every creature type and no other subtype). A **behavior block** (`rl/model/card_behavior.py`) then reads what a
card's *code* does, so cards that print alike but act differently (Cast Down vs
Unexpected Fangs, Lightning Bolt vs Galvanic Blast, Dispel vs Mental Note, the
three Urza lands) do not share a vector: the shared engine primitives its code
reaches (kept when 2–40 cards reach them), the small constants in its own code
(damage amounts, mill counts), and categorical `extra` values such as
`tron_type`. Only three pairs still collide, and they are the same card as
implemented (Llanowar/Fyndhorn Elves, Gladecover Scout/Slippery Bogle,
Contaminated Aquifer/Ice Tunnel) — pinned in
`tests/component/encoder/test_l3_static_and_vocab.py`.

Dynamic half: `cost_reduction_delta` (own-hand only), tapped, effective
P/T, combat commitments, Aura count/attached flag, the division of combat
damage being made (points on each blocker, points left on the attacker),
per-kind counters, whether currently targeted by anything on the stack,
zone, mine/theirs, and
two **copy counts** (how many identical cards, and how many identical-state
cards, the observation holds — see *Counting* below), and **link slots** that
pair tokens up: an Aura with its host, a spell on the stack with its target,
a blocker with the attacker it blocks (source and destination share a slot;
slots come from a canonical, order-independent sort of the edges), plus which
player a spell targets.

Second, a **scalar vector** (`rl/decision/agent.py`'s `_scalar_features`):
turn number, lands played, mulligans taken, whose turn, floating mana pool
by colour, phase, life totals (capped at 200), the life totals again at fine
resolution (capped at 20, so life 0 to 20 spans the whole [0, 1]), library sizes, opponent's hand size,
whether the stack targets either player directly, who is on the play, the
opponent's mulligans and cleanup discards, who holds the initiative and which
Undercity room each player's dungeon marker is in, plus **exact counts** per
side (permanents by card type, untapped permanents by type, graveyard, exile,
stack entries) and the agent's own hand size — cardinalities the token encoder
cannot recover by itself. All public knowledge in real Magic.

Third, for a **memory network** only (`encoder.memory`, the memory arm of docs/PLAN.md
section 4), the **game record**: the engine's public record of the game (`game.record`), each
event as the agent's own seat may see it (`game.record.seat_view`). `rl/model/record_tokens.py`
turns an event into one token per card or target it names (a cast with two targets gives two),
with the permanents that paid for it pooled into every token of the event. `SeatAgent` keeps a
per-seat cache that tokenizes and embeds only the events new since its last decision. The window
is the newest `memory_events` (512) events of the kinds in `memory_kinds` (every kind but passes
and phase changes, which the engine records anyway).

For a **facts network** only (`encoder.facts`, test C of
docs/experiments/2026-12-28_injected_facts.md), **three facts** the record holds, read from the same
seat view by `rl/model/facts.py`'s `FactsTracker`: the top card of the seat's library where the seat
knows it (a card it saw put there, such as Brainstorm's put-back, until it leaves or a shuffle or a
search clears what is known), the names the opponent cast in its most recent turn (copies excluded),
and the names known to be in the opponent's hand (seen entering it, less those seen leaving it, a
cast from hand included). Each is a block of `vocab.size` 0/1 indicators, so 3 x 156 = 468
columns at today's vocabulary, which `SeatAgent` appends to the scalar features.

Every deck has its own network, encoder included — nothing is shared
between decks but the card index mapping:

- **`SetTransformer` (`rl/model/arch.py`)** — embeds/projects tokens, runs
  joint self-attention over both sides' tokens, pools with two
  learned-query heads: a "mine" summary (trunk input) and a "theirs"
  summary (FiLM conditioning input). Pre-norm, `torch.nn.MultiheadAttention`
  / `TransformerEncoderLayer`. Default 64-wide, 2 layers, 4 heads, feed-forward 128;
  a config's `encoder` key (`d_model`, `n_layers`, `dim_feedforward`; heads are always
  `d_model // 16`) sizes FRESH decks' encoders, and every loader reads a saved net's
  shape off its checkpoint (`rl.model.arch.encoder_kwargs_from_state_dict`), so nets of
  different sizes can play each other. `trunk_hidden` sizes the trunk the same way. Both
  `run_training_pipeline.py` and `run_league.py` read these keys.
  A side with no tokens (e.g. the opponent's empty board early in a game) pools to an
  exact zero summary — never to whichever token happens to come first.
  **Memory.** With `memory: true` in the `encoder` key (and `memory_events`, default 512, and
  `memory_kinds`), a memory block sits after self-attention and before the pools: a two-layer MLP
  embeds each record token (plus a sinusoidal code of its event index); the card tokens and a
  learned record query attend over [a learned BOS token; the window] in one pre-norm
  cross-attention block (`n_heads` heads, feed-forward `dim_feedforward`); and the "mine" summary
  gains the query's output and a scaled sum of the window (`memory_dim = 2 * d_model`). The memory
  settings and a hash of the record's vocabularies are saved as buffers and read back by
  `encoder_kwargs_from_state_dict`, so a checkpoint built against other vocabularies refuses to
  load. About +113k parameters at the defaults (the count follows the record's vocabularies). With
  memory off, the module tree, the parameter names and every output are exactly the baseline's,
  checked against every frozen reference snapshot (`tests/unit/rl/model/test_memory_arch.py`), and
  the mulligan model is unchanged.
  **Facts.** With `facts: true` in the `encoder` key, the encoder builds no module: a `facts_on`
  buffer marks the network, and `encoder_kwargs_from_state_dict` reads it back. `DeckNetwork` adds a
  bias-free projection of the facts block, zero at init, to the first trunk layer's pre-activation
  (before FiLM and the activation). Its other parameters are a baseline's under the same seed, so a
  fresh facts network computes the baseline's function on any facts
  (`tests/unit/rl/model/test_facts_arch.py`). With facts off nothing is added.
  **Holds.** With `holds: true` in the `encoder` key (holds v2, docs/experiments/2026-12-31_holds_v2.md),
  the encoder builds no module: a `holds_on` buffer marks the network, and
  `encoder_kwargs_from_state_dict` reads it back. `DeckNetwork` makes its action head and its
  previous-action embedding two rows wider, for the hold rows ("Hold until my main phase", offered
  in its own upkeep; "Hold until the opponent's end step", offered from its own main phase through
  the opponent's turn but not in their end step), and keeps the deck's Pass row index as a buffer
  (`hold_pass_row`); a fresh network starts with both hold rows exact copies of Pass's row
  (`init_hold_rows`). While a seat holds, it passes every priority window without building anything
  (no legal mask, no tokens, no forward), its own main phases included; required decisions
  (attackers, blockers, discards, a resolving effect's choices) are still asked. The hold lifts at
  anything newly put on the stack (anyone's), at its target, or at its own next turn; a hold
  until the opponent's end step also checks in once per combat, at the first window of declare
  blockers, where acting lifts it and the hold row keeps it (`rl/decision/holds.py`). Pass covers
  one window. Its PPO entropy bonus subtracts `log(m) * P(legal pass rows)` (m of them legal), so
  its pass-or-act target is the baselines'. With holds off nothing is added: every other network
  builds, loads and plays as before.
  **Counting.** Attention is a weighted mean, so identical cards add nothing to it: n
  copies would encode like one (6 Mountains = 1 Mountain). That is closed three ways,
  so the policy has the information however it prefers to read it: (1) every token
  carries `copies_same_card` / `copies_same_state` (log-scaled counts of identical
  cards and of identical-state cards — tokens are never merged, each copy stays
  pointer-addressable); (2) each side's summary is the attention pool **concatenated
  with a plain sum** of its tokens' representations (`summary_dim = 2 * d_model`);
  (3) the scalar block carries exact per-side counts (permanents by card type,
  untapped by type, graveyard, exile, stack entries) plus my hand size
  (`rl.model.deck.COUNT_SCALARS_DIM`). Checked in
  `tests/component/encoder/test_l11_counting.py`.
- **`FiLM`** — turns the "theirs" summary into per-layer (gamma, beta)
  trunk modulation.
- **A `GRU`** between trunk and every head, making the critic, fixed-action
  head, and pointer query history-aware (the raw observation is otherwise
  Markov). Its input includes the previous action and — for a pointer pick —
  **which token** was picked (its card identity and feature row), since every
  pointer pick shares one action symbol. Keyed **by seat** (a mirror pairing puts one `SeatAgent` on both
  seats) and cleared **per game**.
- **`DeckNetwork` (`rl/model/deck.py`)** — small trunk + critic + a
  pointer-network action head. Action space = a **fixed table**
  (non-targeting actions: play land, cast X, pass, mana payments, the
  decision buttons, ...; no mulligan rows, the mulligan model owns those)
  union a **pointer-scored** set (attack / assign-blocker / choose-target,
  scored against post-attention tokens). Both halves feed one combined
  softmax. **The fixed table's row order is load-bearing:** the action head
  has one logit per row, so reordering or relabelling rows (even at the same
  length) silently scrambles every saved checkpoint. A hold network's
  `SeatAgent` appends two rows, the hold rows, after the engine's rows, in its
  own copy of the table; the engine's table is unchanged.
  `tests/component/action_space/test_action_table_order.py` pins it; regenerate its snapshot
  only for a deliberate change that retrains the affected decks. The trunk reads the "mine"
  summary (`summary_dim`, plus `memory_dim` for a memory network) and the scalars (for a facts
  network, all but the facts block, which enters through its own projection); FiLM still
  reads the "theirs" summary.
- **Pregame mulligan model (`rl/model/mulligan.py`)** — separate small head
  for every pregame keep/mulligan/bottom decision, reading its own deck's
  `SetTransformer` output over the full hand token set. Holds that encoder
  by plain reference (not a registered child) and runs under
  `torch.no_grad()`, so its own optimizer never steps the
  encoder PPO owns. `SeatAgent` routes pregame decisions to it, everything
  else to `DeckNetwork`. Its heads are value estimates of the whole-game
  reward (Q(keep), Q(mulligan), Q of each bottom pick, and V), each fit to
  the outcome by squared error, decoupled from PPO. It takes the largest Q;
  in training, a random legal choice `EPSILON` (10%) of the time. Until
  2026-12-27 it was REINFORCE with an entropy bonus of 1.0, which held it
  near a coin flip at every land count; the parameters are unchanged, so an
  earlier net loads and plays greedy games exactly as before.

Training is **PPO self-play** (`rl/training/train.py` rollout loop,
`rl/training/ppo.py` update math). Mirror matches pool both seats into one
buffer/update; cross-matchups give each net its own buffer. Rollout
collection parallelizes across worker processes
(`rl/training/rollout_parallel.py`). With `in_flight` above 1
(`collect_rollout_league`, default 1) a worker keeps that many games in
flight (`rl/training/batched.py`): every waiting decision of one network goes
through one forward, each game with its own random streams and its own
agents. Its logits match one game at a time within 1e-5, the P7 rounding
allowance (`batched.Shadow`; `analysis/eval/batched_check.py` checks a
league's real collection). Every other path plays one game at a time. A game keeps the engine's record
(`record_log=[]`) only if one of its agents reads it, a memory or facts network (`SeatAgent.uses_record`);
otherwise it runs exactly as before (`record_log=None`). Each memory transition
carries `(tape, now)` in `RolloutBuffer.memory`: one shared `RecordTape` per
seat-episode, sent once per episode across the worker boundary, from which
`ppo_update` replays each decision's window.

The **league** (`rl/league/league.py`, `rl/league/league_runner.py`) keeps
a rolling window of historical snapshots per deck. Each game resamples an
opponent two-level: a deck (including the training deck itself, for
mirrors), then one of its snapshots or current live weights.

Both levels are **PFSP-weighted** (`LeaguePool.sample_opponent`'s
`pfsp=True` default): `weight = PFSP_FLOOR + (1 - win_rate) ** PFSP_POWER`,
so an opponent currently beating the training deck more gets sampled more,
with a floor so a thoroughly-beaten opponent stays sampleable. A
never-played candidate gets a neutral 0.5 win-rate prior. Win/loss tallies
(`LeaguePool.record_outcome`) persist to
`<league_dir>/<deck>/opponent_stats.json`.

An evicted snapshot is **archived, not deleted**
(`checkpoints/<league>/<deck>/archive/`,
`DEFAULT_MAX_SNAPSHOTS_PER_DECK=32`), so win rate against a much-older self
stays measurable for the life of a run. See **Instrumentation** below.

---

## Training pipeline

All decks share one vocabulary (`checkpoints/vocab.json`, append-only) —
the card index mapping, not learned weights. Run from **`src/`**.

**`run_training_pipeline.py --config PATH [--fresh]`** is the primary way to
train a league end to end: one command trains from wherever
`progress.json` says a league is at to `--config`'s `total_games`/deck,
running the full **validation/** check suite every `checks_cadence_pct` of
the way there (see **Validation checks** below) — no repeated manual
invocation needed.

```
cd src
python run_training_pipeline.py --config ../training_configs/small_league.json [--fresh]
```

`run_league.py` itself remains for `--matchup` training and one-off debug
runs (`--n-iterations`, bypassing auto-sizing):

```
cd src
python run_league.py --n-iterations N --snapshot-every 15 --n-workers 6
```

Every deck trains every iteration against a resampled league opponent. A
deck with no `live.pt` yet starts from a fresh net, encoder included.

**PPO samples whole episodes, not transitions**: the GRU needs each game
replayed from its own start, so the update segments the buffer on `done`
and minibatches over trajectories. `seq_batch_size_start`/
`seq_batch_size_cap` count **episodes**.

Each deck's live net/optimizer persists in
`checkpoints/league/<deck>/live.pt`; snapshots live alongside; a
`session.txt` counter makes runs resumable.

Key flags:
- `--n-workers` — parallel rollout processes (default 6).
- `--collect-in-flight` — games each rollout process keeps in flight (default 1;
  the run config's `collect_in_flight`). See below.
- `--snapshot-every` — iterations between registering a snapshot of every
  deck and checkpointing live nets (default 20).
- `--total-games` (with `--league-config`, e.g.
  `../training_configs/small_league.json`) — auto-sizing target: instead of
  `--n-iterations`, doubles the batch size each invocation until this many
  games/deck have been played.
- `--checkpoint-opponent-rate` — probability a sampled opponent is a frozen
  historical snapshot instead of live weights (default 0.0 without a config;
  `baseline_settings.json` sets 0.15).
- `--pfsp` / `--no-pfsp` — PFSP-weight opponent sampling instead of uniform
  (default True).

`create_training_league`/`checks_cadence_pct`/`checks_games`/`stratify_0land_pct`/`overlap_collect`
are config-only fields (no `run_league.py` flag) — they're read by
`run_training_pipeline.py`, not `run_league.py` itself. See **Validation
checks** below.

`overlap_collect` (default `false`) pipelines the two stages of a round: while
the PPO update for deck *k* runs on the GPU, the workers already collect deck
*k+1*, from the weights as they stood just before update *k* (one update older
than the sequential schedule uses). The cost is that one-update policy lag, off-policy
data for PPO's ratio/clip to absorb; measured, it cost no detectable learning for 24% less
wall time (`docs/PLAN.md` section 5), so `small_league.json` turns it on; the code default stays `false`. A round
is only prefetched across an iteration boundary when no mulligan flush or snapshot
is due there. Needs `n_workers > 1`.

`collect_in_flight` (default `1`, read by both launchers, `--collect-in-flight` on
`run_league.py`) is the number of games each collection worker keeps in flight
(`rl/training/batched.py`, P7): their waiting decisions go through one forward
per network. `1` plays one game at a time, exactly as before. Above 1 it changes
only collection speed and which specific games are played (each game has its own
seeds), not what training sees on average: the networks, rewards, pool and update
are the same, and the logits match one game at a time within 1e-5
(`docs/experiments/2026-12-27_p7_throughput.md`). `--matchup` and `--log` always play
one game at a time.
On this machine (6 cores) 12 workers with 8 games in flight was the fastest
setting for both network kinds, and trained a 5k-games-per-deck run 1.69 times
faster than one game at a time (2026-12-27). The next batch of runs uses it.

`--games-per-iteration` isn't a flag — defaults to `max(1, n_workers)`,
overridable via the run-config's `games_per_iteration`.

PPO knobs (`lr`, `mulligan_lr`, `gamma`, `gae_lambda`, `target_kl`,
`n_epochs`, `adv_norm_floor`, `ent_coef`, `max_token_rows`) come from
`rl.league.league_runner.PPO_DEFAULTS`, overridable per league via a
run-config `"ppo"` object; an unknown key is a hard error.

`ent_coef` defaults to `None` (`rl.training.train.ent_coef_schedule`'s
0.02 -> 0.005 anneal); a float pins it constant instead.

**Default recipe for new small-league runs: `training_configs/small_v2.json`** (its results:
`docs/PLAN.md` section 5):
`games_per_iteration` 96,
`ppo.gamma` 1.0, `ppo.gae_lambda` 0.97, `ppo.max_token_rows` 40000, plus a linear learning-rate decay
2e-4 -> 2e-5 over the run. The decay is not a config key (the stock loop has a flat `ppo.lr`); it is
applied by the launcher, from `src/`:
`python analysis/eval/run_lr_decay.py --config ../training_configs/<config extending small_v2.json>
--lean <ceil(total_games / 96)> --lr-start 2e-4 --lr-end 2e-5 --decay-games <total_games>`
(`run_league.py` semantics: no twin, no in-run checks, `overlap_collect` on). A config extending
`small_v2.json` must not define its own `ppo` object (a child's replaces its parent's: the loader
merges shallowly). `baseline_settings.json`, `PPO_DEFAULTS` and `small_league.json` describe the baseline
recipe (the tests pin them).
The 4x larger iteration changes two things besides the batch: the mulligan net steps every 768
games/deck instead of 192 (`MULLIGAN_UPDATE_EVERY` counts iterations), and there are 4x fewer PPO rounds.

`max_token_rows` defaults to `None`: each PPO minibatch (16 whole episodes by late
training) is replayed in one forward/backward pass, padded to its longest episode, so
peak GPU memory grows with 16 x that episode (a 700-step episode alone reaches ~10 GB
on the default net, and the larger nets do not fit at all). A number (e.g. `40000`)
splits each minibatch's episodes, longest first, into chunks of at most that many
token-rows (episodes x longest episode x widest board), accumulates their gradients
and steps once per minibatch. It is the same update up to floating-point rounding (each
chunk's loss is divided by the whole minibatch's real-step count; episodes never
interact), with peak memory bounded by the budget and about half the padded compute.
Only an episode that alone exceeds the budget is replayed over it, since the recurrent
layer needs it whole.

A memory network's update also replays each decision's record window. Each transition
carries `(tape, now)` (one `RecordTape` per seat-episode); once per update `ppo_update`
computes every step's window from it, and once per chunk it pads that chunk's tapes, embeds
them with gradient (the record encoder and the shared card embedding train), and lets each
step read only its own window through a band mask. On CUDA the memory block runs only on the
efficient attention kernel and raises rather than fall back to the math kernel (about 1.9 GB
a chunk). Measured on a real buffer: the update takes 26-36% longer at minibatch 4 and 35-42%
at 16, with 110-146 MiB more peak GPU memory; a baseline network's update is bit-identical to
before.

An episode shorter than the longest one in its pass is padded by repeating its last step,
and the recurrent layer runs on past the end of the game, so a padded step's probability
ratio means nothing (it can underflow to 0 or overflow to inf). The update pins every
padded step's log-ratio to exactly 0 before exponentiating it (`rl.training.ppo._ratio_terms`),
so no padded step can make the loss, a gradient or the KL estimate non-finite (zeroing a
non-finite value by multiplication gives NaN). Each `ppo` metrics record carries
`max_abs_log_ratio`, the largest |log-ratio| over the update's real steps: a collapse of
one step's probability shows there when no mean moves.

`lr` defaults to `2e-4`. `--device cuda` (or `"device"` in the run config;
falls back to CPU) moves the PPO update — and only the update — to GPU.
Each update ends by releasing PyTorch's CUDA cache (`torch.cuda.empty_cache()`): minibatch shapes vary, so the
cache otherwise fills a 16 GB card with unused blocks, and on Windows the driver then spills into system RAM instead
of reporting out-of-memory, slowing every iteration ~10x until the process restarts.
Collection stays on CPU across `n_workers` processes. Checkpoints are
always written as CPU tensors, so a league can move between CPU/GPU
between sessions with no conversion.

### Reduced parameter surface

Not exposed as CLI flags: `--games-per-iteration` (derived) and the PPO
minibatch ramp (`rl.training.train.batch_size_for_iteration`'s own 4->16
episode defaults).

Kept as real per-run decisions: `--total-games`, `--n-workers`, `--collect-in-flight`,
`--checkpoint-opponent-rate`, `--games`/`--seed`, `--n-iterations` (a debug
escape hatch), `--snapshot-every`/`snapshot_every_games`.

### Instrumentation

Every league session appends to `checkpoints/<league>/metrics.jsonl`, one
JSON line per record:

- `kind: "session_start"` — one header per session: reward function,
  roster, cumulative games/deck, every resolved PPO hyperparameter.
- `kind: "ppo"` — per deck per iteration: `policy_loss`, `value_loss`,
  `entropy`, `explained_variance`, `buffer_size`/`batch_size` side by side
  (so a saturated minibatch ramp is visible), `cumulative_games`.
- `kind: "mulligan"` — per deck per mulligan flush, the value-regression loss/n.

The primary-vs-training-league comparison and the other quality checks don't
append here automatically every session -- they're validation/'s checks, on
their own much coarser cadence. See **Validation checks**. (Archived `metrics.jsonl` files may hold `kind: "vs_history"` lines from a
retired check; `analysis/eval/report_metrics.py` still reads them.)

Every game also gets one `game_over` event (`winner`, `turn_won`, `drawn`) appended
to its own `event_log`.

`python analysis/eval/report_metrics.py <league_dir> [--window N]` prints a
plain-text summary from `metrics.jsonl` — stdlib only. Leads with the
per-record sequence for every win-rate series before pooling (pooling
hides a decline). Five verdicts: `IMPROVING` / `FLAT` / `REGRESSING`
(linear decline) / `PAST PEAK` (below a window this run already reached) /
`SATURATED` (late win rate at or above `evaluation.verdicts.SATURATED_AT`, 0.95).
`PAST PEAK`'s threshold is Šidák-corrected for the number of windows
searched. `FLAT` is annotated with the minimum effect the sample size
could have detected.

### Validation checks

`run_training_pipeline.py` runs the full `validation/` check suite every
`checks_cadence_pct` of `total_games` (default 5%, so ~20 passes over a
full run), `checks_games` games each (default 50, `ctx.games_per_check`) --
a single umbrella covering every mid-run quality/stats question, in one
place, easy to extend (add a module to `validation/`, register it in
`validation/__init__.py`'s `CHECKS` list). A check that raises is logged
and skipped; training itself is never aborted by a bad check.

Six checks today (the last three are the *history checks*, described after the list):
- **`primary_vs_primary_round_robin`** — every training deck plays every
  other, mirrors included, on current live weights. A deck's recorded win
  rate is its record against the *other* decks (mirror games are played and
  listed under `pairings` but excluded from `deck_totals`/`win_rate`); a game nobody won
  (horizon timeout or draw) counts in `games` and in neither side's wins. Its own output file
  (`checkpoints/<league>/checks/primary_vs_primary_round_robin_<N>games.json`)
  embeds every one of those games' full event log (a `"games"` key)
  alongside the aggregate win/loss summary, so that exact file opens
  directly in the webapp's replay viewer — see "Replay viewer" below.
  `write_league_json` strips that key before mirroring into the webapp
  submodule's small, git-committed copy (the stats page never reads it, and a
  full round robin's games can be hundreds of MB). The replay site gets a
  small review set instead: each pairing's first 2 games, written straight
  into the webapp submodule's own `logs/replays/<league>/`
  (`round_robin_review_<N>games.json`, meta `check` `primary_round_robin_review`), so
  it shows up in the replay viewer's file tree automatically. They are the
  very games a 2-game round robin would play on the same seed (a chunk's size
  never changes its first games), so none is played twice. Only each league's
  newest 10 are kept (see "Automatic publishing"). Skipped when `src/webapp`
  isn't a checked-out submodule, or for a league outside `checkpoints/`.
- **`primary_vs_training_round_robin`** — the FULL cross product against an
  independently-trained **training league** -- every primary deck vs every
  training-league deck, not just same-name pairs. A genuinely external
  reference: a shared population-wide blind spot is something an
  independently-evolved population is more likely to expose than any
  opponent drawn from this league's own history. Opt in per league config
  with `"create_training_league": true` (same roster/mechanics as the
  primary league, auto-managed under `checkpoints/<league_name>-training/`).
  When set, `run_training_pipeline.py` trains that twin to a **fixed**
  `TRAINING_LEAGUE_GAMES` (10,000) games/deck first, once, before the
  primary league's own training starts; it is never extended past that cap
  even if the primary's `total_games` later rises -- a stable benchmark
  population, not a moving target. Skipped (logged, not fatal) whenever
  `create_training_league` is unset/false, or until the twin has a
  checkpoint for a given deck.
- **`mulligan_audit`** — % of hands kept vs. mulliganed by land count (0-7),
  from two sources: (1) the SAME games the two round-robin checks above just
  played (primary-controlled seats only, even in a cross-league game) -- not
  a separate batch of its own; and (2) a sculpted-hand probe that loads each
  deck's current live + mulligan weights and queries fixed, seeded synthetic
  hands covering every land count 0-7 on demand, filling in the buckets
  natural self-play rarely or never draws. Both report keep/mulligan rate
  (the probe: its greedy choice's, with the mean gap Q(mulligan) - Q(keep))
  plus an entropy figure, which for a net trained since 2026-12-27 shows only
  its exploration.

**History checks** (`strength_history`, `policy_movement`, `progress_indicator`;
report only -- they never stop or change training). They answer "is the league
still learning?" from the league's archived snapshots (see "Training history"
under "Evaluating agents"). Each cadence point:
- `strength_history` plays each deck's *current* agent against (`own`) its own
  snapshots and (`field`) every other deck's snapshots at the ladder ages
  (`history_ladder`, default 1k, 5k, 10k, 20k, 30k, 40k, 50k, 75k, 100k, 150k, 200k,
  300k, 400k, 500k games/deck, keeping those at least two snapshot intervals
  older than now), `history_checks_games` (100) and `field_checks_games` (40)
  games per cell (the reference anchor's cell, which `progress_indicator` reads,
  gets 4x the games). Metrics: `strength_history` (per deck and anchor) and
  `strength_field` (per opponent deck and anchor).
- `policy_movement` runs a fixed probe suite (`probe_states_dir`, recorded once
  with `python -m evaluation probe record`; `small_league.json` points at `data/probe_states/small_league/`, recorded
  from `small_probe_seed.json`'s league (recorded again on 2026-12-28, after the deviation batch widened the token rows
  from 352 to 354, and on 2026-12-24, after the 2026-12-23 suite stopped loading on the Undercity row); `load_probe`
  refuses a suite recorded on another action table, so an engine change to a deck's table means recording it again,
  and so does a change of the token width, which it doesn't check) through the current policy and its anchors: JS divergence and
  top-1 agreement, entropy, and two scale references (snapshots one interval
  apart; a random net). Skipped without `probe_states_dir`, and for a deck with no probe file. Metrics:
  `policy_movement`, `policy_scale`. A memory or facts network can't be probed this way (a probe state
  carries no game record), nor a hold network (its action head is two rows wider than a probe state's mask): the probe
  raises, and the check logs the error and training goes on.
- `progress_indicator` prints a banner and records `kind=progress_indicator`:
  the pooled score of the current agents against their own ~0.6x-age selves
  (at least 10k games old), and how far the policy has moved from them as a
  fraction of the distance to a random net. IMPROVING = the score's 95%
  interval is above 50%; otherwise CHURNING (policy still moving), STUCK
  (policy frozen), FLAT (no probe) or WARMUP. **The thresholds are provisional**
  (`REF_FRACTION`, `MIN_REF_GAMES`, `MOVING_FRACTION` in
  `evaluation/verdicts.py`, the one shared "is it still improving" rule, which
  `analysis/eval/report_metrics.py` also uses to re-derive the label for every
  tick of a finished run); the numbers behind the label are always
  printed and recorded. `history_checks: false` turns all three off.

Output, at two levels: `checkpoints/<primary_league>/checks/` for
league-wide results (both round robins; a league-wide rollup for the other
two), `checkpoints/<primary_league>/<deck>/checks/` for a single deck's
own results (`mulligan_audit`). Every file is
stamped with the games/deck count at that cadence point
(`<check>_<games>games.json`) and never overwritten, so a whole run's
history stays on disk. Each check also drops a compact per-deck summary
into `metrics.jsonl` (`kind` matching the check's own name above) for
`report_metrics.py`'s existing trend tooling (the review replay is a file in the webapp's
`logs/replays/`, not a metric).

### Run manifest (`rl/league/manifest.py`)

One league directory is one run: its weights, `metrics.jsonl`, `checks/` and
`manifest.json` travel together, so archiving or discarding a run is one
operation. `run_training_pipeline.py` writes the manifest at the start of every
invocation and closes it at the end (a failure to write it never stops training;
it is mirrored to the web app like `progress.json`; the PFSP tallies in each deck's `opponent_stats.json` are mirrored the same way, combined into one file, and shown on the stats page's Training tab under "What did it train against?"). It records the resolved
`config` and the network architecture (`model`: trunk widths, encoder size,
parameter count, a hash of the module structure, vocabulary and action-table
sizes), each with a `*_history` of what a later session replaced -- so a model
change between runs, or mid-run, is explicit -- plus the git commit / branch /
dirty flag per session, the python / torch / CUDA environment, and one `sessions`
entry per invocation (start and end games/deck, argv).

### Metrics reference (`rl/league/metrics.py`)

`checkpoints/<league>/metrics.jsonl` is the one append-only record of a run: one JSON object per line, always with a `kind` and (except `session_start`'s header fields) a `cumulative_games` stamp. `metrics.append` is the only writer (it also mirrors the line to the web app) and `metrics.read` the only reader; `metrics.KINDS` is the schema this section is generated from, and `tests/unit/rl/league/test_metrics.py` fails if code emits an unregistered kind or this list omits one. Training writes `session_start`, `ppo` and `mulligan`; each validation check writes the kind(s) named after it. Readers must use `.get` -- the file is append-only across many schema revisions.

- `session_start` -- league_runner._run_session
  - `session`: session number
  - `reward_fn`: reward function name
  - `roster`: all decks in the pool
  - `train_decks`: decks being trained
  - `n_iterations`: iterations this session
  - `games_per_iteration`: games/deck per iteration
  - `snapshot_every`: iterations between snapshots
  - `checkpoint_rate`: share of games against a frozen snapshot
  - `pfsp`: PFSP opponent sampling
  - `n_workers`: collection workers
  - `horizon`: turn horizon
  - `pfsp_power`: PFSP exponent
  - `stratify_0land_pct`: forced 0-land hand rate
  - `overlap_collect`: collect/update overlapped
  - `collect_in_flight`: games in flight per collection worker (1: one at a time)
  - `lr / mulligan_lr / gamma / gae_lambda / target_kl / n_epochs / adv_norm_floor / ent_coef / max_token_rows`: PPO hyper-parameters in force
  - `seq_batch_size_start / seq_batch_size_cap`: minibatch ramp
- `ppo` -- league_runner._run_session (per deck per iteration)
  - `deck`: deck
  - `games`: games collected
  - `buffer_size`: transitions in the update
  - `batch_size`: episodes per minibatch
  - `salvaged`: transitions salvaged from other decks' games
  - `ent_coef`: entropy coefficient
  - `policy_loss`: last minibatch of the last epoch
  - `value_loss`: last minibatch
  - `entropy`: policy entropy (nats), last minibatch
  - `approx_kl`: k3 estimate, last minibatch (policy going into its step)
  - `clip_fraction`: share of ratios clipped, last minibatch
  - `policy_loss_mean / value_loss_mean / entropy_mean / approx_kl_mean / clip_fraction_mean`: the same five, averaged over every minibatch of every epoch run (weighted by real steps); added 2026-11-12, absent from older lines
  - `max_abs_log_ratio`: largest |log pi_new - log pi_old| over the update's real steps, every minibatch of every epoch run: a policy-collapse alarm that no mean shows (a healthy update is well under 1); added 2026-11-18, absent from older lines
  - `epochs_run`: epochs before target_kl stopped it
  - `explained_variance`: critic fit before the update
  - `adv_std`: raw advantage spread
  - `target_kl`: the early-stop threshold in force
- `mulligan` -- league_runner._run_session (per deck per mulligan flush)
  - `deck`: deck
  - `n`: mulligan decisions in the flush
  - `loss`: value-regression loss
- `mulligan_audit` -- validation.mulligan_audit
  - `deck`: deck or ALL
  - `decisions`: mulligan decisions audited
  - `mulligan_rate`: share mulliganed
  - `by_land_count`: keep/mulligan by land count (natural games)
  - `probe_hands`: share mulliganed (greedy) on synthetic hands of every land count
- `primary_vs_primary_round_robin` -- validation.round_robin_primary
  - `deck`: deck
  - `games`: games vs OTHER decks (mirrors excluded since 2026-11-10; older lines counted each mirror game as a win)
  - `wins`: a game nobody won (timeout or draw) is in games and a win for neither side (before 2026-12-24 it counted as deck b's)
  - `win_rate`
- `primary_vs_training_round_robin` -- validation.round_robin_training
  - `deck`: deck
  - `games`: games vs the independently trained twin league
  - `wins`
  - `win_rate`
  - `mana_burnt_by_deck`: diagnostic, on this kind only
- `strength_history` -- validation.strength_history (own)
  - `deck`: deck
  - `anchor_games`: age (games/deck) of the deck's own snapshot played
  - `games`: games in the cell
  - `score`: current agent's score against that snapshot
- `strength_field` -- validation.strength_history (field)
  - `deck`: OPPONENT deck B
  - `anchor_games`: B's snapshot age
  - `games`: games, pooled over the other decks' current agents
  - `score`: their pooled score against B@age
- `policy_movement` -- validation.policy_movement
  - `deck`: deck
  - `anchor_games`: age of the snapshot compared with
  - `js`: mean Jensen-Shannon divergence, current vs that snapshot, on the probe suite (nats)
  - `top1`: share of probe decisions with the same favourite action
- `policy_scale` -- validation.policy_movement
  - `deck`: deck
  - `entropy`: current policy entropy on the probe suite
  - `adjacent_js`: JS between the newest two snapshots (one interval apart)
  - `random_js`: JS between a random net and the current policy
- `progress_indicator` -- validation.progress_indicator
  - `deck`: ALL
  - `label`: IMPROVING / CHURNING / STUCK / FLAT / WARMUP (provisional thresholds)
  - `score`: pooled score of current vs ~0.6x-age selves
  - `lo / hi`: 95% interval
  - `games`: games behind the score
  - `policy_ratio`: policy distance as a fraction of the random distance
- `vs_history` -- (retired 2026-11-10; legacy records only)
  - `deck`: deck
  - `label`: archive_oldest | active_oldest
  - `snapshot_id`
  - `games`
  - `live_wins`
  - `win_rate`

### Evaluating agents (`src/evaluation/`, `python -m evaluation`)

`validation/` checks one league inside its own directory. `evaluation/` answers
the cross-directory questions instead -- is arm L1 as strong as arm S? is today's
`elves` better than last month's? -- because an agent is just a deck plus the
directory its `live.pt`/`mulligan.pt` sit in.

Two arms head to head at matched snapshot ids, pooled over decks, is
`analysis/eval/compare_arms.py`. Other designs are a few lines over the library
(`from evaluation import AgentRef, gauntlet, play_matchups`): `gauntlet`
(subjects against a field), `head_to_head` (one deck from two directories),
`round_robin` (every pair from one directory, mirrors included) and `cross`.
Play is greedy by default (`greedy=False` samples from the policy), an executor
spreads it over processes (results never depend on the worker count), and a
game's starting player is a per-game coin flip, so neither side is
systematically on the play. Every score is `wins + 0.5 * timeouts` over games,
with a Wilson 95% interval (`evaluation.stats`). Each chunk's seed depends only
on the seed, the two deck names and the chunk index -- not on the directories --
so variants of one deck face identical deals against the same opponent (a paired
comparison), and `stats.diff_interval` puts a 95% interval on their difference.

**Training history.** Every snapshot a deck ever took is kept (the active window
plus `archive/`), one per `snapshot_every * games_per_iteration` games per deck
(192 for every league in `training_configs/`), so a finished run can be evaluated at any earlier age
with no extra storage: an `AgentRef` takes an optional `snapshot` id, and
`evaluation.history` maps ids to games trained (`(id + 1) * 192`, checked
against `progress.json`). Two sweeps build on it (run from `src/`):

```
python -m evaluation history matrix --league DIR --games 100   # each age vs every older age
python -m evaluation history field  --league DIR --games 40    # final agents vs every deck's history
python -m evaluation probe record --league DIR --probes PROBES_DIR
python -m evaluation probe run    --league DIR --probes PROBES_DIR --out probe.json
```

`matrix` reads as a steady-improvement curve: the newer agent's score against
ever-older selves, and a plateau is rows that stop changing. `field` plays each
deck's final agent against every deck's agent at each age, so a column's fall
with age is that deck's improvement as seen by a fixed yardstick. The probe is
not a strength measure: `record` plays fixed-seed reference games and stores the
network inputs at each decision, and `run` replays those games through each
checkpoint (the recorded actions fed back in, so the GRU sees the same history)
and compares the action distributions it gives at the mid-game decisions
(turn >= 5, >= 6 permanents, >= 3 legal actions). Read its distances against the
two scale lines it prints: snapshots one interval apart (a normal step) and a
randomly initialised net (unrelated policies). A flat strength curve with a
still-moving policy is churning; with a frozen one, stuck.

### Direct matchup (no league sampling)

```
python run_league.py --matchup DECK_A DECK_B [--games 50] [--log path/to/games.json]
```

Runs a fixed pairing between two named decks, still updating and
checkpointing both. `--log` captures the event log for every game as one
JSON file (wired only through `--matchup` mode) — the replay viewer's input.

### Rewards & win condition

- **`deploy_reward_v6`** (`rl/rewards.py`): flat **+1.0 win, -1.0 loss or
  no-winner timeout or draw** (`flat_win_loss_reward`), plus a dense mana-burn
  penalty applied to the **winner only**. No efficiency scaling, no
  cleanup-discard penalty — hoarded cards stay visible in game state, so
  the win/loss signal attributes their cost on its own given enough
  training. `mana_burnt_total`/`mana_burnt_this_turn` are diagnostics only,
  fed to no reward. The **mulligan model** trains on its own reward
  (`WIN_REWARD` if the seat won, `LOSS_REWARD` otherwise — symmetric +/-1,
  matching `flat_win_loss_reward`'s scale), accumulated across several
  league iterations per update.

  **Dense mana-burn shaping** (`with_dense_mana_burn_penalty`,
  `refund_on_loss=True`): a per-transition penalty for mana burnt at a
  phase boundary (rule 500.5), read from a **per-pip attributed** subset of
  the total (`mana_pool_single_pip` tracks pips from a "single-pip" mana
  event — exactly 1 symbol produced). A plain land or Llanowar Elves
  qualifies; Rakdos Carnarium/Utopia Sprawl's bonus (2+ symbols per tap)
  never does; a Tron land qualifies only while not all three Tron types are
  controlled; a mana filter's output (Conduit Pylons) is always untagged.
  Spending a pip consumes an untagged pip of that colour first, so burst
  mana's own unavoidable excess absorbs blame ahead of an avoidable tap.

  `Phase.END` runs a real end-step priority round (513) first, sweeps mana
  at an explicit sub-boundary, then runs cleanup, so mana floated during
  the forced hand-size discard is charged correctly. `in_cleanup` is the
  only thing distinguishing the end step from cleanup (they share
  `Phase.END`), but nothing in the engine reads it now: mana abilities are
  legal in the cleanup portion only to pay for something cast in it (a
  discarded Madness card's trigger gives a priority round, 514.3a), because
  speculative floating is legal only in the active player's own main phase
  (D-75, an owner-authorized simplification).

  Charged to the winner only (`refund_on_loss=True`) — charging both bands
  would reward losing passively over losing while trying. Implemented as a
  **deferral, not a terminal refund** (`train.py`'s `deferred_charges`):
  charges are computed per-tap as they happen, held for the whole game, and
  applied at the terminal flush only on a win — a terminal refund wouldn't
  be equivalent under GAE, which discounts a refund back through time far
  less accurately than crediting it at the step it happened.

  Curve (`mana_burn_c=2.9`, `p=4.0`, `mana_burn_weight=0.5`,
  `game_penalty_cap=1.5`): per-turn charge by pips burnt —
  `1->0.007`, `2->0.092`, `3->0.267`, `4->0.392`, `5->0.449`, asymptoting
  toward `0.5`. Worst-case win = `1.0 - 1.5 = -0.5`; every loss = `-1.0`
  exactly — only the win-vs-loss ordering matters, so a sloppy win scoring
  negative is fine.
- **Win condition**: the engine's real one — life total hitting 0, or
  decking out. No separate termination heuristic. The game ends as soon as the effect
  that took a life total to 0 has finished (no further decision is asked of either
  player, no further stack item resolves — D-73, an owner-authorized simplification of the
  real state-based-action timing). A combat damage step is one such effect: all of its damage
  and lifelink gains are applied before the check (510.2). If one effect takes both players to 0 it is a
  **draw** (`winner` None, `drawn` True), which downstream is a no-winner game like a
  horizon timeout: reward -1 for each seat, excluded from PFSP outcomes and from
  `mulligan_audit`'s after-keep win rate, a tie (0.5) in the `evaluation` scores
  (`Tally.score`: `python -m evaluation`, `strength_history`, `progress_indicator`),
  and a game won by neither side in the two validation round robins' `wins / games`.

---

## Web app (`src/webapp/`)

A React app and the small Flask API behind it: a replay viewer that steps through a logged game's board state one
event at a time (from the same event-log JSON `--log` writes), a validation-stats dashboard for what training
exports, and the training-methodology explainer. Training runs launch via `run_league.py` directly — this app has no
training-launch surface.

**A git submodule**, not a tracked directory —
[github.com/JensJansen/pauper-sim-replay](https://github.com/JensJansen/pauper-sim-replay).
A plain `git clone` of this repo leaves `src/webapp/` empty; clone with
`--recurse-submodules`, or run `git submodule update --init` after. A
viewer change is a commit in *that* repo, then a second commit here
bumping the pinned submodule SHA.

```
cd src/webapp/frontend && npm ci && npm run build   # once, and after frontend changes
cd ..
python app.py          # http://127.0.0.1:5000 -- localhost only, no auth
```

`--log` output needs to land inside the submodule's own checkout for the
server-side log browser to find it (`logs/replays/` resolves relative to
`src/webapp/` -- a sibling `logs/validation/` holds mirrored validation
metrics instead, see `src/webapp_publish/mirror.py`), e.g. from `src/`:
```
python run_league.py --matchup deck_a deck_b --log webapp/logs/replays/<run-name>/event_log.json
```

### Automatic publishing (`src/webapp_publish/sync.py`)

Every validation cadence tick (`checks_cadence_pct`), once the checks have run,
`run_training_pipeline.py` starts `webapp_publish.sync.sync_async(...)` on a background
thread (training doesn't wait; the final sync still completes before the process
exits). It never raises -- a git or network problem is printed and retried at the
next tick. It does nothing if `src/webapp` isn't a checked-out submodule, and no
test can reach it (`tests/conftest.py` stubs it; `tests/integration/scripts/test_webapp_sync.py`
drives it against throwaway git repos).

1. **Prune.** A *set* is one tick for one league: its entry in every
   `checks/<check>.jsonl` (league-level and per-deck) plus its replay
   `logs/replays/<league>/round_robin_review_<N>games.json`. Each league keeps its
   **newest 10 sets** (by game count, not file time); older ones are removed from
   the webapp copy only -- `checkpoints/` keeps everything and git history keeps
   whatever was ever committed. **`metrics.jsonl` and `progress.json` are never
   pruned** (the full training curves). Hand-made replays in `logs/replays/` are
   never touched. Legacy flat replays (`<league>_round_robin_review_<N>games.json`)
   are moved into their league folder the first time it runs.
2. **Commit + push, data only.** It commits `logs/replays/` and each
   `logs/validation/<league>/` to the replay repo's `main` and pushes -- never
   viewer code, never `logs/validation/README.md`, so a half-finished edit in the
   submodule is never published. If the submodule is detached it checks out
   `main`. Normal case is a plain push; only if the push is rejected (someone else
   pushed) it rebases onto `origin/main` (`--autostash`, so uncommitted edits
   survive). A rebase conflict is aborted and reported -- never forced -- and the
   data is retried next tick.
   Each replay also gets a `<replay>.json.gameindex` sidecar (byte range and labels
   per game; built here before the commit, pruned with its replay) so the viewer
   can read one game without parsing the whole file.
3. **Bump the pointer.** If the replay repo's head moved, it makes a **local**
   commit in *this* repo touching only `src/webapp`, on whatever branch is checked
   out. That commit is not pushed (`webapp_sync.PUSH_PARENT`), so this never
   pushes unrelated unpushed work.

Every push to the replay repo redeploys the public Render site. `.gitmodules`
records `branch = main` for the submodule, so `git submodule update --remote`
follows it. Writes into `logs/validation/` and the sync's `git add` share one lock
(`webapp_mirror.WRITE_LOCK`), so a commit never captures a half-written line.

### Game replay viewer (`/replay`)

Retroactive viewing of an already-completed `--log` file only (no live
game viewing).

- `replay_engine.py`'s `GameReducer` folds the raw event-log JSON directly
  into one board-state snapshot per event (name-based zone identity, DFC
  face reverts, aura-orphan handling, same-phase-recast identity) — no
  intermediate replay format.
- A hamburger drawer holds an expanding league → replay file → game tree over the board; any number of nodes can be
  open and the tree keeps its state while the drawer closes. A log is never sent whole: the file list is
  `GET /api/replay/runs`, a file's game list comes from its index, and one game is read server-side
  (`GET /api/replay/runs/<name>/games[/<i>]`). A replay is ~30 MB, one game ~200 KB. The list covers every `*.json`
  under the submodule's own `logs/replays/` (grouped by league and newest game count first, since a git checkout
  makes file times meaningless) -- a sibling `logs/validation/` holds unrelated validation metrics for the stats page
  and is never scanned here; `app_public.py` has the same routes against its own `logs/replays/`. Games are labeled
  from `deck_a`/`deck_b` fields; older logs fall back to a file-level label. There is no local-file upload: a check
  output such as `primary_vs_primary_round_robin`'s own file (which embeds a `"games"` key, see "Validation checks"
  above) can be copied into `logs/replays/` to browse it.
- Both hands and the stack are always fully visible — this is post-hoc
  review, not live play.
- Card art is hotlinked from Scryfall by name (no local cache).
- Layout: both players' hands in their own box, three battlefield rows each (creatures, other permanents, lands)
  mirrored around the middle, a stats panel per player (life, hand/library counts, mana pool, graveyard and exile
  piles that open into a hover flyout). Tapped permanents render rotated 90°; auras and equipment tuck behind the
  permanent they attach to. Every card enlarges on hover.
- One shared stack (top first), each entry tinted by its controller's seat color, sits in the center strip.
- The center strip also shows the deciding player's candidate actions by post-mask probability (chosen one marked,
  value estimate beside it); it is dimmed and labelled when the current event isn't a decision, and flags a pick
  that wasn't the policy's most likely option. Opt-in instrumentation (`decision_weights` event), logged only when
  `state.event_log is not None` and the decision has >1 legal option — no extra inference call.
- Every mulligan-round draw/reject/bottom-pick is its own step, not netted
  into one summary (owner directive).
- **Library count is a simplified approximation** (owner-authorized):
  assumes a real 60-card deck, decrements once per card drawn, restores on
  a mulligan take/bottom put-back. Non-draw depletion (search, mill,
  impulse exile, scry-to-graveyard) isn't counted — a rough count, not a
  source of truth.
- Events with no board-visible effect (`priority_flip`, `resolution_begin`
  /`complete`, etc.) still advance the scrubber with a plain label.
- A creature's P/T badge tracks current effective stats (`state_based`'s
  `check_state_based_actions` recomputes them each check), colored red/
  green against the printed `base_power`/`base_toughness` it entered with.
- **`pass` is dropped entirely** (owner-authorized): a pass carries no
  information beyond the stack resolving or the phase advancing, and is
  often a large fraction of a game's step count.
- **A phase with nothing but passes is skipped straight through** to
  whatever phase actually has something happen (`phase_change` is
  buffered until a real event or the next phase-change resolves it).
- `decision_weights` panels are buffered alongside their phase's header
  (owner directive): they fire for any >1-option decision regardless of
  whether the choice was pass, so a merely-considered-and-declined action
  does not defeat the empty-phase collapse above.
- A one-row bar shows the turn, whose turn it is, and clickable phase pills (each jumps to that phase in the current
  turn) next to the step/phase/turn arrows, a scrubber and an event-number box.
- Deferred, not in scope: live re-inference against an arbitrary checkpoint.

### Public hosting (`app_public.py`)

Deploy-only entrypoint with the same routes as `app.py` (the frontend and the API), scoped to files already committed to the public
repo's own `logs/replays/` (deliberately not gitignored there). `replay_engine.py`
has no imports beyond the stdlib.

Hosting is driven from the
[pauper-sim-replay](https://github.com/JensJansen/pauper-sim-replay) repo
directly — its own `render.yaml` builds the frontend and deploys `app_public.py` as a Render
free-tier service off `requirements-public.txt` (`flask` + `gunicorn`),
independent of this repo's CUDA-pinned `requirements.txt`. A push here
bumps the pinned submodule commit; Render only redeploys on a push to the
other repo.

---

## Setup

```
git clone --recursive <repo>        # or, in an existing clone: git submodule update --init
pip install -r requirements.txt      # includes `-e ./engine` (the rules engine submodule)
```

`requirements.txt` pins a CUDA (cu128) PyTorch build plus `numpy`.
**Training defaults to CPU and needs no GPU** — the pinned wheel just keeps
pip from silently swapping to a CPU-only build on a machine that has one,
and is what `--device cuda` needs. The replay converter additionally needs
`grpcio-tools`. The web app (`src/webapp/`, a submodule) has its own
dependencies: `flask` (Python) and Node/npm for the frontend build. After pulling a commit that bumps the `engine` pointer, run `git submodule update` so
`engine/` matches (the editable install follows the checkout).

---

## Tests

Three tiers, each a folder under `tests/`: **unit** (one card/function/rule; mirrors `src/`), **component** (a subsystem
stress-tested against its contract over real games: today `encoder`, `action_space`, `training`, `agent_pipeline`, `validation`) and
**integration** (components wired together, the pipeline scripts). `pyproject.toml` puts `src/` and `tests/` on the path,
so everything runs from the repo root. **The rules engine's own tests** (every card, the turn loop, mana, and the whole
action-space suite against an independent oracle) live in the `engine/` submodule and run from there
(`cd engine && pytest tests/unit`); this repo keeps only the tests about the policy stack and its contract with the
engine (`tests/component/action_space/`: the row-order pin and the pointer-identity contract).

```
pip install -r requirements.txt   # pytest included
pytest tests/unit                  # ~2 min; -m "not deviation" leaves out the tests that fail by design
pytest tests/component/encoder     # one component (~3 min)
pytest tests/component             # every component (~6 min)
pytest tests/integration           # ~3 min
pytest tests                       # everything, ~12 min
python tests/support/mutation_sweep.py encoder   # plant deliberate bugs, report any the suite misses
python tests/support/mutation_sweep.py agent_pipeline   # same for the training/league/evaluation pipeline (85 planted bugs)
```

Budgets: a single component under 1 hour, the whole suite under 12. There is no nightly tier. Policies (golden pins
needing owner sign-off, jointly maintained planted-bug lists) and how to build a component suite are in
[`tests/README.md`](tests/README.md); each component documents its own contract and gaps (e.g.
[`tests/component/encoder/README.md`](tests/component/encoder/README.md)). Tests are run by hand, not on push
(owner, 2026-12-24); the linter gates commits (below).

### Lint

`ruff` (config in `pyproject.toml`, installed by `requirements.txt`) checks
`src/` and `tests/`:

```
ruff check src tests               # must report "All checks passed!"
```

The rule set is bug-finding and dead-code rules only (unused imports and
variables, ambiguous names, unclosed files, `assert False`, and the like) —
no formatting rules, so it never asks for churn. Three rules are off on
purpose because their "fix" changes behavior: `B905` (`zip(strict=...)` would
raise where `zip` truncates today), `PLW0108` (`lambda: f()` -> `f` swaps
call-time lookup for definition-time binding, breaking monkeypatching) and
`PLW0603` (the per-process module-global caches are deliberate). `__init__.py`
files may re-export and star-import their submodules. `src/webapp` is its own
repo and is excluded, as is `engine/` (its own ruff config and hooks).

A pre-commit hook (`.githooks/pre-commit`) runs the same `ruff check` and
refuses the commit if it fails. There is no push hook. Git doesn't version hook config, so enable it
once per clone:

```
git config core.hooksPath .githooks
```

---

## Generated artifacts (gitignored)

`checkpoints/` (trained weights) and `logs/` (event logs from `--log` runs)
— regenerable by rerunning training. `checkpoints/vocab.json` alone is
tracked: it is the card index every checkpoint reads its cards with. `.gitignore` also
lists `models/`, `reports/`, `graphify-out/`.

---

## Project status

The engine and DRL architecture are the current, active surface.

- **The DRL pipeline is 2-player only.** The engine tolerates a
  no-opponent (1-player) configuration for isolated card-behavior tests,
  but the token architecture always encodes an opponent seat.
