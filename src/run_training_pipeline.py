"""Single, complete training pipeline: trains a whole league from wherever
progress.json says it's at, to --config's total_games/deck, running the
full validation/ check suite every ~checks_cadence_pct of the way there
(including the final 100% segment that ends the run).

Supersedes manually re-invoking run_league.py session by session: this
script owns the whole loop internally. Chunks are fixed-size (~checks_cadence_pct
of total_games each, clipped on the final chunk), not the old doubling/
shakeout ladder -- there's no more per-invocation judgment call about
sequential-vs-parallel or when to trust a bigger batch, since one process
now runs the entire thing. One ProcessPoolExecutor is created once and
reused for every chunk, same reuse rationale run_league.py's own docstring
describes. A validation check that raises is logged and skipped -- see
validation.run_all -- training itself is never aborted by a bad check.

After every tick it also publishes, in a background thread (webapp_publish.sync.sync_async): it commits
the run's data in the src/webapp submodule, pushes it to the replay repo's main, and commits the new
submodule pointer in THIS repo, on whatever branch is checked out (not pushed). It is a no-op when the
submodule isn't checked out. analysis/eval/run_lr_decay.py --lean skips the pipeline, and with it all of this.

Config (--config, e.g. training_configs/small_league.json): the same schema
run_league.py reads (run-mechanics + league identity, "extends"-composable
via config_loader), plus create_training_league (bool, default False),
checks_cadence_pct (default 5), checks_games (default 50), and the history
checks' knobs (validation.strength_history / policy_movement / progress_indicator):
history_checks (default true; false skips all three), history_checks_games (games per
current-vs-own-snapshot cell, default 100),
field_checks_games (per current-vs-other-deck-snapshot cell, default 40),
history_ladder (anchor ages in games/deck; default validation.strength_history.DEFAULT_LADDER),
encoder (SetTransformer kwargs d_model / n_layers / dim_feedforward, and the memory arm's memory / memory_events /
memory_kinds, for FRESH decks; default is the 64/2/128 encoder without memory; a resumed deck keeps the shape and memory
settings of its own live.pt; trunk widths: trunk_hidden),
probe_states_dir (repo-relative directory of recorded probe suites; unset skips policy_movement).
--matchup training and one-off debug runs still go through run_league.py
directly -- this script is league training only.

create_training_league: if True, an independently-trained twin population
(same roster/mechanics, different nondeterministic trajectory -- see
validation.round_robin_training's own docstring for why that's useful)
is trained under checkpoints/<league_name>-training/ to a FIXED
TRAINING_LEAGUE_GAMES games/deck before this league's own training starts,
unless it's already there. It is never extended past that cap, even if this
league's own total_games later rises -- a stable benchmark, not a moving
target. No validation checks run during the twin's own build; nothing
consumes them until it has weights to be compared against.

Usage:
  python run_training_pipeline.py --config ../training_configs/small_league.json [--fresh]
"""
import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext

from config_loader import load_config
from repo_paths import CHECKPOINTS_DIR, REPO_ROOT
from rl.league import manifest
from rl.league.league import PFSP_POWER
from rl.league.league_runner import TRUNK_HIDDEN, _load_progress, _run_session, advance_progress, build_deck_net
from rl.roster import build_pool
from run_league import _resolve_device
from webapp_publish import sync as webapp_sync
from validation import ValidationContext, run_all

# Fixed regardless of the primary league's own total_games -- see
# create_training_league in the module docstring.
TRAINING_LEAGUE_GAMES = 10000


def _build_arg_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, metavar="PATH",
                    help="A league config (run_league.py's own schema, extends-composable) -- see "
                         "training_configs/small_league.json. Everything about this run is config-driven; "
                         "there is deliberately no other flag besides --fresh.")
    ap.add_argument("--fresh", action="store_true",
                    help="Wipe this league's entire checkpoint tree (live.pt/mulligan.pt/snapshots/archive/"
                         "progress.json/metrics.jsonl/checks/, everything) plus the shared vocab.json, so "
                         "every deck starts genuinely fresh. Destructive -- does not touch a training "
                         "league's own checkpoints, only this run's own primary league dir.")
    return ap


def _resolve_options(cfg):
    """Every value here is config-driven (see module docstring), resolved
    with the same fallback defaults main() would otherwise apply inline.
    Split out so the cadence/games-per-chunk arithmetic is testable without
    build_pool() or a real device -- device is returned unvalidated (a bare
    string); main() runs it through _resolve_device (a real CUDA check)
    separately."""
    league_name = cfg.get("league_name")
    assert league_name, "config has no league_name"
    total_games = cfg.get("total_games")
    assert total_games, "config has no total_games"

    n_workers = cfg.get("n_workers", 6)
    games_per_iteration = cfg.get("games_per_iteration") or max(1, n_workers)
    checks_cadence_pct = cfg.get("checks_cadence_pct", 5)
    checkpoint_rate = cfg.get("checkpoint_opponent_rate", 0.0)
    stratify_0land_pct = cfg.get("stratify_0land_pct", 0.0)
    overlap_collect = bool(cfg.get("overlap_collect", False))
    collect_in_flight = cfg.get("collect_in_flight", 1)  # games in flight per collection worker (P7); 1 = one at a time
    create_training_league = bool(cfg.get("create_training_league", False))
    if stratify_0land_pct > 0 and checkpoint_rate <= 0:
        # stratify only ever fires against a frozen-snapshot opponent (see
        # collect_rollout_league's own docstring) -- sample_opponent
        # (rl.league.league) can only return one when rng.random() <
        # checkpoint_rate, so at checkpoint_rate<=0 that branch is dead and
        # this config's stratify_0land_pct would silently never activate.
        print(f"Warning: stratify_0land_pct={stratify_0land_pct} is set but checkpoint_opponent_rate is "
              f"{checkpoint_rate} -- stratify only fires against a frozen-snapshot opponent, so it will "
              f"never activate at this rate.")

    return {
        "league_name": league_name,
        "total_games": total_games,
        "roster": cfg.get("roster"),
        "create_training_league": create_training_league,
        "training_league_name": f"{league_name}-training" if create_training_league else None,
        "checks_cadence_pct": checks_cadence_pct,
        "checks_games": cfg.get("checks_games", 50),
        "history_checks": bool(cfg.get("history_checks", True)),
        "history_games": cfg.get("history_checks_games", 100),
        "field_games": cfg.get("field_checks_games", 40),
        "history_ladder": tuple(cfg["history_ladder"]) if cfg.get("history_ladder") else None,
        "probe_states_dir": str(REPO_ROOT / cfg["probe_states_dir"]) if cfg.get("probe_states_dir") else None,
        "n_workers": n_workers,
        "games_per_iteration": games_per_iteration,
        "snapshot_every": max(1, cfg.get("snapshot_every_games", 200) // games_per_iteration),
        "checkpoint_rate": checkpoint_rate,
        "stratify_0land_pct": stratify_0land_pct,
        "overlap_collect": overlap_collect,
        "collect_in_flight": collect_in_flight,
        "pfsp": cfg.get("pfsp", True),
        "pfsp_power": cfg.get("pfsp_power", PFSP_POWER),
        "device": cfg.get("device", "cpu"),
        "trunk_hidden": tuple(cfg.get("trunk_hidden", TRUNK_HIDDEN)),
        # SetTransformer kwargs, memory keys included, for FRESH decks only (None = default 64-wide, 2 layers, no memory)
        "encoder": cfg.get("encoder"),
        "ppo_hparams": cfg.get("ppo"),
        "seed": cfg.get("seed"),
        "cadence_games": max(1, round(total_games * checks_cadence_pct / 100)),
    }


def _train_to(league_dir, target_games, opts, executor, device, on_chunk=None, chunk_games=None):
    """Runs cadence-sized chunks (persisting progress after each, so a kill
    mid-run resumes rather than restarting) until league_dir reaches
    target_games/deck. on_chunk(new_progress), if given, runs after every
    chunk -- the primary league's validation cadence; the training league's
    own build has nothing to consume it and passes None.

    chunk_games: chunk size in games/deck, default opts["cadence_games"]
    (sized off the PRIMARY league's own total_games). Pass an explicit value
    when target_games isn't the primary's total_games -- e.g. the training
    league's fixed TRAINING_LEAGUE_GAMES cap -- so a kill mid-build still
    resumes from a recent chunk instead of one single session covering the
    whole cap (opts["cadence_games"] can exceed a smaller target_games)."""
    chunk_games = chunk_games if chunk_games is not None else opts["cadence_games"]
    while True:
        progress = _load_progress(str(league_dir))
        remaining = target_games - progress["cumulative_games_per_deck"]
        if remaining <= 0:
            return progress
        chunk = min(chunk_games, remaining)
        n_iterations = max(1, chunk // opts["games_per_iteration"])

        _run_session(n_iterations, opts["games_per_iteration"], opts["snapshot_every"], executor,
                    opts["n_workers"], league_dir=str(league_dir), seed=opts["seed"], roster=opts["roster"],
                    pfsp=opts["pfsp"], checkpoint_rate=opts["checkpoint_rate"],
                    cumulative_games=progress["cumulative_games_per_deck"], ppo_hparams=opts["ppo_hparams"],
                    pfsp_power=opts["pfsp_power"], trunk_hidden=opts["trunk_hidden"], device=device,
                    stratify_0land_pct=opts["stratify_0land_pct"], overlap_collect=opts["overlap_collect"],
                    encoder=opts["encoder"], collect_in_flight=opts["collect_in_flight"])

        # auto_sizing=False: fixed cadence-sized chunks, not the doubling
        # ladder -- last_batch_size is meaningless here and left untouched.
        advance_progress(str(league_dir), n_iterations, opts["games_per_iteration"], auto_sizing=False,
                         session_start_games=progress["cumulative_games_per_deck"])

        new_progress = _load_progress(str(league_dir))
        if on_chunk is not None:
            on_chunk(new_progress)


def _wipe(league_dir):
    if league_dir.exists():
        print(f"--fresh: wiping {league_dir}")
        shutil.rmtree(league_dir)
    vocab_path = CHECKPOINTS_DIR / "vocab.json"
    if vocab_path.exists():
        print(f"--fresh: wiping {vocab_path}")
        vocab_path.unlink()


def main():
    args = _build_arg_parser().parse_args()
    opts = _resolve_options(load_config(args.config))
    league_dir = CHECKPOINTS_DIR / opts["league_name"]

    if args.fresh:
        _wipe(league_dir)

    device = _resolve_device(opts["device"])
    decklists, vocab, deck_ctxs, fixed_tables = build_pool()
    train_decks = list(opts["roster"]) if opts["roster"] is not None else sorted(decklists)

    print(f"training pipeline: league={opts['league_name']!r} total_games={opts['total_games']} "
          f"checks_cadence_pct={opts['checks_cadence_pct']} (~{opts['cadence_games']} games/deck/chunk) "
          f"checks_games={opts['checks_games']} training_league={opts['training_league_name']!r} "
          f"device={device} n_workers={opts['n_workers']}")

    try:  # the run manifest is a record, never a reason not to train
        example = train_decks[0]
        manifest.start_session(
            str(league_dir), opts,
            manifest.model_info(build_deck_net(vocab.size, len(fixed_tables[example]), opts["trunk_hidden"], opts["encoder"]),
                                vocab.size, opts["trunk_hidden"], {d: len(fixed_tables[d]) for d in train_decks}),
            _load_progress(str(league_dir))["cumulative_games_per_deck"], REPO_ROOT)
    except Exception as e:  # noqa: BLE001
        print(f"manifest: not written ({type(e).__name__}: {e})", flush=True)

    executor_cm = ProcessPoolExecutor(max_workers=opts["n_workers"]) if opts["n_workers"] > 1 else nullcontext(None)
    with executor_cm as executor:
        if opts["create_training_league"]:
            training_league_dir = CHECKPOINTS_DIR / opts["training_league_name"]
            twin_progress = _load_progress(str(training_league_dir))
            if twin_progress["cumulative_games_per_deck"] >= TRAINING_LEAGUE_GAMES:
                print(f"training league {opts['training_league_name']!r} already at "
                      f"{twin_progress['cumulative_games_per_deck']}/{TRAINING_LEAGUE_GAMES} games/deck -- "
                      f"fixed, not extending")
            else:
                print(f"training league {opts['training_league_name']!r}: "
                      f"{twin_progress['cumulative_games_per_deck']}/{TRAINING_LEAGUE_GAMES} games/deck -- "
                      f"training to its fixed cap first (no validation checks)", flush=True)
                twin_chunk_games = max(1, round(TRAINING_LEAGUE_GAMES * opts["checks_cadence_pct"] / 100))
                _train_to(training_league_dir, TRAINING_LEAGUE_GAMES, opts, executor, device,
                         chunk_games=twin_chunk_games)

        def _validate(new_progress):
            print(f"=== cadence checkpoint: {new_progress['cumulative_games_per_deck']}/{opts['total_games']} "
                  f"games/deck -- running validation checks ===", flush=True)
            ctx = ValidationContext(
                primary_league_name=opts["league_name"], train_decks=train_decks, decklists=decklists, vocab=vocab,
                deck_ctxs=deck_ctxs, fixed_tables=fixed_tables, games_per_check=opts["checks_games"],
                seed=opts["seed"], cumulative_games=new_progress["cumulative_games_per_deck"],
                training_league_name=opts["training_league_name"],
                # Same pool _train_to just used for training collection -- provably idle for the
                # whole duration of run_all, since it only runs between training chunks, never
                # concurrently with one. Checks reuse opts["n_workers"], the same knob training uses.
                executor=executor, n_workers=opts["n_workers"],
                games_per_snapshot=(opts["snapshot_every"] * opts["games_per_iteration"]
                                    if opts["history_checks"] else None),  # None: the three history checks skip themselves
                history_ladder=opts["history_ladder"], history_games=opts["history_games"],
                field_games=opts["field_games"], probe_states_dir=opts["probe_states_dir"],
            )
            run_all(ctx)
            # Prune each league to its newest 10 sets, commit + push the data to the replay
            # repo, bump the submodule pointer -- background thread, never raises
            # (see webapp_publish/sync.py). No-op when the submodule isn't checked out.
            webapp_sync.sync_async(f"{opts['league_name']} through "
                                   f"{new_progress['cumulative_games_per_deck']} games/deck")

        _train_to(league_dir, opts["total_games"], opts, executor, device, on_chunk=_validate)

    final_games = _load_progress(str(league_dir))["cumulative_games_per_deck"]
    try:
        manifest.finish_session(str(league_dir), final_games)
    except Exception as e:  # noqa: BLE001
        print(f"manifest: not finalised ({type(e).__name__}: {e})", flush=True)
    print(f"training pipeline done: {opts['league_name']!r} reached {final_games}/{opts['total_games']} games/deck")


if __name__ == "__main__":
    main()
