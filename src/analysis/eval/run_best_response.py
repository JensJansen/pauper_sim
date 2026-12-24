"""Best-response diagnostic: how much better than the league's own agent for DECK can a learner get against the
league's FROZEN final field?

Copies <source league>'s live nets into checkpoints/<out>/ and trains a DECK agent (net + mulligan net) against them
only: the other decks never update, so every opponent is a frozen final net. Same run mechanics as the source league
(ppo hyper-parameters, games_per_iteration, n_workers) taken from the source league's config. Two modes:

  default    A from-scratch DECK agent, against every deck but DECK copied (no snapshots, no history).
             checkpoint_opponent_rate is 0, so DECK's own mirror opponent is the fresh agent itself. Every snapshot of
             it is kept (the config's cadence), so strength-vs-age against the frozen field can be read afterwards. It
             trains at the config's flat ppo.lr: the v2 recipe's lr decay lives in run_lr_decay.py and is not applied
             here.
  --exploit  P4's exploitability measurement (docs/PLAN.md section 4, item 4). Every deck is copied, and the learner
             starts as the source's own DECK agent: its weights, Adam state and games trained, so the entropy and
             batch-size schedules carry on where it stopped. Only the learning rate is reset, to a flat --lr through
             run_lr_decay.install: a resumed Adam keeps its saved rate, which a decayed run ends near 2e-5. Its mirror
             opponent is that agent frozen: the one snapshot in DECK's pool, drawn in every mirror game (checkpoint
             rate 1). Opponents are drawn uniformly, not by PFSP, as check_best_response.py --exploit weighs them. The
             learner takes no snapshots, which would join that pool; every --age-every games its weights are kept
             under <out>/ages/<games>/DECK/ instead, where evaluation can load them and the pool never looks.

Read either with check_best_response.py, which sets the learner beside the source league's own DECK agent against
the same field.

Not a faithful reproduction of the league's training conditions: the field does not adapt to the learner. That is
the point -- a fixed field isolates "can this deck be played better".

Usage:
  python analysis/eval/run_best_response.py --deck elves [--source small_v2] [--games 50000]
                  [--config ../training_configs/small_v2.json] [--out br_elves]
  python analysis/eval/run_best_response.py --deck elves --exploit [--source small_v2] [--games 19968]
                  [--age-every 2496] [--lr 2e-4] [--config ../training_configs/small_v2.json] [--out xp_small_v2_elves]
"""
import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.eval import run_lr_decay
from config_loader import load_config
from evaluation import play
from repo_paths import CHECKPOINTS_DIR
from rl import checkpoint as ckpt_io
from rl.league.league import PFSP_POWER
from rl.league.league_runner import TRUNK_HIDDEN, _run_session, advance_progress
from run_league import _resolve_device


def _copy_agent(src_dir, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in ("live.pt", "mulligan.pt"):
        shutil.copy2(src_dir / f, dst_dir / f)


def exploit(src, out, deck, roster, games_per_iteration, n_iterations, age_every, executor, n_workers, **session_kw):
    """--exploit's run (see the module docstring): copies every deck of league `src` into `out`, puts `src`'s own
    `deck` agent into `deck`'s pool as its one snapshot, frozen, then trains `deck` on from that agent in sessions of
    `age_every` games, keeping each age under out/ages/<games>/<deck>/."""
    for d in roster:
        _copy_agent(src / d, out / d)
    net, mnet = play._load(str(src), deck)
    ckpt_io.save_snapshot(str(out / deck / "snapshot_0.pt"), net, mnet)
    start = json.loads((src / "progress.json").read_text())["cumulative_games_per_deck"]
    chunk, done = max(1, age_every // games_per_iteration), 0
    while done < n_iterations:
        n, session_start = min(chunk, n_iterations - done), start + done * games_per_iteration
        # snapshot_every 10**9 iterations: never. The cadence counts cumulative games, so a value just past this
        # session's length could still fire.
        _run_session(n, games_per_iteration, 10**9, executor, n_workers, league_dir=out, train_decks=[deck],
                     roster=roster, checkpoint_rate=1.0, pfsp=False, cumulative_games=session_start, **session_kw)
        advance_progress(out, n, games_per_iteration, False, session_start_games=session_start)
        done += n
        _copy_agent(out / deck, out / "ages" / str(done * games_per_iteration) / deck)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deck", required=True)
    ap.add_argument("--source", default="small_v2")
    ap.add_argument("--config", default="../training_configs/small_v2.json")
    ap.add_argument("--games", type=int, default=None,
                    help="games/deck to train the learner (default 50000, or 19968 with --exploit)")
    ap.add_argument("--out", default=None,
                    help="league dir name under checkpoints/ (default br_<deck>, or xp_<source>_<deck> with --exploit)")
    ap.add_argument("--exploit", action="store_true",
                    help="P4: start from the source's own DECK agent, and play the mirror against it frozen")
    ap.add_argument("--age-every", type=int, default=2496, help="--exploit: games/deck between kept ages")
    ap.add_argument("--lr", type=float, default=2e-4, help="--exploit: the learner's flat learning rate")
    args = ap.parse_args()

    cfg = load_config(args.config)
    roster = cfg["roster"]
    assert args.deck in roster, f"{args.deck} not in roster {roster}"
    src = CHECKPOINTS_DIR / args.source
    out = CHECKPOINTS_DIR / (args.out or (f"xp_{args.source}_{args.deck}" if args.exploit else f"br_{args.deck}"))
    assert not out.exists() or not any(out.iterdir()), f"{out} already exists; delete it to rerun"

    gpi = cfg.get("games_per_iteration") or cfg.get("n_workers", 6)
    n_workers = cfg.get("n_workers", 6)
    n_iterations = (args.games or (19968 if args.exploit else 50000)) // gpi
    session_kw = {
        "ppo_hparams": cfg.get("ppo"), "pfsp_power": cfg.get("pfsp_power", PFSP_POWER),
        "trunk_hidden": tuple(cfg.get("trunk_hidden", TRUNK_HIDDEN)),
        "device": _resolve_device(cfg.get("device", "cpu")), "overlap_collect": cfg.get("overlap_collect", False),
    }
    if args.exploit:
        print(f"exploiter: {args.source}'s {args.deck} vs the frozen {args.source} field, its own mirror included "
              f"-> {out}; {n_iterations} iterations x {gpi} games, lr {args.lr}, an age every {args.age_every} games",
              flush=True)
        run_lr_decay.install(out / "progress.json", args.lr, args.lr, 1,
                             Path(__file__).resolve().parents[3] / "logs" / f"lr_{out.name}.jsonl")
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            exploit(src, out, args.deck, roster, gpi, n_iterations, args.age_every, executor, n_workers, **session_kw)
        print("exploiter done", flush=True)
        return

    for d in roster:
        if d != args.deck:
            _copy_agent(src / d, out / d)
    shutil.copy2(src / "session.txt", out / "session.txt") if (src / "session.txt").exists() else None
    snapshot_every = max(1, cfg["snapshot_every_games"] // gpi) if "snapshot_every_games" in cfg else 20
    print(f"best response: {args.deck} fresh vs frozen {args.source} field -> {out}; {n_iterations} iterations x {gpi} games",
          flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        _run_session(n_iterations, gpi, snapshot_every, executor, n_workers, train_decks=[args.deck], roster=roster,
                     league_dir=out, checkpoint_rate=0.0, pfsp=cfg.get("pfsp", True), cumulative_games=0, **session_kw)
    advance_progress(out, n_iterations, gpi, False, session_start_games=0)
    print("best response done", flush=True)


if __name__ == "__main__":
    main()
