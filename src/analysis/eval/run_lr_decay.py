"""Runs the training loop with a learning-rate schedule on the deck nets' optimizers: a linear decay, a warmup, or both.

The training loop has no lr schedule (lr is a flat ppo.lr), and the main pipeline is not to be edited for an
experiment, so this wrapper wraps `rl.league.league_runner.ppo_update` in-process: just before every deck-net PPO
update it sets every param group's lr to lr_at(games, ...), where `games` is the league's cumulative games/deck read
from <league>/progress.json (which the loop advances at every snapshot, so lr is constant within a snapshot interval of
~192 games -- <1% of a 25k decay). The mulligan net's lr is NOT scheduled. Each lr change is appended to
logs/lr_<league>.jsonl.

  lr_at(games) = lr_start -> lr_end, linearly over `decay_games` games starting at `decay_start` (flat before and after),
                 times a warmup factor that rises linearly from `warmup_floor` (0.1) at games = 0 to 1 at `warmup_games`.

Two ways to run it:
  default      the stock run_training_pipeline.py (collection, schedules, validation checks, publishing)
  --lean N     run_league.py for N iterations: training only (no validation tick, nothing published, no twin), with
               overlap_collect on as in the pipeline. What the branch experiments of docs/METHODOLOGY_REVIEW_2026-11.md use.

Usage (from src/): python analysis/eval/run_lr_decay.py --config ../training_configs/small_lrdecay.json
                       [--lr-start 2e-4] [--lr-end 2e-5] [--decay-games 25000] [--decay-start-games 0] [--warmup-games 0]
                       [--lean N_ITERATIONS]
A branch from a league already at G games/deck decays from G with --decay-start-games G (the schedule is keyed on cumulative games).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config_loader import load_config
from rl.league import league_runner
from repo_paths import CHECKPOINTS_DIR


def lr_at(games, lr_start, lr_end, decay_games, decay_start=0, warmup_games=0, warmup_floor=0.1):
    """The learning rate at `games` cumulative games/deck (see the module docstring)."""
    assert decay_games > 0, "decay_games must be positive (use lr_start == lr_end for a constant rate)"
    lr = lr_start + (lr_end - lr_start) * min(1.0, max(0.0, (games - decay_start) / decay_games))
    if warmup_games > 0:
        lr *= warmup_floor + (1.0 - warmup_floor) * min(1.0, max(0.0, games / warmup_games))
    return lr


def install(progress_path, lr_start, lr_end, decay_games, log_path, decay_start=0, warmup_games=0):
    """Replaces league_runner.ppo_update with a wrapper that applies the scheduled lr first."""
    real_update = league_runner.ppo_update
    last = [None]

    def lr_now():
        try:
            games = json.loads(Path(progress_path).read_text())["cumulative_games_per_deck"]
        except (OSError, ValueError, KeyError):
            games = 0
        return games, lr_at(games, lr_start, lr_end, decay_games, decay_start, warmup_games)

    def update(net, optimizer, *args, **kwargs):
        games, lr = lr_now()
        for group in optimizer.param_groups:
            group["lr"] = lr
        if lr != last[0]:
            last[0] = lr
            with open(log_path, "a") as f:
                f.write(json.dumps({"t": time.time(), "cumulative_games": games, "lr": lr}) + "\n")
        return real_update(net, optimizer, *args, **kwargs)

    league_runner.ppo_update = update


def force_overlap_collect():
    """run_league.py does not read overlap_collect from the config (run_training_pipeline.py does): turn it on for a lean run so the
    collect/update overlap matches the pipeline's."""
    import run_league

    real_session = run_league._run_session

    def overlapped(*args, **kwargs):
        kwargs["overlap_collect"] = True
        return real_session(*args, **kwargs)

    run_league._run_session = overlapped
    return run_league


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--lr-start", type=float, default=2e-4)
    ap.add_argument("--lr-end", type=float, default=2e-5)
    ap.add_argument("--decay-games", type=int, default=25000)
    ap.add_argument("--decay-start-games", type=int, default=0)
    ap.add_argument("--warmup-games", type=int, default=0)
    ap.add_argument("--lean", type=int, metavar="N_ITERATIONS", help="run_league.py for N iterations instead of the full pipeline")
    args = ap.parse_args(argv)
    league = load_config(args.config)["league_name"]
    log_path = Path(__file__).resolve().parents[3] / "logs" / f"lr_{league}.jsonl"
    log_path.parent.mkdir(exist_ok=True)
    install(CHECKPOINTS_DIR / league / "progress.json", args.lr_start, args.lr_end, args.decay_games, log_path,
            args.decay_start_games, args.warmup_games)
    if args.lean is not None:
        run_league = force_overlap_collect()
        sys.argv = ["run_league.py", "--run-config", args.config, "--league-config", args.config, "--n-iterations", str(args.lean)]
        run_league.main()
    else:
        import run_training_pipeline

        sys.argv = ["run_training_pipeline.py", "--config", args.config]
        run_training_pipeline.main()


if __name__ == "__main__":
    main()
