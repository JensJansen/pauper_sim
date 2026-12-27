"""G4 of P7 (docs/experiments/2026-12-27_p7_throughput.md): the batched collector computes the same decision function
as the sequential one, over real league collection.

  python analysis/eval/batched_check.py --league small_v2 [--train a,b] [--games 500] [--in-flight 16] [--seed 0]
                                        [--out FILE.json]

--league is a name under checkpoints/ or a path; its decks are those with a live.pt. For each training deck (--train,
default all of them; one per process runs them in parallel), plays --games games of its league collection
as training collects it (its live networks against the league's pool: the mirror, the other decks' live nets, frozen
snapshots at rate 0.15 under PFSP; deploy_reward_v6, sampled) through rl.training.batched.collect_rollout_batched with
shadow mode on: every row of every batched forward is recomputed through the batch-of-1 forward and compared
(batched.Shadow: the mask equal; logits over the legal actions, value and next hidden state within 1e-5; the greedy
choice the same unless the top two logits are within 1e-5). Reports the largest differences, the near ties and the
first violations; exit status 1 if there is any. Read-only (nothing is trained or written but --out); it plays games
in one process, so keep it off a training window (6-core budget)."""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from repo_paths import CHECKPOINTS_DIR


def check(league_dir, decks, train, games, in_flight, seed=0, checkpoint_rate=0.15, pfsp_power=0.5):
    from evaluation import play
    from rl.league import league, league_runner
    from rl.rewards import deploy_reward_v6
    from rl.training import batched
    from rl.training.train import _make_league_pairing

    decklists, _vocab, deck_ctxs, _tables = play._pool()
    loaded = {d: play._load(league_dir, d) for d in decks}
    nets, mulls = {d: n for d, (n, _m) in loaded.items()}, {d: m for d, (_n, m) in loaded.items()}
    shadow = batched.Shadow()
    per_deck = {}
    for deck in train:
        pool = league.LeaguePool(league_dir, decks, pfsp_power=pfsp_power)  # read-only: no outcome is recorded
        pairing = _make_league_pairing(deck, nets, mulls, deck_ctxs, decklists, pool, deploy_reward_v6,
                                       checkpoint_rate=checkpoint_rate, pfsp=True)
        rows, started = shadow.rows, time.time()
        rng = random.Random(seed * 1009 + decks.index(deck))
        batched.collect_rollout_batched(pairing, games, league_runner.HORIZON, rng, in_flight, shadow=shadow)
        per_deck[deck] = {"rows": shadow.rows - rows, "seconds": round(time.time() - started, 1)}
    return {"league": str(league_dir), "decks": decks, "train": train, "games_per_deck": games, "in_flight": in_flight,
            "seed": seed, **shadow.summary(), "per_deck": per_deck}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--league", required=True, help="a name under checkpoints/, or a path")
    ap.add_argument("--train", help="training decks, comma list (default: every deck of the league)")
    ap.add_argument("--games", type=int, default=500, help="games per training deck")
    ap.add_argument("--in-flight", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="write the report here as JSON")
    args = ap.parse_args(argv)
    league_dir = Path(args.league) if os.path.isdir(args.league) else CHECKPOINTS_DIR / args.league
    decks = sorted(d for d in os.listdir(league_dir) if (league_dir / d / "live.pt").exists())
    train = args.train.split(",") if args.train else decks
    assert set(train) <= set(decks), (train, decks)
    report = check(str(league_dir), decks, train, args.games, args.in_flight, args.seed)
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    return 0 if report["problems"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
