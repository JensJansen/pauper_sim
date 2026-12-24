"""Reads a best-response run (run_best_response.py): the learner at a few ages against (1) the source league's
frozen DECK agent head-to-head and (2) the frozen field, next to that same frozen DECK agent against the same field.
Score = (wins + 0.5 ties) / games, greedy play, paired seeds, 95% Wilson intervals.

--exploit reads a run_best_response.py --exploit run (P4): the ages are the ones kept under <run>/ages/, and each line
adds the exploitability, the learner's score minus the frozen agent's own, with the four frozen opponents weighed
equally: the field's decks, and the mirror, where the frozen agent's own score is 50%.

Usage: python analysis/eval/check_best_response.py --deck elves [--source small_v2] [--ages 2000,5000,...]
                                                   [--games 200] [--workers 3] [--exploit] [--run DIR]
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import history
from evaluation.matchups import AgentRef, Matchup, available_decks
from evaluation.play import play_matchups
from evaluation.stats import tally, wilson_interval
from repo_paths import CHECKPOINTS_DIR


def _fmt(results):
    t = tally(results)
    lo, hi = wilson_interval(t)
    return f"{t.score:5.1%} [{lo:5.1%},{hi:5.1%}] n={t.games}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deck", required=True)
    ap.add_argument("--source", default="small_v2")
    ap.add_argument("--ages", default="", help="comma list of games/deck; default: ~5 evenly spaced up to the newest "
                                               "(--exploit: every kept age)")
    ap.add_argument("--live", action="store_true", help="also test the final live net (--exploit: its last age)")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--exploit", action="store_true", help="read a run_best_response.py --exploit run")
    ap.add_argument("--run", default=None,
                    help="the run's league dir under checkpoints/ (default br_<deck>, or xp_<source>_<deck> with --exploit)")
    args = ap.parse_args()
    src = str(CHECKPOINTS_DIR / args.source)
    br = str(CHECKPOINTS_DIR / (args.run or (f"xp_{args.source}_{args.deck}" if args.exploit else f"br_{args.deck}")))
    field = [d for d in available_decks(br) if d != args.deck]
    wanted = [int(a) for a in args.ages.split(",")] if args.ages else []
    if args.exploit:
        ages = sorted(int(a) for a in os.listdir(os.path.join(br, "ages")))
        ages = sorted({min(ages, key=lambda a: abs(a - w)) for w in wanted}) if wanted else ages
        learners = [(f"{a:>6}", AgentRef(args.deck, os.path.join(br, "ages", str(a)), "xp")) for a in ages]
    else:
        ids = history.snapshot_ids(br, args.deck)
        if wanted:
            ids = [min(ids, key=lambda i: abs(history.games_at(i) - a)) for a in wanted]
        else:
            ids = sorted({ids[round(k * (len(ids) - 1) / 5)] for k in range(1, 6)})
        ids = ids + [None] * args.live  # None = the final live net
        learners = [("live" if i is None else f"{history.games_at(i):>6}", AgentRef(args.deck, br, "fresh", snapshot=i))
                    for i in ids]
    frozen = AgentRef(args.deck, src, "frozen")
    pooled_field, pooled_h2h = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        base = play_matchups([Matchup(frozen, AgentRef(f, br)) for f in field], args.games, executor=ex)
        print(f"frozen {args.deck} vs frozen field {field}: {_fmt(base)}")
        for age, learner in learners:
            vs_field = play_matchups([Matchup(learner, AgentRef(f, br)) for f in field], args.games, executor=ex)
            h2h = play_matchups([Matchup(learner, frozen)], args.games * len(field), executor=ex)
            pooled_field += vs_field
            pooled_h2h += h2h
            line = f"{learner.label}@{age} games/deck  vs field {_fmt(vs_field)}  |  head-to-head vs frozen {_fmt(h2h)}"
            if args.exploit:  # each field deck and the mirror weigh the same; the frozen agent's own mirror score is 50%
                xp = (len(field) * (tally(vs_field).score - tally(base).score) + tally(h2h).score - 0.5) / (len(field) + 1)
                line += f"  |  exploitability {xp:+.1%}"
            print(line, flush=True)

        if len(learners) > 1:
            print(f"POOLED over {len(learners)} agents: vs field {_fmt(pooled_field)}  |  head-to-head {_fmt(pooled_h2h)}")


if __name__ == "__main__":
    main()
