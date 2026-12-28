"""Does the facts arm use its facts? Readout 1 of test C (docs/experiments/2026-12-28_injected_facts.md: the plan, its
registered rule and the owner's answers).

  python analysis/eval/facts_sensitivity.py --arms small_c_facts,small_c_facts_b --baselines small_c,small_c_b \\
      --ids 257,258,259 [--games 300] [--workers 12] [--out ../logs/facts_sensitivity_<date>.json]

Run from src/. Each facts run's dmir_terror snapshot plays each baseline's dmir_terror snapshot of the same id, greedy,
seeded as compare_arms seeds its games (play.matchup_seed, play.CHUNK_GAMES chunks; the facts seat is seat 0, as in
memory_probe's games). At every real decision of the facts seat:
- swap: when its two known top cards are named and differ (FactsTracker.top_two), one more forward with the top-card
  indicator moved to the second card (A1's swap, made at the input);
- top, casts, hand (the ablations, reported only): for each non-empty fact block, one more forward with it zeroed.
Each edit records the greedy flip, the KL of the true distribution against the edited one over the legal actions,
and the value's change (edited minus true). The game goes on with the true forward. Reported per arm and pooled over
the arms, each a mean with a 2,000-resample game bootstrap, plus the count of real decisions."""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F

from evaluation import history, play
from repo_paths import CHECKPOINTS_DIR
from rl.decision.agent import DecisionResult, SeatAgent, _forward
from rl.league.league_runner import HORIZON
from rl.model.deck import SCALAR_FEATURE_DIM
from rl.rewards import flat_win_loss_reward
from rl.training.train import _constant_pairing, collect_rollout

DECK = "dmir_terror"
SEED = 0  # play_matchups' default, which compare_arms uses
BLOCKS = ("top", "casts", "hand")  # rl.model.facts' blocks, in order
KINDS = ("swap",) + BLOCKS
RESAMPLES = 2000


def edits(scalar, tracker, vocab):
    """[(kind, edited scalar features)] for one decision's scalars (module docstring)."""
    base, facts, n = scalar[:SCALAR_FEATURE_DIM], scalar[SCALAR_FEATURE_DIM:], vocab.size
    out = []
    pair = tracker.top_two()
    if pair is not None:
        out.append(("swap", base + tracker.vector(vocab, top=pair[1])))
    for k, kind in enumerate(BLOCKS):
        if any(facts[k * n:(k + 1) * n]):
            out.append((kind, base + facts[:k * n] + [0.0] * n + facts[(k + 1) * n:]))
    return out


def change(a, b):
    """(greedy flip, KL(a || b) over the legal actions, value change b - a) of two _forward rows."""
    la, lb = F.log_softmax(a[0], -1), F.log_softmax(b[0], -1)
    kl = torch.where(a[3], la.exp() * (la - lb), torch.zeros_like(la)).sum()
    return bool(a[0].argmax() != b[0].argmax()), float(kl), float(b[1] - a[1])


class _Swapper(SeatAgent):
    """The facts seat: SeatAgent.decide, with the edits' forwards between the true forward and complete(). sink gets
    one (kind, flip, kl, dvalue) per edit, and ("decision", ...) per real decision."""

    def __init__(self, main, mulligan, deck_ctx, sink):
        super().__init__(main, mulligan, deck_ctx)
        self.sink = sink

    def decide(self, state, seat, horizon, device, greedy=False):
        step = self.begin(state, seat, horizon, greedy=greedy)
        if isinstance(step, DecisionResult):
            return step
        true = _forward(self.main, [step], device)[0]
        self.sink.append(("decision", False, 0.0, 0.0))
        for kind, scalar in edits(step.dec.scalar, self.facts[seat], self.vocab):
            alt = step._replace(dec=step.dec._replace(scalar=scalar))
            self.sink.append((kind, *change(true, _forward(self.main, [alt], device)[0])))
        return self.complete(step, true, greedy=greedy)


def play_games(arm, base, deck_ctx, decklist, n_games, seed):
    """[(game, kind, flip, kl, dvalue)] from n_games of arm (a (net, mulligan) pair, the facts seat 0) against base."""
    sink, rows, game = [], [], [0]
    agents = [_Swapper(*arm, deck_ctx, sink), SeatAgent(*base, deck_ctx)]

    def on_game_end(_state):
        rows.extend((game[0], *e) for e in sink)
        sink.clear()
        game[0] += 1

    pairing = _constant_pairing(agents, [decklist] * 2, [flat_win_loss_reward()] * 2, ["seat0", "seat1"])
    collect_rollout(pairing, n_games, HORIZON, random.Random(seed), device="cpu", record=False, greedy=True,
                    on_game_end=on_game_end)
    return rows


def run_task(job):
    """Worker: one (arm, baseline, id, chunk)'s games; returns (job, rows)."""
    arm, base, ident, chunk, n_games = job
    torch.set_num_threads(1)
    decklists, _vocab, deck_ctxs, _tables = play._pool()
    nets = [play._load(str(CHECKPOINTS_DIR / name), DECK, ident) for name in (arm, base)]
    assert nets[0][0].encoder.facts and not nets[1][0].encoder.facts, "the arms are facts networks, the baselines not"
    return job, play_games(nets[0], nets[1], deck_ctxs[DECK], decklists[DECK], n_games,
                           play.matchup_seed(SEED, DECK, DECK, chunk))


def game_interval(values, games, resamples=RESAMPLES, seed=0):
    """(mean, [2.5, 97.5] percentiles) of per-decision values under resamples of their games (record_trace's)."""
    if not len(values):
        return None, None
    keys, g = np.unique(np.asarray(games), return_inverse=True)
    counts = np.random.default_rng(seed).multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=resamples)
    w = counts[:, g]
    boot = (w * values).sum(1) / np.maximum(w.sum(1), 1)
    return float(np.mean(values)), [float(x) for x in np.percentile(boot, [2.5, 97.5])]


def summarize(rows):
    """{kind: {n, flip_rate, kl, dvalue}} plus decisions, from [(game key, kind, flip, kl, dvalue)]."""
    out = {"decisions": sum(r[1] == "decision" for r in rows)}
    for kind in KINDS:
        sel = [r for r in rows if r[1] == kind]
        games = [r[0] for r in sel]
        out[kind] = {"n": len(sel), **{name: dict(zip(("mean", "ci"), game_interval(np.array([r[i] for r in sel],
                                                                                         float), games)))
                                      for i, name in ((2, "flip_rate"), (3, "kl"), (4, "dvalue"))}}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", required=True, help="comma list of the facts leagues")
    ap.add_argument("--baselines", required=True, help="comma list of the baseline leagues")
    ap.add_argument("--ids", required=True, help="comma list of snapshot ids")
    ap.add_argument("--games", type=int, default=300, help="games per (arm, baseline, id)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=f"../logs/facts_sensitivity_{time.strftime('%Y-%m-%d')}.json")
    args = ap.parse_args(argv)
    arms, baselines = args.arms.split(","), args.baselines.split(",")
    ids = [int(i) for i in args.ids.split(",")]
    for name in arms + baselines:
        for i in ids:
            history.snapshot_path(str(CHECKPOINTS_DIR / name), DECK, i)  # raises on a missing snapshot, before play
    n_chunks = -(-args.games // play.CHUNK_GAMES)
    jobs = [(a, b, i, c, min(play.CHUNK_GAMES, args.games - c * play.CHUNK_GAMES))
            for a in arms for b in baselines for i in ids for c in range(n_chunks)]
    t0, by_arm = time.time(), {a: [] for a in arms}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for (a, b, i, c, _n), rows in ex.map(run_task, jobs):
            by_arm[a] += [(f"{a}|{b}|{i}|{c}|{g}", *r) for g, *r in rows]
    result = {"arms": {a: summarize(r) for a, r in by_arm.items()},
              "pooled": summarize([r for rs in by_arm.values() for r in rs]),
              "jobs": len(jobs), "seconds": round(time.time() - t0)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result["pooled"], indent=1))


if __name__ == "__main__":
    main()
