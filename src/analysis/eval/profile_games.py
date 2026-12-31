"""Where does a game's wall time go, and what are its decisions made of?

  python analysis/eval/profile_games.py --league small_v2 [--decks a,b] [--games 3] [--seed 0] [--cprofile 25]
                                        [--out FILE.json]

--league is a name under checkpoints/ or a path. Plays real games between the league's LIVE networks (sampled play as in training,
one process, one CPU thread; --games games per ordered deck pairing, mirrors included) and reports:
  wall_s_per_game / decide_share   wall time per game, and the share of it spent in the agent's decision step (SeatAgent.decide:
                                   building the observation and running the network) rather than in the rules engine and harness
  decisions_per_game / forced_share  every decision the engine asked for, and the share that had a single legal action (no forward
                                   pass, nothing recorded)
  recorded_per_game / episode_len  the decisions that became training transitions, and their count per seat per game (mean and
                                   quantiles; training saw maxima of 600-800 steps)
  action_mix                       share of the recorded decisions by kind: the leading word of the fixed-table action label, or
                                   POINTER for a pick among board tokens
--cprofile N also plays the same games under cProfile and prints the N costliest functions by cumulative time (profiling inflates
interpreter overhead, so read those shares as indicative).
This is the baseline the throughput work (P7, docs/experiments/2026-12-27_p7_throughput.md) is measured against. It
plays games, so keep it off a training window (6-core budget)."""
import argparse
import collections
import contextlib
import cProfile
import io
import json
import os
import pstats
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from repo_paths import CHECKPOINTS_DIR, SRC_DIR


@contextlib.contextmanager
def timed_decisions(record):
    """While active, SeatAgent.decide is timed and its result tallied into `record` (a dict that gets decide_s, n_decide, forced,
    recorded and mix); the original method is restored on exit, whatever happens."""
    from rl.decision.agent import SeatAgent

    original = SeatAgent.decide
    record.update(decide_s=0.0, n_decide=0, forced=0, recorded=0, mix=collections.Counter())

    def decide(self, state, seat, horizon, device, greedy=False):
        t0 = time.perf_counter()
        result = original(self, state, seat, horizon, device, greedy=greedy)
        record["decide_s"] += time.perf_counter() - t0
        record["n_decide"] += 1
        if result.ppo_entry is None:
            record["forced"] += 1
        else:
            record["recorded"] += 1
            action, table = result.ppo_entry[3], self.deck_ctx[1]
            record["mix"]["POINTER" if action >= len(table) else table[action][0].split(" ")[0]] += 1
        return result

    SeatAgent.decide = decide
    try:
        yield
    finally:
        SeatAgent.decide = original


def episode_spans(buf):
    """[(start, end)] of each episode in a RolloutBuffer (it ends where `done` is True; a trailing run with no `done` is
    no episode)."""
    spans, start = [], 0
    for i, done in enumerate(buf.done):
        if done:
            spans.append((start, i + 1))
            start = i + 1
    return spans


def episode_lengths(buf):
    """Recorded transitions per episode (an episode ends where `done` is True)."""
    return [end - start for start, end in episode_spans(buf)]


def play_pairings(make_agents, decks, decklists, games_per_pairing, horizon, seed, record_as, on_game_end=None):
    """Yields (a, b, buffers, played) for every ordered pair (a, b) of `decks`, in order, after playing games_per_pairing
    recorded games of it (sampled play, deploy_reward_v6 for both seats, the pair's own seeded game RNG).
    make_agents(a, b) returns the two seats' agents and is called once per pair, just before its games; record_as(a, b)
    returns the two seats' buffer labels (None: not recorded). It neither seeds torch nor sets the thread count: the
    callers do (their draws and float sums depend on it)."""
    from rl.rewards import deploy_reward_v6
    from rl.training.train import collect_rollout, constant_pairing

    for i, a in enumerate(decks):
        for j, b in enumerate(decks):
            pairing = constant_pairing(make_agents(a, b), [decklists[a], decklists[b]], [deploy_reward_v6] * 2,
                                       record_as(a, b))
            buffers, _mulligan, played = collect_rollout(
                pairing, games_per_pairing, horizon, random.Random(seed * 1009 + i * 31 + j), device="cpu", record=True,
                on_game_end=on_game_end)
            yield a, b, buffers, played


def play_all(make_agent, decks, decklists, games_per_pairing, horizon, seed, lengths_by_deck=None, turns=None):
    """Plays games_per_pairing games for every ordered pair of `decks`; returns the number of games played. make_agent(deck) returns a
    fresh SeatAgent (one per seat: each keeps its own recurrent state). Recorded episode lengths and game lengths go into
    lengths_by_deck / turns when given."""
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    n = 0
    for _a, _b, buffers, played in play_pairings(
            lambda a, b: [make_agent(a), make_agent(b)], decks, decklists, games_per_pairing, horizon, seed,
            lambda a, b: [a, b if b != a else a + "#2"],
            on_game_end=(lambda state: turns.append(state.turn_number)) if turns is not None else None):
        n += played
        if lengths_by_deck is not None:
            for bucket, buf in buffers.items():
                lengths_by_deck[bucket.replace("#2", "")].extend(episode_lengths(buf))
    return n


def quantile(sorted_values, q):
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


def profile_games(make_agent, decks, decklists, games_per_pairing, horizon, seed=0):
    """The report described in the module docstring, as a dict."""
    record, lengths_by_deck, turns = {}, collections.defaultdict(list), []
    with timed_decisions(record):
        t0 = time.perf_counter()
        games = play_all(make_agent, decks, decklists, games_per_pairing, horizon, seed, lengths_by_deck, turns)
        wall = time.perf_counter() - t0
    lengths = sorted(x for v in lengths_by_deck.values() for x in v)
    recorded = max(record["recorded"], 1)
    return {
        "games": games,
        "wall_s_per_game": round(wall / games, 3),
        "decide_share": round(record["decide_s"] / wall, 3),
        "ms_per_decision": round(1000 * record["decide_s"] / max(record["n_decide"], 1), 3),
        "decisions_per_game": round(record["n_decide"] / games, 1),
        "forced_share": round(record["forced"] / max(record["n_decide"], 1), 3),
        "recorded_per_game": round(record["recorded"] / games, 1),
        "turns_per_game": round(sum(turns) / max(len(turns), 1), 1),
        "episode_len": ({"mean": round(sum(lengths) / len(lengths), 1), "p10": quantile(lengths, 0.1), "p50": quantile(lengths, 0.5),
                         "p90": quantile(lengths, 0.9), "max": lengths[-1]} if lengths else {}),
        "episode_len_mean_by_deck": {d: round(sum(v) / len(v), 1) for d, v in sorted(lengths_by_deck.items()) if v},
        "action_mix": {k: round(v / recorded, 3) for k, v in record["mix"].most_common()},
    }


def top_functions(make_agent, decks, decklists, games_per_pairing, horizon, seed, n):
    """The n costliest functions by cumulative time over the same games, as text (cProfile; interpreter overhead is inflated)."""
    profiler = cProfile.Profile()
    profiler.runcall(play_all, make_agent, decks, decklists, games_per_pairing, horizon, seed)
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(n)
    return stream.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--league", required=True, help="a name under checkpoints/, or a path")
    ap.add_argument("--decks", help="comma list (default: every deck with a live.pt)")
    ap.add_argument("--games", type=int, default=3, help="games per ordered deck pairing")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cprofile", type=int, default=0, metavar="N", help="also print the N costliest functions")
    ap.add_argument("--out", help="write the report here as JSON")
    args = ap.parse_args(argv)

    league_dir = Path(args.league)
    league_dir = (league_dir if league_dir.exists() else CHECKPOINTS_DIR / args.league).resolve()
    out = Path(args.out).resolve() if args.out else None
    os.chdir(SRC_DIR)  # build_pool's data paths are relative to src/
    from evaluation import play
    from evaluation.matchups import available_decks
    from rl.decision.agent import SeatAgent
    from rl.league import league_runner

    decks = args.decks.split(",") if args.decks else available_decks(str(league_dir))
    decklists, _vocab, deck_ctxs, _tables = play.pool()

    def make_agent(deck):
        net, mulligan = play.load(str(league_dir), deck)
        return SeatAgent(net, mulligan, deck_ctxs[deck])

    report = profile_games(make_agent, decks, decklists, args.games, league_runner.HORIZON, args.seed)
    print(json.dumps(report, indent=1))
    if args.cprofile:
        print(top_functions(make_agent, decks, decklists, args.games, league_runner.HORIZON, args.seed, args.cprofile))
    if out:
        out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
