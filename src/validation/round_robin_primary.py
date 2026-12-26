"""Check: primary_vs_primary_round_robin -- every training deck in the
primary league plays every other, mirrors included, ctx.games_per_check
games per pairing, greedy, on current live weights. A deck's win-rate total
is its record against the OTHER decks (mirrors excluded, see
deck_win_totals); the mirror games are still played and still listed in
"pairings". A game nobody won (horizon timeout or draw) counts in "games" and
in neither side's wins (see pairing_tallies).

Reuses evaluation.roundrobin.run_round_robin (the same round-robin-with-mirrors
core run_league.py --eval exposes standalone for a manual --matchup check)
rather than re-implementing the pairing/collection loop. The check's own
output file embeds every one of those games' full event log (payload
"games", same shape rl.league.league_runner._write_event_log/--log use)
alongside the aggregate win/loss summary, so the SAME
checks/primary_vs_primary_round_robin_<N>games.json write_league_json
already produces is directly openable in the webapp's replay viewer -- no
separate file. See write_league_json's own docstring on why that embedded
"games" key is excluded from the small, git-committed webapp mirror
(the stats page never reads it, and a full round robin's games can be hundreds of
MB) while staying in the real, local checkpoints/ copy untouched.

The replay site's review set comes from these games too: each pairing's first
REPLAY_GAMES_PER_PAIRING games go to the webapp's
logs/replays/<league>/round_robin_review_<N>games.json (webapp_publish.sync keeps
each league's newest 10 and pushes them). They are exactly the games a separate
2-game round robin would play on the same seed -- a chunk's seed is
(seed, decks, chunk index) and its size never changes its first games
(evaluation.play.matchup_seed) -- so none are played twice. Skipped when the
webapp isn't checked out, or for a league outside checkpoints/ (a test's
throwaway dir), the same guard webapp_mirror.mirror_json applies.
"""
import time
from collections import defaultdict

from evaluation.roundrobin import run_round_robin
from rl.league.league_runner import _write_event_log
from webapp_publish import mirror as webapp_mirror

from . import _common

NAME = "primary_vs_primary_round_robin"
REPLAY_NAME = "primary_round_robin_review"  # the replay file's meta "check", unchanged since it was its own check
REPLAY_GAMES_PER_PAIRING = 2


def deck_win_totals(decks, by_pairing):
    """Each deck's record against the OTHER decks: {deck: {"wins", "games"}}.

    Mirror pairings (a == b) are left out. A mirror game has no winner from the deck's point of view -- one side of
    it always wins, so counting it for the deck made every deck's win rate carry a guaranteed win in 1 of every
    len(decks) pairings (a flat +1/len(decks) offset, and a pooled win rate that was the same constant at every
    cadence point). The mirror's own results stay in the output's "pairings"; metrics lines written before this
    fix (games = len(decks) * games_per_pairing, win_rate inflated by that offset) are not comparable with ones
    written after (games = (len(decks) - 1) * games_per_pairing)."""
    totals = {d: {"wins": 0, "games": 0} for d in decks}
    for (a, b), p in by_pairing.items():
        if a == b:
            continue
        totals[a]["wins"] += p["a_wins"]
        totals[a]["games"] += p["games"]
        totals[b]["wins"] += p["b_wins"]
        totals[b]["games"] += p["games"]
    return totals


def pairing_tallies(game_logs, game_pairings):
    """Each pairing's outcomes from its games' game_over events: {(deck_a, deck_b): {"games", "a_wins", "b_wins",
    "no_winner"}}. Seat 0 = deck a, seat 1 = deck b, fixed for the whole pairing. A game nobody won -- a horizon
    timeout or a draw, logged with winner None -- or one with no game_over event is no_winner: it still counts in
    games, as a game won by neither side."""
    by_pairing = defaultdict(lambda: {"games": 0, "a_wins": 0, "b_wins": 0, "no_winner": 0})
    for ev, (a, b) in zip(game_logs, game_pairings):
        outcome = next((e for e in ev if e["kind"] == "game_over"), None)
        winner = None if outcome is None else outcome["winner"]
        p = by_pairing[(a, b)]
        p["games"] += 1
        if winner is None:
            p["no_winner"] += 1
        elif winner == 0:
            p["a_wins"] += 1
        else:
            p["b_wins"] += 1
    return by_pairing


def run(ctx):
    game_logs = []
    t0 = time.time()
    decks, game_pairings = run_round_robin(ctx.primary_league_dir, ctx.train_decks, ctx.games_per_check, greedy=True,
                                           seed=ctx.seed, game_logs=game_logs, executor=ctx.executor,
                                           n_workers=ctx.n_workers)
    elapsed_ms = (time.time() - t0) * 1000

    by_pairing = pairing_tallies(game_logs, game_pairings)
    for ev, (a, b) in zip(game_logs, game_pairings):
        # Feed mulligan_audit -- every seat here is a primary-league deck.
        ctx.collected_game_logs.append(ev)
        ctx.collected_deck_league.append({0: ("primary", a), 1: ("primary", b)})

    pairing_results = [{"deck_a": a, "deck_b": b, **p} for (a, b), p in by_pairing.items()]
    win_totals = deck_win_totals(decks, by_pairing)

    # Same shape rl.league.league_runner._write_event_log produces (and
    # replay_engine.list_games/reduce_game expect): one entry per game, its
    # own deck_a/deck_b stamped on from game_pairings (aligned 1:1 with
    # game_logs -- see the zip() above) so a many-pairing round-robin log is
    # self-describing.
    games = [{"game_index": i, "deck_a": a, "deck_b": b, "events": ev}
             for i, (ev, (a, b)) in enumerate(zip(game_logs, game_pairings))]

    payload = {"check": NAME, "primary_league": ctx.primary_league_name, "decks": decks,
               "games_per_pairing": ctx.games_per_check, "seed": ctx.seed,
               "cumulative_games": ctx.cumulative_games, "elapsed_ms": elapsed_ms,
               "pairings": pairing_results,
               "deck_totals": {d: {"wins": t["wins"], "games": t["games"],
                                   "win_rate": t["wins"] / t["games"] if t["games"] else None}
                              for d, t in win_totals.items()},
               "games": games}
    write_path = _common.write_league_json(ctx, NAME, payload)

    for d in decks:
        t = win_totals[d]
        wr = t["wins"] / t["games"] if t["games"] else float("nan")
        _common.append_metric(ctx, kind=NAME, deck=d, games=t["games"], wins=t["wins"], win_rate=wr)

    return {"pairings": len(by_pairing), "games": len(game_logs), "elapsed_ms": elapsed_ms, "wrote": write_path,
            "replay": write_replay(ctx, decks, game_logs, game_pairings, elapsed_ms)}


def write_replay(ctx, decks, game_logs, game_pairings, elapsed_ms):
    """Each pairing's first REPLAY_GAMES_PER_PAIRING games into the webapp's replay folder (see the module
    docstring). Returns the path written, or None when skipped."""
    # Module-attribute access (not `from webapp_publish.mirror import WEBAPP_DIR`) so a test's
    # monkeypatch.setattr(webapp_mirror, "WEBAPP_DIR", ...) is seen here.
    if webapp_mirror._real_league_name(ctx.primary_league_dir) is None or not webapp_mirror.webapp_ready():
        return None
    per_pairing = min(REPLAY_GAMES_PER_PAIRING, ctx.games_per_check)
    seen = defaultdict(int)
    logs, pairings = [], []
    for ev, pair in zip(game_logs, game_pairings):  # a pairing's games are contiguous and in play order
        if seen[pair] < per_pairing:
            seen[pair] += 1
            logs.append(ev)
            pairings.append(pair)
    path = webapp_mirror.review_replay_path(ctx.primary_league_name, ctx.cumulative_games)
    meta = {"check": REPLAY_NAME, "primary_league": ctx.primary_league_name, "decks": decks,
            "games_per_pairing": per_pairing, "seed": ctx.seed, "cumulative_games": ctx.cumulative_games,
            "elapsed_ms": elapsed_ms}
    _write_event_log(str(path), logs, meta, game_pairings=pairings)
    return str(path)
