"""Check: mulligan_audit -- % of hands kept vs. mulliganed by land count
(0-7), primary league only, per deck plus a league-wide rollup.

Two data sources, both per deck:

  1. NATURAL-GAME AUDIT (by_land_count). Post-hoc analysis of the games
     round_robin_primary and round_robin_training already played this
     cadence point (ctx.collected_game_logs / ctx.collected_deck_league) --
     registry order in validation/__init__.py puts this check after both,
     so that data already exists by the time it runs. A non-primary seat in
     a cross-league game (the training-league side) is excluded by
     construction: only entries present in the per-game seat->deck map
     count. Whatever land counts self-play happened to draw -- 0- and
     7-land hands are rare or absent, so those buckets are thin or missing.
  2. SCULPTED-HAND PROBE (probe_hands). Loads the deck's current live +
     mulligan weights and queries fixed, seeded synthetic hands covering
     every land count 0-7 on demand (build_probe_hands_sampled and
     probe_land_count_stats below) -- fills in exactly the buckets (1) can't
     reliably reach, and reports the share of hands the greedy choice
     mulligans regardless of what self-play happened to draw, with the mean
     gap between the net's two keep_head outputs.

Both report an entropy figure (entropy_bits, 0-1) beside the keep/mulligan
rate: in (1) of the policy probability the game logged, in (2) of the greedy
choice. Since 2026-12-27 the mulligan net chooses by value estimates with
EPSILON exploration (rl.model.mulligan), so (1)'s entropy is the exploration
rate's (0 in a greedy round robin) and (2)'s is always 0; read the rates and
the gap. Before then, a REINFORCE policy that always kept showed as ~0 bits.

The hand reconstruction (audit_land_counts) and the probe hands live here
too: this check is their only user.
"""
import math
import random

import torch

import game
from game.state import GameState, PlayerState
from evaluation import play
from rl.model.arch import pad_token_batch
from rl.model.features import build_token_set

from . import _common

NAME = "mulligan_audit"
PROBE_VARIANTS_PER_LAND_COUNT = 6  # sculpted hands per land count; see build_probe_hands_sampled


def _binary_entropy_bits(p):
    """Shannon entropy of a Bernoulli(p) keep/mulligan choice, in bits (0 at
    p=0 or 1, max 1.0 at p=0.5 -- a flat, collapse-agnostic scale for
    tracking a policy sharpening toward "always keep" over a training
    run). 0*log2(0) := 0 by convention."""
    def term(x):
        return -x * math.log2(x) if x > 0 else 0.0
    return term(p) + term(1 - p)


def audit_land_counts(game_logs, deck_by_game_seat):
    """Reconstructs each game's hand at every keep/mulligan decision from its
    event log (zone_move/draw, /mulligan_take, /mulligan_bottom -- there is
    no separate "hand contents" event, the draw events are the hand) and
    buckets by deck and land count: {deck_name: {land_count: {...}}}. Only
    meaningful for an arm whose pregame decider is a real MulliganNet --
    AlwaysKeep/RandomMulligan never emit the decision_weights events this
    reads.

    deck_by_game_seat: a list parallel to game_logs, each entry {seat:
    deck_name} attributing that game's seats to a deck. A seat absent from
    the dict is excluded entirely -- the caller's way to filter out a seat it
    doesn't want counted (run() passes an entry only for the primary-
    controlled seat, so a training-league seat in a cross-league game never
    counts)."""
    by_deck = {}
    for i, events in enumerate(game_logs):
        seat_deck = deck_by_game_seat[i]
        hand = {0: [], 1: []}
        winner = None
        decisions = []  # (deck_name, seat, land_count, chosen, p_keep)
        for ev in events:
            k, seat = ev.get("kind"), ev.get("active_idx")
            if k == "zone_move" and ev.get("reason") == "draw" and ev.get("to_zone") == "hand":
                hand[seat].extend(ev["cards"])
            elif k == "zone_move" and ev.get("reason") == "mulligan_take":
                hand[seat] = []
            elif k == "zone_move" and ev.get("reason") == "mulligan_bottom":
                name = ev.get("card")
                if name in hand[seat]:
                    hand[seat].remove(name)
            elif k == "decision_weights" and ev.get("network") == "mulligan_keep":
                if seat not in seat_deck:
                    continue  # this seat is excluded by the caller
                deck_name = seat_deck[seat]
                chosen = ev["chosen_index"]
                p_keep = next(c["probability"] for c in ev["candidates"] if c["fixed_label"] == "Keep")
                lc = sum(1 for c in hand[seat] if game.CARD_DEFS[c].card_type.name == "LAND")
                decisions.append((deck_name, seat, lc, chosen, p_keep))
            elif k == "game_over":
                winner = ev.get("winner")
        last_by_seat = {}  # seat -> (deck_name, land_count)
        for deck_name, seat, lc, chosen, p_keep in decisions:
            by_lc = by_deck.setdefault(deck_name, {})
            d = by_lc.setdefault(lc, {"kept": 0, "mulliganed": 0, "keep_probs": [], "entropy_bits": [],
                                       "wins": 0, "losses": 0})
            d["entropy_bits"].append(_binary_entropy_bits(p_keep))  # every decision, kept or not
            if chosen == 0:
                d["kept"] += 1
                d["keep_probs"].append(p_keep)
                last_by_seat[seat] = (deck_name, lc)
            else:
                d["mulliganed"] += 1
        for seat, (deck_name, lc) in last_by_seat.items():
            if winner is None:
                continue
            by_deck[deck_name][lc]["wins" if winner == seat else "losses"] += 1
    return by_deck


def _hand_tokens(card_names, vocab):
    """One 7-card hand -> the build_token_set tokens decide()/update() would
    see for it (pregame: every zone but this hand is empty)."""
    p0, p1 = PlayerState(on_the_play=True), PlayerState(on_the_play=False)
    p0.hand = [game.CARD_DEFS[n] for n in card_names]
    state = GameState(on_the_play=True, players=[p0, p1], event_log=None)
    state.active_idx = 0
    return build_token_set(state, 0, vocab)


def build_probe_hands_sampled(decklist, vocab, land_counts=range(8), n_variants=6, seed=0):
    """n_variants distinct synthetic hands per land count in land_counts,
    each sampled without replacement from the real card multiplicities in
    decklist (an actual possible 7-card draw). Seeded rather than random, so the
    same call always returns the same hands -- comparable across cadence
    points during a run -- while averaging out any one hand's idiosyncrasy
    and reaching land counts (6, 7; often 0 too) natural self-play rarely or
    never draws. Returns {land_count: [tokens, ...]}.

    A land_count this deck could never actually draw (lc lands sampled
    without replacement needs lc <= len(lands), and the other 7-lc slots
    need 7-lc <= len(spells)) is skipped rather than raising or padding with
    a fake repeat -- e.g. a low-land deck like spy_combo (4 real Lands, the
    rest mana creatures) can't ever be dealt a 5+-land hand, so probing for
    one isn't a rare case worth forcing, it's asking about a hand that
    can't exist. Returns whatever subset of land_counts is achievable;
    probe_land_count_stats' own {lc: ...} dict comprehension already only
    walks the keys actually present."""
    rng = random.Random(seed)
    lands = [n for n, c, *_ in decklist for _ in range(c) if game.CARD_DEFS[n].card_type.name == "LAND"]
    spells = [n for n, c, *_ in decklist for _ in range(c) if game.CARD_DEFS[n].card_type.name != "LAND"]
    assert lands and spells, "a deck with no lands or no spells can't build these probes"
    out = {}
    for lc in land_counts:
        if lc > len(lands) or 7 - lc > len(spells):
            continue
        hands = []
        for _ in range(n_variants):
            hand = rng.sample(lands, lc) + rng.sample(spells, 7 - lc)
            rng.shuffle(hand)
            hands.append(_hand_tokens(hand, vocab))
        out[lc] = hands
    return out


def probe_land_count_stats(net, probes_by_lc, scalars=(0.0, 1.0)):
    """{land_count: {p_mulligan_mean, p_mulligan_spread, entropy_bits_mean,
    q_gap_mean, n}} for hands built by build_probe_hands_sampled -- the
    sculpted-hand counterpart to audit_land_counts' natural-game numbers:
    exact land counts on demand instead of whatever self-play happened to
    draw. `net` is the MulliganNet. Per hand, its greedy choice (mulligan
    iff keep_head's mulligan output is the larger, what evaluation plays, for
    a net of either trainer) and that gap, Q(mulligan) - Q(keep); so
    p_mulligan_mean is the share of hands mulliganed, the spread 0 or 1, the
    entropy 0. Read-only, safe to call mid-training."""
    sc = torch.tensor([list(scalars)], dtype=torch.float32)
    out = {}
    with torch.inference_mode():
        for lc, hands in probes_by_lc.items():
            ps, gaps = [], []
            for tokens in hands:
                vocab_idx, features, key_padding_mask, _identities = pad_token_batch([tokens])
                side_flag = features[:, :, -1]
                mine_summary, _token_reps = net.encode(vocab_idx, features, key_padding_mask, side_flag)
                q, _value = net.decision(mine_summary, sc)
                gaps.append((q[0, 1] - q[0, 0]).item())
                ps.append(1.0 if gaps[-1] > 0 else 0.0)  # ties keep, as argmax does
            out[lc] = {
                "p_mulligan_mean": sum(ps) / len(ps),
                "p_mulligan_spread": max(ps) - min(ps),
                "entropy_bits_mean": sum(_binary_entropy_bits(p) for p in ps) / len(ps),
                "q_gap_mean": sum(gaps) / len(gaps),
                "n": len(ps),
            }
    return out


def _rate_table(by_lc):
    """{land_count: {...}} -> the same, plus a keep_rate, avg_p_keep, and
    avg_entropy_bits, with the non-serializable keep_probs/entropy_bits
    lists dropped (not JSON-friendly, and the averages carry them)."""
    table = {}
    for lc in sorted(by_lc):
        d = by_lc[lc]
        decided = d["kept"] + d["mulliganed"]
        avg_p = sum(d["keep_probs"]) / len(d["keep_probs"]) if d["keep_probs"] else None
        avg_ent = sum(d["entropy_bits"]) / len(d["entropy_bits"]) if d["entropy_bits"] else None
        wl = d["wins"] + d["losses"]
        table[str(lc)] = {
            "kept": d["kept"], "mulliganed": d["mulliganed"],
            "keep_rate": d["kept"] / decided if decided else None,
            "avg_p_keep_when_kept": avg_p,
            "avg_entropy_bits": avg_ent,
            "win_rate_after_keep": d["wins"] / wl if wl else None,
            "wins": d["wins"], "losses": d["losses"],
        }
    return table


def _probe_table(mnet, decklist, vocab):
    """{land_count: {...}} sculpted-hand probe stats -- see module docstring."""
    probes = build_probe_hands_sampled(decklist, vocab, n_variants=PROBE_VARIANTS_PER_LAND_COUNT)
    stats = probe_land_count_stats(mnet, probes)
    return {str(lc): stats[lc] for lc in sorted(stats)}


def run(ctx):
    if not ctx.collected_game_logs:
        return {"skipped": "no games collected this cadence point (round-robin checks ran first?)"}

    deck_by_game_seat = [
        {seat: deck for seat, (league, deck) in game_map.items() if league == "primary"}
        for game_map in ctx.collected_deck_league
    ]
    by_deck = audit_land_counts(ctx.collected_game_logs, deck_by_game_seat)

    per_deck_tables = {}
    for deck in ctx.train_decks:
        table = _rate_table(by_deck.get(deck, {}))
        _net, mnet = play.load_live(ctx.primary_league_dir, deck, ctx.vocab, ctx.fixed_tables[deck])
        probe_table = _probe_table(mnet, ctx.decklists[deck], ctx.vocab)
        per_deck_tables[deck] = {"by_land_count": table, "probe_hands": probe_table}
        payload = {"check": NAME, "primary_league": ctx.primary_league_name, "deck": deck,
                  "cumulative_games": ctx.cumulative_games, "by_land_count": table, "probe_hands": probe_table}
        _common.write_deck_json(ctx, deck, NAME, payload)

        decided_total = sum(d["kept"] + d["mulliganed"] for d in by_deck.get(deck, {}).values())
        mulliganed_total = sum(d["mulliganed"] for d in by_deck.get(deck, {}).values())
        # by_land_count/probe_hands deliberately excluded here -- they're
        # already written in full above (write_deck_json) and in the league
        # rollup below (write_league_json); metrics.jsonl stays a compact
        # trend-line record, matching every other check's append_metric call
        # (both round robins).
        _common.append_metric(ctx, kind=NAME, deck=deck,
                              decisions=decided_total, mulligan_rate=mulliganed_total / decided_total
                              if decided_total else None)

    league_payload = {"check": NAME, "primary_league": ctx.primary_league_name,
                      "cumulative_games": ctx.cumulative_games, "decks": per_deck_tables}
    write_path = _common.write_league_json(ctx, NAME, league_payload)

    return {"decks": len(per_deck_tables), "wrote": write_path}
