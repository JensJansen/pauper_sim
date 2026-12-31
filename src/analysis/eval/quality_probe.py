"""Absolute-quality probes of one league's agents: does the critic
respond to life totals, does the policy take free lethal and chump when it must, is the value calibrated.

Behavior probes (mode none's seats, read-only, owner 2026-12-27): the share of fresh 7-card hands the greedy mulligan
choice mulligans, by land count, on the play and on the draw (validation.mulligan_audit's sculpted hands, no games); how often a seat starts an opponent's
turn holding a counter (COUNTERS) it can't pay for, among turns it controls enough lands to have kept it up; when each
instant is cast (own or opponent's turn, by step); unspent mana per game, all of it and the part from single-mana taps
(the avoidable part, game.mana.float_mana's tag); and what Cleansing Wildfire targets (own or opponent's land,
indestructible or not), reported with no right answer.

Hold readouts (holds_usage; docs/experiments/2026-12-31_holds_v2.md), for any network: decisions per seat-game (forced
included, the pregame's not), the share of priority windows the seat is asked at (1 for a baseline), each hold row's
share of the passes it chose, combat check-ins per seat-game and the share kept (the hold row, chosen or forced),
holds lifted per seat-game by reason (rl.decision.holds: the stack, the target, a new own turn), and the share of its
own turns that reach their end step with a land in hand and none played (a land drop a hold can forfeit).

Mirror games only (a deck against itself). Seat 0 is the subject; seat 1 is the same net, always greedy. --games games per
deck, in chunks of 25, on seeds that depend only on (--seed, deck, chunk), so every mode of a suite plays the SAME
deals and its results pair game by game with mode none.

Suites:
  core  mode none, both seats instrumented.
  full  modes none, lethal, chump, aggro, sampled, nomem, nohidden, noprev -- each subject's score, paired against none.
  defer modes none and defer_upkeep, paired the same way (docs/experiments/2026-12-30_holds.md, step 1).
Modes (the subject's only; the opponent always plays pure greedy):
  none      the greedy policy, unchanged
  lethal    attack with everything when the unblockable power is lethal
  chump     when unblocked incoming power >= my life, chump the biggest unblocked attacker with the smallest blocker
  aggro     always attack with everything
  sampled   sample from the policy instead of argmax
  nomem     zero GRU state and no previous-action/pointer inputs at every decision
  nohidden  zero GRU state only
  noprev    no previous-action/pointer inputs only
  defer_upkeep  pass at every priority decision in my own upkeep with an empty stack: what casting there costs
A memory network (the memory arm) reads its game record at every decision exactly as SeatAgent does, in every mode: no
mode takes the record away (nomem is the GRU's memory only). A facts network (test C) gets its facts the same way
(SeatAgent._with_facts), in every mode.

Counterfactuals ("life := 1") rerun the same forward with one player's life set to 1 in BOTH life representations (the
/LIFE_CAP column and the fine /LIFE_FINE_CAP one); a memory network's rerun reads the same record summary.

Usage (from src/): python analysis/eval/quality_probe.py --league small_v2 [--snapshot 103] [--suite core|full|defer]
                   [--games 100] [--workers 6] [--seed 1] [--out PATH] [--raw PATH]
Default --out: ../logs/quality/<league>_<snapshot id or "live">_<suite>.json. --raw also writes the per-game records."""
import argparse
import collections
import json
import random
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

import game
from evaluation import play
from evaluation.matchups import available_decks
from evaluation.stats import Tally, wilson_interval
from repo_paths import CHECKPOINTS_DIR
from rl.decision import agent as A
from rl.decision import holds
from rl.league import league_runner
from rl.model.arch import pad_token_batch
from rl.model.deck import LIFE_AT, LIFE_FINE_AT
from rl.model.mulligan import MulliganNet
from rl.rewards import deploy_reward_v6
from rl.training.train import constant_pairing, collect_rollout
from validation.mulligan_audit import build_probe_hands_sampled, probe_land_count_stats

CHUNK = 25
SUITES = {"core": ("none",), "full": ("none", "lethal", "chump", "aggro", "sampled", "nomem", "nohidden", "noprev"),
          "defer": ("none", "defer_upkeep")}
CREATURE = game.CardType.CREATURE
# ponytail: the league's counters, by name; add a deck's own when one plays others.
COUNTERS = ("Counterspell", "Spell Pierce")
PASS_KEYS = {"Pass": "pass", holds.HOLD_MAIN_LABEL: "hold_main", holds.HOLD_END_LABEL: "hold_end"}  # holds_usage's counts
WINDOW = {"untap": "upkeep/draw", "upkeep": "upkeep/draw", "draw": "upkeep/draw", "main1": "main", "main2": "main",
          "beginning_of_combat": "combat", "declare_attackers": "combat", "declare_blockers": "combat",
          "first_strike_damage": "combat", "combat_damage": "combat", "end_of_combat": "combat", "end": "end"}
MULL_VARIANTS = 24  # sculpted hands per land count (mulligan_audit's in-run check uses 6)


def _pw(state, p):
    return max(game.permanent_power(state, p), 0)


def _untapped_creatures(pl):
    return [p for p in pl.battlefield if p.card_type == CREATURE and not p.tapped]


def _free_power(state, seat, attackers):
    """Power among `attackers` that no untapped opposing creature can legally block."""
    blockers = _untapped_creatures(state.players[1 - seat])
    return sum(_pw(state, a) for a in attackers if not any(game.can_block(state, b, a) for b in blockers))


def _is_attack_window(state, seat):
    """`seat` is declaring attackers (the declare attackers step's own decision, before its priority)."""
    return state.active_idx == state.turn_player_idx == seat and _pend_kind(state) == "declare_attackers"


def _is_own_empty_upkeep(state, seat):
    """`seat` holds priority in its own upkeep, before its draw, with nothing on the stack."""
    return (state.pending_resolution is None and state.phase is game.turn.Phase.UPKEEP and state.turn_player_idx == seat
            and not state.stack)


def _pend_kind(state):
    p = state.pending_resolution
    return None if p is None or state.active_mana_subdecision is not None else p["kind"]


def _set_life_one(scalar_t, k):
    """A copy of the [1, SCALAR_FEATURE_DIM] scalars with player k's life (0 = me, 1 = the opponent) set to 1 in both
    representations."""
    s2 = scalar_t.clone()
    s2[0, LIFE_AT + k] = 1 / A.LIFE_CAP
    s2[0, LIFE_FINE_AT + k] = 1 / A.LIFE_FINE_CAP
    return s2


class ProbeAgent(A.SeatAgent):
    """A SeatAgent with an override rule, memory ablations and instrumentation. Its decide() duplicates
    SeatAgent.decide (begin, rl.decision.agent._forward and _finish: it needs the forward's inputs for the
    counterfactuals), a memory network's game record included: it reads it through SeatAgent's own per-seat record cache
    (_memory_callable), after the forced-move return as SeatAgent.begin does, and a facts network's facts through its
    per-seat trackers (_with_facts), and a hold network's holds through SeatAgent's own _hold_window and _note_choice.
    tests/unit/scripts/test_quality_probe.py pins that mode none plays exactly like SeatAgent, with a baseline, a memory
    and a hold network, to catch drift. Its DecisionResult carries no memory: quality_probe never
    records transitions."""

    def __init__(self, main, mulligan, deck_ctx, mode="none", instrument=True):
        super().__init__(main, mulligan, deck_ctx)
        self.mode, self.instrument = mode, instrument
        self.stats = collections.Counter()  # override fired/changed counts, across games
        self.reset()

    def reset(self):
        super().reset()
        self.attack_win, self.block_win, self.intended, self.values = {}, {}, {}, []
        self.n_sens = 0
        self.opp_turns, self.seen = {}, []  # _watch's: opponent turn -> held open / tapped out / None; stack entries seen
        self.own_ends = set()  # _watch's: own turns whose end step it has reached
        self.casts, self.wildfire = collections.defaultdict(collections.Counter), collections.Counter()
        self.usage = collections.Counter()  # _count's, and the held windows

    def _watch(self, state, seat):
        """Read-only, at every priority `seat` gets (so state.active_idx == seat, which plan_payment reads). Its first
        priority in an opponent's turn comes before anything of its own untaps, so its mana there is what it kept up.
        A spell's caster gets priority before the spell can resolve, so every spell it casts is seen on the stack. Its
        first window of its own end step (held or asked) tells whether that turn missed a land drop."""
        own = state.turn_player_idx == seat
        if not own and state.turn_number not in self.opp_turns:
            held = [c for c in state.players[seat].hand if c.name in COUNTERS]
            lands = sum(1 for p in state.players[seat].battlefield if p.card_type is game.CardType.LAND)
            # ponytail: "could have kept it up" = lands >= the cheapest held counter's mana value; colors not checked.
            kept = held and lands >= min(sum(c.cast_cost.values()) for c in held)
            self.opp_turns[state.turn_number] = any(game.plan_payment(state, c.cast_cost) for c in held) if kept else None
        if own and state.phase is game.turn.Phase.END and state.turn_number not in self.own_ends:  # its first window there
            self.own_ends.add(state.turn_number)
            self.usage["own_end_turns"] += 1
            self.usage["missed_land"] += state.lands_played_this_turn == 0 and any(
                c.card_type is game.CardType.LAND for c in state.players[seat].hand)
        for e in state.stack:
            if e["controller"] != seat or not e.get("is_spell", True) or e.get("is_copy") or any(e is s for s in self.seen):
                continue
            self.seen.append(e)
            cd = e["card_def"]
            if cd.card_type is game.CardType.INSTANT:
                self.casts[cd.name][f"{'own' if own else 'opp'} {WINDOW[state.phase.value]}"] += 1
            if cd.name == "Cleansing Wildfire" and e["targets"]:
                land = e["targets"][0][1]
                side = "own" if land in state.players[seat].battlefield else "opp"
                self.wildfire[f"{side} {'indestructible' if land.card_def.extra.get('indestructible') else 'other'}"] += 1

    def _count(self, state, seat, dec, action, forced, window):
        """The hold readouts at a decision built for `seat`; window: SeatAgent._hold_window's answer (None but at a hold
        network's priority window; a held window is counted in decide)."""
        if not self.instrument:
            return
        u = self.usage
        u["decisions"] += 1
        if not holds.is_priority(state):
            return
        u["asked"] += 1
        label = dec.fixed_table[action][0] if action < dec.n_fixed else None
        if window == holds.CHECKIN:
            u["checkin"] += 1
            u["checkin_kept"] += label == holds.HOLD_END_LABEL
        elif window not in (None, holds.ASKED):
            u[f"lift_{window}"] += 1
        if not forced and label in PASS_KEYS:  # the passes it chose (a forced one is always a plain Pass or a check-in's)
            u[PASS_KEYS[label]] += 1

    def _ptr(self, dec, perm):
        for i, ident in enumerate(dec.identities):
            if ident is perm and dec.full_mask[dec.n_fixed + i]:
                return dec.n_fixed + i
        return None

    def _rule(self, state, seat, dec):
        """Override action index, or None for the policy's own choice."""
        if self.mode == "defer_upkeep" and _is_own_empty_upkeep(state, seat):
            return next(i for i, row in enumerate(dec.fixed_table) if row[0] == "Pass")
        if self.mode in ("lethal", "aggro") and _is_attack_window(state, seat):
            eligible = [p for p in state.battlefield if game.creature_attack_eligible(state, p)]
            if not eligible:
                return None
            if self.mode == "lethal" and _free_power(state, seat, eligible + list(state.attackers)) < state.players[1 - seat].life_total:
                return None
            for p in sorted(eligible, key=lambda p: -_pw(state, p)):
                idx = self._ptr(dec, p)
                if idx is not None:
                    return idx
            return None
        if self.mode == "chump":
            kind = _pend_kind(state)
            if kind == "declare_blockers":
                tp = state.players[state.turn_player_idx]
                unblocked = [a for a in tp.attackers if not tp.blocked_by.get(a)]
                if sum(_pw(state, a) for a in unblocked) < state.players[seat].life_total:
                    return None
                mine = [p for p in state.players[seat].battlefield if game.creature_block_eligible(state, p)]
                for att in sorted(unblocked, key=lambda a: -_pw(state, a)):
                    cands = sorted((b for b in mine if game.can_block(state, b, att)),
                                   key=lambda b: (_pw(state, b), game.permanent_toughness(state, b)))
                    for b in cands:
                        idx = self._ptr(dec, b)
                        if idx is not None:
                            self.intended[seat] = att
                            return idx
                return None
            if kind == "choose_opponent_permanent" and self.intended.get(seat) is not None:
                return self._ptr(dec, self.intended.pop(seat))
        return None

    def _observe(self, state, seat, dec, action):
        if not self.instrument:
            return
        label = dec.fixed_table[action][0] if action < dec.n_fixed else "POINTER"
        if _is_attack_window(state, seat):
            w = self.attack_win.get(state.turn_number)
            if w is None:
                eligible = [p for p in state.battlefield if game.creature_attack_eligible(state, p)]
                opp = state.players[1 - seat]
                w = self.attack_win[state.turn_number] = {
                    "n_eligible": len(eligible), "opp_life": opp.life_total,
                    "free_lethal": _free_power(state, seat, eligible) >= opp.life_total > 0}
            if label != "POINTER":
                w["declared_power"] = sum(_pw(state, p) for p in state.attackers)
                w["declared_free"] = _free_power(state, seat, list(state.attackers))
        if _pend_kind(state) == "declare_blockers" and label == "Done blocking":
            tp = state.players[state.turn_player_idx]
            unblocked = [a for a in tp.attackers if not tp.blocked_by.get(a)]
            mine = [p for p in state.players[seat].battlefield if game.creature_block_eligible(state, p)]
            # ponytail: greedy chump plan (biggest unblocked attackers first, each blocker absorbs one it can legally block,
            # a trampler only loses what the blocker's toughness soaks up) -- a lower bound on what chumping could save.
            incoming = sum(_pw(state, a) for a in unblocked)
            free_blockers, saved = list(mine), 0
            for att in sorted(unblocked, key=lambda a: -_pw(state, a)):
                cands = [b for b in free_blockers if game.can_block(state, b, att)]
                if not cands:
                    continue
                b = max(cands, key=lambda b: game.permanent_toughness(state, b))
                free_blockers.remove(b)
                tr = game.has_keyword(state, att, "trample")
                saved += min(_pw(state, att), max(game.permanent_toughness(state, b), 0)) if tr else _pw(state, att)
            life = state.players[seat].life_total
            self.block_win[state.turn_number] = {
                "savable": incoming >= life > incoming - saved, "incoming": incoming, "life": life,
                "blockers_left": len(mine), "n_attackers": len(tp.attackers),
                "n_blocked": sum(1 for a in tp.attackers if tp.blocked_by.get(a))}

    def _sense(self, state, seat, dec, net, args, value, masked, full_mask):
        """Every second non-forced decision at turn >= 4: the critic (and, at attack/block windows, P(Pass)/P(Done
        blocking)) with the true scalars vs with a life := 1, all from the same GRU input state."""
        mine, theirs, scalar_t, reps, kw = args
        out = {"v": float(value), "t": state.turn_number, "my": state.players[seat].life_total,
               "opp": state.players[1 - seat].life_total}

        def rerun(k):
            return net(mine, theirs, _set_life_one(scalar_t, k), reps, full_mask[:, dec.n_fixed:], **kw)

        out["v_me1"], out["v_opp1"] = float(rerun(0)[1]), float(rerun(1)[1])
        probs = torch.softmax(masked, -1)[0]
        if _is_attack_window(state, seat) and any(dec.full_mask[dec.n_fixed:]):
            i = next(i for i, r in enumerate(dec.fixed_table) if r[0] == "Pass")
            out["p_pass"] = float(probs[i])
            out["p_pass_opp1"] = float(torch.softmax(rerun(1)[0].masked_fill(~full_mask, -1e8), -1)[0, i])
        if _pend_kind(state) == "declare_blockers" and any(dec.full_mask[dec.n_fixed:]):
            i = next((i for i, r in enumerate(dec.fixed_table) if r[0] == "Done blocking"), None)
            if i is not None and dec.full_mask[i]:
                out["p_done"] = float(probs[i])
                out["p_done_me1"] = float(torch.softmax(rerun(0)[0].masked_fill(~full_mask, -1e8), -1)[0, i])
        self.values.append(out)

    def decide(self, state, seat, horizon, device, greedy=False):
        pend = state.pending_resolution
        if pend is not None and pend["kind"] in A.PREGAME_KINDS:
            return super().decide(state, seat, horizon, device, greedy=greedy)
        if self.instrument:
            self._watch(state, seat)
        net = self.main
        hidden, prev_action, prev_pointer = self.hidden.get(seat), self.prev_action.get(seat), self.prev_pointer.get(seat)
        if self.mode == "nomem":
            hidden, prev_action, prev_pointer = None, None, None
        elif self.mode == "nohidden":
            hidden = None
        elif self.mode == "noprev":
            prev_action, prev_pointer = None, None
        greedy = greedy and self.mode != "sampled"
        window, hold_ctx = self._hold_window(state, seat)  # a hold network's window, as SeatAgent.begin
        if window == holds.HELD:
            self.usage["held"] += self.instrument
            return A.HELD_PASS
        dec = A._build_decision(state, seat, self.deck_ctx, horizon, hold_ctx)
        if dec.sole_action is not None:
            self._note_choice(state, seat, dec, dec.sole_action)
            self._observe(state, seat, dec, dec.sole_action)
            self._count(state, seat, dec, dec.sole_action, True, window)
            return A.DecisionResult(A._executor_for(state, dec.sole_action, dec.fixed_table, dec.identities), None, None,
                                    A._is_pass(dec.sole_action, dec.fixed_table))
        dec = self._with_facts(dec, state, seat)
        vocab_idx, features, kpm, _ = pad_token_batch([dec.tokens])
        full_mask = A._padded_full_mask(dec.full_mask, dec.n_fixed, vocab_idx.shape[1], "cpu").unsqueeze(0)
        with torch.inference_mode():
            memory = self._memory_callable(state, seat)() if net.encoder.memory else None
            mine, theirs, reps = net.encoder(vocab_idx, features, kpm, features[:, :, -1], memory=memory)
            scalar_t = torch.as_tensor(dec.scalar, dtype=torch.float32).unsqueeze(0)
            kw = {"hidden": hidden, "prev_action": net.prev_action_symbols([prev_action]),
                  "prev_pointer": A._prev_pointer_tensors(prev_pointer, "cpu")}
            logits, value, new_hidden = net(mine, theirs, scalar_t, reps, full_mask[:, dec.n_fixed:], **kw)
            masked = logits.masked_fill(~full_mask, -1e8)
            action = int(masked.argmax(dim=-1).item()) if greedy else int(torch.distributions.Categorical(logits=masked).sample().item())
            if self.instrument and state.turn_number >= 4:
                self.n_sens += 1
                if self.n_sens % 2 == 0:
                    self._sense(state, seat, dec, net, (mine, theirs, scalar_t, reps, kw), value, masked, full_mask)
        override = self._rule(state, seat, dec)
        if override is not None and dec.full_mask[override]:
            self.stats[f"override_changed_{self.mode}"] += override != action
            self.stats[f"override_fired_{self.mode}"] += 1
            action = override
        self._observe(state, seat, dec, action)
        self._count(state, seat, dec, action, False, window)
        chosen_pointer = None
        if action >= dec.n_fixed:
            cv, crow, _ident = dec.tokens[action - dec.n_fixed]
            chosen_pointer = (int(cv), np.asarray(crow, dtype=np.float32))
        self.hidden[seat], self.prev_action[seat], self.prev_pointer[seat] = new_hidden.clone(), action, chosen_pointer
        self._note_choice(state, seat, dec, action)
        entry = (dec.tokens, dec.scalar, dec.full_mask, action, 0.0, float(value))
        return A.DecisionResult(A._executor_for(state, action, dec.fixed_table, dec.identities), entry, None,
                                A._is_pass(action, dec.fixed_table))


def play_mirror(subject, opponent, decklist, n_games, seed, horizon=league_runner.HORIZON):
    """n_games greedy games, subject on seat 0 and opponent on seat 1, both with `decklist`. Returns one record per game:
    winner, turns, and per seat its outcome z and the instrumented windows/values."""
    agents, games = [subject, opponent], []

    def on_game_end(state):
        rec = {"winner": state.winner, "turns": state.turn_number, "seats": []}
        for seat, ag in enumerate(agents):
            z = 1.0 if state.winner == seat else -1.0
            died_turn = state.turn_number if state.winner is not None and state.winner != seat else None
            rec["seats"].append({
                "z": z, "attack": [dict(w, turn=t) for t, w in getattr(ag, "attack_win", {}).items()],
                "block": [dict(w, turn=t, died_this_turn=(died_turn == t)) for t, w in getattr(ag, "block_win", {}).items()],
                "values": [dict(v, z=z) for v in getattr(ag, "values", [])],
                "counter_turns": [t for t in getattr(ag, "opp_turns", {}).values() if t is not None],
                "instants": {c: dict(w) for c, w in getattr(ag, "casts", {}).items()},
                "wildfire": dict(getattr(ag, "wildfire", {})),
                "mana_wasted": state.players[seat].mana_burnt_total,
                "mana_wasted_single": state.players[seat].mana_burnt_total_single_pip,
                "usage": dict(getattr(ag, "usage", {}))})
        games.append(rec)

    pairing = constant_pairing(agents, [decklist, decklist], [deploy_reward_v6] * 2, [None, None])
    collect_rollout(pairing, n_games, horizon, random.Random(seed), device="cpu", record=False, greedy=True,
                    on_game_end=on_game_end)
    return games


def chunk_seed(seed, deck, c):
    # The deck appears twice (mirror games); kept that way so existing runs' seeds stay reproducible.
    return seed * 100003 + zlib.crc32(f"{deck}|{deck}".encode()) % 9973 * 101 + c


def run_chunk(task):
    league_dir, deck, n_games, c, seed, mode, snapshot = task
    torch.set_num_threads(1)
    s = chunk_seed(seed, deck, c)
    torch.manual_seed(s)
    decklists, vocab, deck_ctxs, _tables = play.pool()
    net, mul = play.load(league_dir, deck, snapshot)
    subject = ProbeAgent(net, mul, deck_ctxs[deck], mode, instrument=True)
    opponent = ProbeAgent(net, mul, deck_ctxs[deck], "none", instrument=(mode == "none"))
    games = play_mirror(subject, opponent, decklists[deck], n_games, s)
    mull = mulligan_table(mul, decklists[deck], vocab) if mode == "none" and c == 0 and isinstance(mul, MulliganNet) else None
    return {"deck": deck, "mode": mode, "chunk": c, "games": games, "stats": dict(subject.stats), "mulligan": mull}


def mulligan_table(mnet, decklist, vocab):
    """{"play"|"draw": {land count: share mulliganed}}: the greedy choice over MULL_VARIANTS sculpted 7-card hands."""
    probes = build_probe_hands_sampled(decklist, vocab, n_variants=MULL_VARIANTS)
    return {side: {lc: st["p_mulligan_mean"] for lc, st in probe_land_count_stats(mnet, probes, scalars=(0.0, flag)).items()}
            for side, flag in (("play", 1.0), ("draw", 0.0))}


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _wilson(k, n, ties=0):
    t = Tally(k, ties, n)
    lo, hi = wilson_interval(t)
    return {"share": t.score if n else None, "lo": lo if n else None, "hi": hi if n else None, "n": n}


def _ratio(a, b):
    return a / b if b else None


def _score(g):
    return 1.0 if g["winner"] == 0 else (0.5 if g["winner"] is None else 0.0)


def deck_quality(games):
    """The core metrics for one deck, pooled over both seats of every instrumented game."""
    seats = [s for g in games for s in g["seats"]]
    vs = [v for s in seats for v in s["values"]]
    mid = [v for v in vs if v["my"] >= 8 and v["opp"] >= 8]
    pp, pd = [v for v in vs if "p_pass" in v], [v for v in vs if "p_done" in v]
    zbar = _mean([v["z"] for v in vs])
    var_z = _mean([(v["z"] - zbar) ** 2 for v in vs]) if vs else None
    mse = _mean([(v["z"] - v["v"]) ** 2 for v in vs])
    bins = collections.defaultdict(list)
    for v in vs:
        bins[min(int((v["v"] + 1) * 5), 9)].append(v["z"])
    resid = {}
    for name, lo, hi in (("1-3", 1, 3), ("4-7", 4, 7), ("8-12", 8, 12), ("13+", 13, 10 ** 9)):
        sel = [v["z"] - v["v"] for v in vs if lo <= v["opp"] <= hi]
        resid[name] = {"mean": _mean(sel), "n": len(sel)}
    att = [w for s in seats for w in s["attack"] if w["n_eligible"] > 0]
    lethal = [w for w in att if w["free_lethal"]]
    blk = [w for s in seats for w in s["block"]]
    savable = [w for w in blk if w["savable"]]
    held = [t for s in seats for t in s["counter_turns"]]
    instants = collections.defaultdict(collections.Counter)
    wildfire, usage = collections.Counter(), collections.Counter()
    for s in seats:
        usage.update(s.get("usage", {}))
        for card, w in s["instants"].items():
            instants[card].update(w)
        wildfire.update(s["wildfire"])
    passes = sum(usage[k] for k in PASS_KEYS.values())
    return {
        "games": len(games), "seat_games": len(seats), "n_values": len(vs),
        "critic_life_response": {"mean": _mean([v["v_opp1"] - v["v"] for v in mid]), "n": len(mid)},
        "critic_self_life_response": {"mean": _mean([v["v_me1"] - v["v"] for v in mid]), "n": len(mid)},
        "attack_pass_response": {"mean": _mean([v["p_pass_opp1"] - v["p_pass"] for v in pp]), "n": len(pp)},
        "block_done_response": {"mean": _mean([v["p_done_me1"] - v["p_done"] for v in pd]), "n": len(pd)},
        "ev_vs_outcome": 1 - mse / var_z if var_z else None,
        "calibration": {f"{b / 5 - 1:+.1f}": {"mean_z": _mean(zs), "n": len(zs)} for b, zs in sorted(bins.items())},
        "residual_by_opp_life": resid,
        "free_lethal": _wilson(sum(w.get("declared_free", 0) >= w["opp_life"] for w in lethal), len(lethal)),
        # per 100 seat-games: unblocked incoming power >= my life with an eligible blocker left unused
        "fatal_noblocks_per_100": 100 * sum(w["incoming"] >= w["life"] > 0 and w["blockers_left"] > 0 for w in blk) / max(len(seats), 1),
        "savable_chump": {"windows": len(savable), "died": sum(w["died_this_turn"] for w in savable)},
        "blocks_per_attacker": sum(w["n_blocked"] for w in blk) / max(sum(w["n_attackers"] for w in blk), 1),
        "mean_turns": _mean([g["turns"] for g in games]),
        "zero_attack_share": _mean([w.get("declared_power", 0) == 0 for w in att]),
        # behavior probes (module docstring)
        "counter_tapped_out": {"share": _mean([not t for t in held]), "n": len(held)},
        "instant_timing": {card: dict(w) for card, w in sorted(instants.items())},
        "wildfire_targets": dict(wildfire),
        "wasted_mana_per_game": {"all": _mean([s["mana_wasted"] for s in seats]),
                                 "single_pip": _mean([s["mana_wasted_single"] for s in seats])},
        "holds_usage": {"decisions_per_seat_game": _ratio(usage["decisions"], len(seats)),
                        "asked_share": _ratio(usage["asked"], usage["asked"] + usage["held"]),
                        "hold_main_share": _ratio(usage["hold_main"], passes),
                        "hold_end_share": _ratio(usage["hold_end"], passes),
                        "checkins_per_seat_game": _ratio(usage["checkin"], len(seats)),
                        "checkin_kept_share": _ratio(usage["checkin_kept"], usage["checkin"]),
                        "lifts_per_seat_game": {r: _ratio(usage[f"lift_{r}"], len(seats))
                                                for r in (holds.LIFT_STACK, holds.LIFT_TARGET, holds.LIFT_TURN)},
                        "missed_land_drop_share": _ratio(usage["missed_land"], usage["own_end_turns"]),
                        "counts": dict(usage)},
    }


def summarize(chunks, suite):
    """chunks: run_chunk results. Returns {"suite", "decks": {deck: deck_quality}, "modes": {mode: {deck|ALL: score + paired}}}."""
    by = collections.defaultdict(list)  # (mode, deck) -> chunks, in chunk order
    for r in sorted(chunks, key=lambda r: r["chunk"]):
        by[(r["mode"], r["deck"])].append(r)
    decks = sorted({r["deck"] for r in chunks})
    out = {"suite": suite, "decks": {d: deck_quality([g for r in by[("none", d)] for g in r["games"]]) for d in decks}}
    for d in decks:
        out["decks"][d]["mulligan_by_lands"] = next((r["mulligan"] for r in by[("none", d)] if r.get("mulligan")), None)
    if len(SUITES[suite]) > 1:
        out["modes"] = {}
        for mode in SUITES[suite]:
            rows, pooled = {}, collections.Counter()
            for d in decks:
                base = [_score(g) for r in by[("none", d)] for g in r["games"]]
                mine = [_score(g) for r in by[(mode, d)] for g in r["games"]]
                n = min(len(base), len(mine))
                diff = [mine[i] - base[i] for i in range(n)]
                wins, ties = sum(x == 1.0 for x in mine), sum(x == 0.5 for x in mine)
                stats = collections.Counter()
                for r in by[(mode, d)]:
                    stats.update(r["stats"])
                rows[d] = {"score": _wilson(wins, len(mine), ties), "paired": {"n": n, "flips": sum(x != 0 for x in diff),
                                                                                "net": sum(diff)}, "overrides": dict(stats)}
                pooled.update({"wins": wins, "ties": ties, "games": len(mine), "n": n,
                               "flips": rows[d]["paired"]["flips"], "net": sum(diff)})
            rows["ALL"] = {"score": _wilson(pooled["wins"], pooled["games"], pooled["ties"]),
                           "paired": {"n": pooled["n"], "flips": pooled["flips"], "net": pooled["net"]}}
            out["modes"][mode] = rows
    return out


def _f(x, fmt):
    return "  -  " if x is None else format(x, fmt)


def print_table(summary):
    print(f"{'deck':16s} {'turns':>5} {'EV':>6} {'dV(o->1)':>9} {'dV(m->1)':>9} {'dPpass':>7} {'dPdone':>7} {'lethal':>7}"
          f" {'fatalNB':>7} {'blk/att':>7} {'zeroAtk':>7}")
    for d, q in summary["decks"].items():
        print(f"{d:16s} {_f(q['mean_turns'], '5.1f')} {_f(q['ev_vs_outcome'], '6.3f')}"
              f" {_f(q['critic_life_response']['mean'], '+9.3f')} {_f(q['critic_self_life_response']['mean'], '+9.3f')}"
              f" {_f(q['attack_pass_response']['mean'], '+7.3f')} {_f(q['block_done_response']['mean'], '+7.3f')}"
              f" {_f(q['free_lethal']['share'], '7.1%')} {q['fatal_noblocks_per_100']:7.1f} {q['blocks_per_attacker']:7.1%}"
              f" {_f(q['zero_attack_share'], '7.1%')}")
    print(f"\n{'deck':16s} {'tappedOut':>13} {'waste/g':>7} {'avoid/g':>7}  share mulliganed (greedy) on the play, by lands 0..7")
    for d, q in summary["decks"].items():
        t, w, m = q["counter_tapped_out"], q["wasted_mana_per_game"], (q.get("mulligan_by_lands") or {}).get("play", {})
        mull = " ".join(_f(m.get(lc), ".2f") for lc in range(8)) if m else "-"
        print(f"{d:16s} {_f(t['share'], '6.1%')} n={t['n']:<4d} {_f(w['all'], '7.2f')} {_f(w['single_pip'], '7.2f')}  {mull}")
    print(f"\n{'deck':16s} {'dec/game':>8} {'asked':>7} {'holdMain':>8} {'holdEnd':>7} {'chk/g':>6} {'kept':>6}"
          f" {'lift stack/target/turn per game':>31} {'noLand':>7}  (hold readouts)")
    for d, q in summary["decks"].items():
        h = q["holds_usage"]
        lifts = "/".join(_f(v, ".2f") for v in h["lifts_per_seat_game"].values())
        print(f"{d:16s} {_f(h['decisions_per_seat_game'], '8.1f')} {_f(h['asked_share'], '7.1%')}"
              f" {_f(h['hold_main_share'], '8.1%')} {_f(h['hold_end_share'], '7.1%')}"
              f" {_f(h['checkins_per_seat_game'], '6.2f')} {_f(h['checkin_kept_share'], '6.1%')} {lifts:>31}"
              f" {_f(h['missed_land_drop_share'], '7.1%')}")
    for d, q in summary["decks"].items():
        for card, w in q["instant_timing"].items():
            print(f"  {d} {card}: " + ", ".join(f"{k} {n}" for k, n in sorted(w.items(), key=lambda kv: -kv[1])))
        if q["wildfire_targets"]:
            print(f"  {d} Cleansing Wildfire targets: " + ", ".join(f"{k} {n}" for k, n in sorted(q["wildfire_targets"].items())))
    for mode, rows in summary.get("modes", {}).items():
        a = rows["ALL"]
        print(f"  mode {mode:9s} score {_f(a['score']['share'], '.1%')} [{_f(a['score']['lo'], '.1%')}, {_f(a['score']['hi'], '.1%')}]"
              f" n={a['score']['n']}  paired vs none: flips {a['paired']['flips']} net {a['paired']['net']:+.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--league", required=True)
    ap.add_argument("--snapshot", type=int, default=None, help="snapshot id (default: live)")
    ap.add_argument("--suite", choices=sorted(SUITES), default="core")
    ap.add_argument("--games", type=int, default=100, help="games per deck (per mode)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--raw", help="also write the per-game records here")
    args = ap.parse_args()
    league_dir = str(CHECKPOINTS_DIR / args.league)
    decks = available_decks(league_dir)
    assert decks, f"no decks with a live.pt under {league_dir}"
    out = Path(args.out or f"../logs/quality/{args.league}_{'live' if args.snapshot is None else args.snapshot}_{args.suite}.json")
    tasks = [(league_dir, d, min(CHUNK, args.games - c), c, args.seed, mode, args.snapshot)
             for mode in SUITES[args.suite] for d in decks for c in range(0, args.games, CHUNK)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        chunks = list(ex.map(run_chunk, tasks))
    summary = {"league": args.league, "snapshot": args.snapshot, "games_per_deck": args.games, "seed": args.seed,
               **summarize(chunks, args.suite)}
    print_table(summary)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    if args.raw:
        Path(args.raw).write_text(json.dumps(chunks))


if __name__ == "__main__":
    main()
