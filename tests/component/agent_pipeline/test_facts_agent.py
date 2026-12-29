"""Test C's facts agent on real games (rl.model.facts through rl.decision.agent.SeatAgent;
docs/experiments/2026-12-28_injected_facts.md): dmir_terror, the deck with Brainstorm, against each other league deck,
small random facts networks, the record on.

- Nothing hidden reaches the facts: renaming every card a seat can't see, in a copy of the record, leaves that seat's
  facts unchanged after every event.
- The facts agree with _Labels, an independent reading of the omniscient record (the memory arm's probe labels, kept
  here when the probe was removed, 2026-12-28): the top card wherever a put_on_top card is on top, the opponent's casts
  always, and the known hand within the names seen entering the opponent's hand.
- A facts agent's buffer entries carry the facts after the scalars, a baseline's don't; a mirror keeps one tracker per
  seat; one PPO update moves the facts projection."""
import functools
import random

import pytest
import torch

from game.record import seat_view
from rl.decision.agent import AlwaysKeep, SeatAgent
from rl.league.league_runner import build_deck_net
from rl.model.deck import SCALAR_FEATURE_DIM
from rl.model.facts import FACT_KINDS, FactsTracker
from rl.rewards import flat_win_loss_reward
from rl.roster import build_pool
from rl.training.ppo import ppo_update
from rl.training.train import _constant_pairing, collect_rollout

SMALL = {"d_model": 16, "n_heads": 2, "n_layers": 1, "dim_feedforward": 32}
OPPONENTS = ("elves", "rakdos_madness", "mono_red_rally")
N_GAMES, HORIZON = 4, 14
RENAMED = "Lightning Bolt"  # what every hidden name becomes in the renamed copy (any real card works)


def _continues(e, prev):
    """Is move `e` the next card of `prev`'s move? (one event per card, library positions rising by one)"""
    if prev is None or e["kind"] != "move" or prev["kind"] != "move":
        return False
    if any(e[k] != prev[k] for k in ("owner", "from_zone", "to_zone", "reason", "turn", "phase")):
        return False
    rising = False
    for k in ("from_pos", "to_pos"):
        p, q = e[k], prev[k]
        if isinstance(p, int) and isinstance(q, int):
            if p != q + 1:
                return False
            rising = True
        elif p != q:
            return False
    return rising


class _Labels:
    """The memory probe's labels for one seat, event by event over the omniscient record: the names seen entering the
    opponent's hand, the seat's known library prefix from the top ([name, put on top by Brainstorm]), and the
    opponent's casts in its most recent turn, copies left out."""

    def __init__(self, seat):
        self.seat, self.opp = seat, 1 - seat
        self.revealed, self.library, self.opp_turn, self.opp_casts = set(), [], None, set()
        self._prev, self._card = None, 0  # the previous event; the index of this card within its move

    def see(self, e):
        self._card = self._card + 1 if _continues(e, self._prev) else 0
        self._prev, kind = e, e["kind"]
        if kind == "move":
            self._move(e)
        elif kind == "cast":
            if e["controller"] == self.opp and not e["copy"] and e["turn"] == self.opp_turn:
                self.opp_casts.add(e["card"])
        elif kind == "turn" and e["player"] == self.opp:
            self.opp_turn, self.opp_casts = e["turn"], set()
        elif kind == "shuffle" and e["owner"] == self.seat:
            self.library.clear()

    def _move(self, e):
        owner, name = e["owner"], e["card"]
        if e["to_zone"] == "hand" and owner == self.opp and seat_view(e, self.seat)["card"] is not None:
            self.revealed.add(name)
        if owner != self.seat:
            return
        lib = self.library
        if e["from_zone"] == "library":
            p = e["from_pos"]
            if p is None:
                lib.clear()
            elif p != "bottom" and p - self._card < len(lib):
                del lib[p - self._card]
        if e["to_zone"] == "library":
            q = e["to_pos"]
            if q is None:
                lib.clear()
            elif q != "bottom" and q <= len(lib):
                lib.insert(q, [name, e["reason"] == "put_on_top"])


@functools.lru_cache(maxsize=None)
def _pool():
    return build_pool()  # cwd=src/ (conftest), once per session


def _net(deck, facts, seed=0):
    _decklists, vocab, _ctxs, tables = _pool()
    torch.manual_seed(seed)
    return build_deck_net(vocab.size, len(tables[deck]), (16, 16), {**SMALL, "facts": facts}).eval()


def _play(agents, decks, n_games, seed=0, on_game_end=None):
    decklists = _pool()[0]
    pairing = _constant_pairing(agents, [decklists[d] for d in decks], [flat_win_loss_reward()] * 2, list(decks))
    return collect_rollout(pairing, n_games, HORIZON, random.Random(seed), device="cpu", on_game_end=on_game_end)


@functools.lru_cache(maxsize=None)
def _games():
    """[(opponent deck, [record logs])]: dmir_terror against each opponent, both seats facts networks."""
    ctxs = _pool()[2]
    out = []
    for opp in OPPONENTS:
        logs = []
        agents = [SeatAgent(_net(d, True), AlwaysKeep(), ctxs[d]) for d in ("dmir_terror", opp)]
        _play(agents, ("dmir_terror", opp), N_GAMES, on_game_end=lambda state, logs=logs: logs.append(state.record_log))
        out.append((opp, logs))
    return out


def _states(log, seat):
    """The seat's facts after each event of log, through FactsTracker.read (as the agent reads them), as the vector's
    nonzero indices."""
    vocab, t = _pool()[1], FactsTracker(seat)
    return [tuple(i for i, x in enumerate(t.read(log[:n], vocab)) if x) for n in range(1, len(log) + 1)]


@pytest.mark.parametrize("seat", [0, 1])
def test_renaming_every_card_a_seat_cannot_see_leaves_its_facts_unchanged(seat):
    renamed_any = 0
    for _opp, logs in _games():
        for log in logs:
            renamed = []
            for e in log:
                hidden = e["kind"] == "move" and seat_view(e, seat)["card"] is None and e["card"] != RENAMED
                renamed.append({**e, "card": RENAMED} if hidden else e)
                renamed_any += hidden
            assert _states(renamed, seat) == _states(log, seat)
    assert renamed_any > 0, "no hidden move in the corpus: the check checked nothing"


@pytest.mark.parametrize("seat", [0, 1])
def test_the_facts_agree_with_an_independent_reading_of_the_record(seat):
    t2_checked = 0
    for _opp, logs in _games():
        for log in logs:
            probe, facts = _Labels(seat), FactsTracker(seat)
            for e in log:
                probe.see(e)
                facts.see(seat_view(e, seat))
                if probe.library and probe.library[0][1]:  # T2 is defined: a put_on_top card on top
                    assert facts.library and facts.library[0] == probe.library[0][0]
                    t2_checked += 1
                assert facts.opp_casts == probe.opp_casts
                assert {n for n, c in facts.opp_hand.items() if c} <= probe.revealed
    if seat == 0:  # dmir_terror's seat: the corpus must reach a Brainstorm put-back
        assert t2_checked > 0, "no Brainstorm put-back in the corpus: the top-card check checked nothing"


def test_a_facts_agents_entries_carry_the_facts_after_the_scalars_and_a_baselines_dont():
    ctxs, vocab = _pool()[2], _pool()[1]
    agents = [SeatAgent(_net("dmir_terror", True), AlwaysKeep(), ctxs["dmir_terror"]),
              SeatAgent(_net("elves", False), AlwaysKeep(), ctxs["elves"])]
    buffers, _mull, _played = _play(agents, ("dmir_terror", "elves"), 1)
    assert {len(s) for s in buffers["dmir_terror"].scalar} == {SCALAR_FEATURE_DIM + FACT_KINDS * vocab.size}
    assert {len(s) for s in buffers["elves"].scalar} == {SCALAR_FEATURE_DIM}


def test_a_mirror_keeps_one_tracker_per_seat_and_reset_drops_them():
    agent = SeatAgent(_net("dmir_terror", True), AlwaysKeep(), _pool()[2]["dmir_terror"])
    seen = []
    _play([agent, agent], ("dmir_terror", "dmir_terror"), 1,
          on_game_end=lambda state: seen.append({s: (t.seat, id(t)) for s, t in agent.facts.items()}))
    assert {s: t[0] for s, t in seen[0].items()} == {0: 0, 1: 1} and seen[0][0][1] != seen[0][1][1]
    agent.reset()
    assert agent.facts == {}


def test_one_ppo_update_on_a_facts_buffer_moves_the_projection():
    ctxs = _pool()[2]
    net = _net("dmir_terror", True)
    agents = [SeatAgent(net, AlwaysKeep(), ctxs["dmir_terror"]), SeatAgent(_net("elves", True), AlwaysKeep(), ctxs["elves"])]
    buffers, _mull, _played = _play(agents, ("dmir_terror", "elves"), 2)
    net.train()
    before = net.facts_proj.weight.detach().clone()
    ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-3), buffers["dmir_terror"], "cpu", n_epochs=1)
    assert not torch.equal(net.facts_proj.weight, before)
