"""The memory arm and test C's facts arm: collect_rollout turns the engine's public game record on (record_log=[]) for
a game iff one of its agents reads it (SeatAgent.uses_record: a memory or facts network), so a game between baselines
runs exactly as before the record existed (record_log None). A memory or facts agent in a game without the record raises
at its first real decision -- a pregame or forced decision reads nothing -- instead of playing blind."""
import functools
import random
import types

import pytest
import torch

import game
from rl.decision.agent import PREGAME_KINDS, AlwaysKeep, SeatAgent, _build_decision
from rl.league.league_runner import build_deck_net
from rl.rewards import flat_win_loss_reward
from rl.roster import build_pool
from rl.training.train import _constant_pairing, collect_rollout

SMALL = {"d_model": 16, "n_heads": 2, "n_layers": 1, "dim_feedforward": 32}
DECKS = ("elves", "rakdos_madness")
HORIZON = 6


@functools.lru_cache(maxsize=None)
def _pool():
    return build_pool()  # cwd=src/ (conftest), once per session


def _agent(deck, memory=False, facts=False):
    _decklists, vocab, ctxs, tables = _pool()
    torch.manual_seed(0)
    net = build_deck_net(vocab.size, len(tables[deck]), (16, 16), {**SMALL, "memory": memory, "facts": facts})
    return SeatAgent(net.eval(), AlwaysKeep(), ctxs[deck])


def test_the_record_is_on_iff_an_agent_of_the_game_reads_it(monkeypatch):
    passed = []
    real = game.run_multiplayer_game

    def spy(*args, **kwargs):  # the engine entry collect_rollout calls: note what it was given, then play for real
        record_log = kwargs.get("record_log", "absent")
        passed.append(record_log if record_log in (None, "absent") else ("on", len(record_log)))
        return real(*args, **kwargs)

    monkeypatch.setattr(game, "run_multiplayer_game", spy)
    decklists = _pool()[0]
    base = [_agent(d, memory=False) for d in DECKS]
    mem = [_agent(d, memory=True) for d in DECKS]
    facts = [_agent(d, facts=True) for d in DECKS]
    assert [a.uses_record for a in base + mem + facts] == [False, False, True, True, True, True]
    plain = types.SimpleNamespace(decide=base[0].decide, reset=base[0].reset)  # an agent type without uses_record
    cases = [((base[0], base[1]), None), ((plain, base[1]), None), ((base[0], mem[1]), ("on", 0)),
             ((mem[0], base[1]), ("on", 0)), ((mem[0], mem[1]), ("on", 0)), ((base[0], facts[1]), ("on", 0)),
             ((facts[0], base[1]), ("on", 0)), ((facts[0], mem[1]), ("on", 0))]
    for agents, want in cases:
        pairing = _constant_pairing(list(agents), [decklists[d] for d in DECKS], [flat_win_loss_reward()] * 2,
                                    list(DECKS))
        collect_rollout(pairing, 1, HORIZON, random.Random(0), device="cpu", record=False)
        assert passed[-1] == want, f"{[getattr(a, 'uses_record', None) for a in agents]}: record_log {passed[-1]}"


@pytest.mark.parametrize("kind", ["memory", "facts"])
def test_a_record_reader_without_the_record_raises_at_its_first_real_decision(kind):
    decklists, _vocab, _ctxs, _tables = _pool()
    agent = _agent(DECKS[0], **{kind: True})
    real_decision = []

    def choose(state):
        seat = state.active_idx
        pending = state.pending_resolution
        pregame = pending is not None and pending["kind"] in PREGAME_KINDS
        real_decision.append(not pregame and _build_decision(state, seat, agent.deck_ctx, HORIZON).sole_action is None)
        result = agent.decide(state, seat, HORIZON, "cpu")
        return None if result.is_pass else result.executor

    with pytest.raises(RuntimeError, match=r"this agent reads the game record: run the game with record_log=\[\]"):
        game.run_multiplayer_game([decklists[DECKS[0]]] * 2, random.Random(0), 0, choose, horizon=HORIZON,
                                  combat_enabled=True)  # record_log left at its default, None
    assert real_decision[-1] and not any(real_decision[:-1]) and len(real_decision) > 1, (
        "the pregame and forced decisions before it must read nothing; the first real one raises")
