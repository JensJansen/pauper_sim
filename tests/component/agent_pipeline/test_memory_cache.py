"""The memory arm: a memory network's per-game record cache (rl.decision.agent._RecordCache) gives the encoder
what recomputing the whole record gives it, at every decision of real games.

While playing, each seat's cache tokenizes that seat's view of the record events since its last decision, embeds only
their tokens, and keeps their keys, values and normalized rows; a decision reads BOS and the window of the newest
memory_events enabled events. The recompute embeds the seat's whole final tape at once and reads the same window
through record_memory's band (lo, hi, now from record_tokens.window), as ppo_update and unit_health replay a buffer. The
two must give the same encoder outputs (atol 1e-5), with a window that never fills (512 events) and with one that
truncates (8). The tape the buffer gets is exactly the seat's own view of the record up to each decision, one cache per
seat and game.

The window test perturbs one record event just older than a decision's window of 8 events (nothing changes) and the
oldest one inside it (the outputs move), in the cached path. Its PPO-path half, the same perturbations through
ppo_update's replay (rl.training.ppo._record_windows and _chunk_memory), is
tests/component/training/test_rollout_update_equivalence.py's test_the_update_reads_each_steps_window_and_nothing_older,
on _window_case below."""
import functools
import random

import numpy as np
import pytest
import torch

import game
import rl.decision.agent as A
from rl.decision.agent import AlwaysKeep, SeatAgent
from rl.league.league_runner import build_deck_net
from rl.model.features import TOKEN_FEATURE_DIM
from rl.model.record_tokens import DEFAULT_MEMORY_KINDS, RecordTape, pad_tapes, window
from rl.rewards import flat_win_loss_reward
from rl.roster import build_pool
from rl.training.train import _constant_pairing, collect_rollout

SMALL = {"d_model": 16, "n_heads": 2, "n_layers": 1, "dim_feedforward": 32}
DECKS = ("elves", "rakdos_madness")  # two decks, so each network plays one seat and records into its own bucket
HORIZON = 16


@functools.lru_cache(maxsize=None)
def _pool():
    return build_pool()  # cwd=src/ (conftest), once per session


def _agents(memory=True, memory_events=512, seed=0):
    decklists, vocab, ctxs, tables = _pool()
    torch.manual_seed(seed)
    enc = {**SMALL, "memory": memory, "memory_events": memory_events} if memory else SMALL
    return [SeatAgent(build_deck_net(vocab.size, len(tables[d]), (16, 16), enc).eval(), AlwaysKeep(), ctxs[d])
            for d in DECKS]


def _collect(agents, n_games, seed, record=True):
    decklists = _pool()[0]
    pairing = _constant_pairing(agents, [decklists[d] for d in DECKS], [flat_win_loss_reward()] * 2, list(DECKS))
    return collect_rollout(pairing, n_games, HORIZON, random.Random(seed), device="cpu", record=record)


def _episodes(buf):
    bounds, start = [], 0
    for i, done in enumerate(buf.done):
        if done:
            bounds.append((start, i + 1))
            start = i + 1
    return bounds


@pytest.mark.parametrize("memory_events", [512, 8])
def test_the_cache_gives_what_recomputing_the_record_gives_at_every_decision(memory_events):
    agents = _agents(memory_events=memory_events)
    played = {id(a.main.encoder): [] for a in agents}  # per encoder, in order: (state inputs, outputs) of each forward

    def capture(module, args, kwargs, output):
        if kwargs.get("memory") is not None:
            played[id(module)].append((args, output))

    hooks = [a.main.encoder.register_forward_hook(capture, with_kwargs=True) for a in agents]
    try:
        buffers, _mull, n_games = _collect(agents, 3, seed=memory_events)
    finally:
        for h in hooks:
            h.remove()
    assert n_games == 3
    for agent, deck in zip(agents, DECKS):
        enc, buf = agent.main.encoder, buffers[deck]
        # one forward with memory per recorded decision, in the same order
        assert len(played[id(enc)]) == len(buf) > 0 and all(m is not None for m in buf.memory)
        bounds = _episodes(buf)
        assert len(bounds) == 3 and len({id(m[0]) for m in buf.memory}) == 3, "one tape per episode"
        for s, e in bounds:
            assert all(m[0] is buf.memory[s][0] for m in buf.memory[s:e]), "every step of an episode holds its tape"
            assert all(a[1] <= b[1] for a, b in zip(buf.memory[s:e - 1], buf.memory[s + 1:e]))
        embedded, truncated = {}, 0
        for (args, cached), (tape, now) in zip(played[id(enc)], buf.memory, strict=True):
            with torch.inference_mode():
                if id(tape) not in embedded:  # the whole final tape, embedded at once
                    batch = pad_tapes([tape], "cpu")
                    embedded[id(tape)] = (enc.embed_record(batch), batch.pad)
                E, pad = embedded[id(tape)]
                lo, hi = window(tape, now, memory_events)
                truncated += lo > 0
                memory = enc.record_memory(E, pad, *(torch.tensor([[int(x)]]) for x in (lo, hi, now)))
                again = enc(*args, memory=memory)
            for got, want in zip(again, cached, strict=True):
                torch.testing.assert_close(got, want, atol=1e-5, rtol=0)
        assert truncated > 0 if memory_events == 8 else truncated == 0


def test_each_cache_holds_its_own_seats_view_of_its_own_game(monkeypatch):
    """The tape the buffer gets is record_tokens' tokens of exactly the record entries before each decision, as that
    seat sees them (not as the opponent does), with now = the enabled events among them; and reset() starts every game
    with new caches."""
    reads = []
    real_read = A._RecordCache.read

    def spy(self, record_log):
        memory = real_read(self, record_log)
        reads.append((self, record_log, len(record_log), int(memory.now)))
        return memory

    monkeypatch.setattr(A._RecordCache, "read", spy)
    agents = _agents()
    _collect(agents, 3, seed=1, record=False)
    vocab = _pool()[1]
    caches = {id(c): c for c, *_ in reads}
    assert len(caches) == 6, "one cache per seat and game"
    assert len({id(log) for _c, log, _n, _now in reads}) == 3
    for cache in caches.values():
        mine = [(log, n, now) for c, log, n, now in reads if c is cache]
        assert len({id(log) for log, _n, _now in mine}) == 1, "a cache reads one game's record: reset() drops it"
        log = mine[0][0]
        for _log, n, now in mine:
            assert now == sum(e["kind"] in DEFAULT_MEMORY_KINDS for e in log[:n])
        n = mine[-1][1]
        own = RecordTape().extend(log[:n], cache.seat, vocab).arrays()
        theirs = RecordTape().extend(log[:n], 1 - cache.seat, vocab).arrays()
        got = cache.tape.arrays()
        assert own.keys() == got.keys() and all(np.array_equal(own[k], got[k]) for k in own)
        assert not np.array_equal(theirs["card"], got["card"]), "the opponent's view differs (its draws are hidden)"


def _window_case():
    """(record, decisions, old, inside) for a window of 8 events: a real game's omniscient record; the record lengths at
    two decisions of seat 0 (20, then 40 enabled events read, so the second one's window is events 32 to 39); and the
    record with event 31 (just older than that window) or event 32 (its oldest) perturbed. The perturbation moves the
    event's turn by 50, which changes every token's dense turn column."""
    decklists, _vocab, _ctxs, _tables = _pool()
    agents = _agents(memory=False)  # the record is the engine's: who plays does not matter
    record = []

    def choose(state):
        result = agents[state.active_idx].decide(state, state.active_idx, HORIZON, "cpu")
        return None if result.is_pass else result.executor

    game.run_multiplayer_game([decklists[d] for d in DECKS], random.Random(0), 0, choose, horizon=HORIZON,
                              combat_enabled=True, record_log=record)
    enabled = [i for i, e in enumerate(record) if e["kind"] in DEFAULT_MEMORY_KINDS]
    assert len(enabled) >= 40

    def perturbed(j):
        out = list(record)
        out[enabled[j]] = {**record[enabled[j]], "turn": record[enabled[j]]["turn"] + 50}
        return out

    return record, (enabled[19] + 1, enabled[39] + 1), perturbed(31), perturbed(32)


def test_a_decision_reads_only_its_window_in_the_cached_path():
    record, decisions, old, inside = _window_case()
    vocab = _pool()[1]
    torch.manual_seed(1)
    enc = build_deck_net(vocab.size, 5, (16, 16), {**SMALL, "memory": True, "memory_events": 8}).encoder.eval()
    gen = torch.Generator().manual_seed(2)
    features = torch.rand(1, 5, TOKEN_FEATURE_DIM, generator=gen)
    features[0, :, -1] = torch.tensor([1.0, 1.0, 0.0, 0.0, 1.0])  # both sides present
    state = (torch.randint(1, vocab.size, (1, 5), generator=gen), features, torch.zeros(1, 5, dtype=torch.bool),
             features[:, :, -1])

    def outputs(rec):
        cache = A._RecordCache(enc, 0, vocab)
        for n in decisions:  # read as the game would: a few events at a time
            memory = cache.read(rec[:n])
        lo, hi = window(cache.tape, 40, 8)
        assert int(memory.now) == 40 and memory.k.shape[2] == 1 + int(memory.hi) == 1 + hi - lo, "BOS, then the window"
        with torch.inference_mode():
            return enc(*state, memory=memory)

    base = outputs(record)
    assert all(torch.equal(a, b) for a, b in zip(outputs(old), base, strict=True)), "event 31 is outside the window"
    moved = max(float((a - b).abs().max()) for a, b in zip(outputs(inside), base, strict=True))
    assert moved > 1e-6, "event 32 is the window's oldest: perturbing it must move the outputs"
