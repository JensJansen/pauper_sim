"""P7's batched collector (rl.training.batched) against the sequential path, on small networks built from seeds.

G5, a game played in a batch is the game played alone. The same per-game seeds go through collect_rollout one game at a
time (torch.manual_seed(the torch seed), then random.Random(the game seed): what collect_rollout_batched gives each game)
and through collect_rollout_batched at K = 1, 4 and 16 games in flight. At K = 1 every forward is a batch of one, so
the buffers are bitwise equal. At 4 and 16 the actions, rewards, done flags, tokens, scalars, masks, record tapes and
mulligan transitions are equal, and log-probabilities and values within 1e-5 (the plan's rounding allowance). Cases:
sampled and greedy play, baseline, memory, facts and hold networks (the facts projection drawn at random, so the facts
move play; a hold network's held windows build nothing, so a held game must batch as it plays alone), deploy_reward_v6 (its mana-burn charges), and league collection against live and frozen-snapshot opponents
with stratified hands, outcomes included. The league case is
also the two hazards: games in flight against one cached snapshot agent, and each game credited to its own opponent.

G4, the batched path computes the same decision function: shadow mode recomputes every batched row through the
batch-of-1 forward (batched.Shadow), with up to 8 games in flight."""
import functools
import random

import numpy as np
import pytest
import torch

from rl.decision.agent import AlwaysKeep, SeatAgent
from rl.decision.holds import pass_index
from rl.league.league import LeaguePool
from rl.league.league_runner import build_deck_net
from rl.model.mulligan import MulliganNet
from rl.rewards import deploy_reward_v6
from rl.roster import build_pool
from rl.training import batched as B
from rl.training.train import RolloutBuffer, constant_pairing, collect_rollout, collect_rollout_league

DECKS = ("elves", "rakdos_madness")
HORIZON = 14
LEAGUE_HORIZON = 60  # past decking: every game has a winner, so each one's outcome is recorded
N_GAMES = 12
SMALL = {"d_model": 16, "n_heads": 2, "n_layers": 1, "dim_feedforward": 32}
TOL = B.ALLOWANCE  # the owner's rounding allowance


@functools.lru_cache(maxsize=None)
def _pool():
    return build_pool()  # cwd=src/ (conftest), once per session


def _nets(kind, seed=0):
    _decklists, vocab, _ctxs, tables = _pool()
    torch.manual_seed(seed)
    enc = {"baseline": SMALL, "memory": {**SMALL, "memory": True, "memory_events": 64},
           "facts": {**SMALL, "facts": True}, "holds": {**SMALL, "holds": True}}[kind]
    nets = {d: build_deck_net(vocab.size, len(tables[d]), (16, 16), enc).eval() for d in DECKS}
    for d, net in nets.items():
        if kind == "facts":  # zero at init: draw it so the facts reach the logits
            torch.nn.init.normal_(net.facts_proj.weight)
        if kind == "holds":  # init ties the hold rows to Pass exactly: draw them, or greedy picks between them by rounding
            net.init_hold_rows(pass_index(tables[d]))
            with torch.no_grad():
                torch.nn.init.normal_(net.non_targeting_head.weight[-2:])
    return nets, {d: MulliganNet(nets[d].encoder).eval() for d in DECKS}


def _pairing(nets, mulls):
    decklists, _vocab, ctxs, _tables = _pool()
    agents = [SeatAgent(nets[d], mulls[d], ctxs[d]) for d in DECKS]
    return constant_pairing(agents, [decklists[d] for d in DECKS], [deploy_reward_v6] * 2, list(DECKS))


def _seeds(seed, n=N_GAMES):
    """The per-game (game seed, torch seed) pairs collect_rollout_batched draws from random.Random(seed)."""
    r = random.Random(seed)
    return [(r.getrandbits(63), r.getrandbits(63)) for _ in range(n)]


def _merge(into, got):
    bufs, mulls = into
    for deck, buf in got[0].items():
        bufs.setdefault(deck, RolloutBuffer()).extend(buf)
    for deck, entries in got[1].items():
        mulls.setdefault(deck, []).extend(entries)


def _sequential(pairing, seed, greedy):
    out = ({}, {})
    for game_seed, torch_seed in _seeds(seed):
        torch.manual_seed(torch_seed)
        _merge(out, collect_rollout(pairing, 1, HORIZON, random.Random(game_seed), greedy=greedy)[:2])
    return out


def _batched(pairing, seed, k, greedy, shadow=None):
    bufs, mulls, played = B.collect_rollout_batched(pairing, N_GAMES, HORIZON, random.Random(seed), k, greedy=greedy,
                                                    shadow=shadow)
    assert played == N_GAMES
    return bufs, mulls


def _exact(a, b, where):
    """Bitwise equality of nested entries; engine objects (token identities) are per-run and skipped."""
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b), where
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and np.array_equal(a, b), where
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _exact(x, y, (where, i))
    elif a is None or isinstance(a, (bool, int, float, str, np.generic)):
        assert a == b, where


def _tape(t):
    return (t.n_tokens, t.n_events, t._n_paid, {k: v[:t.n_tokens].tobytes() for k, v in t._tok.items()},
            t._paid[:t._n_paid].tobytes())


def _compare(ref, got, exact):
    (rb, rm), (gb, gm) = ref, got
    assert rb.keys() == gb.keys() and rb, (sorted(rb), sorted(gb))
    for deck in rb:
        x, y = rb[deck], gb[deck]
        assert len(x) == len(y) > 0, deck
        assert x.action == y.action and x.reward == y.reward and x.done == y.done, deck
        for i in range(len(x)):
            _exact([(v, r) for v, r, _id in x.token_lists[i]], [(v, r) for v, r, _id in y.token_lists[i]], (deck, i))
            _exact(x.scalar[i], y.scalar[i], (deck, i))
            _exact(x.mask[i], y.mask[i], (deck, i))
            if x.memory[i] is None:
                assert y.memory[i] is None, (deck, i)
            else:
                assert x.memory[i][1] == y.memory[i][1] and _tape(x.memory[i][0]) == _tape(y.memory[i][0]), (deck, i)
        if exact:
            assert x.logp == y.logp and x.value == y.value, deck
        else:
            assert np.allclose(x.logp, y.logp, atol=TOL, rtol=0), (deck, np.abs(np.subtract(x.logp, y.logp)).max())
            assert np.allclose(x.value, y.value, atol=TOL, rtol=0), (deck, np.abs(np.subtract(x.value, y.value)).max())
    assert rm.keys() == gm.keys()
    for deck in rm:  # the mulligan net decides inline, one game at a time: bitwise at every K
        _exact(rm[deck], gm[deck], deck)


@pytest.mark.parametrize("greedy", [False, True], ids=["sampled", "greedy"])
@pytest.mark.parametrize("kind", ["baseline", "memory", "facts", "holds"])
def test_a_game_played_in_a_batch_is_the_game_played_alone(kind, greedy):
    nets, mulls = _nets(kind)
    pairing = _pairing(nets, mulls)
    ref = _sequential(pairing, 7, greedy)
    assert sum(len(b) for b in ref[0].values()) > 100 and ref[1], "the case must record real games"
    for k in (1, 4, 16):
        _compare(ref, _batched(pairing, 7, k, greedy), exact=k == 1)


def test_league_collection_in_a_batch_is_league_collection_alone(tmp_path):
    """The training deck against its mirror, the other deck's live net and frozen snapshots of both (other weights),
    stratified hands at 0.3: every game's buffers, mulligan picks and outcome, in game order, at K = 2, 4 and 16
    (in_flight=1 is collect_rollout itself, one rng for the whole round). Played past decking (LEAGUE_HORIZON), so no
    game times out: a timeout records no outcome."""
    decklists, _vocab, ctxs, _tables = _pool()
    live, live_mulls = _nets("baseline", seed=1)
    old, old_mulls = _nets("baseline", seed=2)
    root = str(tmp_path)
    registrar = LeaguePool(root, list(DECKS))
    for d in DECKS:
        registrar.register_snapshot(d, old[d], old_mulls[d])

    def league(n_games, rng, k):
        pool = LeaguePool(root, list(DECKS), pfsp_power=0.5)  # fresh, as a worker's: an empty snapshot-agent cache
        return collect_rollout_league(DECKS[0], live, live_mulls, ctxs, decklists, pool, deploy_reward_v6,
                                      LEAGUE_HORIZON, n_games, rng, checkpoint_rate=0.5, pfsp=True, stratify_0land_pct=0.3,
                                      in_flight=k)

    ref, ref_outcomes = ({}, {}), []
    pool = LeaguePool(root, list(DECKS), pfsp_power=0.5)
    for game_seed, torch_seed in _seeds(11):
        torch.manual_seed(torch_seed)
        bufs, mulls, _n, outcomes = collect_rollout_league(
            DECKS[0], live, live_mulls, ctxs, decklists, pool, deploy_reward_v6, LEAGUE_HORIZON, 1, random.Random(game_seed),
            checkpoint_rate=0.5, pfsp=True, stratify_0land_pct=0.3)
        _merge(ref, (bufs, mulls))
        ref_outcomes += outcomes
    snap_games = sum(snap is not None for _opp, snap, _won, _strat in ref_outcomes)
    assert snap_games >= 2 and len({opp for opp, *_ in ref_outcomes}) == 2, ref_outcomes  # both hazards are exercised
    for k in (2, 4, 16):
        bufs, mulls, played, outcomes = league(N_GAMES, random.Random(11), k)
        assert played == N_GAMES and outcomes == ref_outcomes, k
        _compare(ref, (bufs, mulls), exact=False)


@pytest.mark.parametrize("kind", ["baseline", "memory", "facts", "holds"])
def test_shadow_mode_finds_every_batched_row_within_the_allowance(kind):
    nets, mulls = _nets(kind)
    shadow = B.Shadow()
    _batched(_pairing(nets, mulls), 5, 8, greedy=False, shadow=shadow)
    s = shadow.summary()
    assert shadow.ok and s["batched_rows"] > 100 and s["max_logit_diff"] <= TOL, s


def test_each_game_gets_its_own_agents_and_a_mirror_keeps_one():
    _decklists, _vocab, ctxs, _tables = _pool()
    nets, _mulls = _nets("baseline")
    a, b = (SeatAgent(nets[d], AlwaysKeep(), ctxs[d]) for d in DECKS)
    a.hidden[0] = "stale"
    mirror = B._own_agents([a, a])
    assert mirror[0] is mirror[1] and mirror[0] is not a and mirror[0].main is a.main and mirror[0].hidden == {}
    assert a.hidden == {0: "stale"}, "copying must not touch the original's state"
    cross = B._own_agents([a, b])
    assert cross[0] is not a and cross[1] is not b and cross[0] is not cross[1]

    class Overriding(SeatAgent):
        def decide(self, state, seat, horizon, device, greedy=False):
            return super().decide(state, seat, horizon, device, greedy=greedy)

    with pytest.raises(TypeError):
        B._own_agents([Overriding(nets[DECKS[0]], AlwaysKeep(), ctxs[DECKS[0]]), b])


def test_a_logged_run_and_no_games_in_flight_are_refused(tmp_path):
    decklists, _vocab, ctxs, _tables = _pool()
    nets, mulls = _nets("baseline")
    with pytest.raises(ValueError):
        collect_rollout_league(DECKS[0], nets, mulls, ctxs, decklists, LeaguePool(str(tmp_path), list(DECKS)),
                               deploy_reward_v6, HORIZON, 2, random.Random(0), game_logs=[], in_flight=4)
    with pytest.raises(ValueError):
        B.collect_rollout_batched(_pairing(nets, mulls), 2, HORIZON, random.Random(0), 0)


def test_the_callers_torch_stream_is_put_back():
    nets, mulls = _nets("baseline")
    torch.manual_seed(3)
    before = torch.get_rng_state()
    B.collect_rollout_batched(_pairing(nets, mulls), 2, HORIZON, random.Random(0), 2)
    assert torch.equal(torch.get_rng_state(), before)
