"""Holds v2 on real games (rl.decision.holds through rl.decision.agent.SeatAgent; docs/experiments/2026-12-31_holds_v2.md,
C1-C10): small random hold networks.

- C1 A hold network is two fixed rows wider; a baseline is built as before.
- C2 A checkpoint's state_dict rebuilds a hold network as one, its Pass row index included.
- C3 A fresh hold network's two hold rows are exact copies of Pass's row, and every other row is untouched.
- C4 A hold network that never presses a hold (its hold rows offered, never chosen) plays a baseline's games, decision
  for decision (greedy; the same distribution at every decision), and is asked at every priority window.
- C6 Every window of real games matches an independent restatement of the spec (tests/support/holds_trace.py),
  holds taken often: held windows build nothing, the rows offered, the forced rule, the hold lifts.
- C7 The forced rule: Pass and a hold row only is forced as Pass; Pass and one play is a real choice; a check-in
  with nothing else legal is forced as the hold row, which keeps the hold.
- C8 One PPO update on a hold buffer runs and moves each hold row that was legal in it.
- C9 A mirror keeps one hold per seat; reset drops them.
- C10 The entropy correction is minus the KL divergence to the one-pass-row target, plus log 2."""
import functools
import math
import random

import pytest
import torch

from game import scenario
from game.turn import Phase
from rl.decision import agent as agent_mod
from rl.decision import holds
from rl.decision.agent import AlwaysKeep, SeatAgent
from rl.league.league_runner import build_deck_net
from rl.model.arch import encoder_kwargs_from_state_dict
from rl.rewards import flat_win_loss_reward
from rl.roster import build_pool
from rl.training.ppo import pass_rows_correction, ppo_update
from rl.training.train import collect_rollout, constant_pairing
from support import holds_trace

SMALL = {"d_model": 16, "n_heads": 2, "n_layers": 1, "dim_feedforward": 32}
DECKS = ("dmir_terror", "elves")
HORIZON = 14


@functools.lru_cache(maxsize=None)
def _pool():
    return build_pool()  # cwd=src/ (conftest), once per session


def _net(deck, hold, seed=0, raise_holds=0.0):
    """A small random network for `deck`; a hold network's hold rows initialized, then raised by raise_holds."""
    _decklists, vocab, _ctxs, tables = _pool()
    torch.manual_seed(seed)
    net = build_deck_net(vocab.size, len(tables[deck]), (16, 16), {**SMALL, "holds": hold}).eval()
    if hold:
        net.init_hold_rows(holds.pass_index(tables[deck]))
        with torch.no_grad():
            net.non_targeting_head.bias[-2:] += raise_holds
    return net


def _play(agents, decks, n_games, seed=0, on_game_end=None):
    decklists = _pool()[0]
    pairing = constant_pairing(agents, [decklists[d] for d in decks], [flat_win_loss_reward()] * 2, list(decks))
    return collect_rollout(pairing, n_games, HORIZON, random.Random(seed), device="cpu", on_game_end=on_game_end)


def _agents(decks=DECKS, raise_holds=2.0):
    ctxs = _pool()[2]
    return [SeatAgent(_net(d, True, seed=i, raise_holds=raise_holds), AlwaysKeep(), ctxs[d]) for i, d in enumerate(decks)]


def test_c1_a_hold_network_is_two_rows_wider_and_a_baseline_is_unchanged():
    table = _pool()[3]["dmir_terror"]
    base, hold = _net("dmir_terror", False), _net("dmir_terror", True)
    assert base.non_targeting_head.out_features == base.n_fixed == len(table)
    assert hold.non_targeting_head.out_features == hold.n_fixed == len(table) + len(holds.HOLD_ROWS) == len(table) + 2
    assert hold.prev_action_embed.num_embeddings == len(table) + 4
    assert not hasattr(base, "hold_pass_row") and "encoder.holds_on" not in base.state_dict()
    assert set(hold.state_dict()) - set(base.state_dict()) == {"encoder.holds_on", "hold_pass_row"}


def test_c2_a_hold_networks_state_dict_rebuilds_it():
    _decklists, vocab, _ctxs, tables = _pool()
    sd = _net("dmir_terror", True).state_dict()
    kwargs = encoder_kwargs_from_state_dict(sd)
    assert kwargs["holds"] is True
    again = build_deck_net(vocab.size, len(tables["dmir_terror"]), (16, 16), kwargs)
    again.load_state_dict(sd)
    assert int(again.hold_pass_row) == holds.pass_index(tables["dmir_terror"])
    assert "holds" not in encoder_kwargs_from_state_dict(_net("dmir_terror", False).state_dict())


def test_c3_a_fresh_hold_networks_hold_rows_copy_pass_and_nothing_else_moves():
    _decklists, vocab, _ctxs, tables = _pool()
    p = holds.pass_index(tables["dmir_terror"])
    torch.manual_seed(0)
    net = build_deck_net(vocab.size, len(tables["dmir_terror"]), (16, 16), {**SMALL, "holds": True})
    before = {k: v.clone() for k, v in net.state_dict().items()}
    net.init_hold_rows(p)
    after = net.state_dict()
    w, b = after["non_targeting_head.weight"], after["non_targeting_head.bias"]
    for row in (-2, -1):
        assert torch.equal(w[row], w[p]) and torch.equal(b[row], b[p])
    assert torch.equal(w[:-2], before["non_targeting_head.weight"][:-2]), "Pass and every engine row untouched"
    assert torch.equal(b[:-2], before["non_targeting_head.bias"][:-2])
    assert int(after["hold_pass_row"]) == p
    for k in before:
        if k not in ("non_targeting_head.weight", "non_targeting_head.bias", "hold_pass_row"):
            assert torch.equal(after[k], before[k]), k


def _as_hold_network(base, deck):
    """A hold network carrying `base`'s weights, its hold rows offered but never chosen (bias -1e4: exp underflows to
    an exact 0 in float32). The previous-action symbols move by the two rows: pointer n -> n + 2, none n + 1 -> n + 3."""
    n = len(_pool()[3][deck])
    hold = _net(deck, True, seed=99)
    sd, src = hold.state_dict(), base.state_dict()
    for k, v in src.items():
        if k == "non_targeting_head.weight":
            sd[k][:n] = v
        elif k == "non_targeting_head.bias":
            sd[k][:n], sd[k][n:] = v, -1e4
        elif k == "prev_action_embed.weight":
            sd[k][:n], sd[k][n + 2:] = v[:n], v[n:]
        else:
            assert sd[k].shape == v.shape, k
            sd[k] = v.clone()
    hold.load_state_dict(sd)
    return hold.eval()


def test_c4_a_hold_network_that_never_holds_plays_a_baselines_games(monkeypatch):
    """Greedy play, so the comparison is of the decisions themselves: torch's sampler draws one random number per
    action column (an exponential race), so the two extra columns would move every later draw even with equal
    probabilities. At every forwarded decision the whole distribution is compared, the hold columns exactly 0."""
    ctxs, tables = _pool()[2], _pool()[3]
    bases = [_net(d, False, seed=i) for i, d in enumerate(DECKS)]
    holders = [_as_hold_network(b, d) for b, d in zip(bases, DECKS)]
    answers, dists = [], []
    real_at, real_finish = holds.Hold.at_window, agent_mod._finish

    def spy_at(self, state, seat):
        answers.append(real_at(self, state, seat))
        return answers[-1]

    def spy_finish(state, dec, masked_logits, value, *rest, **kw):
        dists.append((dec.n_fixed, torch.softmax(masked_logits[0], -1).clone(), float(value)))
        return real_finish(state, dec, masked_logits, value, *rest, **kw)

    monkeypatch.setattr(holds.Hold, "at_window", spy_at)
    monkeypatch.setattr(agent_mod, "_finish", spy_finish)
    runs = []
    for nets in (bases, holders):
        outcomes, dists[:] = [], []
        agents = [SeatAgent(net, AlwaysKeep(), ctxs[d]) for net, d in zip(nets, DECKS)]
        decklists = _pool()[0]
        pairing = constant_pairing(agents, [decklists[d] for d in DECKS], [flat_win_loss_reward()] * 2, list(DECKS))
        buffers, _mull, _played = collect_rollout(pairing, 3, HORIZON, random.Random(5), device="cpu", greedy=True,
                                                  on_game_end=lambda state, out=outcomes: out.append((state.winner, state.turn_number)))
        runs.append((buffers, outcomes, list(dists)))
    (base_buf, base_out, base_d), (hold_buf, hold_out, hold_d) = runs
    assert base_out == hold_out, "the same games"
    assert answers and set(answers) == {holds.ASKED}, "asked at every priority window, never held"
    assert len(base_d) == len(hold_d) > 0, "the same forwarded decisions"
    for (nb, pb, vb), (nh, ph, vh) in zip(base_d, hold_d):
        assert nh == nb + 2 and torch.equal(ph[nb:nb + 2], torch.zeros(2)), "the hold columns: exactly 0"
        assert torch.allclose(torch.cat([ph[:nb], ph[nb + 2:]]), pb, atol=1e-6) and math.isclose(vh, vb, abs_tol=1e-6)
    offered = 0
    for d in DECKS:
        n, b, h = len(tables[d]), base_buf[d], hold_buf[d]
        assert len(b) == len(h) > 0, d
        for i in range(len(b)):
            assert h.action[i] not in (n, n + 1), "a hold row chosen"
            assert (h.action[i] if h.action[i] < n else h.action[i] - 2) == b.action[i], (d, i)
            mask = list(h.mask[i])
            offered += mask[n] or mask[n + 1]
            assert mask[:n] + mask[n + 2:] == list(b.mask[i]), (d, i)
            assert [t[0] for t in h.token_lists[i]] == [t[0] for t in b.token_lists[i]]
            assert all((x[1] == y[1]).all() for x, y in zip(h.token_lists[i], b.token_lists[i]))
            assert list(h.scalar[i]) == list(b.scalar[i])
            assert math.isclose(h.logp[i], b.logp[i], abs_tol=1e-6) and math.isclose(h.value[i], b.value[i], abs_tol=1e-6)
            assert (h.reward[i], h.done[i]) == (b.reward[i], b.done[i])
    assert offered, "the hold rows were offered"


def test_c6_every_window_of_real_games_follows_the_spec():
    statuses = []
    for decks in (DECKS, ("mono_red_rally", "rakdos_madness")):
        with holds_trace.recording() as log:
            _play(_agents(decks), decks, 2, seed=1)
        statuses += holds_trace.check(log)
    seen = {s for s, _w in statuses}
    labels = {w.label for _s, w in statuses}
    assert {"held", "asked", "stack", "target", "checkin"} <= seen, seen
    assert {holds.HOLD_MAIN_LABEL, holds.HOLD_END_LABEL, "Pass"} <= labels, labels


def _hold_agent(deck="mono_red_rally"):
    return SeatAgent(_net(deck, True), AlwaysKeep(), _pool()[2][deck])


def _board(phase, turn_player, mountains, hand=()):
    s = scenario.build(scenario.seat(bf=["Mountain"] * mountains, hand=list(hand)), scenario.seat(bf=["Mountain"]))
    s.active_idx, s.turn_player_idx, s.turn_number, s.phase = 0, turn_player, 3, phase
    return s


def _decide(agent, s):
    window, ctx = agent._hold_window(s, 0)
    return window, agent_mod._build_decision(s, 0, agent.deck_ctx, HORIZON, ctx)


def test_c7_pass_and_a_hold_row_only_is_forced_as_pass_and_a_play_beside_them_is_a_choice():
    agent = _hold_agent()
    n, p = len(agent.deck_ctx[1]), agent.hold_pass_row
    _w, forced = _decide(agent, _board(Phase.UPKEEP, 0, 0))
    assert forced.n_legal == 2 and forced.full_mask[n] and forced.sole_action == p, "Pass and until main only"
    agent.reset()
    _w, asked = _decide(agent, _board(Phase.UPKEEP, 0, 1, ["Lightning Bolt"]))
    assert asked.sole_action is None and asked.full_mask[p] and asked.full_mask[n]


def test_c7_pass_and_one_play_with_no_hold_row_is_a_real_choice():
    """The opponent's end step offers no hold row: Pass and one play are two legal actions, not a forced Pass."""
    agent = _hold_agent()
    n, p = len(agent.deck_ctx[1]), agent.hold_pass_row
    _w, dec = _decide(agent, _board(Phase.END, 1, 1, ["Lightning Bolt"]))
    assert dec.n_legal == 2 and dec.full_mask[p] and not dec.full_mask[n:n + 2].any(), "Pass and Cast Lightning Bolt"
    assert dec.sole_action is None


def _at_check_in(agent, mountains, hand=()):
    s = _board(Phase.MAIN1, 0, mountains, hand)
    assert agent._hold_window(s, 0)[0] == holds.ASKED
    agent.holds[0].chose(holds.HOLD_END_LABEL)
    s.phase = Phase.DECLARE_BLOCKERS
    window, ctx = agent._hold_window(s, 0)
    assert window == holds.CHECKIN
    return s, agent_mod._build_decision(s, 0, agent.deck_ctx, HORIZON, ctx)


@pytest.mark.parametrize("castable", [False, True])
def test_c7_a_check_in_offers_the_hold_row_not_pass_and_a_lone_hold_row_is_forced_and_keeps_the_hold(castable):
    agent = _hold_agent()
    n, p = len(agent.deck_ctx[1]), agent.hold_pass_row
    s, dec = _at_check_in(agent, 1 if castable else 0, ["Lightning Bolt"] if castable else ())
    assert not dec.full_mask[p] and not dec.full_mask[n] and dec.full_mask[n + 1]
    if castable:
        assert dec.sole_action is None
        return
    assert dec.n_legal == 1 and dec.sole_action == n + 1
    agent._note_choice(s, 0, dec, dec.sole_action)
    assert agent.holds[0].mode == holds.HOLD_END


def test_c8_one_ppo_update_on_a_hold_buffer_runs_and_moves_each_hold_row_that_was_legal(monkeypatch):
    """A row gets a gradient only where it is legal (and Adam moves nothing without one); rakdos_madness's buffer here
    has both hold rows legal somewhere. The entropy correction gets the deck's Pass and both hold rows."""
    import rl.training.ppo as ppo_mod
    got, real = [], ppo_mod.pass_rows_correction

    def spy(probs, mask, rows):
        got.append(list(rows))
        return real(probs, mask, rows)

    monkeypatch.setattr(ppo_mod, "pass_rows_correction", spy)
    decks = ("mono_red_rally", "rakdos_madness")
    agents = _agents(decks)
    buffers, _mull, _played = _play(agents, decks, 2)
    buf, net, n = buffers["rakdos_madness"], agents[1].main, len(_pool()[3]["rakdos_madness"])
    legal = [any(bool(m[n + r]) for m in buf.mask) for r in (0, 1)]
    assert legal == [True, True], "both hold rows legal in the buffer"
    net.train()
    before = net.non_targeting_head.weight[-2:].detach().clone()
    torch.manual_seed(0)
    ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-3), buf, "cpu", n_epochs=1)
    after = net.non_targeting_head.weight[-2:]
    assert [not torch.equal(after[r], before[r]) for r in (0, 1)] == legal
    pass_row = holds.pass_index(_pool()[3]["rakdos_madness"])
    assert got and all(rows == [pass_row, n, n + 1] for rows in got)


def test_c9_a_mirror_keeps_one_hold_per_seat_and_reset_drops_them():
    ctxs, decklists = _pool()[2], _pool()[0]
    agent = SeatAgent(_net("dmir_terror", True), AlwaysKeep(), ctxs["dmir_terror"])
    seen = []
    pairing = constant_pairing([agent, agent], [decklists["dmir_terror"]] * 2, [flat_win_loss_reward()] * 2,
                                ["dmir_terror"] * 2)
    collect_rollout(pairing, 1, HORIZON, random.Random(0), device="cpu",
                    on_game_end=lambda state: seen.append(dict(agent.holds)))
    assert set(seen[0]) == {0, 1} and seen[0][0] is not seen[0][1]
    agent.reset()
    assert agent.holds == {}


@pytest.mark.parametrize("hold_legal", [2, 3], ids=["until main", "until end"])
def test_c10_the_entropy_correction_is_minus_the_kl_to_the_one_pass_row_target(hold_legal):
    """[a play, Pass, until main, until end] with Pass and one hold row legal: H - correction = log 2 -
    KL(pi || (1/2, 1/4, 1/4)) over the legal three; one legal pass row: no correction."""
    torch.manual_seed(0)
    mask = torch.ones(64, 4, dtype=torch.bool)
    mask[:, 5 - hold_legal] = False
    logits = (torch.randn(64, 4) * 2).masked_fill(~mask, -1e8)
    dist = torch.distributions.Categorical(logits=logits)
    rows = [1, 2, 3]
    bonus = dist.entropy() - pass_rows_correction(dist.probs, mask, rows)
    legal = dist.probs[:, mask[0]]
    kl = (legal * (legal.log() - torch.tensor([0.5, 0.25, 0.25]).log())).sum(-1)
    assert torch.allclose(bonus, math.log(2) - kl, atol=1e-5)
    one_row = mask.clone()
    one_row[:, hold_legal] = False
    assert torch.equal(pass_rows_correction(dist.probs, one_row, rows), torch.zeros(64)), "one legal pass row: none"
