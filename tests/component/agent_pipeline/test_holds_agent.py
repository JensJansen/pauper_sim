"""The holds agent on real games (rl.decision.holds through rl.decision.agent.SeatAgent;
docs/experiments/2026-12-30_holds.md): small random hold networks, dmir_terror against elves.

- A hold network is one fixed row wider than its deck's engine table; a baseline network is built as before.
- A checkpoint's state_dict rebuilds a hold network as a hold network, its Pass row included.
- A fresh hold network splits what Pass alone would get evenly between Pass and the hold row.
- A held window builds nothing: every decision built at a priority window is one the seat's hold asked for.
- The hold row is chosen and recorded, and every recorded fixed mask is the widened table's.
- A decision with only the two pass rows legal is forced, as Pass; with a play legal it is a real one.
- A mirror keeps one hold per seat; reset drops them.
- The entropy correction is minus the KL divergence to the baselines' target, plus log 2."""
import functools
import math
import random

import torch

from rl.decision import agent as agent_mod
from rl.decision import holds
from rl.decision.agent import AlwaysKeep, SeatAgent
from rl.league.league_runner import build_deck_net
from rl.model.arch import encoder_kwargs_from_state_dict
from rl.rewards import flat_win_loss_reward
from rl.roster import build_pool
from rl.training.ppo import pass_rows_correction, ppo_update
from rl.training.train import _constant_pairing, collect_rollout

SMALL = {"d_model": 16, "n_heads": 2, "n_layers": 1, "dim_feedforward": 32}
DECKS = ("dmir_terror", "elves")
HORIZON = 14


@functools.lru_cache(maxsize=None)
def _pool():
    return build_pool()  # cwd=src/ (conftest), once per session


def _net(deck, hold, seed=0):
    _decklists, vocab, _ctxs, tables = _pool()
    torch.manual_seed(seed)
    net = build_deck_net(vocab.size, len(tables[deck]), (16, 16), {**SMALL, "holds": hold}).eval()
    if hold:
        net.init_hold_row(holds.pass_index(tables[deck]))
    return net


def _play(agents, n_games, seed=0, on_game_end=None):
    decklists = _pool()[0]
    pairing = _constant_pairing(agents, [decklists[d] for d in DECKS], [flat_win_loss_reward()] * 2, list(DECKS))
    return collect_rollout(pairing, n_games, HORIZON, random.Random(seed), device="cpu", on_game_end=on_game_end)


def _agents():
    ctxs = _pool()[2]
    return [SeatAgent(_net(d, True, seed=i), AlwaysKeep(), ctxs[d]) for i, d in enumerate(DECKS)]


def test_a_hold_network_is_one_row_wider_and_a_baseline_is_unchanged():
    table = _pool()[3]["dmir_terror"]
    base, hold = _net("dmir_terror", False), _net("dmir_terror", True)
    assert base.non_targeting_head.out_features == base.n_fixed == len(table)
    assert hold.non_targeting_head.out_features == hold.n_fixed == len(table) + 1
    assert hold.prev_action_embed.num_embeddings == len(table) + 3
    assert not hasattr(base, "hold_pass_row") and "encoder.holds_on" not in base.state_dict()
    assert set(hold.state_dict()) - set(base.state_dict()) == {"encoder.holds_on", "hold_pass_row"}


def test_a_hold_networks_state_dict_rebuilds_it():
    _decklists, vocab, _ctxs, tables = _pool()
    sd = _net("dmir_terror", True).state_dict()
    kwargs = encoder_kwargs_from_state_dict(sd)
    assert kwargs["holds"] is True
    again = build_deck_net(vocab.size, len(tables["dmir_terror"]), (16, 16), kwargs)
    again.load_state_dict(sd)
    assert int(again.hold_pass_row) == holds.pass_index(tables["dmir_terror"])
    assert "holds" not in encoder_kwargs_from_state_dict(_net("dmir_terror", False).state_dict())


def test_a_fresh_hold_network_splits_passs_share_between_the_two_pass_rows():
    table = _pool()[3]["dmir_terror"]
    p = holds.pass_index(table)
    _decklists, vocab, _ctxs, _tables = _pool()
    torch.manual_seed(0)
    net = build_deck_net(vocab.size, len(table), (16, 16), {**SMALL, "holds": True})
    h = torch.randn(5, net.non_targeting_head.in_features)
    before = net.non_targeting_head(h).detach()
    net.init_hold_row(p)
    after = net.non_targeting_head(h).detach()
    assert torch.allclose(after[:, p], before[:, p] - math.log(2), atol=1e-6)
    assert torch.allclose(after[:, -1], after[:, p], atol=1e-6)
    others = [i for i in range(len(table)) if i != p]
    assert torch.equal(after[:, others], before[:, others])


def test_a_held_window_builds_nothing(monkeypatch):
    asked, built = [], []
    wants, build = holds.Hold.wants, agent_mod._build_decision

    def spy_wants(self, state, seat):
        asked.append(wants(self, state, seat))
        return asked[-1]

    def spy_build(state, seat, *args, **kwargs):
        if holds.is_priority(state):
            built.append(seat)
        return build(state, seat, *args, **kwargs)

    monkeypatch.setattr(holds.Hold, "wants", spy_wants)
    monkeypatch.setattr(agent_mod, "_build_decision", spy_build)
    _play(_agents(), 2)
    assert False in asked and True in asked, "the games must reach both held and asked windows"
    assert len(built) == asked.count(True), "a priority decision was built that no hold asked for"


def test_the_hold_row_is_chosen_and_recorded_on_the_widened_table():
    buffers, _mull, _played = _play(_agents(), 2)
    tables = _pool()[3]
    for deck in DECKS:
        n_fixed = len(tables[deck]) + 1
        buf = buffers[deck]
        assert any(a == n_fixed - 1 for a in buf.action), f"{deck}: the hold row was never chosen"
        p = holds.pass_index(tables[deck])
        for mask, a in zip(buf.mask, buf.action):
            if a == n_fixed - 1:
                assert mask[p] and mask[n_fixed - 1], "the hold row chosen where it or Pass was illegal"


def test_each_priority_choice_reaches_the_seats_hold(monkeypatch):
    """SeatAgent hands every priority choice to the seat's Hold (test_holds.py checks what Hold.chose does with it).
    The hold row is never forced, so each one in the buffers is one chose(HOLD_LABEL)."""
    labels, chose = [], holds.Hold.chose

    def spy(self, label):
        labels.append(label)
        chose(self, label)

    monkeypatch.setattr(holds.Hold, "chose", spy)
    buffers, _mull, _played = _play(_agents(), 2)
    tables = _pool()[3]
    held = sum(sum(a == len(tables[d]) for a in buffers[d].action) for d in DECKS)
    assert held and labels.count(holds.HOLD_LABEL) == held, "a hold row chosen that never reached the hold"
    assert "Pass" in labels and set(labels) - set(holds.PASS_LABELS), "plain passes and plays reach the hold too"


def test_one_ppo_update_on_a_hold_buffer_runs_and_moves_the_hold_row():
    agents = _agents()
    buffers, _mull, _played = _play(agents, 2)
    net = agents[0].main
    net.train()
    before = net.non_targeting_head.weight[-1].detach().clone()
    ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-3), buffers["dmir_terror"], "cpu", n_epochs=1)
    assert not torch.equal(net.non_targeting_head.weight[-1], before)


def test_a_decision_with_only_the_pass_rows_legal_is_forced_as_pass():
    from game import scenario
    from game.turn import Phase
    ctx = _pool()[2]["mono_red_rally"]
    agent = SeatAgent(_net("mono_red_rally", True), AlwaysKeep(), ctx)

    def decision(mountains):
        s = scenario.build(scenario.seat(bf=["Mountain"] * mountains, hand=["Lightning Bolt"]), scenario.seat(bf=["Mountain"]))
        s.active_idx, s.turn_player_idx, s.turn_number, s.phase = 0, 1, 3, Phase.UPKEEP
        return agent_mod._build_decision(s, 0, ctx, HORIZON, agent.hold_ctx)

    p = holds.pass_index(ctx[1])
    forced = decision(0)
    assert forced.n_legal == 2 and forced.sole_action == p and forced.full_mask[len(ctx[1])], "Pass and the hold row only"
    asked = decision(1)
    assert asked.sole_action is None and asked.full_mask[p] and asked.full_mask[len(ctx[1])], "Bolt castable: a real choice"


def test_a_mirror_keeps_one_hold_per_seat_and_reset_drops_them():
    ctxs, decklists = _pool()[2], _pool()[0]
    agent = SeatAgent(_net("dmir_terror", True), AlwaysKeep(), ctxs["dmir_terror"])
    seen = []
    pairing = _constant_pairing([agent, agent], [decklists["dmir_terror"]] * 2, [flat_win_loss_reward()] * 2,
                                ["dmir_terror"] * 2)
    collect_rollout(pairing, 1, HORIZON, random.Random(0), device="cpu",
                    on_game_end=lambda state: seen.append(dict(agent.holds)))
    assert set(seen[0]) == {0, 1} and seen[0][0] is not seen[0][1]
    agent.reset()
    assert agent.holds == {}


def test_the_entropy_correction_is_minus_the_kl_to_the_baselines_target():
    """[a play, Pass, the hold row], all legal: H - correction = log 2 - KL(pi || (1/2, 1/4, 1/4)), so its greatest
    value puts the pass rows at the one-pass-row target's share, split evenly."""
    torch.manual_seed(0)
    target = torch.tensor([0.5, 0.25, 0.25])
    mask = torch.ones(64, 3, dtype=torch.bool)
    logits = torch.randn(64, 3) * 2
    dist = torch.distributions.Categorical(logits=logits)
    bonus = dist.entropy() - pass_rows_correction(dist.probs, mask, 1, 2)
    kl = (dist.probs * (dist.probs.log() - target.log())).sum(-1)
    assert torch.allclose(bonus, math.log(2) - kl, atol=1e-5)
    one_row = mask.clone()
    one_row[:, 2] = False
    assert torch.equal(pass_rows_correction(dist.probs, one_row, 1, 2), torch.zeros(64)), "one legal pass row: none"
