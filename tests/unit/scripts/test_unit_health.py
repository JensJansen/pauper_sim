"""analysis/eval/unit_health.py: the layer measures on matrices whose answer is known, and the replay on a tiny network.

The tool exists so the 5k-game health gate (docs/PLAN.md section 2) is a command, not a one-off script; these
tests pin what each number means, so a threshold quoted there keeps meaning the same thing."""
import numpy as np
import pytest
import torch

import analysis.eval.unit_health as unit_health
from rl.model.arch import SetTransformer
from rl.model.deck import DeckNetwork
from rl.model.record_tokens import CAT_SIZES, DENSE_FIELDS, RecordTape, TokenRow
from rl.training.train import RolloutBuffer
from support.ppo_reference import N_FIXED, make_token_buffer, tiny_net


def _matrix():
    """200 states x 10 units: 3 dead (always 0), 2 constant at 0.7, 1 pinned at the rails (+-1), 4 ordinary."""
    gen = torch.Generator().manual_seed(0)
    a = torch.randn(200, 10, generator=gen) * 0.3
    a[:, :3] = 0.0
    a[:, 3:5] = 0.7
    a[:, 5] = torch.where(torch.arange(200) % 2 == 0, 1.0, -1.0)
    return a


# ---- layer_stats ------------------------------------------------------------------------------------------------------------

def test_layer_stats_counts_dead_constant_and_saturated_units():
    stats = unit_health.layer_stats(_matrix(), saturated=True)
    assert stats["units"] == 10
    assert stats["low_activity_frac"] == pytest.approx(0.3)  # the three dead units; 0.7-constant and +-1 units are active
    assert stats["constant_frac"] == pytest.approx(0.5)  # the dead three and the two constants: they never vary
    assert stats["saturated_frac"] == pytest.approx(0.1)  # the +-1 unit only (a constant 0.7 is under the 0.95 rail)


def test_saturated_fraction_is_reported_only_when_asked():
    assert "saturated_frac" not in unit_health.layer_stats(_matrix())


def test_effective_rank_counts_the_independent_directions():
    gen = torch.Generator().manual_seed(1)
    low = torch.randn(300, 3, generator=gen) @ torch.randn(3, 12, generator=gen)  # exactly three directions
    stats = unit_health.layer_stats(low)
    assert stats["effective_rank"] == 3 and stats["rank_ratio"] == pytest.approx(3 / 12)
    assert unit_health.layer_stats(torch.randn(300, 12, generator=gen))["effective_rank"] >= 11  # white noise needs nearly all


def test_a_layer_with_no_variation_has_rank_zero_and_every_unit_flagged():
    stats = unit_health.layer_stats(torch.zeros(10, 4), saturated=True)
    assert stats["effective_rank"] == 0 and stats["rank_ratio"] == 0.0
    assert stats["low_activity_frac"] == 1.0 and stats["constant_frac"] == 1.0 and stats["saturated_frac"] == 0.0


def test_layer_stats_refuses_fewer_than_two_states():
    with pytest.raises(AssertionError, match="states"):
        unit_health.layer_stats(torch.ones(1, 4))


# ---- the replay -------------------------------------------------------------------------------------------------------------

def test_episode_spans_end_where_done_is_true():
    buf = make_token_buffer([3, 1, 4], seed=0)
    assert unit_health.episode_spans(buf) == [(0, 3), (3, 4), (4, 8)]


def test_replay_returns_one_row_per_state_and_one_row_per_real_token():
    net = tiny_net(seed=3).eval()
    buf = make_token_buffer([5, 8, 3], seed=1)
    acts = unit_health.replay_activations(net, [buf])
    n_tokens = sum(len(tokens) for tokens in buf.token_lists)
    assert n_tokens > 0
    assert acts["gru_out"].shape == (len(buf), net.hidden_size) and acts["trunk_out"].shape == (len(buf), net.hidden_size)
    assert acts["token_reps"].shape == (len(buf), net.d_model)
    assert acts["ffn_first"].shape == (n_tokens, 16) and acts["ffn_last"].shape == (n_tokens, 16)  # tiny_net: one layer, ff 16
    assert all(torch.isfinite(a).all() for a in acts.values())
    assert not net.gru._forward_hooks and not net.gru._forward_pre_hooks, "the measuring hooks must be removed afterwards"


def test_each_episode_is_replayed_from_a_fresh_recurrent_state():
    """One buffer holding two episodes gives the same activations as two buffers holding one each: the second episode must not
    inherit the first one's hidden state."""
    net = tiny_net(seed=4).eval()
    first, second = make_token_buffer([6], seed=2), make_token_buffer([9], seed=3)
    merged = RolloutBuffer()
    merged.extend(first)
    merged.extend(second)
    together = unit_health.replay_activations(net, [merged])
    apart = unit_health.replay_activations(net, [first, second])
    for layer in unit_health.LAYERS:
        assert torch.allclose(together[layer], apart[layer], atol=1e-6), layer


# ---- a memory network ---------------------------------------------------------------------------------------------------------

def _memory_net(seed=0):
    torch.manual_seed(seed)
    encoder = SetTransformer(vocab_size=5, d_model=8, n_heads=2, n_layers=1, dim_feedforward=16, memory=True)
    return DeckNetwork(encoder, non_targeting_n_actions=N_FIXED, trunk_hidden=(16, 16)).eval()


def _tape(n_events, seed, bump=None):
    """A hand-built record tape: 1 or 2 tokens an event with random fields, cards and paid objects from tiny_net's 5-card
    vocab; event `bump`'s dense columns are shifted by 1."""
    rng = np.random.default_rng(seed)
    tape = RecordTape()
    for e in range(n_events):
        rows = []
        for _ in range(int(rng.integers(1, 3))):
            dense = rng.random(len(DENSE_FIELDS)) + (e == bump)
            rows.append(TokenRow(tuple(int(rng.integers(n)) for n in CAT_SIZES), tuple(dense), int(rng.integers(5)),
                                 int(rng.integers(5)), tuple(int(c) for c in rng.integers(1, 5, int(rng.integers(3))))))
        tape.append(rows, e)
    return tape


def _with_memory(buf, bump=None):
    """buf, each episode's steps reading one tape (as RolloutBuffer.memory holds it: (tape, now) per step), now rising by 0 to 3
    events a step; each tape runs two events past its episode's last decision, which no step may read. bump="unread" shifts the
    first of those, bump=0 the tape's first event, which every step reads."""
    rng = np.random.default_rng(0)
    buf.memory = []
    for start, end in unit_health.episode_spans(buf):
        nows = np.cumsum(rng.integers(0, 4, end - start)) + 1
        last = int(nows[-1])
        tape = _tape(last + 2, seed=start, bump=last if bump == "unread" else bump)
        buf.memory += [(tape, int(n)) for n in nows]
    return buf


def test_a_memory_network_adds_ffn_memory_over_real_card_tokens_only():
    buf = make_token_buffer([5, 8, 3], seed=1)
    n_tokens = sum(len(tokens) for tokens in buf.token_lists)
    assert list(unit_health.replay_activations(tiny_net(seed=3).eval(), [buf])) == list(unit_health.LAYERS)
    net = _memory_net()
    acts = unit_health.replay_activations(net, [_with_memory(buf)])
    assert list(acts) == [*unit_health.LAYERS, unit_health.MEMORY_LAYER]
    assert acts["ffn_memory"].shape == (n_tokens, 16) and acts["ffn_last"].shape == (n_tokens, 16)  # the record query left out
    assert acts["gru_out"].shape == (len(buf), net.hidden_size)
    assert all(torch.isfinite(a).all() for a in acts.values()) and (acts["ffn_memory"] >= 0).all()
    assert not net.encoder.mem_ff1._forward_hooks, "the measuring hooks must be removed afterwards"


def test_the_replay_reads_each_steps_window_of_its_episodes_tape():
    net = _memory_net()
    base = unit_health.replay_activations(net, [_with_memory(make_token_buffer([6, 4], seed=2))])["gru_out"]
    unread = unit_health.replay_activations(net, [_with_memory(make_token_buffer([6, 4], seed=2), bump="unread")])["gru_out"]
    first = unit_health.replay_activations(net, [_with_memory(make_token_buffer([6, 4], seed=2), bump=0)])["gru_out"]
    assert torch.equal(base, unread), "an event after an episode's last decision is in no step's window"
    assert (first - base).abs().amax(dim=1).gt(1e-6).all(), "event 0 is in every step's window: every state reads it"


def test_mean_over_decks_and_the_report_list_ffn_memory_only_for_a_memory_network():
    gen = torch.Generator().manual_seed(6)
    layers = (*unit_health.LAYERS, unit_health.MEMORY_LAYER)
    per_deck = {"elves": {"states": 50, **{n: unit_health.layer_stats(torch.randn(50, 6, generator=gen)) for n in layers}}}
    assert list(unit_health.mean_over_decks(per_deck)) == list(layers)
    assert len(unit_health.report_lines({"26": per_deck})) == 1 + len(layers)


# ---- the report -------------------------------------------------------------------------------------------------------------

def _results():
    gen = torch.Generator().manual_seed(5)
    layer = {name: unit_health.layer_stats(torch.randn(50, 6, generator=gen), saturated=name in unit_health.TANH_LAYERS)
             for name in unit_health.LAYERS}
    return {"26": {"elves": {"states": 50, **layer}, "boggles": {"states": 50, **layer}}, "live": {"elves": {"states": 50, **layer}}}


def test_mean_over_decks_averages_each_measure():
    per_deck = _results()["26"]
    per_deck["boggles"] = {**per_deck["boggles"], "ffn_last": {**per_deck["boggles"]["ffn_last"], "low_activity_frac": 0.5}}
    per_deck["elves"] = {**per_deck["elves"], "ffn_last": {**per_deck["elves"]["ffn_last"], "low_activity_frac": 0.1}}
    mean = unit_health.mean_over_decks(per_deck)
    assert set(mean) == set(unit_health.LAYERS)
    assert mean["ffn_last"]["low_activity_frac"] == pytest.approx(0.3)
    assert "saturated_frac" in mean["gru_out"] and "saturated_frac" not in mean["ffn_last"]


def test_the_report_has_a_header_and_one_row_per_id_and_layer():
    lines = unit_health.report_lines(_results())
    assert len(lines) == 1 + 2 * len(unit_health.LAYERS)
    assert "low_activity" in lines[0] and "rank/units" in lines[0]
    assert sum(line.lstrip().startswith("live") for line in lines) == len(unit_health.LAYERS)
