"""analysis/eval/record_trace.py, tests A and B of docs/experiments/2026-12-27_record_interpretation.md.

The edit finds exactly a Brainstorm's two put-back tokens and swaps only their cards; it covers the decisions from the
first that sees both tokens while the top card stays; a replay with the edited tape equals the true one before the
put-back and differs after it; the reader's direct route computed alone is the full forward's; and a few of B's
training steps lower its loss."""
import numpy as np
import torch

import analysis.eval.record_trace as rt
from rl.model.arch import SetTransformer
from rl.model.deck import DeckNetwork
from rl.model.record_tokens import DENSE_FIELDS, RecordTape, TokenRow, _cat
from support.ppo_reference import N_FIXED, make_token_buffer

PUT = {"kind": "move", "owner": "me", "from_zone": "hand", "to_zone": "library", "reason": "put_on_top"}


def row(card, **fields):
    return TokenRow(_cat(fields or {"kind": "pass"}), (0.0,) * len(DENSE_FIELDS), card, 0, ())


def tape_with_put_back(n_events, at, cards=(1, 2), second_reason="put_on_top"):
    """Filler events, with a put-back of `cards` (positions 0 then 1) as events at and at + 1."""
    tape = RecordTape()
    for e in range(n_events):
        if e == at:
            tape.append([row(cards[0], **PUT, to_pos="0")], e)
        elif e == at + 1:
            tape.append([row(cards[1], **{**PUT, "reason": second_reason}, to_pos="1")], e)
        else:
            tape.append([row(3 + e % 2, kind="move", owner="me", from_zone="library", to_zone="hand", reason="draw")], e)
    return tape


def test_put_backs_finds_only_a_brainstorms_two_tokens_and_swapped_changes_only_their_cards():
    tape = tape_with_put_back(8, 3)
    assert rt.put_backs(tape) == [(3, 4)]
    assert rt.put_backs(tape_with_put_back(8, 3, cards=(2, 2))) == [], "two copies of one card: nothing to swap"
    assert rt.put_backs(tape_with_put_back(8, 3, second_reason="draw")) == []
    edited = rt.swapped(tape, 3, 4)
    a, b = tape.arrays(), edited.arrays()
    assert list(b["card"][3:5]) == [2, 1] and list(a["card"][3:5]) == [1, 2], "the original is untouched"
    assert np.array_equal(np.delete(a["card"], [3, 4]), np.delete(b["card"], [3, 4]))
    assert all(np.array_equal(a[k], b[k]) for k in a if k != "card")


def test_an_edit_covers_from_the_first_decision_seeing_both_tokens_while_the_top_card_stays():
    tape = tape_with_put_back(10, 3)  # tokens 3 and 4 are events 3 and 4: seen both from now 5
    nows, t2 = [2, 4, 5, 6, 7, 9], [-1, -1, 1, 1, 2, 2]
    assert rt.covered(tape, nows, t2, 3, 4) == [2, 3], "the top card drawn at now 7: the label moves to card 2"
    assert rt.covered(tape, nows, [-1, -1, 1, 1, 1, 1], 3, 4, next_i=7) == [2, 3, 4], "a later put-back in view at 9"
    assert rt.covered(tape, nows, [-1, -1, 4, 1, 1, 1], 3, 4) == [], "the top card already gone"


def _memory_net(seed=0):
    torch.manual_seed(seed)
    encoder = SetTransformer(vocab_size=5, d_model=8, n_heads=2, n_layers=1, dim_feedforward=16, memory=True)
    return DeckNetwork(encoder, non_targeting_n_actions=N_FIXED, trunk_hidden=(16, 16)).eval()


def _episode(n_steps=6, n_events=12, at=4):
    buf = make_token_buffer([n_steps], seed=1)
    tape = tape_with_put_back(n_events, at)
    nows = np.linspace(2, n_events, n_steps).astype(int)
    buf.memory = [(tape, int(n)) for n in nows]
    return buf, tape, nows


def test_an_edited_replay_equals_the_true_one_before_the_put_back_and_differs_after():
    net = _memory_net()
    buf, tape, nows = _episode()
    swapped = rt.swapped(tape, 4, 5)
    edited = [(swapped, now) for _t, now in buf.memory]
    a, b = rt._replay(net, buf, 0, len(buf)), rt._replay(net, buf, 0, len(buf), edited)
    before, after = nows <= 4, nows > 5
    assert before.any() and after.any()
    for k in (*rt.STAGES, "value"):
        assert torch.equal(a[k][before], b[k][before]), k
    assert (a["direct"][after] - b["direct"][after]).abs().amax(1).gt(1e-6).all(), "the record query reads the edit"
    kl, flip, dvalue = rt._policy_change(a, b)
    assert torch.equal(kl[before], torch.zeros(int(before.sum()))) and not flip[before].any()
    assert (kl >= -1e-7).all() and torch.isfinite(kl).all()


def test_the_direct_route_computed_alone_is_the_full_forwards():
    net = _memory_net()
    buf, tape, nows = _episode()
    full = rt._replay(net, buf, 0, len(buf))["direct"]
    reader = rt.Reader(5, 3)
    reader.enc = net.encoder
    with torch.no_grad():
        alone = reader.direct([tape], [nows])
    torch.testing.assert_close(alone, full, atol=1e-6, rtol=0)


def test_a_few_training_steps_lower_the_readers_loss():
    """The label is the card put on top; the reader must find it in the record."""
    rng = np.random.default_rng(0)
    tapes, nows, labels = [], [], []
    for _s in range(8):
        a, b = rng.choice([1, 2, 3, 4], 2, replace=False)
        tapes.append(tape_with_put_back(10, int(rng.integers(0, 6)), cards=(int(a), int(b))))
        nows.append(np.array([8, 9, 10]))
        labels += [int(a) - 1] * 3
    model = rt.Reader(5, 4)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    parts = [("brainstorm_top", slice(0, 4), np.array(labels), None)]
    pos = np.arange(len(labels))
    losses = []
    for _ in range(30):
        loss = rt._loss(model(tapes, nows), pos, parts, "cpu")
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]
