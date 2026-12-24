"""Padded steps in a PPO update must never put a non-finite number into the update (docs/METHODOLOGY_REVIEW_2026-11.md, 4.6).

ppo_update replays ragged episodes in a rectangular grid: a short episode is padded by repeating its last transition, and the
recurrent layer keeps running on past the end of the game. The probability ratio at such a step means nothing, and every loss term
multiplies it by a 0/1 validity mask. That is not enough: infinity times zero is NaN, so a padded ratio that underflows to 0 made
the KL estimate NaN (silently disabling the target_kl early stop), and one that overflowed would make the gradient NaN. Arm A of the
2026-11 capacity run hit this in 76 updates. The fix pins a padded step's log-ratio to exactly 0 BEFORE it is exponentiated.

The tests below make the padded steps extreme on purpose: a wrapper adds a huge logit to one action at exactly the padded rows
(a padded row is the "no previous action" symbol anywhere but an episode's first step), so the stored action's probability there
is about e^-300 and its ratio underflows to 0. Real rows are untouched, so anything the update reports or learns from them must
be unchanged."""

import numpy as np
import pytest
import torch

from rl.training import ppo
from rl.training.ppo import ppo_update
from support.ppo_reference import make_buffer, policy_outputs, sgd, tiny_net

EXTREME = 300.0
LENGTHS = [2, 9, 4, 1, 7]


def _buffer(lengths, seed):
    """make_buffer(lengths) in which action column 0 is legal at every step and is never the stored action, so adding a huge
    logit to column 0 makes the stored action about e^-EXTREME unlikely."""
    buf = make_buffer(lengths, seed=seed)
    for i in range(len(buf)):
        mask = np.array(buf.mask[i], dtype=bool)
        mask[0] = True
        if buf.action[i] == 0:
            others = np.flatnonzero(mask[1:]) + 1
            if not len(others):
                mask[1] = True
                others = np.array([1])
            buf.action[i] = int(others[0])
        buf.mask[i] = mask
    return buf


def _boost_padded_steps(net, amount=EXTREME):
    """Wraps net.forward so every padded step of a replayed grid gets `amount` added to the logit of action column 0."""
    real_forward = net.forward
    no_previous = net.non_targeting_head.out_features + 1  # prev_action symbol for "no previous action"

    def forward(*args, **kwargs):
        logits, values, hidden = real_forward(*args, **kwargs)
        n_seq, steps = kwargs["seq"]
        step = torch.arange(n_seq * steps) % steps
        padded = (kwargs["prev_action"] == no_previous) & (step > 0)  # only a padded step has no previous action after step 0
        boost = torch.zeros_like(logits)
        boost[padded, 0] = amount
        return logits + boost, values, hidden

    net.forward = forward
    return net


def _update(net, buf, lr=0.0, **kw):
    stats = {}
    out = ppo_update(net, sgd(net, lr=lr), buf, "cpu", n_epochs=kw.pop("n_epochs", 1), batch_size=len(LENGTHS), target_kl=None,
                     stats_out=stats, **kw)
    return out, stats


def _onpolicy_buffer(net, deltas, seed):
    """Length-1 episodes whose recorded log-probability is set so that, at the net's own weights, step i has log-ratio
    log pi_new - log pi_old == deltas[i] exactly (no recurrence, no padding, so the net's output on a step is its first-step output)."""
    n = len(deltas)
    buf = make_buffer([1] * n, seed=seed)
    logits, _values = policy_outputs(net, buf)
    new_logp = torch.log_softmax(logits.double(), dim=-1)[torch.arange(n), torch.as_tensor(buf.action)].numpy()
    buf.logp = [float(x) for x in new_logp - np.asarray(deltas, dtype=np.float64)]
    return buf


# ---- the bug: a padded step whose ratio underflows --------------------------------------------------------------------------

@pytest.mark.parametrize("max_token_rows", [None, 20])
def test_padded_steps_with_an_underflowing_ratio_leave_every_reported_number_finite(max_token_rows):
    out, stats = _update(_boost_padded_steps(tiny_net(seed=2)), _buffer(LENGTHS, seed=3), max_token_rows=max_token_rows)
    for value in (*out, *stats.values()):
        assert np.isfinite(value), (out, stats)


def test_padded_steps_do_not_change_the_update_wide_statistics():
    """One episode per minibatch has no padding at all; the same data in one padded minibatch (with extreme padded logits) must
    report the same update-wide statistics. With lr 0 the weights never move, so they are properties of the data."""
    buf = _buffer(LENGTHS, seed=3)
    net = tiny_net(seed=2)
    unpadded = {}
    ppo_update(net, sgd(net), buf, "cpu", n_epochs=1, batch_size=1, target_kl=None, stats_out=unpadded)
    _, padded = _update(_boost_padded_steps(tiny_net(seed=2)), buf)
    assert set(padded) == set(unpadded)
    for key in unpadded:
        assert padded[key] == pytest.approx(unpadded[key], abs=1e-4), key


def test_extreme_padded_steps_change_nothing_the_update_learns():
    """The padded steps follow the real ones in time, so they cannot reach a real step's recurrent state, and their loss terms are
    masked: the weights after a real SGD step must be identical with and without the extreme padded logits."""
    buf = _buffer(LENGTHS, seed=4)
    plain, boosted = tiny_net(seed=5), _boost_padded_steps(tiny_net(seed=5))
    for model in (plain, boosted):
        np.random.seed(11)
        _update(model, buf, lr=0.05, n_epochs=2)
    for a, b in zip(plain.parameters(), boosted.parameters(), strict=True):
        assert torch.isfinite(b).all()
        assert torch.allclose(a, b, atol=1e-6)


# ---- the new statistic: max_abs_log_ratio ----------------------------------------------------------------------------------

def test_max_abs_log_ratio_ignores_padded_steps():
    buf = _buffer(LENGTHS, seed=3)
    _, plain = _update(tiny_net(seed=2), buf)
    _, boosted = _update(_boost_padded_steps(tiny_net(seed=2)), buf)
    assert boosted["max_abs_log_ratio"] == pytest.approx(plain["max_abs_log_ratio"], abs=1e-5)
    assert boosted["max_abs_log_ratio"] < 20.0, "a padded step's log-ratio of about -300 must not be counted"


def test_a_collapsed_real_step_shows_in_max_abs_log_ratio_and_keeps_the_kl_finite():
    """A real step whose action is now ~e^-150 times as likely as when it was recorded: the ratio underflows to 0, and the KL
    estimate used to become +inf (the two arm A rows). It must now be a large finite number, and visible in the new statistic."""
    deltas = np.zeros(10)
    deltas[4] = -150.0
    net = tiny_net(seed=7)
    buf = _onpolicy_buffer(net, deltas, seed=7)
    stats = {}
    ppo_update(net, sgd(net), buf, "cpu", n_epochs=1, batch_size=10, target_kl=None, stats_out=stats)
    assert stats["max_abs_log_ratio"] == pytest.approx(150.0, abs=1e-3)
    assert np.isfinite(stats["approx_kl_mean"]) and stats["approx_kl_mean"] == pytest.approx(149.0 / 10, rel=0.02)


@pytest.mark.parametrize("max_token_rows", [None, 1])
def test_max_abs_log_ratio_covers_every_minibatch_epoch_and_chunk(max_token_rows):
    """The largest log-ratio sits in one episode. Whichever minibatch (or chunk) that episode lands in, and whether it is the first
    or the last one processed, the update reports it: six shuffles, two epochs, minibatches of two episodes."""
    deltas = np.array([0.3, -0.2, 2.75, 0.1, -0.4, 0.5])
    for seed in range(6):
        net = tiny_net(seed=8)
        buf = _onpolicy_buffer(net, deltas, seed=8)
        np.random.seed(seed)
        stats = {}
        ppo_update(net, sgd(net), buf, "cpu", n_epochs=2, batch_size=2, target_kl=None, stats_out=stats,
                   max_token_rows=max_token_rows)
        assert stats["max_abs_log_ratio"] == pytest.approx(2.75, abs=1e-4), seed


# ---- the helper, directly ---------------------------------------------------------------------------------------------------

REAL_LOGP = torch.tensor([-0.4, -1.3, -0.1])
REAL_OLD = torch.tensor([-0.5, -1.0, -0.3])
REAL_ADV = torch.tensor([0.7, -0.4, 1.1])


def _terms(padded_logp, requires_grad=False):
    new_logp = torch.cat([REAL_LOGP, torch.tensor([padded_logp])]).requires_grad_(requires_grad)
    old_logp = torch.cat([REAL_OLD, torch.tensor([-0.7])])
    adv = torch.cat([REAL_ADV, torch.tensor([-0.9])])  # a NEGATIVE advantage at the padded step: the case that used to go NaN
    valid = torch.tensor([1.0, 1.0, 1.0, 0.0])
    return new_logp, ppo._ratio_terms(new_logp, old_logp, adv, valid, 0.2)


@pytest.mark.parametrize("padded_logp", [-1e4, -300.0, -0.2, 90.0, 300.0, 1e4, float("inf"), float("-inf"), float("nan")])
def test_ratio_terms_ignore_whatever_a_padded_step_holds(padded_logp):
    """Every output, and the gradient, equals what the three real steps alone give, however extreme (or non-finite) the padded
    step's probability is -- a negative advantage and a positive log-ratio of +300 used to give NaN in the forward and backward pass."""
    reference = ppo._ratio_terms(REAL_LOGP, REAL_OLD, REAL_ADV, torch.ones(3), 0.2)
    new_logp, got = _terms(padded_logp, requires_grad=True)
    for g, r in zip(got, reference, strict=True):
        assert torch.isfinite(g) and g.item() == pytest.approx(r.item(), rel=1e-6, abs=1e-7)
    got[0].backward()
    assert torch.isfinite(new_logp.grad).all() and new_logp.grad[3] == 0.0


@pytest.mark.parametrize("scale", [1e-4, 1e-3, 1e-2])
def test_the_kl_estimate_is_never_negative_and_matches_x_squared_over_two_for_a_barely_moved_policy(scale):
    """The k3 estimate is >= 0 by definition. Computed from float32 exp(x) and the unrounded x, its rounding error (about 6e-8 per
    term) swamps x^2/2 once |x| is small, and a metrics record came out at -2.7e-9."""
    gen = torch.Generator().manual_seed(0)
    for _ in range(300):
        log_ratio = torch.randn(64, generator=gen) * scale
        _, kl_sum, _, _ = ppo._ratio_terms(log_ratio, torch.zeros(64), torch.zeros(64), torch.ones(64), 0.2)
        assert kl_sum.item() >= 0.0
        assert kl_sum.item() == pytest.approx(0.5 * float((log_ratio.double() ** 2).sum()), rel=2e-2)


def test_ratio_terms_match_the_clipped_surrogate_on_real_steps():
    ratio = torch.exp(REAL_LOGP - REAL_OLD)
    surrogate = torch.minimum(ratio * REAL_ADV, torch.clamp(ratio, 0.8, 1.2) * REAL_ADV)
    policy_sum, kl_sum, clip_sum, max_abs = ppo._ratio_terms(REAL_LOGP, REAL_OLD, REAL_ADV, torch.ones(3), 0.2)
    assert policy_sum.item() == pytest.approx(-surrogate.sum().item(), abs=1e-6)
    assert kl_sum.item() == pytest.approx((ratio - 1 - torch.log(ratio)).sum().item(), abs=1e-6)
    assert clip_sum.item() == pytest.approx(float(((ratio - 1).abs() > 0.2).sum()), abs=1e-9)
    assert max_abs.item() == pytest.approx((REAL_LOGP - REAL_OLD).abs().max().item(), abs=1e-7)
