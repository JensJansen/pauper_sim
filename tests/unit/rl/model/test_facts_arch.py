"""The facts arm's network (test C: SetTransformer(facts=True), rl.model.deck.DeckNetwork's facts_proj).

Facts off is the baseline exactly: no module, buffer or parameter is added (test_memory_arch.py's PINNED reference
outputs guard the forward). Facts on: every shared parameter is a baseline's under the same seed, the projection starts
at zero so a fresh facts network computes the baseline's function on any facts, the facts block is the scalars' tail,
and a gradient reaches the projection from the first update."""
import pytest
import torch

from rl.league.league_runner import build_deck_net
from rl.model.arch import encoder_kwargs_from_state_dict
from rl.model.deck import SCALAR_FEATURE_DIM
from rl.model.facts import FACT_KINDS

V, N_FIXED, TRUNK = 30, 5, (16, 16)
SMALL = {"d_model": 16, "n_heads": 2, "n_layers": 1, "dim_feedforward": 32}


def _net(facts, seed=0):
    torch.manual_seed(seed)
    return build_deck_net(V, N_FIXED, TRUNK, {**SMALL, "facts": facts})


def _inputs(net, batch=3, seed=1):
    g = torch.Generator().manual_seed(seed)
    d = net.encoder.d_model
    mine, theirs = torch.randn(batch, 2 * d, generator=g), torch.randn(batch, 2 * d, generator=g)
    reps = torch.randn(batch, 4, d, generator=g)
    scalar = torch.rand(batch, SCALAR_FEATURE_DIM, generator=g)
    facts = (torch.rand(batch, FACT_KINDS * V, generator=g) < 0.1).float()
    return mine, theirs, scalar, facts, reps, torch.ones(batch, 4, dtype=torch.bool)


def test_facts_off_adds_nothing():
    base = _net(False)
    assert base.encoder.facts is False and base.encoder.facts_dim == 0 and base.facts_dim == 0
    assert not hasattr(base, "facts_proj")
    assert not any("facts" in k for k in base.state_dict())


def test_facts_on_is_the_baseline_plus_a_zero_projection_and_a_flag():
    base, facts = _net(False), _net(True)
    extra = set(facts.state_dict()) - set(base.state_dict())
    assert extra == {"encoder.facts_on", "facts_proj.weight"} and not set(base.state_dict()) - set(facts.state_dict())
    assert all(torch.equal(v, facts.state_dict()[k]) for k, v in base.state_dict().items())  # the same draws
    assert facts.facts_proj.weight.shape == (TRUNK[0], FACT_KINDS * V) and not facts.facts_proj.weight.any()
    assert facts.facts_proj.bias is None


def test_a_fresh_facts_network_computes_the_baselines_function_on_any_facts():
    base, facts = _net(False).eval(), _net(True).eval()
    mine, theirs, scalar, f, reps, mask = _inputs(base)
    with torch.no_grad():
        want = base(mine, theirs, scalar, reps, mask)
        got = facts(mine, theirs, torch.cat([scalar, f], dim=-1), reps, mask)
    for a, b in zip(want, got):
        assert torch.equal(a, b)


def test_the_facts_are_the_scalars_tail_added_to_the_first_trunk_layers_pre_activation():
    """A facts network with projection W, on one row with facts f, is the baseline with W f added to trunk layer 0's
    bias: the facts enter there, before FiLM and the activation, and nowhere else."""
    base, facts = _net(False).eval(), _net(True).eval()
    mine, theirs, scalar, f, reps, mask = _inputs(base, batch=1)
    assert f.any()
    with torch.no_grad():
        facts.facts_proj.weight.normal_()
        base.trunk_layers[0].bias += facts.facts_proj(f)[0]
        want = base(mine, theirs, scalar, reps, mask)
        got = facts(mine, theirs, torch.cat([scalar, f], dim=-1), reps, mask)
        fresh = facts(mine, theirs, torch.cat([scalar, torch.zeros_like(f)], dim=-1), reps, mask)
    for a, b in zip(want, got):
        assert torch.allclose(a, b, atol=1e-6)
    assert not torch.allclose(got[1], fresh[1])  # and they matter


@pytest.mark.parametrize("facts", [False, True])
def test_the_scalar_width_is_checked(facts):
    net = _net(facts).eval()
    mine, theirs, scalar, f, reps, mask = _inputs(net)
    wrong = torch.cat([scalar, f], dim=-1) if not facts else scalar
    with pytest.raises(AssertionError, match="SCALAR_FEATURE_DIM \\+ facts_dim"):
        net(mine, theirs, wrong, reps, mask)


def test_a_gradient_reaches_the_projection_from_zero():
    net = _net(True).train()
    mine, theirs, scalar, f, reps, mask = _inputs(net)
    logits, value, _h = net(mine, theirs, torch.cat([scalar, f], dim=-1), reps, mask)
    (value.sum() + logits.sum()).backward()
    grad = net.facts_proj.weight.grad
    assert grad is not None and grad[:, f.sum(0) > 0].abs().sum() > 0
    assert not grad[:, f.sum(0) == 0].any()  # an inactive fact gets no gradient


def test_the_flag_round_trips_through_the_state_dict():
    assert encoder_kwargs_from_state_dict(_net(True).state_dict())["facts"] is True
    assert "facts" not in encoder_kwargs_from_state_dict(_net(False).state_dict())
