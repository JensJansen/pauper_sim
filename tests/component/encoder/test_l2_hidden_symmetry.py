"""Layer 2 -- hidden information and symmetry. The metamorphic checks run on the LIVE state while the corpus is built
(they have to mutate it and restore it), so here we demand they all held and that enough of them ran, that every
decision made over a library was checked, plus negative controls: a planted library leak, in the tokens or in the
legal-action mask, fails the hidden checks, and a column swap is what the mirror comparison undoes."""
import os

import numpy as np
import pytest

import drl_env
import game
from drl_env import action_bridge as AB
from game.turn import Phase
from rl.decision.agent import _build_decision, _scalar_features
from rl.model import features as F
from support import corpus as ec
from support import scenario as sc


@pytest.mark.parametrize("flag,what", [
    ("hidden_ok", "reordering the opponent's hand and both libraries changed the observation"),
    ("hidden_mask_ok", "reordering the opponent's hand and both libraries changed which actions are legal"),
    ("symmetry_ok", "the other seat's view of the shared tokens is not this view mirrored"),
    ("slot_ok", "relabelling permanent slot numbers changed the observation"),
])
def test_metamorphic_property_holds_on_every_checked_decision(frames, flag, what):
    checked = [(k, getattr(f, flag)) for k, f in enumerate(frames) if getattr(f, flag) is not None]
    assert len(checked) >= 500, f"only {len(checked)} decisions were checked"
    failed = [k for k, ok in checked if not ok]
    assert not failed, f"{what}: {len(failed)}/{len(checked)} decisions, e.g. frame {failed[0]}"


# KNOWN DEVIATION, test harness (not game rules, so no D-id): disabled by the owner on 2026-12-27, to revisit later
# with test_l1_oracle's coverage gate (ROADMAP.md, Not scheduled). The mutation sweep's 5-deck corpus
# (tests/component/encoder/mutations.py, ENV) holds no card that makes these decisions (Ancient Stirrings is
# monster_tron's; surveil comes from Conduit Pylons and Tocasia's Dig Site), so these two cases can never pass under
# it, and with the sweep's -x every mutation that gets past them counts as caught. They are skipped under that corpus
# only; the full corpus reaches them, and the full suite still runs them.
SWEEP_UNREACHED = {"ancient_stirrings", "surveil"}


@pytest.mark.parametrize("kind", [
    pytest.param(k, marks=pytest.mark.skipif(bool(os.environ.get("ENCODER_CORPUS_DECKS")) and k in SWEEP_UNREACHED,
                                             reason="known deviation (2026-12-27): the sweep's corpus never reaches it"))
    for k in ec.LIBRARY_KINDS])
def test_every_decision_made_over_a_library_was_checked(frames, kind):
    kept = [f for f in frames if f.pending_kind == kind]
    assert kept, f"the corpus reaches no {kind} decision: its hidden-information check never ran"
    assert all(f.hidden_mask_ok is not None for f in kept), f"{kind}: a decision went unchecked"


LIBRARY = ("Lightning Bolt", "Counterspell", "Island", "Mountain", "Guttersnipe", "Kitchen Imp", "Rancor",
           "Faithless Looting")  # distinct cards: the check's shuffle moves a different card to the top


@pytest.fixture
def position():
    """Seat 0's main phase, both libraries LIBRARY (top first); its deck context holds every scenario card."""
    st = sc.build(sc.seat(bf=["Mountain", "Island"], hand=["Lightning Bolt"]), sc.seat(bf=["Kitchen Imp"]))
    st.phase, st.turn_number, st.turn_player_idx, st.active_idx = Phase.MAIN1, 3, 0, 0
    for pl in st.players:
        pl.library = [game.CARD_DEFS[n] for n in LIBRARY]
    table = AB.build_fixed_action_table([(n, 1) for n in sc.NAMES], token_card_defs=AB.TOKEN_DEFS)
    return st, (sc.make_vocab(), table)


def _hidden_checks(st, ctx):
    """(hidden_ok, hidden_mask_ok) at seat 0's decision; its observation is taken under whatever is patched in."""
    tokens = ec.build_token_set_(st, 0, ctx[0])
    scalar = np.asarray(_scalar_features(st, 0, 60), dtype=np.float32)
    return ec.metamorphic_checks(st, 0, ctx, 60, tokens, scalar, _build_decision(st, 0, ctx, 60).full_mask)[:2]


def test_the_hidden_checks_catch_a_planted_library_leak(position, monkeypatch):
    st, ctx = position
    assert _hidden_checks(st, ctx) == (True, True)

    def top(s):
        return s.players[0].library[0].name

    real_tokens, real_mask = F.build_token_set, drl_env.legal_action_mask
    with monkeypatch.context() as m:  # my library's top card, tokenized
        m.setattr(F, "build_token_set", lambda s, seat, vocab, **kw: real_tokens(s, seat, vocab, **kw) + [
            (vocab.index(top(s)), F._token_row(top(s), "hand", True, vocab), None)])
        assert _hidden_checks(st, ctx) == (False, True)
    with monkeypatch.context() as m:  # an action legal only while a given card is on top
        m.setattr(drl_env, "legal_action_mask", lambda s, table: [*real_mask(s, table)[:-1], top(s) == LIBRARY[0]])
        assert _hidden_checks(st, ctx) == (True, False)
    assert [c.name for c in st.players[0].library] == list(LIBRARY)  # the checks put the state back


def test_mirror_transform_is_an_involution_and_swaps_the_right_columns():
    row = np.zeros(F.TOKEN_FEATURE_DIM, dtype=np.float32)
    row[ec.COL["side_mine"]] = 1.0
    row[ec.COL["targeted_by_mine"]] = 1.0
    flipped = ec._flip(row)
    assert flipped[ec.COL["side_mine"]] == 0.0
    assert flipped[ec.COL["targeted_by_theirs"]] == 1.0 and flipped[ec.COL["targeted_by_mine"]] == 0.0
    assert (ec._flip(flipped) == row).all()
