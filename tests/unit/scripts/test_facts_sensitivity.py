"""analysis/eval/facts_sensitivity.py, readout 1 of docs/experiments/2026-12-28_injected_facts.md.

The swap moves only the top-card indicator, to the second card; each ablation zeroes only its own block; and two
games of a small facts network (its projection drawn, so the facts move it) against a baseline give each kind's
edits (the casts' at least), with the bootstrap's interval around its point."""
import functools

import numpy as np
import torch

import analysis.eval.facts_sensitivity as fs
from rl.decision.agent import AlwaysKeep
from rl.league.league_runner import build_deck_net
from rl.model.deck import SCALAR_FEATURE_DIM
from rl.model.facts import FactsTracker
from rl.roster import build_pool
from support.fixtures import _cwd_in_src  # noqa: F401  (autouse: build_pool's paths are relative to src/)

SMALL = {"d_model": 16, "n_heads": 2, "n_layers": 1, "dim_feedforward": 32}


@functools.lru_cache(maxsize=None)
def _pool():
    return build_pool()  # cwd=src/ (_cwd_in_src)


def _move(card, owner, from_zone, to_zone, from_pos=None, to_pos=None):
    return {"kind": "move", "card": card, "owner": owner, "slot": None, "from_zone": from_zone, "to_zone": to_zone,
            "from_pos": from_pos, "to_pos": to_pos, "reveal": False, "reason": None, "tapped": None, "turn": 2,
            "phase": "main1", "tp": 0}


def test_the_swap_moves_only_the_top_card_and_each_ablation_zeroes_only_its_block():
    vocab = _pool()[1]
    t = FactsTracker(0)
    t.read([_move("Island", 0, "hand", "library", to_pos=0), _move("Brainstorm", 0, "hand", "library", to_pos=0),
            {"kind": "turn", "player": 1, "turn": 2, "phase": "untap", "tp": 1},
            {"kind": "cast", "card": "Lightning Bolt", "spell": None, "controller": 1, "from_zone": "hand",
             "targets": [], "copy": False, "paid_with": [], "turn": 2, "phase": "main1", "tp": 1},
            _move("Gurmag Angler", 1, "battlefield", "hand")], vocab)  # a bounce: public, so known
    assert t.top_two() == ("Brainstorm", "Island")
    scalar = [0.5] * SCALAR_FEATURE_DIM + t.vector(vocab)
    got = dict(fs.edits(scalar, t, vocab))
    assert set(got) == {"swap", "top", "casts", "hand"}
    n = vocab.size
    diff = {k: [i for i, (a, b) in enumerate(zip(scalar, v)) if a != b] for k, v in got.items()}
    top = SCALAR_FEATURE_DIM
    assert diff["swap"] == sorted([top + vocab.index("Brainstorm"), top + vocab.index("Island")])
    assert got["swap"][top + vocab.index("Island")] == 1.0 and got["swap"][top + vocab.index("Brainstorm")] == 0.0
    for k, kind in enumerate(fs.BLOCKS):
        block = range(top + k * n, top + (k + 1) * n)
        assert diff[kind] and set(diff[kind]) <= set(block) and not any(got[kind][i] for i in block)


def test_two_games_give_each_kinds_edits_with_an_interval_around_the_point():
    decklists, vocab, ctxs, tables = _pool()
    deck = fs.DECK
    torch.manual_seed(0)
    arm = build_deck_net(vocab.size, len(tables[deck]), (16, 16), {**SMALL, "facts": True}).eval()
    torch.nn.init.normal_(arm.facts_proj.weight, std=3.0)
    base = build_deck_net(vocab.size, len(tables[deck]), (16, 16), SMALL).eval()
    rows = fs.play_games((arm, AlwaysKeep()), (base, AlwaysKeep()), ctxs[deck], decklists[deck], 2, seed=0)
    assert {r[0] for r in rows} == {0, 1}
    out = fs.summarize([(f"g{r[0]}", *r[1:]) for r in rows])
    assert out["decisions"] > 0 and out["casts"]["n"] > 0
    for kind in fs.KINDS:
        if out[kind]["n"]:
            for m in ("flip_rate", "kl", "dvalue"):
                lo, hi = out[kind][m]["ci"]
                assert lo - 1e-9 <= out[kind][m]["mean"] <= hi + 1e-9, (kind, m, out[kind][m])
    assert out["casts"]["kl"]["mean"] > 0  # the drawn projection: zeroing a block moves the policy


def test_the_interval_is_none_without_values_and_degenerate_on_constants():
    assert fs.game_interval(np.array([]), []) == (None, None)
    assert fs.game_interval(np.ones(6), list("aabbcc")) == (1.0, [1.0, 1.0])
