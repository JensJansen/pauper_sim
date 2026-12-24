"""analysis/eval/branch_league.py: a branch is a NEW league resuming from an existing one, optionally with its inactive encoder
feed-forward units reset (docs/METHODOLOGY_REVIEW_2026-11.md, O1/O2).

What must hold: the source league is never touched; the reset changes exactly the inactive units and nothing else; a reset unit
leaves the network's function unchanged at once (zero outgoing weights) and starts with clean Adam moments."""
import hashlib
import json
import math

import pytest
import torch

import analysis.eval.branch_league as branch_league
from evaluation import play
from rl import checkpoint as ckpt_io
from rl.league import league_runner
from rl.model.mulligan import MulliganNet
from support.paths import SRC
from support.ppo_reference import tiny_net


# ---- the helpers ------------------------------------------------------------------------------------------------------------

def test_dormant_units_flags_the_units_that_never_respond():
    acts = torch.rand(100, 8) + 0.5
    acts[:, [2, 5]] = 0.0
    assert torch.nonzero(branch_league.dormant_units(acts, 0.025)).flatten().tolist() == [2, 5]
    assert not branch_league.dormant_units(torch.rand(100, 8) + 0.5, 0.025).any()


def _layer(net):
    return net.encoder.encoder.layers[0]


def test_reset_units_redraws_the_incoming_weights_and_zeroes_the_outgoing_ones_and_touches_nothing_else():
    net = tiny_net(seed=1)
    layer = _layer(net)
    before = {k: v.clone() for k, v in layer.state_dict().items()}
    n = branch_league.reset_units(layer, [3, 7], torch.Generator().manual_seed(0))
    assert n == 2
    bound = 1.0 / math.sqrt(layer.linear1.in_features)
    keep = [u for u in range(layer.linear1.out_features) if u not in (3, 7)]
    for u in (3, 7):
        assert not torch.equal(layer.linear1.weight[u], before["linear1.weight"][u])
        assert layer.linear1.weight[u].abs().max() <= bound and abs(float(layer.linear1.bias[u])) <= bound
        assert (layer.linear2.weight[:, u] == 0).all()
    assert torch.equal(layer.linear1.weight[keep], before["linear1.weight"][keep])
    assert torch.equal(layer.linear1.bias[keep], before["linear1.bias"][keep])
    assert torch.equal(layer.linear2.weight[:, keep], before["linear2.weight"][:, keep])
    for key in ("linear2.bias", "self_attn.in_proj_weight", "norm1.weight", "norm2.weight"):
        assert torch.equal(layer.state_dict()[key], before[key]), key


def test_resetting_dead_units_leaves_the_networks_output_exactly_unchanged():
    """A dead unit contributes nothing; its replacement has zero outgoing weights: the function does not move."""
    net = tiny_net(seed=2).eval()
    layer = _layer(net)
    with torch.no_grad():
        layer.linear1.weight[[3, 7]] = 0.0
        layer.linear1.bias[[3, 7]] = -50.0  # relu(-50) = 0 for every input: dead
    x = torch.randn(4, 6, layer.linear1.in_features)
    with torch.no_grad():
        before = layer(x)
    branch_league.reset_units(layer, [3, 7], torch.Generator().manual_seed(1))
    with torch.no_grad():
        after = layer(x)
    assert torch.equal(before, after)


def test_reset_adam_moments_zeroes_exactly_the_replaced_entries():
    net = tiny_net(seed=3)
    layer = _layer(net)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    for p in net.parameters():
        p.grad = torch.randn_like(p)
    optimizer.step()
    before = {id(p): {k: v.clone() for k, v in optimizer.state[p].items()} for p in net.parameters()}
    branch_league.reset_adam_moments(optimizer, layer, [3, 7])
    for key in ("exp_avg", "exp_avg_sq"):
        assert (optimizer.state[layer.linear1.weight][key][[3, 7]] == 0).all()
        assert (optimizer.state[layer.linear1.bias][key][[3, 7]] == 0).all()
        assert (optimizer.state[layer.linear2.weight][key][:, [3, 7]] == 0).all()
        keep = [u for u in range(16) if u not in (3, 7)]
        assert torch.equal(optimizer.state[layer.linear1.weight][key][keep], before[id(layer.linear1.weight)][key][keep])
        assert torch.equal(optimizer.state[layer.linear2.weight][key][:, keep], before[id(layer.linear2.weight)][key][:, keep])
    assert torch.equal(optimizer.state[layer.linear1.weight]["step"], before[id(layer.linear1.weight)]["step"])


# ---- copying a league -------------------------------------------------------------------------------------------------------

def _fake_league(root):
    for deck in ("elves", "boggles"):
        (root / deck / "archive").mkdir(parents=True)
        for name in ("live.pt", "mulligan.pt", "opponent_stats.json", "snapshot_5.pt", "snapshot_6.pt"):
            (root / deck / name).write_text(f"{deck}/{name}")
        (root / deck / "archive" / "snapshot_1.pt").write_text("old")
    (root / "progress.json").write_text('{"last_batch_size": 0, "cumulative_games_per_deck": 100}')
    (root / "session.txt").write_text("3")
    (root / "metrics.jsonl").write_text('{"kind": "ppo"}\n')


def test_copy_league_takes_the_resumable_state_and_leaves_the_history_behind(tmp_path):
    _fake_league(tmp_path / "src")
    decks = branch_league.copy_league(tmp_path / "src", tmp_path / "dst")
    assert decks == ["boggles", "elves"]
    for deck in decks:
        assert sorted(p.name for p in (tmp_path / "dst" / deck).iterdir()) == [
            "live.pt", "mulligan.pt", "opponent_stats.json", "snapshot_5.pt", "snapshot_6.pt"]
    assert (tmp_path / "dst" / "progress.json").read_text() == (tmp_path / "src" / "progress.json").read_text()
    assert (tmp_path / "dst" / "session.txt").read_text() == "3"
    assert not (tmp_path / "dst" / "metrics.jsonl").exists(), "the branch starts its own record"


def test_copy_league_refuses_an_existing_destination_and_an_empty_source(tmp_path):
    _fake_league(tmp_path / "src")
    (tmp_path / "taken").mkdir()
    with pytest.raises(AssertionError, match="already exists"):
        branch_league.copy_league(tmp_path / "src", tmp_path / "taken")
    (tmp_path / "empty").mkdir()
    with pytest.raises(AssertionError, match="no deck"):
        branch_league.copy_league(tmp_path / "empty", tmp_path / "out")


# ---- the whole tool on a small real checkpoint ------------------------------------------------------------------------------

def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_reset_branch_resets_exactly_the_dead_units_and_leaves_the_source_untouched(tmp_path, monkeypatch):
    monkeypatch.chdir(SRC)  # build_pool's data paths are relative to src/
    torch.manual_seed(0)
    _decklists, vocab, _ctxs, tables = play._pool()
    encoder = {"d_model": 32, "n_heads": 2, "n_layers": 2, "dim_feedforward": 32}
    src, dst = tmp_path / "src", tmp_path / "dst"
    killed = {"ffn_first": [10, 11, 12, 13], "ffn_last": [0, 1, 2, 3, 4, 5]}
    for deck in ("elves", "boggles"):
        net = league_runner.build_deck_net(vocab.size, len(tables[deck]), (16, 16), encoder)
        layers = net.encoder.encoder.layers
        with torch.no_grad():
            layers[0].linear1.bias[killed["ffn_first"]] = -50.0
            layers[1].linear1.bias[killed["ffn_last"]] = -50.0
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
        for p in net.parameters():
            p.grad = torch.randn_like(p)
        optimizer.step()
        ckpt_io.save_deck_checkpoint(str(src / deck / "live.pt"), net, optimizer)
        mull = MulliganNet(net.encoder)
        ckpt_io.save_deck_checkpoint(str(src / deck / "mulligan.pt"), mull, torch.optim.Adam(mull.parameters()))
    (src / "progress.json").write_text(json.dumps({"last_batch_size": 0, "cumulative_games_per_deck": 100}))
    digests = {p.name + p.parent.name: _digest(p) for p in src.rglob("*.pt")}

    decks = branch_league.copy_league(src, dst)
    report = branch_league.apply_reset(src, dst, decks, threshold=0.025, games=1, seed=0)

    assert {p.name + p.parent.name: _digest(p) for p in src.rglob("*.pt")} == digests, "the source league must not change"
    for deck in decks:
        reset_first, reset_last = report[deck]["ffn_first"][1], report[deck]["ffn_last"][1]
        assert set(killed["ffn_first"]) <= set(reset_first) and set(killed["ffn_last"]) <= set(reset_last), report[deck]
        a = torch.load(src / deck / "live.pt", weights_only=True)
        b = torch.load(dst / deck / "live.pt", weights_only=True)
        for layer, reset in ((0, reset_first), (1, reset_last)):
            prefix = f"encoder.encoder.layers.{layer}."
            keep = [u for u in range(32) if u not in reset]
            assert (b["net"][prefix + "linear2.weight"][:, reset] == 0).all()
            assert not torch.equal(b["net"][prefix + "linear1.weight"][reset], a["net"][prefix + "linear1.weight"][reset])
            assert torch.equal(b["net"][prefix + "linear1.weight"][keep], a["net"][prefix + "linear1.weight"][keep])
            assert torch.equal(b["net"][prefix + "linear2.weight"][:, keep], a["net"][prefix + "linear2.weight"][:, keep])
        unchanged = [k for k in a["net"] if "ffn" not in k and "linear" not in k]
        assert all(torch.equal(a["net"][k], b["net"][k]) for k in unchanged), "nothing but the feed-forward layers may change"
        names = [n for n, _p in tmp_named(deck, vocab, tables)]
        moment = b["optimizer"]["state"][names.index("encoder.encoder.layers.1.linear1.weight")]["exp_avg"]
        assert (moment[reset_last] == 0).all() and moment.abs().sum() > 0, "reset units start clean, the rest keep their moments"


def tmp_named(deck, vocab, tables):
    """Parameter names in optimizer order for the small test architecture."""
    net = league_runner.build_deck_net(vocab.size, len(tables[deck]), (16, 16),
                                       {"d_model": 32, "n_heads": 2, "n_layers": 2, "dim_feedforward": 32})
    return list(net.named_parameters())
