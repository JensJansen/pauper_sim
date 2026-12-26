"""The encoder is configurable (rl.model.arch.SetTransformer kwargs) and every loader reads its shape off the checkpoint,
the memory arm's memory settings included (they ride in the state_dict as buffers)."""
import torch

from config_loader import load_config
from rl import checkpoint as ckpt_io
from rl.league.league_runner import build_deck_net
from rl.model.arch import SetTransformer, encoder_kwargs_from_state_dict
from rl.model.record_tokens import DEFAULT_MEMORY_KINDS
from support.paths import REPO

BIG = {"d_model": 128, "n_layers": 4, "dim_feedforward": 512, "n_heads": 8}


def test_default_encoder_kwargs_are_the_defaults():
    sd = build_deck_net(20, 5).state_dict()
    assert encoder_kwargs_from_state_dict(sd) == {"d_model": 64, "n_layers": 2, "dim_feedforward": 128, "n_heads": 4}


def test_a_big_checkpoint_round_trips_through_its_own_kwargs(tmp_path):
    net = build_deck_net(20, 5, (32, 32), BIG)
    path = str(tmp_path / "live.pt")
    ckpt_io.save_deck_checkpoint(path, net)
    kw = ckpt_io.encoder_from_deck_checkpoint(path)
    assert kw == BIG
    rebuilt = build_deck_net(20, 5, ckpt_io.trunk_hidden_from_deck_checkpoint(path), kw)
    ckpt_io.load_deck_checkpoint(path, rebuilt)
    assert all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), rebuilt.state_dict().values()))
    assert ckpt_io.encoder_from_deck_checkpoint(str(tmp_path / "nowhere.pt")) is None


def test_build_deck_net_without_encoder_is_the_default_setransformer():
    assert build_deck_net(20, 5).encoder.d_model == SetTransformer(20).d_model == 64


def test_the_memory_configs_are_their_baselines_plus_the_memory_key():
    """Plus one difference that changes only the wall clock: run 2 plays on 10 workers, not 6 (owner, 2026-12-26; see
    its _note)."""
    for name, base, league, workers in (("small_v2_mem.json", "small_v2.json", "small_v2_mem", 6),
                                        ("small_v2_mem_b.json", "small_v2_b.json", "small_v2_mem_b", 10)):
        cfg, base_cfg = (load_config(REPO / "training_configs" / n) for n in (name, base))
        assert (cfg.pop("league_name"), cfg.pop("encoder"), "encoder" in base_cfg) == (league, {"memory": True}, False)
        assert (cfg.pop("n_workers"), base_cfg.pop("n_workers")) == (workers, 6)
        del base_cfg["league_name"]
        assert {k: v for k, v in cfg.items() if k != "_note"} == {k: v for k, v in base_cfg.items() if k != "_note"}


def test_a_memory_checkpoint_round_trips_through_the_loaders(tmp_path):
    net = build_deck_net(20, 5, encoder=load_config(REPO / "training_configs" / "small_v2_mem.json")["encoder"])
    live, snapshot = str(tmp_path / "live.pt"), str(tmp_path / "snapshot_0.pt")
    ckpt_io.save_deck_checkpoint(live, net)
    ckpt_io.save_snapshot(snapshot, net)
    kw = ckpt_io.encoder_from_deck_checkpoint(live)
    assert kw == {"d_model": 64, "n_layers": 2, "dim_feedforward": 128, "n_heads": 4,
                  "memory": True, "memory_events": 512, "memory_kinds": DEFAULT_MEMORY_KINDS}
    assert "pass" not in kw["memory_kinds"] and "phase" not in kw["memory_kinds"]
    assert encoder_kwargs_from_state_dict(ckpt_io.load_snapshot(snapshot)["state_dict"]) == kw  # a weights_only load
    rebuilt = build_deck_net(20, 5, ckpt_io.trunk_hidden_from_deck_checkpoint(live), kw)
    ckpt_io.load_deck_checkpoint(live, rebuilt)  # strict
    assert all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), rebuilt.state_dict().values()))
    assert rebuilt.trunk_layers[0].in_features == net.trunk_layers[0].in_features
