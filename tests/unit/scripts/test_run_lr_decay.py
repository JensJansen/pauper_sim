"""analysis/eval/run_lr_decay.py: the learning-rate schedule and the ppo_update wrapper that applies it.

The Phase 1 branch experiments (docs/METHODOLOGY_REVIEW_2026-11.md, O1/O7) rest on this schedule: a decay that must start at the branch
point and not at game 0, and a warmup for freshly initialised networks."""
import json

import pytest
import torch

import analysis.eval.run_lr_decay as run_lr_decay
from rl.league import league_runner


def test_decay_runs_linearly_from_start_to_end_over_the_decay_games():
    f = lambda g: run_lr_decay.lr_at(g, 2e-4, 2e-5, 10000)  # noqa: E731
    assert f(0) == pytest.approx(2e-4) and f(10000) == pytest.approx(2e-5)
    assert f(5000) == pytest.approx(1.1e-4)
    assert f(-50) == pytest.approx(2e-4) and f(99999) == pytest.approx(2e-5)  # flat before and after


def test_a_decay_start_offset_keeps_a_branch_at_the_full_rate_until_the_branch_point():
    """From a 100,008-game checkpoint the decay must begin AT 100,008: without the offset the rate would already be the final one."""
    f = lambda g: run_lr_decay.lr_at(g, 2e-4, 2e-5, 20000, decay_start=100008)  # noqa: E731
    assert f(100008) == pytest.approx(2e-4)
    assert f(110008) == pytest.approx(1.1e-4)
    assert f(120008) == pytest.approx(2e-5)
    assert run_lr_decay.lr_at(100008, 2e-4, 2e-5, 20000) == pytest.approx(2e-5), "no offset: already fully decayed"


def test_warmup_rises_from_a_tenth_to_the_full_rate_and_composes_with_a_constant_rate():
    f = lambda g: run_lr_decay.lr_at(g, 1e-4, 1e-4, 1, warmup_games=576)  # noqa: E731
    assert f(0) == pytest.approx(1e-5)  # the first snapshot interval trains, at a tenth of the rate
    assert f(288) == pytest.approx(1e-4 * (0.1 + 0.9 * 0.5))
    assert f(576) == pytest.approx(1e-4) and f(5000) == pytest.approx(1e-4)
    rates = [f(g) for g in range(0, 700, 64)]
    assert rates == sorted(rates), "warmup never lowers the rate"


def test_warmup_and_decay_multiply():
    got = run_lr_decay.lr_at(100, 2e-4, 2e-5, 1000, warmup_games=200)
    assert got == pytest.approx((2e-4 + (2e-5 - 2e-4) * 0.1) * (0.1 + 0.9 * 0.5))


def test_the_decay_length_must_be_positive():
    with pytest.raises(AssertionError, match="decay_games"):
        run_lr_decay.lr_at(0, 1e-4, 1e-4, 0)


def test_the_wrapper_sets_every_param_groups_lr_from_progress_json_and_logs_each_change_once(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(league_runner, "ppo_update", lambda net, optimizer, *a, **k: seen.append([g["lr"] for g in optimizer.param_groups]))
    progress, log = tmp_path / "progress.json", tmp_path / "lr.jsonl"
    run_lr_decay.install(progress, 2e-4, 2e-5, 20000, log, decay_start=100000, warmup_games=0)
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([{"params": [p]}, {"params": [torch.nn.Parameter(torch.zeros(1))]}], lr=9.0)
    progress.write_text(json.dumps({"cumulative_games_per_deck": 100000}))
    league_runner.ppo_update(None, opt)
    league_runner.ppo_update(None, opt)  # same games: no new log line
    progress.write_text(json.dumps({"cumulative_games_per_deck": 110000}))
    league_runner.ppo_update(None, opt)
    assert seen[0] == [pytest.approx(2e-4)] * 2 and seen[2] == [pytest.approx(1.1e-4)] * 2
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert [round(x["cumulative_games"]) for x in lines] == [100000, 110000]


def test_a_missing_progress_file_reads_as_game_zero(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(league_runner, "ppo_update", lambda net, optimizer, *a, **k: seen.append(optimizer.param_groups[0]["lr"]))
    run_lr_decay.install(tmp_path / "nowhere.json", 1e-4, 1e-4, 1, tmp_path / "lr.jsonl", warmup_games=576)
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=9.0)
    league_runner.ppo_update(None, opt)
    assert seen == [pytest.approx(1e-5)]
