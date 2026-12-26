"""Self-check for report_metrics.py: synthetic metrics.jsonl in, readable
summary lines out. Pure stdlib logic (no torch/game engine involved), so
unlike most rl.* tests this isn't marked slow.
"""
import json

import analysis.eval.report_metrics as report_metrics


def _write_jsonl(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _vs_history(deck, label, wins_by_session, games=20):
    return [{"kind": "vs_history", "session": s, "iteration": 1, "deck": deck, "label": label,
             "games": games, "live_wins": w, "snapshot_wins": games - w, "no_winner": 0}
            for s, w in enumerate(wins_by_session)]


def test_report_summarizes_ppo_mulligan_and_vs_history(tmp_path):
    path = tmp_path / "metrics.jsonl"
    _write_jsonl(path, [
        {"kind": "ppo", "session": 0, "iteration": 0, "deck": "elves", "games": 6, "buffer_size": 400,
         "batch_size": 32, "salvaged": 0, "policy_loss": 0.5, "value_loss": 1.0, "entropy": 1.2},
        {"kind": "ppo", "session": 0, "iteration": 1, "deck": "elves", "games": 6, "buffer_size": 410,
         "batch_size": 64, "salvaged": 0, "policy_loss": 0.4, "value_loss": 0.9, "entropy": 0.3},
        {"kind": "mulligan", "session": 0, "iteration": 1, "deck": "elves", "n": 6, "loss": 0.2},
        {"kind": "vs_history", "session": 0, "iteration": 1, "deck": "elves", "label": "archive_oldest",
         "games": 20, "live_wins": 11, "snapshot_wins": 9, "no_winner": 0},
    ])
    records = report_metrics.load(str(path))
    assert len(records) == 4

    lines = report_metrics.report(records)
    text = "\n".join(lines)
    assert "=== elves ===" in text
    assert "[ppo] 2 iterations" in text and "entropy" in text
    assert "[mulligan] 1 updates" in text and "loss=0.2000" in text
    assert "[vs_history:archive_oldest]" in text


def test_a_decline_is_flagged_and_never_reads_as_FLAT(tmp_path):
    """Real dmir_terror vs archive_oldest series, sessions 24-37, as
    percentages of 20 games. Either decline verdict is correct; FLAT is not."""
    wins = [int(pct / 100 * 20) for pct in
            (60, 80, 85, 65, 80, 60, 60, 80, 75, 55, 50, 60, 60, 45)]
    lines = report_metrics.report(_vs_history("dmir_terror", "archive_oldest", wins))
    text = "\n".join(lines)
    assert "REGRESSING" in text or "PAST PEAK" in text, \
        f"a 85%->45% decline must not read as FLAT:\n{text}"
    # per-record sequence must be visible before any statistic
    assert "60 80 85 65 80" in text, f"per-record trend missing:\n{text}"


def test_rise_then_fall_is_caught_even_though_the_linear_trend_is_flat():
    """A Cochran-Armitage trend test reads a symmetric rise-then-fall as no
    trend at all, so PAST PEAK -- comparing the current window against the
    best window this run reached -- is what has to catch it."""
    up_then_down = [6, 8, 10, 12, 14, 16, 18, 16, 14, 12, 10, 8, 6, 4]
    lines = report_metrics.report(_vs_history("d", "archive_oldest", up_then_down))
    text = "\n".join(lines)
    assert abs(report_metrics.trend_z(
        _vs_history("d", "archive_oldest", up_then_down))) < 2, "fixture is not trend-flat"
    assert "PAST PEAK" in text, f"rise-then-fall must not read as FLAT:\n{text}"
    assert "already on disk" in text  # points the operator at the recoverable checkpoint


def test_peak_comparison_is_corrected_for_how_many_windows_it_searched():
    """A pure coin-flip series must come back FLAT, not PAST PEAK."""
    coin = [10] * 30  # exactly 50% every record, no trend, no peak
    text = "\n".join(report_metrics.report(_vs_history("d", "archive_oldest", coin)))
    assert "PAST PEAK" not in text and "REGRESSING" not in text, text
    _z, _at, crit = report_metrics.peak_comparison(_vs_history("d", "archive_oldest", coin))
    assert crit > 2.0, f"threshold {crit} was not widened for multiple comparisons"


def test_flat_and_improving_and_saturated_are_distinguished(tmp_path):
    flat = report_metrics.report(_vs_history("d", "archive_oldest", [10] * 12))
    assert "FLAT" in "\n".join(flat)

    improving = report_metrics.report(_vs_history("d", "archive_oldest", [2] * 8 + [18] * 8))
    assert "IMPROVING" in "\n".join(improving)

    saturated = report_metrics.report(
        [{"kind": "vs_snapshot", "session": s, "deck": "d", "games": 20, "live_wins": 20,
          "snapshot_wins": 0, "no_winner": 0} for s in range(8)])
    assert "SATURATED" in "\n".join(saturated)


def test_vs_history_labels_are_never_pooled_together():
    """archive_oldest is permanently snapshot_0; active_oldest is a rolling,
    moving reference. They answer different questions and must not be pooled."""
    records = (_vs_history("elves", "archive_oldest", [4] * 10)      # 20%
               + _vs_history("elves", "active_oldest", [16] * 10))   # 80%
    lines = report_metrics.report(records)
    text = "\n".join(lines)
    assert "[vs_history:archive_oldest]" in text and "[vs_history:active_oldest]" in text
    assert "20.0%" in text and "80.0%" in text, f"labels appear pooled:\n{text}"


def test_report_handles_missing_kinds_and_absent_fields_gracefully(tmp_path):
    """A record missing a field must still parse, not KeyError the whole report."""
    lines = report_metrics.report([
        {"kind": "ppo", "deck": "d", "policy_loss": 0.0, "value_loss": 0.0,
         "entropy": 0.0, "buffer_size": 1, "batch_size": 1},  # no approx_kl/ent_coef/session
    ])
    text = "\n".join(lines)
    assert "[ppo] 1 iterations" in text
    assert "cumulative_games=NOT RECORDED" in text  # visibly absent, not silently zero


def test_zero_game_series_does_not_divide_by_zero():
    lines = report_metrics.report(
        [{"kind": "vs_gauntlet", "session": 0, "deck": "d", "games": 0, "live_wins": 0,
          "gauntlet_wins": 0, "no_winner": 0}])
    assert any("no completed games" in ln for ln in lines)


def test_wilson_stays_inside_the_unit_interval_at_the_ends():
    for wins, n in ((0, 20), (20, 20), (1, 3)):
        _p, lo, hi = report_metrics.wilson(wins, n)
        assert 0.0 <= lo <= hi <= 1.0


def _training_log(path, took_ms):
    """A console log shaped like league_runner's: per-deck lines, then "iter N: done ..." with comma thousands."""
    lines = ["League session 0: n_iterations=3 games_per_iteration=96"]
    for i, ms in enumerate(took_ms):
        lines += [f"  iter {i}: start at 16:01:15",
                  f"  iter {i} [elves]: games=96 buf=13485 salvaged=6784 batch_size=4 approx_kl=0.0068 epochs_run=4",
                  f"  iter {i}: done at 16:02:43, took {ms:,}ms across 384 games (227.5ms/game) "
                  f"(session elapsed so far: {sum(took_ms[:i + 1]):,}ms)"]
    path.write_text("\n".join(lines + ["session 0 done in 9ms -- collect=1ms (66%), update=1ms (34%)"]) + "\n")
    return str(path)


def test_timing_reads_the_iteration_lines_in_the_range_and_compares_with_the_baselines(tmp_path):
    arm = _training_log(tmp_path / "arm.log", [127_390, 90_000, 72_000, 1_000_000])
    base_a = _training_log(tmp_path / "a.log", [60_000, 40_000, 50_000])
    base_b = _training_log(tmp_path / "b.log", [70_000, 50_000, 60_000])
    assert report_metrics.iteration_ms(arm, 0, 2) == [127_390, 90_000, 72_000]  # iteration 3 is past the range
    lines = report_metrics.timing_lines(arm, [base_a, base_b], (1, 2))
    text = "\n".join(lines)
    assert "arm.log" in text and "2 iterations, mean   81.0 s" in text
    assert "baselines' mean 50.00 s, stop at 1.5 x 50.00 = 75.0 s; this log 1.62 x -> PAST THE STOP" in text
    assert "under the stop" in "\n".join(report_metrics.timing_lines(base_a, [base_b], (0, 2)))


def _ppo(deck, it, kl, ev):  # one deck's update at iteration it, 1 game a deck an iteration
    return {"kind": "ppo", "session": 0, "iteration": it, "deck": deck, "cumulative_games": it,
            "approx_kl_mean": kl, "explained_variance": ev}


def test_the_gate_reads_kl_over_its_window_and_ev_over_its_tail_pooled_over_decks():
    records = [_ppo(d, it, kl, ev) for it in range(4) for d, kl, ev in (("a", 0.004, 0.2 * it), ("b", 0.008, 0.3))]
    records.append(_ppo("a", 4, 9.9, -9.9))  # past the window: never read
    text = "\n".join(report_metrics.gate_lines(records, games=4, ev_games=2))
    assert "a                   4 updates  KL 0.0040  EV 0.500" in text  # EV over iterations 2 and 3: 0.4, 0.6
    assert "pooled              8 updates  KL 0.0060  EV 0.400" in text
    assert "KL pass, EV FAIL, NaN pass" in text  # 0.40 is under the 0.69 bar
    records[1]["approx_kl_mean"] = float("nan")
    assert "NaN rows 1" in "\n".join(report_metrics.gate_lines(records, games=4, ev_games=2))

