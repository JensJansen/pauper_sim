"""analysis/eval/profile_games.py: the throughput and decision-mix profile, on real games between small random networks.

The numbers the review quotes (decision step = 95% of a game's wall time, 60% of decisions forced) come from this tool; these tests
pin what each field means and that the timing patch of SeatAgent.decide never outlives the measurement."""
import pytest
import torch

import analysis.eval.profile_games as profile_games
from evaluation import play
from rl.decision.agent import AlwaysKeep, SeatAgent
from rl.league import league_runner
from support.paths import SRC
from support.ppo_reference import make_buffer

DECKS = ["elves", "boggles"]
HORIZON = 30
GAMES = 2


@pytest.fixture(scope="module")
def setup():
    mp = pytest.MonkeyPatch()
    mp.chdir(SRC)  # build_pool's data paths are relative to src/
    try:
        torch.manual_seed(0)
        decklists, vocab, deck_ctxs, tables = play._pool()
        encoder = {"d_model": 8, "n_heads": 2, "n_layers": 1, "dim_feedforward": 16}
        nets = {d: league_runner.build_deck_net(vocab.size, len(tables[d]), (8, 8), encoder) for d in DECKS}

        def make_agent(deck):
            return SeatAgent(nets[deck], AlwaysKeep(), deck_ctxs[deck])

        yield make_agent, decklists
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def report(setup):
    make_agent, decklists = setup
    original = SeatAgent.decide
    result = profile_games.profile_games(make_agent, DECKS, decklists, GAMES, HORIZON, seed=1)
    assert SeatAgent.decide is original, "the timing patch must be removed once the measurement is over"
    return result


def test_every_ordered_deck_pairing_is_played(report):
    assert report["games"] == len(DECKS) ** 2 * GAMES


def test_the_decision_step_is_a_share_of_the_wall_time(report):
    assert report["wall_s_per_game"] > 0 and 0 < report["decide_share"] <= 1.0 and report["ms_per_decision"] > 0


def test_forced_and_recorded_decisions_are_counted_separately(report):
    assert report["decisions_per_game"] >= report["recorded_per_game"] > 0
    assert 0.0 <= report["forced_share"] < 1.0
    forced = report["forced_share"] * report["decisions_per_game"]
    assert report["decisions_per_game"] - forced == pytest.approx(report["recorded_per_game"], rel=0.02, abs=0.2)


def test_the_action_mix_covers_the_recorded_decisions(report):
    assert report["action_mix"] and sum(report["action_mix"].values()) == pytest.approx(1.0, abs=0.02)
    # Shares are rounded to 3 decimals, so a kind seen once in ~2,000 decisions shows as 0.0; none can be negative.
    assert all(share >= 0 for share in report["action_mix"].values())


def test_episode_lengths_are_ordered_and_game_length_is_bounded_by_the_horizon(report):
    ep = report["episode_len"]
    assert 1 <= ep["p10"] <= ep["p50"] <= ep["p90"] <= ep["max"]
    assert set(report["episode_len_mean_by_deck"]) <= set(DECKS)
    assert 0 < report["turns_per_game"] <= HORIZON + 1


def test_timed_decisions_restores_the_original_method_even_when_the_block_raises():
    original = SeatAgent.decide
    with pytest.raises(RuntimeError, match="boom"), profile_games.timed_decisions({}):
        raise RuntimeError("boom")
    assert SeatAgent.decide is original


def test_episode_lengths_split_a_buffer_at_each_done():
    assert profile_games.episode_lengths(make_buffer([3, 1, 4], seed=0)) == [3, 1, 4]


def test_quantile_picks_the_value_at_that_rank():
    values = list(range(1, 11))
    assert profile_games.quantile(values, 0.5) == 6 and profile_games.quantile(values, 0.0) == 1
    assert profile_games.quantile(values, 1.0) == 10


def test_the_cprofile_listing_names_the_decision_step(setup):
    make_agent, decklists = setup
    text = profile_games.top_functions(make_agent, DECKS, decklists, 1, HORIZON, 0, 15)
    assert "function calls" in text and "decide" in text
