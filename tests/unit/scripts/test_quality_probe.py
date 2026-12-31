"""analysis/eval/quality_probe.py: the absolute-quality probes, on short games between small random networks.

ProbeAgent.decide duplicates SeatAgent.decide (begin, _forward, _finish), so the first test pins that in mode none it
plays exactly like SeatAgent (same winners, turn counts, actions and values on the same seeds), with a baseline network
and with a memory network (which reads its game record); the rest pin the summary's schema, the behavior probes' board
reads (_watch), the hold readouts' counts and the life counterfactual."""
import collections

import pytest
import torch

import analysis.eval.quality_probe as qp
import game
from evaluation import play
from rl.decision.agent import AlwaysKeep, SeatAgent
from rl.league import league_runner
from support.paths import SRC

DECK = "elves"
HORIZON = 30
ENC = {"d_model": 8, "n_heads": 2, "n_layers": 1, "dim_feedforward": 16}


@pytest.fixture(scope="module")
def world():
    mp = pytest.MonkeyPatch()
    mp.chdir(SRC)  # build_pool's data paths are relative to src/
    try:
        torch.manual_seed(0)
        decklists, vocab, deck_ctxs, tables = play.pool()
        net = league_runner.build_deck_net(vocab.size, len(tables[DECK]), (8, 8), ENC).eval()
        yield net, decklists[DECK], deck_ctxs[DECK]
    finally:
        mp.undo()


def _recording(cls):
    """cls with every recorded (non-forced) action index and value logged, so two agents' play compares decision by decision."""
    class Rec(cls):
        log = []

        def decide(self, *args, **kwargs):
            r = super().decide(*args, **kwargs)
            if r.ppo_entry is not None:
                Rec.log.append((r.ppo_entry[3], r.ppo_entry[5]))
            return r
    return Rec


@pytest.mark.parametrize("kind", ["baseline", "memory", "holds"])
def test_mode_none_plays_exactly_like_seat_agent(world, kind):
    net, decklist, ctx = world
    if kind != "baseline":
        torch.manual_seed(1)
        net = league_runner.build_deck_net(ctx[0].size, len(ctx[1]), (8, 8), {**ENC, kind: True}).eval()
        if kind == "holds":  # the hold rows redrawn off init's exact tie with Pass, so greedy play takes holds too
            from rl.decision.holds import pass_index
            net.init_hold_rows(pass_index(ctx[1]))
            with torch.no_grad():
                torch.nn.init.normal_(net.non_targeting_head.weight[-2:])
    runs = []
    for cls in (SeatAgent, qp.ProbeAgent):
        rec = _recording(cls)
        games = qp.play_mirror(rec(net, AlwaysKeep(), ctx), rec(net, AlwaysKeep(), ctx), decklist, 2, 7, HORIZON)
        runs.append(([(g["winner"], g["turns"]) for g in games], rec.log))
    assert runs[0][1], "the games must reach real decisions"
    assert runs[1] == runs[0], "ProbeAgent in mode none drifted from SeatAgent's greedy play"


def test_the_summary_has_every_metric(world):
    net, decklist, ctx = world
    games = qp.play_mirror(qp.ProbeAgent(net, AlwaysKeep(), ctx), qp.ProbeAgent(net, AlwaysKeep(), ctx), decklist, 1, 3, HORIZON)
    s = qp.summarize([{"deck": DECK, "mode": "none", "chunk": 0, "games": games, "stats": {}}], "core")
    assert set(s["decks"]) == {DECK} and "modes" not in s
    for q in s["decks"].values():
        assert q["games"] == 1 and q["seat_games"] == 2 and q["n_values"] > 0, "the probe must sample some decisions"
        assert {"critic_life_response", "critic_self_life_response", "attack_pass_response", "block_done_response",
                "ev_vs_outcome", "calibration", "residual_by_opp_life", "free_lethal", "fatal_noblocks_per_100",
                "savable_chump", "blocks_per_attacker", "mean_turns", "zero_attack_share", "counter_tapped_out",
                "instant_timing", "wildfire_targets", "wasted_mana_per_game", "mulligan_by_lands", "holds_usage"} <= set(q)
        assert q["wasted_mana_per_game"]["single_pip"] <= q["wasted_mana_per_game"]["all"]
        assert set(q["residual_by_opp_life"]) == {"1-3", "4-7", "8-12", "13+"}
        assert q["critic_life_response"]["mean"] is None or q["critic_life_response"]["n"] > 0


@pytest.mark.parametrize("suite, mode", [("full", "aggro"), ("defer", "defer_upkeep")])
def test_a_suite_pairs_every_mode_with_mode_none(suite, mode):
    seat = {"z": 1.0, "attack": [], "block": [], "values": [], "counter_turns": [], "instants": {}, "wildfire": {},
            "mana_wasted": 0, "mana_wasted_single": 0}
    g = {"winner": 0, "turns": 9, "seats": [seat] * 2}
    lose = dict(g, winner=1)
    chunks = [{"deck": "d", "mode": m, "chunk": 0, "games": [g, lose] if m == "none" else [lose, lose], "stats": {}}
              for m in qp.SUITES[suite]]
    modes = qp.summarize(chunks, suite)["modes"]
    assert set(modes) == set(qp.SUITES[suite])
    assert modes["none"]["ALL"]["paired"] == {"n": 2, "flips": 0, "net": 0}
    assert modes[mode]["ALL"]["paired"] == {"n": 2, "flips": 1, "net": -1.0}
    assert modes[mode]["d"]["score"]["share"] == 0.0


def test_defer_upkeep_passes_only_in_its_own_upkeep_with_an_empty_stack(world):
    """The rule names Pass for seat 0 in its own upkeep with nothing on the stack, and nothing anywhere else."""
    from types import SimpleNamespace
    from game import scenario
    net, _decklist, ctx = world
    dec = SimpleNamespace(fixed_table=ctx[1])
    pass_idx = next(i for i, row in enumerate(ctx[1]) if row[0] == "Pass")

    def board(turn_player=0, phase="upkeep", stack=()):
        s = scenario.build(scenario.seat(bf=["Mountain"], hand=["Lightning Bolt"]), scenario.seat(bf=["Mountain"]),
                           stack=stack)
        s.active_idx, s.turn_player_idx, s.turn_number, s.phase = 0, turn_player, 3, game.turn.Phase(phase)
        return s

    ag = qp.ProbeAgent(net, AlwaysKeep(), ctx, mode="defer_upkeep")
    assert ag._rule(board(), 0, dec) == pass_idx
    assert ag._rule(board(turn_player=1), 0, dec) is None, "the opponent's upkeep"
    assert ag._rule(board(phase="draw"), 0, dec) is None, "after the draw"
    assert ag._rule(board(stack=[("Lightning Bolt", 1, None)]), 0, dec) is None, "something to respond to"
    assert qp.ProbeAgent(net, AlwaysKeep(), ctx)._rule(board(), 0, dec) is None, "mode none never overrides"


def test_watch_reads_kept_up_counters_instant_timing_and_wildfire_targets(world):
    """_watch on hand-built boards, seat 0 holding a Counterspell: kept up, tapped out, or short of lands (not counted)
    at the opponent's turn; an instant's window; Cleansing Wildfire's target class; every spell counted once."""
    from game import scenario
    net, _decklist, ctx = world

    def board(tapped, islands=2, stack=(), turn_player=1, phase="upkeep"):
        s = scenario.build(scenario.seat(bf=[("Island", {"tapped": tapped})] * islands + ["Drossforge Bridge"],
                                         hand=["Counterspell"]), scenario.seat(bf=["Mountain"]), stack=stack)
        s.active_idx, s.turn_player_idx, s.turn_number, s.phase = 0, turn_player, 3, game.turn.Phase(phase)
        return s

    for kwargs, want in (({"tapped": False}, [True]), ({"tapped": True}, [False]), ({"tapped": False, "islands": 0}, [])):
        ag = qp.ProbeAgent(net, AlwaysKeep(), ctx)
        ag._watch(board(**kwargs), 0)
        ag._watch(board(tapped=True), 0)  # a later priority in the same turn changes nothing
        assert [t for t in ag.opp_turns.values() if t is not None] == want, kwargs

    ag = qp.ProbeAgent(net, AlwaysKeep(), ctx)
    s = board(False, stack=[("Brainstorm", 0, None), ("Cleansing Wildfire", 0, ("bf", 0, 2)),
                            ("Cleansing Wildfire", 1, ("bf", 0, 0))], turn_player=0, phase="main1")
    ag._watch(s, 0)
    ag._watch(s, 0)
    assert dict(ag.casts) == {"Brainstorm": {"own main": 1}}
    assert dict(ag.wildfire) == {"own indestructible": 1}, "only seat 0's own Wildfire, once"
    assert not ag.opp_turns, "the counter check reads only opponents' turns"


@pytest.mark.parametrize("kind", ["baseline", "holds"])
def test_the_hold_readouts_count_asked_and_held_windows(world, kind):
    """A baseline is asked at every priority window and never holds, checks in or lifts; a hold network, its hold rows
    raised off init's exact tie with Pass (greedy would take Pass at every tie), holds, sits windows out and lifts."""
    net, decklist, ctx = world
    if kind == "holds":
        from rl.decision.holds import pass_index
        torch.manual_seed(1)
        net = league_runner.build_deck_net(ctx[0].size, len(ctx[1]), (8, 8), {**ENC, "holds": True}).eval()
        net.init_hold_rows(pass_index(ctx[1]))
        with torch.no_grad():
            net.non_targeting_head.bias[-2:] += 2.0
    games = qp.play_mirror(qp.ProbeAgent(net, AlwaysKeep(), ctx), qp.ProbeAgent(net, AlwaysKeep(), ctx), decklist, 2, 7, HORIZON)
    h = qp.deck_quality(games)["holds_usage"]
    c = collections.Counter(h["counts"])
    assert c["decisions"] >= c["asked"] > 0 and c["own_end_turns"] >= c["missed_land"]
    assert h["missed_land_drop_share"] is not None
    holding = c["held"] + c["hold_main"] + c["hold_end"] + c["checkin"] + sum(c[f"lift_{r}"] for r in ("stack", "target", "turn"))
    if kind == "baseline":
        assert h["asked_share"] == 1 and holding == 0 and c["pass"] > 0
    else:
        assert 0 < h["asked_share"] < 1 and c["hold_main"] + c["hold_end"] > 0 and c["lift_target"] + c["lift_stack"] > 0


def test_life_one_sets_both_life_representations():
    from rl.decision.agent import LIFE_CAP, LIFE_FINE_CAP
    from rl.model.deck import LIFE_AT, LIFE_FINE_AT, SCALAR_FEATURE_DIM
    s = torch.full((1, SCALAR_FEATURE_DIM), 0.5)
    opp = qp._set_life_one(s, 1)
    assert opp[0, LIFE_AT + 1] == 1 / LIFE_CAP and opp[0, LIFE_FINE_AT + 1] == 1 / LIFE_FINE_CAP
    assert (opp[0, LIFE_AT] == 0.5) and (opp[0, LIFE_FINE_AT] == 0.5) and (s == 0.5).all()
