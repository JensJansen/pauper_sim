"""analysis/eval/memory_probe.py, the memory arm's registered probes.

The labels on hand-built records: a reveal then a cast flips revealed_hand, a hidden second copy keeps the name in
hand, Brainstorm's put-back cards reach the top in turn (a draw of two takes both, a shuffle clears them), and the
opponent's casts are read on the seat's own turns from the opponent's last turn, copies left out. The split is by deal,
the weighted AUROC is the pairwise count, the fit and the read find which networks decode a target, and the better/worse
rule. Then one chunk of real games between small random networks: its games are S's (play._play_chunk's, record for
record), each acting network's replay equals its live forward, and at every decision the rebuilt opponent's hand and
the seat's library prefix equal the live state."""
import collections

import numpy as np
import pytest
import torch

import analysis.eval.memory_probe as mp
from evaluation import play
from rl.decision.agent import AlwaysKeep
from rl.league import league_runner
from support.paths import SRC

OPP = 1  # the hand-built records are read for seat 0


def ev(kind, turn=1, tp=0, phase="main1", **fields):
    return {"kind": kind, "turn": turn, "phase": phase, "tp": tp, **fields}


def move(card, owner, frm, to, from_pos=None, to_pos=None, reveal=False, reason=None, **kw):
    return ev("move", card=card, owner=owner, slot=None, from_zone=frm, to_zone=to, from_pos=from_pos, to_pos=to_pos,
              reveal=reveal, reason=reason, tapped=None, **kw)


def cast(card, controller, copy=False, **kw):
    return ev("cast", card=card, spell=None, controller=controller, from_zone=None if copy else "hand", targets=[],
              copy=copy, paid_with=[], **kw)


def after_each(record, nonland=()):
    """Seat 0's examples (revealed_hand, brainstorm_top, opponent_casts) as if it decided after every event."""
    return mp.seat_examples(record, 0, range(1, len(record) + 1), list(nonland))


# ---- labels -------------------------------------------------------------------------------------------------------------

def test_a_revealed_card_is_in_the_opponents_hand_until_it_is_cast():
    record = [move("Bolt", OPP, "library", "hand", from_pos=0, reason="draw"),  # hidden from seat 0
              move("Elf", 0, "library", "hand", from_pos=0, reason="draw"),     # seat 0's own card
              move("Elf", OPP, "library", "hand", reveal=True, reason="search"),
              cast("Elf", OPP),
              move("Elf", OPP, "stack", "battlefield"),
              move("Elf", OPP, "battlefield", "hand", reason="bounce")]         # public: in view again
    assert [t1 for t1, _t2, _t3 in after_each(record)] == [
        [], [], [("Elf", True)], [("Elf", False)], [("Elf", False)], [("Elf", True)]]


def test_a_hidden_second_copy_keeps_the_name_in_hand():
    record = [move("Elf", OPP, "library", "hand", reveal=True, reason="search"),
              move("Elf", OPP, "library", "hand", from_pos=0, reason="draw"),  # a second copy, unseen
              cast("Elf", OPP),
              cast("Elf", OPP)]
    assert [t1 for t1, _t2, _t3 in after_each(record)] == [
        [("Elf", True)], [("Elf", True)], [("Elf", True)], [("Elf", False)]]


def _brainstorm():
    """Seat 0 draws A, B, C (one move of three cards) and puts C, then A, back on top (one move of two)."""
    return ([move(c, 0, "library", "hand", from_pos=i, reason="draw") for i, c in enumerate("ABC")]
            + [move(c, 0, "hand", "library", to_pos=i, reason="put_on_top") for i, c in enumerate("CA")])


def test_brainstorm_top_reaches_the_second_card_put_back_and_a_shuffle_clears_it():
    record = _brainstorm() + [move("C", 0, "library", "hand", from_pos=0, reason="draw", turn=3, phase="draw"),
                              ev("shuffle", owner=0)]
    assert [t2 for _t1, t2, _t3 in after_each(record)] == [None, None, None, "C", "C", "A", None]


def test_a_move_of_two_cards_takes_both_put_back_cards():
    # Thought Scour milling the top two: positions 0 and 1 before the whole move, so both put-back cards leave.
    record = _brainstorm() + [move(c, 0, "library", "graveyard", from_pos=i, reason="mill", turn=3) for i, c in
                              enumerate("CA")]
    assert [t2 for _t1, t2, _t3 in after_each(record)][-3:] == ["C", "A", None]


def test_the_brainstorm_top_reads_the_engines_own_positions():
    """Brainstorm, a draw, then Thought Scour on its caster, played by the engine with the record on: at each point the
    label's library prefix is the live library's top."""
    import drl_env
    import game
    from drl_env import action_bridge as AB
    from game import resolution, scenario as S
    from game.effects.stack import resolve_top_of_stack
    from game.mana import execute_pool_spend, pool_spend_options
    from game.turn import Phase

    hand = ["Brainstorm", "Thought Scour", "Island"]
    state = S.build(S.seat(hand=hand), S.seat())
    state.phase, state.turn_number, state.turn_player_idx, state.active_idx = Phase.MAIN1, 3, 0, 0
    state.players[0].library = [game.CARD_DEFS[n] for n in ("Forest", "Counterspell", "Mountain", "Ponder", "Swamp")]
    state.players[0].mana_pool.update({"U": 2})
    state.record_log = []
    table = AB.build_fixed_action_table([(n, 1) for n in hand], token_card_defs=AB.TOKEN_DEFS)

    def act(label):
        i = [row[0] for row in table].index(label)
        assert drl_env.legal_action_mask(state, table)[i], label
        table[i][2](state)

    def pay():
        while state.pending_resolution is not None and state.pending_resolution["kind"] == "pay_cost":
            execute_pool_spend(state, pool_spend_options(state)[0])

    def top():
        tracker = mp._Tracker(0)
        for e in state.record_log:
            tracker.see(e)
        assert [n for n, _mark in tracker.library] == [c.name for c in state.players[0].library[:len(tracker.library)]]
        return tracker.examples([])[1]

    act("Cast Brainstorm")
    pay()
    resolve_top_of_stack(state)
    resolution.execute_put_on_top_option(state, "Island")
    resolution.execute_put_on_top_option(state, "Counterspell")
    assert top() == "Island"
    state.draw(1)
    assert top() == "Counterspell"
    act("Cast Thought Scour")
    resolution.execute_choose_target_player_option(state, 0)
    pay()
    resolve_top_of_stack(state)
    assert top() is None and [c.name for c in state.players[0].library] == []


def test_only_the_seats_own_put_back_is_a_brainstorm_top():
    record = [move("X", OPP, "hand", "library", to_pos=0, reason="put_on_top", tp=OPP),
              move("Y", 0, "graveyard", "library", to_pos=0, reason="return")]  # on top, but not by Brainstorm
    assert [t2 for _t1, t2, _t3 in after_each(record)] == [None, None]


def test_opponent_casts_are_read_on_own_turns_from_its_last_turn_only():
    names = ["Bolt", "Counterspell", "Elf"]
    record = [ev("turn", turn=1, tp=0, player=0),                # own turn: the opponent has had none yet
              ev("turn", turn=2, tp=OPP, player=OPP),
              cast("Bolt", OPP, turn=2, tp=OPP),
              cast("Elf", OPP, copy=True, turn=2, tp=OPP),        # a copy is no cast of the name
              ev("turn", turn=3, tp=0, player=0),
              cast("Counterspell", OPP, turn=3, tp=0),            # cast in seat 0's turn, not in its own
              ev("turn", turn=4, tp=OPP, player=OPP),
              ev("turn", turn=5, tp=0, player=0)]
    t3 = [t3 for _t1, _t2, t3 in after_each(record, names)]
    assert t3[:4] == [[], [], [], []] and t3[6] == []
    assert t3[4] == t3[5] == [("Bolt", True), ("Counterspell", False), ("Elf", False)]
    assert t3[7] == [("Bolt", False), ("Counterspell", False), ("Elf", False)]


# ---- split, AUROC, fit, read ---------------------------------------------------------------------------------------------

def test_the_split_and_the_folds_are_by_deal(tmp_path):
    deals = [f"d|{c}|{g}" for c in range(500) for g in range(20)]
    train = np.array([mp.is_train(k) for k in deals])
    assert 0.68 < train.mean() < 0.72
    assert {mp.fold_of(k) for k in np.array(deals)[train]} == set(range(mp.FOLDS))
    # _load_rows keys every row by its game (the bootstrap's unit) and by its deal (the split's): two pairings' games of
    # one deal share the deal key, so they fall on one side; examples follow their rows.
    tasks = [(a, "B", "d", 257, c, 2) for a in ("A", "A2") for c in (0, 1)]
    for a, _b, _d, _i, c, _n in tasks:
        empty = np.zeros(0, np.int64)
        np.savez_compressed(mp._task_path(tmp_path, a, "B", "d", 257, c), h=np.zeros((4, 3, 2), np.float16),
                            trunk=np.ones((4, 3, 2), np.float16), game=np.array([0, 0, 1], np.int16), seat=np.array([0, 1, 0], np.int8),
                            decision=np.arange(3, dtype=np.int32),
                            revealed_hand_row=np.array([2]), revealed_hand_name=np.array([5]),
                            revealed_hand_label=np.array([c == 1]),
                            **{f"{t}_{f}": empty for t in ("brainstorm_top", "opponent_casts")
                               for f in ("row", "name", "label")})
    d = mp._load_rows(tmp_path, tasks, 4)["d"]
    assert d["key"][:6] == ["A|B|d|257|0|0", "A|B|d|257|0|0", "A|B|d|257|0|1",
                            "A|B|d|257|1|0", "A|B|d|257|1|0", "A|B|d|257|1|1"] and d["key"][6] == "A2|B|d|257|0|0"
    assert d["deal"][:6] == d["deal"][6:] == ["d|0|0", "d|0|0", "d|0|1", "d|1|0", "d|1|0", "d|1|1"]
    assert d["revealed_hand"].tolist() == [[2, 5, 0], [5, 5, 1], [8, 5, 0], [11, 5, 1]] and d["h"].shape == (4, 12, 2)
    # --layer trunk_out reads the saved trunk array into the same slot
    assert not d["h"].any() and mp._load_rows(tmp_path, tasks, 4, "trunk")["d"]["h"].all()


def _pairwise_auroc(scores, labels, weights):
    pos, neg = np.flatnonzero(labels), np.flatnonzero(~labels)
    num = sum(weights[i] * weights[j] * ((scores[i] > scores[j]) + 0.5 * (scores[i] == scores[j]))
              for i in pos for j in neg)
    return num / (weights[pos].sum() * weights[neg].sum())


def test_the_weighted_auroc_is_the_pairwise_count_with_ties_half():
    rng = np.random.default_rng(0)
    n = 240
    scores = rng.integers(0, 6, n).astype(float)  # many ties
    labels = rng.random(n) < 0.4
    groups = rng.integers(0, 3, n)
    labels[groups == 2] = True  # group 2 has no negative
    weights = rng.integers(0, 3, (3, n)).astype(float)
    got = mp.auroc_of(scores, labels, groups, "cpu")(torch.as_tensor(weights)).numpy()
    for b in range(3):
        for g in (0, 1):
            m = groups == g
            assert got[b, g] == pytest.approx(_pairwise_auroc(scores[m], labels[m], weights[b, m]))
        assert np.isnan(got[b, 2])


def test_the_record_is_credited_with_two_targets_better_and_none_worse():
    v = mp.verdict
    assert v({"a": (0.01, 0.2), "b": (0.001, 0.1), "c": (-0.1, 0.1)}) == {
        "better": ["a", "b"], "worse": [], "credited": True}
    assert not v({"a": (0.01, 0.2), "b": (0.001, 0.1), "c": (-0.2, -0.01)})["credited"]
    assert not v({"a": (0.01, 0.2), "b": (-0.1, 0.1), "c": None})["credited"]
    assert v({"a": (0.0, 0.2), "b": (-0.2, 0.0)}) == {"better": [], "worse": [], "credited": False}  # zero is no side


def test_the_fit_and_the_read_find_which_networks_decode_a_target():
    """The arm networks' h holds revealed_hand's label, the baselines' opponent_casts' labels, all four brainstorm_top's
    class: better, worse and neither."""
    rng = np.random.default_rng(1)
    n_games, per_game, features = 80, 8, 8
    n = n_games * per_game
    rows = np.arange(n)
    y1 = rng.random(n) < 0.5
    y3 = rng.random((n, 2)) < 0.5
    cls = rng.integers(0, 3, n)
    h = rng.normal(size=(4, n, features))
    h[:2, :, 0] += 3 * (2 * y1 - 1)
    h[2:, :, 1:3] += 3 * (2 * y3 - 1)
    h[:, :, 3:6] += 10 * np.eye(3)[cls]  # every network classifies brainstorm_top perfectly
    data = {"d": {"h": h.astype(np.float16), "key": [f"A|B|d|257|0|{g}" for g in range(n_games) for _ in range(per_game)],
                  "deal": [f"d|0|{g}" for g in range(n_games) for _ in range(per_game)],
                  "revealed_hand": np.stack([rows, np.full(n, 5), y1], 1).astype(np.int64),
                  "brainstorm_top": np.stack([rows, 10 + cls, np.ones(n)], 1).astype(np.int64),
                  "opponent_casts": np.concatenate([np.stack([rows, np.full(n, 7 + k), y3[:, k]], 1)
                                                    for k in (0, 1)]).astype(np.int64)}}
    networks = ["A1", "A2", "B1", "B2"]
    fits = {t: mp.fit_target(t, data, networks, "cpu") for t in mp.TARGETS}
    out, rule, n_test = mp.read(fits, networks[:2], networks[2:], "cpu", resamples=500)
    assert 0 < n_test < n_games
    assert out["revealed_hand"]["networks"]["A1"] > 0.95 and out["revealed_hand"]["networks"]["B1"] < 0.7
    assert out["opponent_casts"]["kept_names"] == {"d": [7, 8]} and out["brainstorm_top"]["kept_names"] == {"d": [10, 11, 12]}
    assert out["brainstorm_top"]["networks"] == dict.fromkeys(networks, 1.0) and out["brainstorm_top"]["interval"] == [0, 0]
    assert rule == {"better": ["revealed_hand"], "worse": ["opponent_casts"], "credited": False}


def test_a_name_needs_its_example_counts_in_both_splits():
    keys = [f"g{g}" for g in range(400)]
    train_row = np.array([mp.is_train(k) for k in keys])
    rows = np.arange(400)
    rare = np.where(train_row, rows % 50 == 0, False)  # name 6: positives in train only, fewer than MIN_TRAIN
    examples = np.concatenate([np.stack([rows, np.full(400, 5), rows % 2], 1),
                               np.stack([rows, np.full(400, 6), rare], 1)]).astype(np.int64)
    _rows, names, Y, M = mp._design(examples, train_row, "revealed_hand")
    assert names.tolist() == [5] and Y.shape == (400, 1) and M.all()


# ---- one chunk of real games -----------------------------------------------------------------------------------------

DECKS = ["dmir_terror", "elves", "mono_red_rally", "rakdos_madness"]  # the 4-deck league's
ENC = {"d_model": 8, "n_heads": 2, "n_layers": 1, "dim_feedforward": 16}
NETWORKS = ["a1", "a2", "b1", "b2"]  # the a's are memory networks


@pytest.fixture(scope="module")
def pool():
    patch = pytest.MonkeyPatch()
    patch.chdir(SRC)  # build_pool's data paths are relative to src/
    try:
        return play._pool()
    finally:
        patch.undo()


def _nets(pool, deck):
    _decklists, vocab, _ctxs, tables = pool
    out = {}
    for i, name in enumerate(NETWORKS):
        torch.manual_seed(i)
        enc = {**ENC, "memory": name.startswith("a")}
        out[name] = (league_runner.build_deck_net(vocab.size, len(tables[deck]), (8, 8), enc).eval(), AlwaysKeep())
    return out


def _capturing(store, real):
    """collect_rollout, storing each game's (record, winner, turns)."""
    def run(*args, on_game_end=None, **kwargs):
        def end(state):
            store.append((state.record_log, state.winner, state.turn_number))
            if on_game_end is not None:
                on_game_end(state)
        return real(*args, on_game_end=end, **kwargs)
    return run


@pytest.mark.parametrize("deck", DECKS)
def test_one_chunk_is_s_games_replayed_as_played_with_labels_matching_the_live_state(pool, deck, monkeypatch):
    nets = _nets(pool, deck)
    monkeypatch.setattr(play, "_load", lambda league_dir, deck, snapshot=None: nets[league_dir])
    monkeypatch.setattr(league_runner, "HORIZON", 14)
    live, checked = [], [0]

    class Watched(mp._Recorder):
        def decide(self, state, seat, horizon, device, greedy=False):
            tracker = mp._Tracker(seat)
            for e in state.record_log:
                tracker.see(e)
            # What the labels read: the opponent's hand (the seat's own can be mid-Brainstorm, cards picked but not
            # yet recorded) and the seat's known library prefix (no card of these decks takes cards off the top of
            # the library while its player decides, as Ponder does).
            assert +tracker.hands[1 - seat] == collections.Counter(c.name for c in state.players[1 - seat].hand)
            assert [n for n, _mark in tracker.library] == [c.name for c in state.players[seat].library[:len(tracker.library)]]
            checked[0] += 1
            result = super().decide(state, seat, horizon, device, greedy=greedy)
            if result.ppo_entry is not None:
                live.append((seat, self.hidden[seat].reshape(-1).clone()))
            return result

    monkeypatch.setattr(mp, "_Recorder", Watched)
    probe_games, s_games = [], []
    monkeypatch.setattr(mp, "collect_rollout", _capturing(probe_games, mp.collect_rollout))
    monkeypatch.setattr(play, "collect_rollout", _capturing(s_games, play.collect_rollout))
    threads = torch.get_num_threads()
    try:
        out = mp.play_chunk("a1", "b1", deck, 0, 3, 2, NETWORKS, {n: n for n in NETWORKS})
        play._play_chunk((("a1", deck, 0), ("b1", deck, 0), 2, play.matchup_seed(0, deck, deck, 3), True, 14))
    finally:
        torch.set_num_threads(threads)
    assert probe_games == s_games and all(r for r, _w, _t in probe_games), "the probe's games must be S's games"
    assert checked[0] > len(live) > 0
    kept = len(out["game"])
    assert out["h"].shape == out["trunk"].shape == (4, kept, 8) and out["h"].dtype == out["trunk"].dtype == np.float16
    assert kept > 0 and not np.array_equal(out["h"], out["trunk"])
    assert len(out["opponent_casts_row"]) > 0 and out["opponent_casts_row"].max() < kept
    order = sorted(range(len(live)), key=lambda i: live[i][0])  # stable: seat 0's decisions first, each in order
    hidden = torch.stack([live[i][1] for i in order]).numpy()[out["decision"]]
    acting = np.where(out["seat"] == 0, NETWORKS.index("a1"), NETWORKS.index("b1"))
    np.testing.assert_allclose(out["h"][acting, np.arange(kept)].astype(np.float32), hidden, atol=2e-3)
