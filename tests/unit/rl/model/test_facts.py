"""The facts tracker (rl.model.facts, test C) on hand-built record events: what each fact keeps and drops, from the
seat's own view (game.record.seat_view applies to these events as to real ones), and the vector's layout."""
import pytest

from rl.model.facts import FACT_KINDS, FactsTracker

ME, OPP = 0, 1


class _Vocab:
    """A stand-in CardVocab: index 1.. for the names below, 0 for anything else."""
    NAMES = ("Island", "Brainstorm", "Counterspell", "Forest", "Llanowar Elves", "Lightning Bolt", "Gurmag Angler")
    size = len(NAMES) + 1

    def index(self, name):
        return self.NAMES.index(name) + 1 if name in self.NAMES else 0


V = _Vocab()


def move(card, owner, from_zone, to_zone, from_pos=None, to_pos=None, reason=None, reveal=False, turn=1, phase="main1"):
    return {"kind": "move", "card": card, "owner": owner, "slot": None, "from_zone": from_zone, "to_zone": to_zone,
            "from_pos": from_pos, "to_pos": to_pos, "reveal": reveal, "reason": reason, "tapped": None, "turn": turn,
            "phase": phase, "tp": ME}


def cast(card, controller, from_zone="hand", copy=False, turn=2):
    return {"kind": "cast", "card": card, "spell": None, "controller": controller, "from_zone": from_zone,
            "targets": [], "copy": copy, "paid_with": [], "turn": turn, "phase": "main1", "tp": controller}


def turn(player, number):
    return {"kind": "turn", "player": player, "turn": number, "phase": "untap", "tp": player}


def shuffle(owner):
    return {"kind": "shuffle", "owner": owner, "turn": 1, "phase": "main1", "tp": ME}


def facts(log, seat=ME):
    t = FactsTracker(seat)
    t.read(log, V)
    return t


def brainstorm(first="Counterspell", second="Gurmag Angler"):
    """Draw three, then put two back: `second` first (it ends up second from the top), `first` on top. As the engine
    records Brainstorm's put-backs: one move per card, to_pos 0 and then 1 in the record's own order."""
    draws = [move(c, ME, "library", "hand", from_pos=i, reason="draw") for i, c in enumerate(("Island", "Forest", "Island"))]
    return draws + [move(first, ME, "hand", "library", to_pos=0, reason="put_on_top"),
                    move(second, ME, "hand", "library", to_pos=1, reason="put_on_top")]


def test_a_brainstorm_put_back_is_my_known_top_two():
    t = facts(brainstorm())
    assert t.library == ["Counterspell", "Gurmag Angler"]
    assert t.top_two() == ("Counterspell", "Gurmag Angler")


def test_a_draw_from_the_top_removes_it_and_a_two_card_mill_removes_both():
    t = facts(brainstorm() + [move("Counterspell", ME, "library", "hand", from_pos=0, reason="draw")])
    assert t.library == ["Gurmag Angler"] and t.top_two() is None
    t = facts(brainstorm() + [move("Counterspell", ME, "library", "graveyard", from_pos=0, reason="mill"),
                              move("Gurmag Angler", ME, "library", "graveyard", from_pos=1, reason="mill")])
    assert t.library == []  # the second card's from_pos 1 is corrected by its index in the move


@pytest.mark.parametrize("event", [shuffle(ME), move("Forest", ME, "library", "hand", from_pos=None, reason="search"),
                                   move("Island", ME, "hand", "library", to_pos=None, reason="mulligan")],
                         ids=["shuffle", "search", "unknown position"])
def test_a_shuffle_a_search_and_an_unknown_position_clear_the_prefix(event):
    assert facts(brainstorm() + [event]).library == []


def test_the_bottom_and_the_opponents_library_leave_my_prefix_alone():
    t = facts(brainstorm() + [move("Island", ME, "hand", "library", to_pos="bottom", reason="effect"),
                              move("Forest", OPP, "library", "hand", from_pos=0, reason="draw"), shuffle(OPP)])
    assert t.library == ["Counterspell", "Gurmag Angler"]


def test_a_card_put_below_the_known_prefix_leaves_it_as_it_is():
    t = facts(brainstorm() + [move("Island", ME, "hand", "library", to_pos=5, reason="effect")])
    assert t.library == ["Counterspell", "Gurmag Angler"]


def test_the_opponents_casts_are_its_most_recent_turns_and_reset_at_its_next():
    log = [turn(OPP, 2), cast("Lightning Bolt", OPP, turn=2), cast("Llanowar Elves", OPP, turn=2),
           cast("Lightning Bolt", OPP, from_zone=None, copy=True, turn=2), turn(ME, 3)]
    t = facts(log)
    assert t.opp_casts == {"Lightning Bolt", "Llanowar Elves"}
    t = facts(log + [cast("Counterspell", OPP, turn=3)])  # cast on MY turn: not the opponent's turn
    assert t.opp_casts == {"Lightning Bolt", "Llanowar Elves"}
    t = facts(log + [turn(OPP, 4)])
    assert t.opp_casts == set()


def test_my_own_casts_are_not_the_opponents():
    assert facts([turn(OPP, 2), cast("Counterspell", ME, turn=2)]).opp_casts == set()


def test_the_known_hand_counts_seen_entries_less_seen_leaves_floored_at_zero():
    entered = [move("Llanowar Elves", OPP, "library", "hand", from_pos=0, reason="reveal", reveal=True),
               move("Forest", OPP, "battlefield", "hand", reason="return")]
    t = facts(entered)
    assert +t.opp_hand == {"Llanowar Elves": 1, "Forest": 1}
    t = facts(entered + [cast("Llanowar Elves", OPP, turn=2)])  # a cast from hand is a seen leave
    assert +t.opp_hand == {"Forest": 1}
    t = facts(entered + [cast("Llanowar Elves", OPP, turn=2)] * 2)  # the second copy was never known: floor at 0
    assert +t.opp_hand == {"Forest": 1}
    t = facts(entered + [move("Forest", OPP, "hand", "battlefield")])  # a land played
    assert +t.opp_hand == {"Llanowar Elves": 1}


def test_a_hidden_draw_and_a_hidden_leave_change_nothing_in_the_known_hand():
    hidden = [move("Counterspell", OPP, "library", "hand", from_pos=0, reason="draw"),  # seat_view hides the name
              move("Llanowar Elves", OPP, "library", "hand", from_pos=0, reason="reveal", reveal=True),
              move("Llanowar Elves", OPP, "hand", "library", to_pos=0, reason="put_on_top")]  # hidden from me
    assert +facts(hidden).opp_hand == {"Llanowar Elves": 1}
    assert +facts(hidden, seat=OPP).opp_hand == {}  # the owner's own hand is not "the opponent's"


def test_the_vector_is_three_blocks_of_vocab_size_with_index_zero_always_off():
    t = facts(brainstorm() + [turn(OPP, 2), cast("Lightning Bolt", OPP, turn=2), cast("Unknown Card", OPP, turn=2),
                              move("Forest", OPP, "battlefield", "hand", reason="return", turn=2)])
    v = t.vector(V)
    n = V.size
    assert len(v) == FACT_KINDS * n
    assert [i for i, x in enumerate(v) if x] == [V.index("Counterspell"), n + V.index("Lightning Bolt"),
                                                  2 * n + V.index("Forest")]
    swapped = t.vector(V, top="Gurmag Angler")
    assert [i for i in range(len(v)) if v[i] != swapped[i]] == [V.index("Counterspell"), V.index("Gurmag Angler")]


def test_read_takes_only_the_new_events_and_refuses_a_game_without_the_record():
    log = brainstorm()
    t = FactsTracker(ME)
    t.read(log[:3], V)
    assert t.library == []
    t.read(log, V)
    assert t.cursor == len(log) and t.library == ["Counterspell", "Gurmag Angler"]
    with pytest.raises(RuntimeError, match="record_log=\\[\\]"):
        FactsTracker(ME).read(None, V)
