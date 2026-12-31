"""rl.decision.holds on scenario boards, seat 0 deciding (docs/experiments/2026-12-31_holds_v2.md, U1-U19).

A board is mutated in place from window to window (its phase, turn, stack), so a stack entry kept on it is the same
object at every window, as in a game."""
import pytest

import game
from game import scenario
from game.turn import Phase
from rl.decision import holds
from rl.decision.holds import (ASKED, AWAKE, CHECKIN, HELD, HOLD_END, HOLD_END_LABEL, HOLD_MAIN, HOLD_MAIN_LABEL,
                               LIFT_STACK, LIFT_TARGET, LIFT_TURN, Hold)

PRIORITY_PHASES = [p for p in Phase if p is not Phase.UNTAP]  # every step where a player gets priority
COMBAT_ON = [Phase.BEGINNING_OF_COMBAT, Phase.DECLARE_ATTACKERS, Phase.DECLARE_BLOCKERS, Phase.FIRST_STRIKE_DAMAGE,
             Phase.COMBAT_DAMAGE, Phase.END_OF_COMBAT]


def board(phase=Phase.MAIN1, turn_player=0, stack=(), turn=3):
    s = scenario.build(scenario.seat(bf=["Mountain", "Voldaren Epicure"], hand=["Lightning Bolt"]),
                       scenario.seat(bf=["Mountain", "Voldaren Epicure"]), stack=stack)
    s.active_idx, s.turn_player_idx, s.turn_number, s.phase = 0, turn_player, turn, phase
    return s


def at(h, s, phase=None, turn_player=None, turn=None):
    """h's answer at seat 0's next window, on s moved to (phase, turn_player, turn)."""
    if phase is not None:
        s.phase = phase
    if turn_player is not None:
        s.turn_player_idx = turn_player
    if turn is not None:
        s.turn_number = turn
    return h.at_window(s, 0)


def chosen(label, s, h=None):
    """A Hold that chose `label` at seat 0's window on s (asked there: it was awake)."""
    h = h or Hold()
    assert at(h, s) == ASKED
    h.chose(label)
    return h


def bolt(controller):
    return {"card_def": game.CARD_DEFS["Lightning Bolt"], "resolve": None, "controller": controller,
            "targets": []}


# --- rows (U1-U6) ---

def _rows(phase, own, checkin=False):
    return holds.rows(board(phase, turn_player=0 if own else 1), 0, checkin)


def test_u1_its_own_upkeep_offers_pass_and_until_my_main_phase_only():
    assert _rows(Phase.UPKEEP, True) == (True, True, False)


def test_u2_its_own_draw_step_offers_pass_only():
    assert _rows(Phase.DRAW, True) == (True, False, False)


@pytest.mark.parametrize("phase", [Phase.MAIN1, *COMBAT_ON, Phase.MAIN2, Phase.END])
def test_u3_its_own_main_phase_through_its_end_step_offer_pass_and_until_the_opponents_end_step(phase):
    assert _rows(phase, True) == (True, False, True)


@pytest.mark.parametrize("phase", [Phase.UPKEEP, Phase.DRAW, Phase.MAIN1, *COMBAT_ON, Phase.MAIN2])
def test_u4_the_opponents_turn_offers_until_its_end_step_but_not_in_it(phase):
    assert _rows(phase, False) == (True, False, True)
    assert _rows(Phase.END, False) == (True, False, False)


@pytest.mark.parametrize("own", [True, False])
def test_u5_a_check_in_offers_the_hold_row_and_not_pass(own):
    assert _rows(Phase.DECLARE_BLOCKERS, own, checkin=True) == (False, False, True)


def test_u6_at_most_one_hold_row_anywhere():
    for phase in PRIORITY_PHASES:
        for own in (True, False):
            assert sum(_rows(phase, own)[1:]) <= 1, (phase, own)


# --- the hold (U7-U17) ---

def test_u7_awake_every_window_is_asked_whatever_is_on_the_stack():
    h, s = Hold(), board()
    for phase in PRIORITY_PHASES:
        assert at(h, s, phase) == ASKED
    s.stack.append(bolt(1))
    assert at(h, s) == ASKED and h.mode == AWAKE


def test_u8_a_hold_passes_every_window_unasked_its_own_main_phase_included():
    s = board(Phase.MAIN1)
    h = chosen(HOLD_END_LABEL, s)
    for phase in (Phase.BEGINNING_OF_COMBAT, Phase.END_OF_COMBAT, Phase.MAIN2, Phase.END):  # no attackers: no blocks
        assert at(h, s, phase) == HELD, phase
    for phase in (Phase.UPKEEP, Phase.DRAW, Phase.MAIN1, Phase.BEGINNING_OF_COMBAT, Phase.DECLARE_ATTACKERS,
                  Phase.END_OF_COMBAT, Phase.MAIN2):
        assert at(h, s, phase, turn_player=1, turn=4) == HELD, phase
    s2 = board(Phase.UPKEEP)
    h2 = chosen(HOLD_MAIN_LABEL, s2)
    assert at(h2, s2, Phase.DRAW) == HELD


def test_u9_a_spell_or_ability_newly_on_the_stack_lifts_the_hold_whoever_controls_it():
    for controller in (1, 0):  # the opponent's spell; its own trigger
        s = board(Phase.MAIN1, turn_player=1, turn=4)
        h = chosen(HOLD_END_LABEL, s)
        s.stack.append(bolt(controller))
        assert at(h, s) == LIFT_STACK and h.mode == AWAKE, controller
        assert at(h, s) == ASKED
    s = board(Phase.MAIN1, turn_player=1, turn=4, stack=[("Lightning Bolt", 1, ("player", 0))])
    h = chosen(HOLD_END_LABEL, s)
    s.stack.append(bolt(1))
    assert at(h, s) == LIFT_STACK, "a second item on top of one already seen"


def test_u10_an_item_on_the_stack_when_the_hold_was_chosen_lifts_nothing():
    s = board(Phase.MAIN1, turn_player=1, turn=4, stack=[("Lightning Bolt", 1, ("player", 0))])
    h = chosen(HOLD_END_LABEL, s)
    assert at(h, s) == HELD and at(h, s) == HELD


def test_u11_a_resolution_lifts_nothing():
    s = board(Phase.MAIN1, turn_player=1, turn=4,
              stack=[("Lightning Bolt", 1, ("player", 0)), ("Lightning Bolt", 0, ("player", 1))])
    h = chosen(HOLD_END_LABEL, s)
    s.stack.pop()
    assert at(h, s) == HELD
    s.stack.pop()
    assert at(h, s) == HELD


def test_u12_until_my_main_phase_lifts_at_its_precombat_main_phase_only():
    s = board(Phase.UPKEEP)
    h = chosen(HOLD_MAIN_LABEL, s)
    assert at(h, s, Phase.DRAW) == HELD
    assert at(h, s, Phase.MAIN1) == LIFT_TARGET and h.mode == AWAKE
    s = board(Phase.UPKEEP)
    h = chosen(HOLD_MAIN_LABEL, s)
    assert at(h, s, Phase.MAIN1, turn_player=1) == HELD, "an opponent's main phase is not the target"


def test_u13_until_the_opponents_end_step_lifts_there_not_at_its_own():
    s = board(Phase.MAIN1)
    h = chosen(HOLD_END_LABEL, s)
    assert at(h, s, Phase.END) == HELD, "its own end step"
    assert at(h, s, Phase.END, turn_player=1, turn=4) == LIFT_TARGET and h.mode == AWAKE


def test_u13_a_spell_at_the_target_lifts_it_as_the_stack_and_the_seat_stays_awake():
    s = board(Phase.MAIN2, turn_player=1, turn=4)
    h = chosen(HOLD_END_LABEL, s)
    s.stack.append(bolt(1))
    assert at(h, s, Phase.END) == LIFT_STACK and h.mode == AWAKE
    assert at(h, s) == ASKED


def test_u14_the_safety_net_lifts_at_its_own_next_turn():
    s = board(Phase.MAIN1, turn_player=1, turn=4)
    h = chosen(HOLD_END_LABEL, s)
    assert at(h, s, Phase.UPKEEP, turn_player=0, turn=5) == LIFT_TURN and h.mode == AWAKE, \
        "the opponent's end step passed over"


def test_u14_the_safety_net_never_fires_inside_the_turn_the_hold_was_chosen_in():
    s = board(Phase.MAIN1)
    h = chosen(HOLD_END_LABEL, s)
    assert at(h, s, Phase.MAIN2) == HELD and at(h, s, Phase.END) == HELD
    s = board(Phase.UPKEEP)
    h = chosen(HOLD_MAIN_LABEL, s)
    assert at(h, s, Phase.DRAW) == HELD


@pytest.mark.parametrize("turn_player", [0, 1])
def test_u15_until_end_step_checks_in_at_the_first_window_of_declare_blockers(turn_player):
    s = board(Phase.MAIN1, turn_player=turn_player)
    h = chosen(HOLD_END_LABEL, s)
    assert at(h, s, Phase.DECLARE_ATTACKERS) == HELD
    assert at(h, s, Phase.DECLARE_BLOCKERS) == CHECKIN
    h.chose(HOLD_END_LABEL)
    assert at(h, s) == HELD, "a later window of the same step"
    for phase in (Phase.FIRST_STRIKE_DAMAGE, Phase.COMBAT_DAMAGE, Phase.END_OF_COMBAT):
        assert at(h, s, phase) == HELD, phase


def test_u15_a_hold_chosen_inside_declare_blockers_has_no_check_in_there():
    s = board(Phase.DECLARE_BLOCKERS)
    h = chosen(HOLD_END_LABEL, s)
    assert at(h, s) == HELD


def test_u15_a_new_item_at_the_check_in_window_lifts_instead():
    s = board(Phase.MAIN1)
    h = chosen(HOLD_END_LABEL, s)
    s.stack.append(bolt(1))
    assert at(h, s, Phase.DECLARE_BLOCKERS) == LIFT_STACK


def test_u15_until_my_main_phase_never_checks_in():
    s = board(Phase.UPKEEP)
    h = chosen(HOLD_MAIN_LABEL, s)
    assert at(h, s, Phase.DECLARE_BLOCKERS) == HELD


def test_u16_choices_move_the_hold():
    s = board(Phase.MAIN1, turn=7)
    for label, mode in ((HOLD_MAIN_LABEL, HOLD_MAIN), (HOLD_END_LABEL, HOLD_END), ("Pass", AWAKE),
                        ("Cast Lightning Bolt", AWAKE), (None, AWAKE)):
        h = chosen(label, s)
        assert h.mode == mode and h.turn == 7, label


def test_u16_at_a_check_in_the_hold_row_keeps_the_hold_and_any_action_lifts_it():
    for label, mode in ((HOLD_END_LABEL, HOLD_END), ("Cast Lightning Bolt", AWAKE), ("Tap Mountain", AWAKE)):
        s = board(Phase.MAIN1)
        h = chosen(HOLD_END_LABEL, s)
        assert at(h, s, Phase.DECLARE_BLOCKERS) == CHECKIN
        h.chose(label)
        assert h.mode == mode, label


def test_u17_pass_covers_one_window():
    s = board(Phase.MAIN1, turn_player=1, turn=4)
    h = chosen(HOLD_END_LABEL, s)
    s.stack.append(bolt(1))
    assert at(h, s) == LIFT_STACK
    h.chose("Pass")
    s.stack.clear()  # it resolved
    assert at(h, s) == ASKED and at(h, s, Phase.MAIN2) == ASKED


# --- plumbing (U18-U19) ---

def test_u18_is_priority_matches_the_engines_pass_row():
    import drl_env
    from rl.decision.action_bridge import build_fixed_action_table
    table = build_fixed_action_table(game.parse_decklist_file("../data/mono_red_rally.txt"))
    p = holds.pass_index(table)
    s = board(Phase.UPKEEP)
    assert holds.is_priority(s) and drl_env.legal_action_mask(s, table)[p]
    s.pending_resolution = {"kind": "declare_attackers"}
    assert not holds.is_priority(s)


@pytest.mark.parametrize("row", holds.HOLD_ROWS, ids=["until main", "until end"])
def test_u18_no_hold_row_is_ever_swept_by_the_engine(row):
    with pytest.raises(AssertionError):
        row[1](board(Phase.UPKEEP))


def test_u19_the_labels_and_their_order():
    from rl.roster import build_pool
    assert holds.PASS_LABELS == ("Pass", HOLD_MAIN_LABEL, HOLD_END_LABEL)
    assert tuple(r[0] for r in holds.HOLD_ROWS) == (HOLD_MAIN_LABEL, HOLD_END_LABEL), "rows() answers in this order"
    for deck, table in build_pool()[3].items():  # so _is_pass is unchanged for every other network
        assert not {r[0] for r in table} & {HOLD_MAIN_LABEL, HOLD_END_LABEL}, deck
