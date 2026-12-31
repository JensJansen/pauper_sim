"""rl.decision.holds on scenario boards, seat 0 deciding (docs/experiments/2026-12-30_holds.md)."""
import pytest

from game import scenario
from game.turn import Phase
from rl.decision import holds
from rl.decision.holds import DEFAULT, END_STEP, HOLD_LABEL, OPEN, Hold


def board(phase, turn_player=0, stack=(), attackers=None, turn=3):
    s = scenario.build(scenario.seat(bf=["Mountain", "Voldaren Epicure"], hand=["Lightning Bolt"]),
                       scenario.seat(bf=["Mountain", "Voldaren Epicure"]), stack=stack, attackers=attackers)
    s.active_idx, s.turn_player_idx, s.turn_number, s.phase = 0, turn_player, turn, phase
    return s


def held(mode=DEFAULT):
    h = Hold()
    h.mode = mode
    return h


@pytest.mark.parametrize("phase", [Phase.MAIN1, Phase.MAIN2])
def test_its_own_main_phases_always_ask(phase):
    h = held()
    s = board(phase)
    assert h.wants(s, 0) and h.wants(s, 0), "every window of its own main phase, not only the first"


@pytest.mark.parametrize("phase", [Phase.UPKEEP, Phase.DRAW, Phase.BEGINNING_OF_COMBAT, Phase.DECLARE_ATTACKERS,
                                   Phase.COMBAT_DAMAGE, Phase.END_OF_COMBAT, Phase.END])
def test_its_own_other_steps_are_held(phase):
    assert not held().wants(board(phase), 0)


@pytest.mark.parametrize("phase", [Phase.UPKEEP, Phase.DRAW, Phase.MAIN1, Phase.BEGINNING_OF_COMBAT,
                                   Phase.COMBAT_DAMAGE, Phase.END_OF_COMBAT, Phase.MAIN2, Phase.END])
def test_the_opponents_steps_are_held_by_default(phase):
    assert not held().wants(board(phase, turn_player=1), 0)


def test_an_opponents_spell_on_the_stack_wakes_once():
    h = held()
    s = board(Phase.MAIN1, turn_player=1, stack=[("Lightning Bolt", 1, ("player", 0))])
    assert h.wants(s, 0), "put on the stack: a wake"
    assert not h.wants(s, 0), "the same spell, seen at a later window: no second wake"
    s.stack.append({"controller": 1})
    assert h.wants(s, 0), "a second item of theirs on top"


def test_its_own_spell_on_the_stack_does_not_wake():
    assert not held().wants(board(Phase.UPKEEP, stack=[("Lightning Bolt", 0, ("player", 1))]), 0)


@pytest.mark.parametrize("controller", [1, 0], ids=["theirs", "its own"])
def test_each_resolution_wakes(controller):
    """Owner, 2026-12-30: "on each resolution we should also wake" (a creature spell is a target only once it has
    resolved, 109.2; a Brainstorm's cards are seen only then)."""
    h = held()
    s = board(Phase.MAIN1, turn_player=1, stack=[("Lightning Bolt", controller, ("player", 1 - controller))])
    assert h.wants(s, 0) == (controller == 1)
    s.stack.clear()  # it resolved
    assert h.wants(s, 0)
    assert not h.wants(s, 0), "one wake per resolution"


def test_the_lower_item_resolving_under_a_new_one_wakes():
    h = held()
    s = board(Phase.MAIN1, turn_player=1, stack=[("Lightning Bolt", 1, ("player", 0)), ("Lightning Bolt", 0, ("player", 1))])
    h.wants(s, 0)
    s.stack.pop()  # its own Bolt, on top, resolved
    assert h.wants(s, 0)


def test_the_opponents_attack_wakes_at_the_first_window_of_the_step():
    h = held()
    s = board(Phase.DECLARE_ATTACKERS, turn_player=1, attackers={1: [1]})
    assert h.wants(s, 0)
    assert not h.wants(s, 0), "a later window of the same step"
    assert held().wants(board(Phase.DECLARE_ATTACKERS, turn_player=1, attackers={1: [1]}, turn=5), 0)
    assert not held().wants(board(Phase.DECLARE_ATTACKERS, turn_player=1), 0), "no attackers declared"


def test_the_attackers_read_are_the_turn_players_not_the_priority_holders():
    """state.attackers proxies to whoever holds priority (seat 0 here), whose own list is empty."""
    s = board(Phase.DECLARE_ATTACKERS, turn_player=1, attackers={1: [1]})
    assert not s.attackers
    assert held().wants(s, 0)


@pytest.mark.parametrize("turn_player", [0, 1])
def test_a_declare_blockers_step_wakes_on_either_turn(turn_player):
    h = held()
    s = board(Phase.DECLARE_BLOCKERS, turn_player=turn_player)
    assert h.wants(s, 0)
    assert not h.wants(s, 0)


def test_the_end_step_hold_wakes_at_the_opponents_end_step_and_returns_to_the_default():
    h = held(END_STEP)
    assert not h.wants(board(Phase.MAIN2, turn_player=1), 0)
    assert h.wants(board(Phase.END, turn_player=1), 0)
    assert h.mode == DEFAULT
    assert not held(END_STEP).wants(board(Phase.END), 0), "its own end step is not the point"
    assert not held().wants(board(Phase.END, turn_player=1), 0), "the default does not stop there"


def test_the_end_step_point_is_spent_even_when_a_spell_wakes_the_same_window():
    h = held(END_STEP)
    s = board(Phase.END, turn_player=1, stack=[("Lightning Bolt", 1, ("player", 0))])
    assert h.wants(s, 0)
    assert h.mode == DEFAULT


def test_open_asks_at_the_next_window():
    assert held(OPEN).wants(board(Phase.UPKEEP), 0)


def test_choices_move_the_hold():
    for start, label, want in ((DEFAULT, "Pass", DEFAULT), (END_STEP, "Pass", END_STEP), (OPEN, "Pass", DEFAULT),
                               (DEFAULT, HOLD_LABEL, END_STEP), (OPEN, HOLD_LABEL, END_STEP),
                               (END_STEP, "Cast Lightning Bolt", OPEN), (DEFAULT, None, OPEN)):
        h = held(start)
        h.chose(label)
        assert h.mode == want, (start, label)


def test_is_priority_matches_the_engines_pass_row():
    import drl_env
    from rl.decision.action_bridge import build_fixed_action_table
    import game
    table = build_fixed_action_table(game.parse_decklist_file("../data/mono_red_rally.txt"))
    p = holds.pass_index(table)
    s = board(Phase.UPKEEP)
    assert holds.is_priority(s) and drl_env.legal_action_mask(s, table)[p]
    s.pending_resolution = {"kind": "declare_attackers"}
    assert not holds.is_priority(s)


def test_the_hold_row_is_never_swept_by_the_engine():
    with pytest.raises(AssertionError):
        holds.HOLD_ROW[1](board(Phase.UPKEEP))
