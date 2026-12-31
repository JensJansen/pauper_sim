"""Holds v2 (docs/experiments/2026-12-31_holds_v2.md; owner, 2026-12-31): a hold network's seat can choose to pass
every priority window until it must decide something or something is put on the stack. Agent-side only: the engine
still gives priority at every window and a holding seat passes, as a player may. A network option
(SetTransformer(holds=True)); every other network never reaches this module.

# OWNER-APPROVED AGENT RESTRICTION (not a rules deviation; owner, 2026-12-31): while a seat holds, it is not asked at
# a priority window -- its own main phases included, so a land drop there is forfeited -- and nothing is built (no
# legal mask, no token set, no forward). Required decisions (attackers, blockers, damage assignment, the hand-size
# discard, a resolving effect's choices) are still asked and leave the hold in force.

The two hold rows follow the deck's engine rows in the agent's own copy of the table; each is legal only where the
engine's Pass is, and at most one at a time (rows):
- "Hold until my main phase": offered in the seat's own upkeep; held until the first window of its precombat main
  phase.
- "Hold until the opponent's end step": offered from its own precombat main phase through the opponent's turn, except
  the opponent's end step; held until the first window of the opponent's end step.
Neither is offered in its own draw step. Pass covers one window.

A hold lifts (the seat is asked at that window, and at every window after until it chooses a hold again) at:
1. a spell or ability newly put on the stack, anyone's, its own triggers included (owner: "If something enters the
   stack, awake the agent"); what was on the stack when the hold was chosen doesn't count;
2. its target;
3. the start of the seat's own next turn (a safety net: the turn structure passes over neither target);
4. any action but the hold row at a combat check-in.
Resolutions, land drops, mana abilities, state-based actions, an empty attack and a required decision don't.

COMBAT CHECK-IN (owner, 2026-12-31, option B: "we should always awake minimally before damage, as combat tricks
exist"): a seat holding until the opponent's end step is asked at its first window of each declare blockers step, on
either player's turn (the step happens only when attackers were declared, 508.8). There Pass is not legal and the hold
row is: choosing it, or having it forced, keeps the hold; any other action lifts it (a mana ability included). Option
A (check-ins before blocks, before damage and after damage) is a possible later test, should holds play worse in
combat. A hold until the seat's own main phase never spans a combat.

# AGENT RESTRICTION (owner, 2026-12-31: "I agree for now until a circumstance changes this"): a priority decision with
# only Pass and a hold row legal is forced, as Pass (rl.decision.agent._build_decision): the seat stays awake."""

from game.turn import Phase

HOLD_MAIN_LABEL = "Hold until my main phase"
HOLD_END_LABEL = "Hold until the opponent's end step"
AWAKE, HOLD_MAIN, HOLD_END = "awake", "hold_main", "hold_end"
# Hold.at_window's answers: held (passed unasked), a check-in, or asked: awake already, or the hold lifts here, and why.
HELD, CHECKIN, ASKED, LIFT_STACK, LIFT_TARGET, LIFT_TURN = "held", "checkin", "asked", "stack", "target", "turn"


def _hold_legal(_state):
    raise AssertionError("a hold row's legality is the agent's (rows), never drl_env's mask sweep")


def _hold_execute(_state):
    pass  # never called: a hold row is a pass, signalled as Pass's own (DecisionResult.is_pass)


# Appended after the deck's engine rows, in this order, in the agent's own table; rows answers in the same order.
HOLD_ROWS = ((HOLD_MAIN_LABEL, _hold_legal, _hold_execute), (HOLD_END_LABEL, _hold_legal, _hold_execute))
PASS_LABELS = ("Pass", HOLD_MAIN_LABEL, HOLD_END_LABEL)
_MODES = {HOLD_MAIN_LABEL: HOLD_MAIN, HOLD_END_LABEL: HOLD_END}


def pass_index(table):
    """The engine Pass row's index in a deck's table (it differs by deck)."""
    return next(i for i, row in enumerate(table) if row[0] == "Pass")


def is_priority(state):
    """True at a priority decision, where Pass is legal: no pending resolution (drl_env's Pass row) and no mana
    ability's own choice open (drl_env.legal_action_mask suppresses every other row then)."""
    return state.pending_resolution is None and state.active_mana_subdecision is None


def rows(state, seat, checkin):
    """(Pass, Hold until my main phase, Hold until the opponent's end step): which of them `seat` may choose at a
    priority window it is asked at. Each also needs the engine's Pass legal (rl.decision.agent._build_decision)."""
    phase = state.phase
    if state.turn_player_idx == seat:
        return not checkin, phase is Phase.UPKEEP, phase not in (Phase.UPKEEP, Phase.DRAW)
    return not checkin, False, phase is not Phase.END


class Hold:
    """One seat's hold this game (mode: AWAKE, HOLD_MAIN or HOLD_END), the turn it was chosen in, and what the seat saw
    at its last priority window: the step (turn number and phase) and the stack's entries. References: an entry seen
    is never mistaken for a new one, and every entry put on the stack is a new object (game.effects.stack and
    game.resolution.handlers_triggers append new entries, and nothing appends one twice)."""

    __slots__ = ("mode", "turn", "step", "seen")

    def __init__(self):
        self.mode, self.turn, self.step, self.seen = AWAKE, None, None, ()

    def at_window(self, state, seat):
        """At every priority window of `seat`'s, held or asked: HELD, CHECKIN, ASKED (it was awake), or why its hold
        lifts here (LIFT_STACK, LIFT_TARGET, LIFT_TURN, checked in that order; the seat is then awake). Records the
        window's step and stack."""
        own, phase, turn = state.turn_player_idx == seat, state.phase, state.turn_number
        first = (turn, phase) != self.step
        new_item = any(all(e is not s for s in self.seen) for e in state.stack)
        self.step, self.seen = (turn, phase), tuple(state.stack)
        if self.mode == AWAKE:
            return ASKED
        target = (own and phase is Phase.MAIN1) if self.mode == HOLD_MAIN else (not own and phase is Phase.END)
        if new_item:
            lift = LIFT_STACK
        elif target:
            lift = LIFT_TARGET
        elif own and turn != self.turn:
            lift = LIFT_TURN
        elif self.mode == HOLD_END and first and phase is Phase.DECLARE_BLOCKERS:
            return CHECKIN
        else:
            return HELD
        self.mode = AWAKE
        return lift

    def chose(self, label):
        """After a priority decision the seat was asked, a forced one included (`label`: the chosen fixed row's, None
        for a pointer action): a hold row holds (at a check-in it keeps the hold); Pass or any other action leaves the
        seat awake."""
        self.mode, self.turn = _MODES.get(label, AWAKE), self.step[0]
