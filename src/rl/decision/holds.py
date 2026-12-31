"""Holds: a hold network's seat passes priority with a plan instead of deciding at every window
(docs/experiments/2026-12-30_holds.md; owner, 2026-12-30). Agent-side only: the engine still gives priority at every
window and a held seat passes, as a player may. A network option (SetTransformer(holds=True)); every other network
never reaches this module.

# OWNER-APPROVED AGENT RESTRICTION (not a rules deviation; owner, 2026-12-30): a held seat is not asked at a priority
# window outside its own main phases unless a wake event below happened ("if it has chosen to hold we should not ask
# it"). Nothing is built at a held window: no legal mask, no token set, no forward.

Each seat keeps one Hold this game, in one of three modes:
- DEFAULT, until my next main phase: asked at every priority window of its own main phases, and at a wake event: the
  opponent puts a spell or ability on the stack (cast, activated or triggered: its targets are chosen then, 601.2c),
  a spell or ability resolves (anyone's: a creature spell becomes a creature to target only on resolution, 109.2; its
  own Brainstorm's cards are seen only then; owner, 2026-12-30: "on each resolution we should also wake"), the
  opponent declares attackers, a declare blockers step begins (on either turn).
- END_STEP: the default's windows plus the opponent's next end step, where the mode returns to DEFAULT. Chosen by the
  hold row, the one action a hold network adds to its deck's table.
- OPEN: asked at the next priority window. Set by any action at a priority decision other than the two pass rows
  (casting, activating, a land), so the seat can respond to or follow up its own play.

A plain Pass resumes the hold in force (OPEN resumes as DEFAULT); the hold row sets END_STEP. Decisions that aren't
priority (targets, attackers, blockers, payments, resolution choices) are always asked and leave the hold as it is.
The hold row is legal whenever Pass is; a priority decision with nothing else legal is forced, and its pass is a plain
Pass (rl.decision.agent._build_decision)."""

from game.turn import Phase

HOLD_LABEL = "Pass until the opponent's end step"
DEFAULT, END_STEP, OPEN = "default", "end_step", "open"
MAIN_PHASES = (Phase.MAIN1, Phase.MAIN2)


def _hold_legal(_state):
    raise AssertionError("the hold row's legality is the agent's (Pass's), never drl_env's mask sweep")


def _hold_execute(_state):
    pass  # never called: the hold row is a pass, signalled as Pass's own (DecisionResult.is_pass)


HOLD_ROW = (HOLD_LABEL, _hold_legal, _hold_execute)  # appended after the deck's engine rows, in the agent's own table
PASS_LABELS = ("Pass", HOLD_LABEL)


def pass_index(table):
    """The engine Pass row's index in a deck's table (it differs by deck)."""
    return next(i for i, row in enumerate(table) if row[0] == "Pass")


def is_priority(state):
    """True at a priority decision, where Pass is legal: no pending resolution (drl_env's Pass row) and no mana
    ability's own choice open (drl_env.legal_action_mask suppresses every other row then)."""
    return state.pending_resolution is None and state.active_mana_subdecision is None


class Hold:
    """One seat's hold this game, and what it had seen at its last priority window: the step (turn number and phase)
    and the stack's entries (references, so an entry seen is never mistaken for a new one). Every stack entry is seen
    before it resolves (it resolves only once both players pass in succession), so an entry seen and gone has
    resolved (or left as it tried to, 608.2b)."""

    __slots__ = ("mode", "step", "seen")

    def __init__(self):
        self.mode, self.step, self.seen = DEFAULT, None, ()

    def wants(self, state, seat):
        """At a priority window of `seat`'s: True when the seat is to be asked, False when it passes held. Records the
        window's step and stack, and returns END_STEP to DEFAULT at the opponent's end step."""
        phase, own = state.phase, state.turn_player_idx == seat
        new_step = (state.turn_number, phase) != self.step
        new_item = any(e["controller"] != seat and all(e is not s for s in self.seen) for e in state.stack)
        resolved = any(all(s is not e for e in state.stack) for s in self.seen)
        self.step, self.seen = (state.turn_number, phase), tuple(state.stack)
        if new_step and not own and phase is Phase.END and self.mode == END_STEP:
            self.mode = DEFAULT
            return True
        if (own and phase in MAIN_PHASES) or self.mode == OPEN or new_item or resolved:
            return True
        if not new_step:
            return False
        if phase is Phase.DECLARE_BLOCKERS:
            return True
        return not own and phase is Phase.DECLARE_ATTACKERS and bool(state.players[state.turn_player_idx].attackers)

    def chose(self, label):
        """After a priority decision the seat was asked, a forced one included: `label` is the chosen fixed row's
        label, None for a pointer action."""
        if label == HOLD_LABEL:
            self.mode = END_STEP
        elif label == "Pass":
            if self.mode == OPEN:
                self.mode = DEFAULT
        else:
            self.mode = OPEN
