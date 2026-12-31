"""Holds v2 seen from outside (docs/experiments/2026-12-31_holds_v2.md, test C6 and the owner's timeline).

recording() records every decision of a hold network's seat: the turn, the step, whose turn, the stack (references),
the engine's own Pass (its own drl_env.legal_action_mask sweep), whether anything was built, the built mask's three
pass rows, the legal count, whether it was forced, and the action taken. Nothing of rl.decision.holds' state is read,
except Hold.at_window's answer, kept for display and a cross-check only.

reference() restates the spec over one seat's whole history of priority windows, in a different form from
rl.decision.holds' incremental one: a hold is in force from the window it was chosen at, and it lifts at an entry on
the stack that no window since then saw, at its target, or at a new own turn; a check-in is the first window of a
declare blockers step since then. check() compares the two and returns the reference's statuses."""
import contextlib
from dataclasses import dataclass

import drl_env
from game.turn import Phase
from rl.decision import agent as agent_mod
from rl.decision import holds

MAIN, END = holds.HOLD_MAIN_LABEL, holds.HOLD_END_LABEL


@dataclass
class Window:
    turn: int
    phase: Phase
    own: bool
    stack: tuple        # the entries, by reference (kept alive here, so ids stay unique)
    priority: bool      # the engine's Pass is legal
    built: bool         # a decision was built (False: passed with nothing built, held)
    pass_rows: tuple    # the built mask's (Pass, until main, until end); None if nothing was built
    n_legal: int
    forced: bool
    label: object       # the action taken's fixed-row label; None for a pointer action or a held window
    answer: object      # Hold.at_window's own answer (display and cross-check only); None off priority


@contextlib.contextmanager
def recording():
    """Yields {(id(agent), its game count, seat): [Window]}, filled by every hold network's SeatAgent.decide inside the
    block; a new game (SeatAgent.reset) starts new lists, as it starts new holds."""
    log, current, games = {}, {}, {}
    real_decide, real_build, real_at = agent_mod.SeatAgent.decide, agent_mod._build_decision, holds.Hold.at_window
    real_reset = agent_mod.SeatAgent.reset

    def reset(self):
        games[id(self)] = games.get(id(self), 0) + 1
        real_reset(self)

    def build(state, seat, deck_ctx, horizon, *hold):
        current["dec"] = real_build(state, seat, deck_ctx, horizon, *hold)
        return current["dec"]

    def at_window(self, state, seat):
        current["answer"] = real_at(self, state, seat)
        return current["answer"]

    def decide(self, state, seat, horizon, device, greedy=False):
        pend = state.pending_resolution
        if self.hold_table is None or (pend is not None and pend["kind"] in agent_mod.PREGAME_KINDS):
            return real_decide(self, state, seat, horizon, device, greedy=greedy)
        current.clear()
        table = self.deck_ctx[1]
        p, n = holds.pass_index(table), len(table)
        priority = bool(drl_env.legal_action_mask(state, table)[p])
        turn, phase, own, stack = state.turn_number, state.phase, state.turn_player_idx == seat, tuple(state.stack)
        dr = real_decide(self, state, seat, horizon, device, greedy=greedy)
        dec = current.get("dec")
        if dec is None:
            w = Window(turn, phase, own, stack, priority, False, None, 0, False, None, current.get("answer"))
        else:
            forced = dec.sole_action is not None
            action = dec.sole_action if forced else dr.ppo_entry[3]
            label = dec.fixed_table[action][0] if action < dec.n_fixed else None
            rows = tuple(bool(dec.full_mask[i]) for i in (p, n, n + 1))
            w = Window(turn, phase, own, stack, priority, True, rows, dec.n_legal, forced, label, current.get("answer"))
        log.setdefault((id(self), games.get(id(self), 0), seat), []).append(w)
        return dr

    agent_mod._build_decision, holds.Hold.at_window, agent_mod.SeatAgent.decide = build, at_window, decide
    agent_mod.SeatAgent.reset = reset
    try:
        yield log
    finally:
        agent_mod._build_decision, holds.Hold.at_window, agent_mod.SeatAgent.decide = real_build, real_at, real_decide
        agent_mod.SeatAgent.reset = real_reset


def _rows(w, checkin):
    until_main = w.own and w.phase is Phase.UPKEEP
    until_end = (w.own and w.phase not in (Phase.UPKEEP, Phase.DRAW)) or (not w.own and w.phase is not Phase.END)
    return (not checkin, until_main, until_end)


def reference(windows):
    """The spec over one seat's priority windows, in order: [(status, rows)], status "held", "checkin", "asked" or why
    the hold lifted ("stack", "target", "turn"), rows the legal (Pass, until main, until end) where it is asked."""
    out, hold = [], None  # hold: (label, the index of the window it was chosen or kept at)
    for i, w in enumerate(windows):
        status = "asked"
        if hold is not None:
            label, j = hold
            seen = {id(e) for v in windows[j:i] for e in v.stack}
            if any(id(e) not in seen for e in w.stack):
                status = "stack"
            elif (w.own and w.phase is Phase.MAIN1) if label == MAIN else (not w.own and w.phase is Phase.END):
                status = "target"
            elif w.own and w.turn != windows[j].turn:
                status = "turn"
            elif label == END and w.phase is Phase.DECLARE_BLOCKERS and all(
                    (v.turn, v.phase) != (w.turn, w.phase) for v in windows[j:i]):
                status = "checkin"
            else:
                status = "held"
        if status == "held":
            out.append((status, None))
            continue
        out.append((status, _rows(w, status == "checkin")))
        hold = (w.label, i) if w.label in (MAIN, END) else None  # Pass covers one window; any action lifts
    return out


def check(log):
    """Asserts every recorded window matches the spec. Returns [(status, Window)] over every seat's priority windows."""
    statuses = []
    for key, windows in log.items():
        for w in windows:
            if not w.priority:
                assert not w.built or w.pass_rows == (False, False, False), (key, w, "a pass row off priority")
        prio = [w for w in windows if w.priority]
        for k, (w, (status, rows)) in enumerate(zip(prio, reference(prio))):
            where = (key, k, w.turn, w.phase, w.own, status)
            assert w.answer == status, (where, "holds.py's own answer", w.answer)
            assert w.built == (status != "held"), (where, "built" if w.built else "nothing built")
            if w.built:
                assert w.pass_rows == rows, (where, "pass rows", w.pass_rows, rows)
                pass_and_hold = w.n_legal == 2 and rows[0] and (rows[1] or rows[2])
                assert w.forced == (w.n_legal == 1 or pass_and_hold), (where, "forced", w.forced, w.n_legal)
                if pass_and_hold:
                    assert w.label == "Pass", (where, "forced as", w.label)
            statuses.append((status, w))
    return statuses


def timeline(windows, seat):
    """`seat`'s windows as text, one line each (the owner's read)."""
    lines = []
    for w in windows:
        stack = ", ".join(f"{e['card_def'].name}({'own' if e['controller'] == seat else 'opp'})" for e in w.stack)
        side = "own" if w.own else "opp"
        if not w.priority:
            lines.append(f"T{w.turn:>2} {side} {w.phase.value:20s}   required decision -> {w.label}")
            continue
        if not w.built:
            lines.append(f"T{w.turn:>2} {side} {w.phase.value:20s} [{stack}] held")
            continue
        offered = "/".join(n for n, on in zip(("Pass", "until main", "until end"), w.pass_rows) if on)
        lines.append(f"T{w.turn:>2} {side} {w.phase.value:20s} [{stack}] {w.answer}: {offered}"
                     f"{' (forced)' if w.forced else ''} -> {w.label}")
    return "\n".join(lines)
