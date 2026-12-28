"""The facts a facts network is handed (test C, docs/experiments/2026-12-28_injected_facts.md): three facts of the game
that a perfect reader of the public record would deliver, each kept from the seat's own view of the record
(game.record.seat_view), so nothing hidden reaches the agent.

1. My known top card: the first name of my library's known prefix. A card put into my library at an integer position
   inside the prefix joins it; one leaving my library from an integer position leaves it; an unknown position (None)
   or a shuffle clears it; "bottom" doesn't touch it. The probe's T2 rules (analysis.eval.memory_probe._Tracker), for
   any reason, not only Brainstorm's put_on_top.
2. The opponent's casts in its most recent turn (the current one while it is the opponent's): card names, copies
   excluded.
3. Cards known in the opponent's hand: per name, +1 for each one seen entering it and -1, floored at 0, for each one
   seen leaving it (a cast from hand included). A hidden leave removes nothing.

FactsTracker.read(record_log, vocab) reads the events since its last call and returns the facts vector: FACT_KINDS
blocks of vocab.size, each a 0/1 indicator per card index, in the order above (index 0, the unknown sentinel, stays 0).
rl.decision.agent.SeatAgent appends it to a facts network's scalar features; rl.model.deck.DeckNetwork reads it.

ponytail: look and reveal events are not read (a scry's kept card, Delver of Secrets' top card, a card revealed from
hand). No card of the 4-deck league leaves a looked-at card on top of its own library or reveals a hand card; read them
here if a deck that does joins a facts league."""
import collections

from game.record import seat_view

FACT_KINDS = 3  # my known top card | the opponent's casts in its most recent turn | cards known in the opponent's hand


def _continues(e, prev):
    """Is move `e` the next card of `prev`'s move? A move of several cards is one event per card, its library
    positions rising by one (game.record.append). The same rule as analysis.eval.memory_probe._continues."""
    if prev is None or e["kind"] != "move" or prev["kind"] != "move":
        return False
    if any(e[k] != prev[k] for k in ("owner", "from_zone", "to_zone", "reason", "turn", "phase")):
        return False
    rising = False
    for k in ("from_pos", "to_pos"):
        p, q = e[k], prev[k]
        if isinstance(p, int) and isinstance(q, int):
            if p != q + 1:
                return False
            rising = True
        elif p != q:
            return False
    return rising


class FactsTracker:
    """One seat's facts over one game (SeatAgent keeps one per seat, created at the seat's first real decision and
    dropped by reset()). cursor: the next state.record_log entry to read."""

    def __init__(self, seat):
        self.seat, self.opp = seat, 1 - seat
        self.cursor = 0
        self.library = []                      # my library's known prefix, from the top (None: a name I didn't see)
        self.opp_turn = None                   # the opponent's most recent turn number
        self.opp_casts = set()
        self.opp_hand = collections.Counter()  # card name -> copies known in the opponent's hand
        self._prev, self._card = None, 0       # the previous event; this card's index within its move

    def read(self, record_log, vocab):
        """The facts vector after every event of record_log (module docstring): reads the entries since the last call."""
        if record_log is None:
            raise RuntimeError("this agent reads the game record: run the game with record_log=[]")
        for e in record_log[self.cursor:]:
            self.see(seat_view(e, self.seat))
        self.cursor = len(record_log)
        return self.vector(vocab)

    def see(self, e):
        """One event, as this seat sees it."""
        self._card = self._card + 1 if _continues(e, self._prev) else 0
        self._prev, kind = e, e["kind"]
        if kind == "move":
            self._move(e)
        elif kind == "cast" and e["controller"] == self.opp and not e["copy"]:
            if e["from_zone"] == "hand":
                self._left_opp_hand(e["card"])
            if e["turn"] == self.opp_turn:
                self.opp_casts.add(e["card"])
        elif kind == "turn" and e["player"] == self.opp:
            self.opp_turn, self.opp_casts = e["turn"], set()
        elif kind == "shuffle" and e["owner"] == self.seat:
            self.library.clear()

    def _left_opp_hand(self, name):
        if self.opp_hand[name] > 0:
            self.opp_hand[name] -= 1

    def _move(self, e):
        name = e["card"]  # None where this seat doesn't see it
        if e["owner"] == self.opp:
            if name is not None:
                if e["from_zone"] == "hand":
                    self._left_opp_hand(name)
                if e["to_zone"] == "hand":
                    self.opp_hand[name] += 1
            return
        lib = self.library
        if e["from_zone"] == "library":
            p = e["from_pos"]
            if p is None:
                lib.clear()
            elif p != "bottom" and p - self._card < len(lib):
                del lib[p - self._card]
        if e["to_zone"] == "library":
            q = e["to_pos"]
            if q is None:
                lib.clear()
            elif q != "bottom" and q <= len(lib):
                lib.insert(q, name)

    def top_two(self):
        """(top, second) of my library when both are named and differ, else None: facts_sensitivity's swap."""
        if len(self.library) >= 2 and None not in self.library[:2] and self.library[0] != self.library[1]:
            return self.library[0], self.library[1]
        return None

    def vector(self, vocab, top=None):
        """The facts vector (module docstring). top: a name to show as my top card instead (facts_sensitivity's swap)."""
        n = vocab.size
        out = [0.0] * (FACT_KINDS * n)
        top = top if top is not None else (self.library[0] if self.library else None)
        if top is not None:
            out[vocab.index(top)] = 1.0
        for name in self.opp_casts:
            out[n + vocab.index(name)] = 1.0
        for name, copies in self.opp_hand.items():
            if copies:
                out[2 * n + vocab.index(name)] = 1.0
        out[0] = out[n] = out[2 * n] = 0.0  # index 0 is the unknown sentinel in every block
        return out
