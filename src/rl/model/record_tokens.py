"""The memory arm's tokenizer: the public game record (game.record) as token rows, for the encoder's memory block
(docs/PLAN.md section 4; rl.model.arch.SetTransformer.embed_record reads them through pad_tapes).

VISIBILITY. tokenize(view, seat, vocab) reads one event only as `seat` sees it: view = game.record.seat_view(event,
seat). It never sees the raw event or the game state, and the true hand is never an input. RecordTape.extend is where
omniscient record entries become views. Every relative field (me / opp) is computed against `seat` from the view's
player indices.

TOKENS. An event gives max(1, k) tokens: k = len(targets) for cast and ability (one token per target), k = len(cards)
for look and reveal (one per card), 1 otherwise (a move holds one card). The tokens of an event share all its fields
but the per-card ones (card, card_state, from_pos) and the per-target ones (ref_kind, ref_owner, ref_slot, ref). A
paid_with (a cast's, an ability's, a choice's, a Plot's move) goes into every token of its event: TokenRow.paid holds
the vocab indices of what paid (the encoder pools their card embeddings by mean), and the dense paid_count =
min(n, 8) / 8, paid_mine and paid_theirs (the shares of those objects the seat and its opponent own). An empty
paid_with gives () and zeros. A token's card, ref and paid entries are CardVocab indices (KeyError for a name missing
from the vocab, never the padding index 0); a token with no card (or ref) has 0 there. The event index (RecordTape)
is the event's 0-based position among the seat's enabled events (memory_kinds): a disabled kind gets no token and no
index.

CATEGORICAL FIELDS (CAT_VALUES, in CAT_FIELDS order; a field's value is its index in its list). The last value of
every field but kind means "not applicable": na, or none for card_state and ref_kind. An unknown value raises.
  kind        KINDS: game.record.KINDS in order (pass and phase kept: enabling them later changes no width)
  card_state  real | hidden (the view's None: a card this seat may not see) | none (the token has no card)
  actor       me | opp | na                             who acts (per kind, below)
  owner       me | opp | na                             the token card's owner (per kind, below)
  from_zone   library | hand | battlefield | graveyard | exile | stack | nowhere (the record's None: a token made,
  to_zone     or one ceasing to exist) | na
  from_pos    0 .. 7 | 8+ | bottom | na                 a library position, from the top
  to_pos
  slot        1 .. 7 | 8+ | na                          the token card's copy number on the battlefield
  reason      sorted(game.record.REASONS - {None}) | na
  ref_kind    player | perm | card | stack | none       the token's target (cast, ability, damage, combat_damage), the
                                                        attacker it blocks (block) or its host (stats)
  ref_owner   me | opp | na                             the player; a perm's or card's owner; a stack entry's controller
  ref_slot    1 .. 7 | 8+ | na                          a perm ref's slot
  phase       game.turn.Phase values | na (pregame)
  tp          me | opp | na                             the turn player
  what        sorted(game.record.CHOICES) | na          a choice's
  value_cat   true | false | color:<game.mana.COLORS> | card_type:<CHOOSABLE_CARD_TYPES> | mode:<MODES> | na
              a choice's value: a categorical one namespaced by its `what` ("creature" is both a card type and a
              mode; MODES is every registry cast_modes and x_cast_modes key), a yes/no one (pay, a "may") true or false
  room        game.effects.undercity.ROOM_NAMES | na

DENSE FIELDS (DENSE_FIELDS, float32, 0 unless set):
  turn                    min(turn, 120) / 120, the scalars' own turn / horizon (league_runner.HORIZON)
  amount                  clip(amount, -20, 20) / 20, signed: life, damage, combat_damage
  total                   clip(total, 0, 40) / 20: life
  value_num               min(value, 10) / 10: a mulligan choice (the count taken) or an x choice
  power, toughness        clip(., -20, 20) / 20 (features.PER_CREATURE_*_CAP): a creature's stats event
  ctr_<COUNTER_VOCAB>     min(n / 8, 1) (features.COUNTER_CAP) per counter kind; ctr_other: of all other kinds' sum
  ctr_other
  kw_<RECORD_KEYWORDS>    multi-hot: features.KEYWORD_VOCAB plus deathtouch and lifelink, which creature_keywords also
                          grants (Toxin Analysis, a lifelink counter); a keyword outside it raises
  bits (BITS)             reveal, tapped, untapped, copy, triggered, spell, other_face, creature, goaded, skip_untap,
                          attached: per kind, below
  mana_<POOL_COLORS>      0.25 x the count of that symbol in a mana event's produced (W, U, B, R, G, C)
  paid_count, paid_mine,  the paid_with (TOKENS, above)
  paid_theirs

PER KIND: the tokens, then card | actor | owner | zones, positions, slot | ref | the rest; "-" is none (no card, or
na). Every token also has kind, phase, tp and turn. A perm ref (name, slot, owner) as the card also sets owner and
slot. ref shapes: ("player", i) -> player, ref_owner rel(i), no ref card; ("perm", name, slot, owner) -> perm;
("card", name, owner, zone) -> card; ("stack", name, controller, slot) -> stack, ref_slot its slot from 2 up.
A stack slot of 1 is na: the only one of its name, or the lowest.
  move            1: card (None: hidden) | - | owner | from_zone, to_zone, from_pos, to_pos, slot | - | reason,
                  reveal, tapped or untapped (when tapped is not None), paid (a Plot)
  cast            k: card | controller | controller | from_zone (None, a copy: na), to_zone stack | target i | copy,
                  other_face (spell is not None: an Omen, a Prototype), paid
  ability         k: card (its source) | controller | controller | slot (a permanent source's; None: na) | target i |
                  triggered, paid
  resolve         1: card | controller | controller | - | - | spell (the event's flag)
  countered       1: card | controller | controller | slot (from 2 up) | - | -
  fizzle          1: card | controller | controller | - | - | -
  look            k: cards[i] (None: hidden) | looker | owner | from_zone library, from_pos i | - | -
  reveal          k: cards[i] | - | owner | from_zone = zone, from_pos i (a library's; a hand's: na) | - | reason
  shuffle         1: - | - | owner | - | - | -
  choice          1: - | player | - | - | - | what, value_cat or value_num, paid (pay)
  life            1: - | player | - | - | - | amount, total, reason
  damage,         1: source (a perm, or a name) | - | the source's (a name: na) | slot (a perm) | target (a perm, or
  combat_damage   a player) | amount
  attack          1: attacker | its owner | its owner | slot | - | tapped or untapped
  block           1: blocker (None, D-76: no card, actor and owner na) | its owner | its owner | slot | the attacker
                  (perm) | -
  mana            1: source | its owner | its owner | slot | - | mana_*, tapped or untapped
  tap             1: perm | - | its owner | slot | - | tapped or untapped, reason
  stats           1: perm (its entered-with name) | - | its owner | slot | its host (perm), when attached | creature,
                  power and toughness (a creature), kw_*, ctr_*, goaded, skip_untap, attached, other_face (face !=
                  its name)
  initiative,     1: - | player | - | - | - | -
  dungeon, turn,
  pass
  room            1: - | player | - | - | - | room
  phase           1: - | - | - | - | - | -

SCHEMA_HASH is the crc32 of every vocabulary and scale above (schema_hash); arch stores it in a memory checkpoint and
refuses to load one built against another (a renamed or reordered value would otherwise load with another meaning)."""
import json
import zlib
from typing import NamedTuple

import numpy as np
import torch

import game
from game import record
from game.effects.undercity import ROOM_NAMES
from game.mana import COLORS, POOL_COLORS
from game.resolution.handlers_casting import CHOOSABLE_CARD_TYPES
from game.turn import Phase
from rl.model.features import (COUNTER_CAP, COUNTER_VOCAB, KEYWORD_VOCAB, PER_CREATURE_POWER_CAP,
                               PER_CREATURE_TOUGHNESS_CAP)

KINDS = record.KINDS
DEFAULT_MEMORY_KINDS = tuple(k for k in KINDS if k not in ("pass", "phase"))  # owner's memory_kinds default

CHOICES = record.CHOICES

# ponytail: game.record names its zones only in its docstring; read a record.ZONES once the engine has one.
ZONES = ("library", "hand", "battlefield", "graveyard", "exile", "stack")
MODES = tuple(sorted({m for spec in game.EFFECT_REGISTRY.values() for key in ("cast_modes", "x_cast_modes")
                      for m in spec.get(key, ())}))
CHOICE_VALUES = {"color": COLORS, "card_type": CHOOSABLE_CARD_TYPES, "mode": MODES}  # categorical choices
CHOICE_NUMBERS = ("mulligan", "x")  # counted choices; every other `what` is a yes or no

_REL = ("me", "opp", "na")
_ZONE = ZONES + ("nowhere", "na")
_POS = tuple(str(i) for i in range(8)) + ("8+", "bottom", "na")
_SLOT = tuple(str(i) for i in range(1, 8)) + ("8+", "na")
CAT_VALUES = {
    "kind": KINDS,
    "card_state": ("real", "hidden", "none"),
    "actor": _REL,
    "owner": _REL,
    "from_zone": _ZONE,
    "to_zone": _ZONE,
    "from_pos": _POS,
    "to_pos": _POS,
    "slot": _SLOT,
    "reason": tuple(sorted(r for r in record.REASONS if r is not None)) + ("na",),
    "ref_kind": ("player", "perm", "card", "stack", "none"),
    "ref_owner": _REL,
    "ref_slot": _SLOT,
    "phase": tuple(p.value for p in Phase) + ("na",),
    "tp": _REL,
    "what": tuple(sorted(CHOICES)) + ("na",),
    "value_cat": ("true", "false") + tuple(f"{w}:{v}" for w, vs in CHOICE_VALUES.items() for v in vs) + ("na",),
    "room": tuple(ROOM_NAMES) + ("na",),
}
CAT_FIELDS = tuple(CAT_VALUES)
CAT_SIZES = tuple(len(v) for v in CAT_VALUES.values())

RECORD_KEYWORDS = tuple(sorted(set(KEYWORD_VOCAB) | {"deathtouch", "lifelink"}))
BITS = ("reveal", "tapped", "untapped", "copy", "triggered", "spell", "other_face", "creature", "goaded", "skip_untap",
        "attached")
DENSE_FIELDS = (("turn", "amount", "total", "value_num", "power", "toughness")
                + tuple(f"ctr_{c}" for c in COUNTER_VOCAB) + ("ctr_other",)
                + tuple(f"kw_{k}" for k in RECORD_KEYWORDS) + BITS
                + tuple(f"mana_{c}" for c in POOL_COLORS) + ("paid_count", "paid_mine", "paid_theirs"))

TURN_CAP = 120  # league_runner.HORIZON (not imported: league_runner imports the encoder, which imports this)
AMOUNT_CAP = 20
TOTAL_CAP, TOTAL_SCALE = 40, 20
VALUE_CAP = 10
PAID_CAP = 8
MANA_SCALE = 0.25
SCALES = {"turn": TURN_CAP, "amount": AMOUNT_CAP, "total": [TOTAL_CAP, TOTAL_SCALE], "value_num": VALUE_CAP,
          "power": PER_CREATURE_POWER_CAP, "toughness": PER_CREATURE_TOUGHNESS_CAP, "counters": COUNTER_CAP,
          "paid_count": PAID_CAP, "mana": MANA_SCALE}


def schema_hash(cat_values, dense_fields, scales):
    """crc32 of a canonical string of the record's token schema: every categorical field with its values, in order,
    the dense field names and the scales."""
    return zlib.crc32(json.dumps([list(cat_values.items()), list(dense_fields), scales], sort_keys=True).encode())


SCHEMA_HASH = schema_hash(CAT_VALUES, DENSE_FIELDS, SCALES)
PAD_EVENT_IDX = np.iinfo(np.int32).max  # a padding row's event index (pad_tapes): above every real one

_COL = {f: i for i, f in enumerate(CAT_FIELDS)}
_INDEX = {f: {v: i for i, v in enumerate(vals)} for f, vals in CAT_VALUES.items()}
_NA_ROW = tuple(size - 1 for size in CAT_SIZES)  # kind's is overwritten by every token
_D = {f: i for i, f in enumerate(DENSE_FIELDS)}
_KW = {k: _D[f"kw_{k}"] for k in RECORD_KEYWORDS}
_CTR = {c: _D[f"ctr_{c}"] for c in COUNTER_VOCAB}
_MANA = {c: _D[f"mana_{c}"] for c in POOL_COLORS}


class TokenRow(NamedTuple):
    """One token: cat (len(CAT_FIELDS) value indices), dense (len(DENSE_FIELDS) floats), card and ref (vocab indices,
    0 for none) and paid (the vocab indices of what paid for its event)."""
    cat: tuple
    dense: tuple
    card: int
    ref: int
    paid: tuple


class RecordBatch(NamedTuple):
    """pad_tapes' padded tensors, [S, R] per token. cat int64 [S, R, len(CAT_FIELDS)], dense float32 [S, R,
    len(DENSE_FIELDS)], card / ref / event_idx int64 [S, R], pad bool [S, R] (True: padding). paid_flat int64 [P] and
    paid_offsets int64 [S * R] are the CSR of every token's paid list, row-major over [S, R]."""
    cat: torch.Tensor
    dense: torch.Tensor
    card: torch.Tensor
    ref: torch.Tensor
    paid_flat: torch.Tensor
    paid_offsets: torch.Tensor
    event_idx: torch.Tensor
    pad: torch.Tensor


def _card(name, names):
    """(card_state, vocab index) of a card name in a view: None is a card this seat may not see."""
    return ("hidden", 0) if name is None else ("real", names[name])


def _pos(p):
    return "na" if p is None else p if p == "bottom" else str(p) if p < 8 else "8+"


def _slot(s):
    return "na" if s is None else str(s) if s < 8 else "8+"


def _stack_slot(s):
    """A stack entry's slot. 1 reads na, as it did before the record had it (2027-01-01), so what a memory net sees
    changes only where two alike are on the stack."""
    return _slot(s) if s > 1 else "na"


def _clip(v, cap):
    return max(-cap, min(v, cap)) / cap


def _tap_bits(d, tapped):
    if tapped is not None:
        d[_D["tapped" if tapped else "untapped"]] = 1.0


def _cat(fields):
    row = list(_NA_ROW)
    for field, value in fields.items():
        try:
            row[_COL[field]] = _INDEX[field][value]
        except KeyError:
            raise ValueError(f"record_tokens: {field} {value!r} is not in its vocabulary") from None
    return tuple(row)


def tokenize(view, seat, vocab):
    """The tokens of one record event as `seat` sees it (view = game.record.seat_view(event, seat)): a list of
    max(1, k) TokenRows (the module docstring). vocab: the CardVocab the network embeds with."""
    names = vocab.name_to_index

    def rel(p):
        return "na" if p is None else "me" if p == seat else "opp"

    def perm(f, ref):  # a perm ref (name, slot, owner) as the token's card
        f.update(card_state="real", owner=rel(ref[2]), slot=_slot(ref[1]))
        return names[ref[0]]

    def target(t):  # a target shape -> (ref fields, ref vocab index)
        if t[0] == "player":
            return {"ref_kind": "player", "ref_owner": rel(t[1])}, 0
        if t[0] == "perm":
            return {"ref_kind": "perm", "ref_owner": rel(t[3]), "ref_slot": _slot(t[2])}, names[t[1]]
        if t[0] == "card":
            return {"ref_kind": "card", "ref_owner": rel(t[2])}, names[t[1]]
        if t[0] == "stack":
            return {"ref_kind": "stack", "ref_owner": rel(t[2]), "ref_slot": _stack_slot(t[3])}, names[t[1]]
        raise ValueError(f"record_tokens: unknown target shape {t!r}")

    kind = view["kind"]
    f = {"kind": kind, "phase": view["phase"] or "na", "tp": rel(view["tp"])}
    d = [0.0] * len(DENSE_FIELDS)
    d[_D["turn"]] = min(view["turn"], TURN_CAP) / TURN_CAP
    card = ref = 0
    per_token = None  # [(fields, card, ref)]: one token per target or card

    if kind == "move":
        f["card_state"], card = _card(view["card"], names)
        f.update(owner=rel(view["owner"]), from_zone=view["from_zone"] or "nowhere",
                 to_zone=view["to_zone"] or "nowhere", from_pos=_pos(view["from_pos"]), to_pos=_pos(view["to_pos"]),
                 slot=_slot(view["slot"]), reason=view["reason"] or "na")
        d[_D["reveal"]] = float(view["reveal"])
        _tap_bits(d, view["tapped"])
    elif kind in ("cast", "ability"):
        f["card_state"], card = "real", names[view["card"]]
        f["actor"] = f["owner"] = rel(view["controller"])
        if kind == "cast":
            f.update(from_zone=view["from_zone"] or "na", to_zone="stack")
            d[_D["copy"]] = float(view["copy"])
            d[_D["other_face"]] = float(view["spell"] is not None)
        else:
            f["slot"] = _slot(view["slot"])
            d[_D["triggered"]] = float(view["triggered"])
        per_token = [({**f, **rf}, card, r) for rf, r in map(target, view["targets"])]
    elif kind in ("resolve", "countered", "fizzle"):
        f["card_state"], card = "real", names[view["card"]]
        f["actor"] = f["owner"] = rel(view["controller"])
        if kind == "resolve":
            d[_D["spell"]] = float(view["spell"])
        elif kind == "countered":
            f["slot"] = _stack_slot(view["slot"])
    elif kind in ("look", "reveal"):
        f["owner"] = rel(view["owner"])
        if kind == "look":
            f["actor"], zone = rel(view["looker"]), "library"
        else:
            zone, f["reason"] = view["zone"], view["reason"] or "na"
        f["from_zone"] = zone
        per_token = []
        for i, name in enumerate(view["cards"]):
            state, c = _card(name, names)
            per_token.append(({**f, "card_state": state, "from_pos": _pos(i) if zone == "library" else "na"}, c, 0))
    elif kind == "shuffle":
        f["owner"] = rel(view["owner"])
    elif kind == "choice":
        what, value = view["what"], view["value"]
        f.update(actor=rel(view["player"]), what=what)
        if what in CHOICE_VALUES:
            f["value_cat"] = f"{what}:{value}"
        elif what in CHOICE_NUMBERS:
            d[_D["value_num"]] = min(value, VALUE_CAP) / VALUE_CAP
        elif isinstance(value, bool):
            f["value_cat"] = "true" if value else "false"
        else:
            raise ValueError(f"record_tokens: choice {what!r} has value {value!r}, not a yes or no")
    elif kind == "life":
        f.update(actor=rel(view["player"]), reason=view["reason"] or "na")
        d[_D["amount"]] = _clip(view["amount"], AMOUNT_CAP)
        d[_D["total"]] = min(max(view["total"], 0), TOTAL_CAP) / TOTAL_SCALE
    elif kind in ("damage", "combat_damage"):
        source, tgt = view["source"], view["target"]
        if isinstance(source, str):  # a spell, or an ability's source, by name
            f["card_state"], card = "real", names[source]
        else:
            card = perm(f, source)
        rf, ref = target(tgt if tgt[0] == "player" else ("perm", *tgt))
        f.update(rf)
        d[_D["amount"]] = _clip(view["amount"], AMOUNT_CAP)
    elif kind in ("attack", "mana"):
        card = perm(f, view["attacker" if kind == "attack" else "source"])
        f["actor"] = f["owner"]
        for symbol in view.get("produced", ()):
            d[_MANA[symbol]] += MANA_SCALE
        _tap_bits(d, view["tapped"])
    elif kind == "block":
        if view["blocker"] is not None:  # None: a lone block on a menace attacker the engine dropped (D-76)
            card = perm(f, view["blocker"])
            f["actor"] = f["owner"]
        rf, ref = target(("perm", *view["attacker"]))
        f.update(rf)
    elif kind == "tap":
        card = perm(f, view["perm"])
        f["reason"] = view["reason"] or "na"
        _tap_bits(d, view["tapped"])
    elif kind == "stats":
        card = perm(f, view["perm"])
        d[_D["other_face"]] = float(view["face"] != view["perm"][0])
        if view["creature"]:
            d[_D["creature"]] = 1.0
            d[_D["power"]] = _clip(view["power"], PER_CREATURE_POWER_CAP)
            d[_D["toughness"]] = _clip(view["toughness"], PER_CREATURE_TOUGHNESS_CAP)
        for kw in view["keywords"]:
            if kw not in _KW:
                raise ValueError(f"record_tokens: keyword {kw!r} is not in RECORD_KEYWORDS")
            d[_KW[kw]] = 1.0
        other = 0
        for counter, n in view["counters"].items():
            if counter in _CTR:
                d[_CTR[counter]] = min(n / COUNTER_CAP, 1.0)
            else:
                other += n
        d[_D["ctr_other"]] = min(other / COUNTER_CAP, 1.0)
        d[_D["goaded"]] = float(view["goaded"] is not None)
        d[_D["skip_untap"]] = float(view["skip_untap"])
        if view["attached"] is not None:
            d[_D["attached"]] = 1.0
            rf, ref = target(("perm", *view["attached"]))
            f.update(rf)
    elif kind in ("initiative", "dungeon", "turn", "pass"):
        f["actor"] = rel(view["player"])
    elif kind == "room":
        f.update(actor=rel(view["player"]), room=view["room"])
    elif kind != "phase":
        raise ValueError(f"record_tokens: no tokens for record kind {kind!r}")

    paid = ()
    paid_with = view.get("paid_with")
    if paid_with:
        n = len(paid_with)
        paid = tuple(names[name] for name, _slot_, _owner in paid_with)
        d[_D["paid_count"]] = min(n, PAID_CAP) / PAID_CAP
        d[_D["paid_mine"]] = sum(owner == seat for *_ref, owner in paid_with) / n
        d[_D["paid_theirs"]] = sum(owner is not None and owner != seat for *_ref, owner in paid_with) / n
    dense = tuple(d)
    return [TokenRow(_cat(fields), dense, c, r, paid) for fields, c, r in (per_token or [(f, card, ref)])]


_TOKEN_ARRAYS = {"cat": (np.int16, (len(CAT_FIELDS),)), "dense": (np.float32, (len(DENSE_FIELDS),)),
                 "card": (np.int32, ()), "ref": (np.int32, ()), "paid_offsets": (np.int32, ()),
                 "event_idx": (np.int32, ())}


def _grow(a, n):
    out = np.zeros((n, *a.shape[1:]), a.dtype)
    out[:len(a)] = a
    return out


class RecordTape:
    """One seat's record tokens over one game, in order: what its memory reads. The agent's per-game cache appends to
    it, and every step of the episode in the rollout buffer holds the same tape. Per token: cat int16 [len(CAT_FIELDS)],
    dense float32 [len(DENSE_FIELDS)], card and ref int32, its paid list (CSR: paid_flat int32, paid_offsets int32, the
    start of each token's list) and event_idx int32, its event's index among the seat's enabled events (sorted: the
    events are appended in order). n_events is one past the last event index. Arrays grow by doubling; pickling trims
    them."""

    def __init__(self):
        self.n_tokens = self.n_events = self._n_paid = 0
        self._tok = {k: np.zeros((16, *shape), dtype) for k, (dtype, shape) in _TOKEN_ARRAYS.items()}
        self._paid = np.zeros(16, np.int32)

    def append(self, rows, event_idx):
        """Store one event's rows (tokenize's) under its event index, which must follow the last one's."""
        if event_idx < self.n_events:
            raise ValueError(f"RecordTape: event {event_idx} appended after event {self.n_events - 1}")
        s, n, p = self.n_tokens, len(rows), self._n_paid
        m = sum(len(r.paid) for r in rows)
        if s + n > len(self._tok["card"]):
            self._tok = {k: _grow(v, max(2 * len(v), s + n)) for k, v in self._tok.items()}
        if p + m > len(self._paid):
            self._paid = _grow(self._paid, max(2 * len(self._paid), p + m))
        t, paid = self._tok, self._paid
        # ponytail: per-row numpy writes, ~6 us an event; buffer rows in lists and convert in arrays() if the gate's
        # timing shows collection overhead here
        for i, r in enumerate(rows, s):
            t["cat"][i], t["dense"][i], t["card"][i], t["ref"][i] = r.cat, r.dense, r.card, r.ref
            t["event_idx"][i], t["paid_offsets"][i] = event_idx, p
            paid[p:p + len(r.paid)] = r.paid
            p += len(r.paid)
        self.n_tokens, self.n_events, self._n_paid = s + n, event_idx + 1, p

    def extend(self, events, seat, vocab, kinds=DEFAULT_MEMORY_KINDS):
        """Append each of `events` (omniscient game.record entries, in order) whose kind is in `kinds`, as `seat` sees
        it: game.record.seat_view, then tokenize, under the next event index. Any other kind gets no token and no
        index; one outside KINDS raises. Returns the tape."""
        for event in events:
            kind = event["kind"]
            if kind in kinds:
                self.append(tokenize(record.seat_view(event, seat), seat, vocab), self.n_events)
            elif kind not in _INDEX["kind"]:
                raise ValueError(f"record_tokens: unknown record kind {kind!r}")
        return self

    @property
    def event_idx(self):
        return self._tok["event_idx"][:self.n_tokens]

    def arrays(self, start=0):
        """The tokens from `start` on: cat, dense, card, ref, event_idx and paid_flat (views of the tape's arrays) and
        paid_offsets (a copy, rebased to that paid_flat)."""
        n = self.n_tokens
        out = {k: v[start:n] for k, v in self._tok.items()}
        p0 = int(out["paid_offsets"][0]) if start < n else self._n_paid
        out["paid_offsets"] = out["paid_offsets"] - p0
        out["paid_flat"] = self._paid[p0:self._n_paid]
        return out

    def __getstate__(self):
        return {"n_events": self.n_events, **self.arrays()}

    def __setstate__(self, state):
        state = dict(state)
        self.n_events, self._paid = state.pop("n_events"), state.pop("paid_flat")
        self._tok, self.n_tokens, self._n_paid = state, len(state["card"]), len(self._paid)


def window(tape, now, memory_events):
    """The token range [lo, hi) a decision at `now` (the seat's enabled events so far) sees: the events with index in
    [now - memory_events, now), the newest memory_events. `now` an int or an array of them (then lo, hi are arrays)."""
    ev = tape.event_idx
    return np.searchsorted(ev, np.subtract(now, memory_events)), np.searchsorted(ev, now)


def pad_tapes(tapes, device, start=0):
    """Tapes (each one's tokens from `start` on) as one RecordBatch on `device`, padded to the longest: a padding row
    has pad True, zeros, event_idx PAD_EVENT_IDX (each row stays sorted) and an empty paid list. The paid CSR is for
    F.embedding_bag(paid_flat, weight, paid_offsets, mode="mean"): an empty list pools to zero."""
    arrays = [t.arrays(start) for t in tapes]
    S, R = len(arrays), max((len(a["card"]) for a in arrays), default=0)
    cat = np.zeros((S, R, len(CAT_FIELDS)), np.int64)
    dense = np.zeros((S, R, len(DENSE_FIELDS)), np.float32)
    card, ref, counts = (np.zeros((S, R), np.int64) for _ in range(3))
    event_idx = np.full((S, R), PAD_EVENT_IDX, np.int64)
    pad = np.ones((S, R), bool)
    for s, a in enumerate(arrays):
        n = len(a["card"])
        cat[s, :n], dense[s, :n], card[s, :n], ref[s, :n] = a["cat"], a["dense"], a["card"], a["ref"]
        event_idx[s, :n], pad[s, :n] = a["event_idx"], False
        counts[s, :n] = np.diff(a["paid_offsets"], append=len(a["paid_flat"]))
    counts = counts.reshape(-1)
    paid_flat = np.concatenate([a["paid_flat"] for a in arrays] + [np.zeros(0, np.int32)]).astype(np.int64)

    def put(x):
        return torch.from_numpy(x).to(device)

    return RecordBatch(put(cat), put(dense), put(card), put(ref), put(paid_flat), put(np.cumsum(counts) - counts),
                       put(event_idx), put(pad))
