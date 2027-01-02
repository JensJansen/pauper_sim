"""rl.model.record_tokens, the memory arm's public game record as token rows.

Hand-built events of every record kind, tokenized from both seats, against rows spelled out field by field; the event
index; unknown values; the leak swap over real games (a seat's tokens never change when the cards it may not see are
swapped in the omniscient record); every name the record can hold is in the vocab; the schema follows from the
engine's constants; the tape, its window and its padding."""
import copy
import functools
import pickle
import random

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import game
from game import record
from game.effects.undercity import ROOM_NAMES
from game.mana import COLORS, POOL_COLORS
from game.resolution.handlers_casting import CHOOSABLE_CARD_TYPES
from game.turn import Phase
from rl import roster
from rl.decision import agent as A
from rl.model import record_tokens as T
from rl.model.features import COUNTER_VOCAB, KEYWORD_VOCAB


@functools.lru_cache(maxsize=None)
def _pool():
    return roster.build_pool()  # the league's persisted vocab; cwd is src/ (tests/unit/rl/conftest.py)


def _vocab():
    return _pool()[1]


# --- expected rows -------------------------------------------------------------------------------------------------

def ev(kind, **fields):
    """A record event as game.record stores it: kind, the envelope (turn 3, seat 0's first main phase), fields."""
    return {"kind": kind, "turn": 3, "phase": "main1", "tp": 0, **fields}


def move(card, owner, frm, to, reason=None, *, slot=None, from_pos=None, to_pos=None, reveal=False, tapped=None,
         **extra):
    return ev("move", card=card, owner=owner, slot=slot, from_zone=frm, to_zone=to, from_pos=from_pos, to_pos=to_pos,
              reveal=reveal, reason=reason, tapped=tapped, **extra)


def cast(card, controller, targets=(), *, frm="hand", spell=None, copy=False, paid_with=()):
    return ev("cast", card=card, spell=spell, controller=controller, from_zone=frm, targets=list(targets), copy=copy,
              paid_with=list(paid_with))


def ability(card, controller, triggered, targets=(), paid_with=(), slot=None):
    return ev("ability", card=card, slot=slot, controller=controller, targets=list(targets), triggered=triggered,
              paid_with=list(paid_with))


def stats(perm, face=None, *, power=None, toughness=None, keywords=(), counters=None, attached=None, goaded=None,
          skip_untap=False):
    return ev("stats", perm=perm, face=face or perm[0], creature=power is not None, power=power, toughness=toughness,
              keywords=list(keywords), counters=counters or {}, attached=attached, goaded=goaded,
              skip_untap=skip_untap)


def tok(kind, card=None, ref=None, paid=(), **fields):
    """An expected row as seat 0 sees it: categorical fields by value name (the field's last value, na or none,
    unless given; card_state real when a card is given), dense ones by value (0 unless given), card, ref and paid by
    name. The envelope is ev's: turn 3, main1, seat 0's turn."""
    names = _vocab().name_to_index
    fields = {"phase": "main1", "tp": "me", "turn": 3 / T.TURN_CAP, "kind": kind,
              **({"card_state": "real"} if card else {}), **fields}
    cat = [len(T.CAT_VALUES[f]) - 1 for f in T.CAT_FIELDS]
    dense = [0.0] * len(T.DENSE_FIELDS)
    for f, v in fields.items():
        if f in T.CAT_VALUES:
            cat[T.CAT_FIELDS.index(f)] = T.CAT_VALUES[f].index(v)
        else:
            dense[T.DENSE_FIELDS.index(f)] = v
    return T.TokenRow(tuple(cat), tuple(dense), names[card] if card else 0, names[ref] if ref else 0,
                      tuple(names[n] for n in paid))


def flip(row):
    """The same row as the other seat sees it: me and opp swap in actor, owner, ref_owner and tp, and paid_mine and
    paid_theirs swap."""
    cat = list(row.cat)
    for f in ("actor", "owner", "ref_owner", "tp"):
        i, values = T.CAT_FIELDS.index(f), T.CAT_VALUES[f]
        me, opp = values.index("me"), values.index("opp")
        cat[i] = {me: opp, opp: me}.get(cat[i], cat[i])
    dense = list(row.dense)
    mine, theirs = T.DENSE_FIELDS.index("paid_mine"), T.DENSE_FIELDS.index("paid_theirs")
    dense[mine], dense[theirs] = dense[theirs], dense[mine]
    return row._replace(cat=tuple(cat), dense=tuple(dense))


ELF, IMP = ("Llanowar Elves", 1, 0), ("Kitchen Imp", 1, 1)  # seat 0's and seat 1's permanents, as (name, slot, owner)


def _cases():
    """name -> (event, seat 0's rows, seat 1's rows: None when they are seat 0's flipped)."""
    on_stack = {"to_zone": "stack"}
    hidden_draw = {"owner": "opp", "from_zone": "library", "to_zone": "hand", "from_pos": "0", "reason": "draw"}
    put_back = {"owner": "me", "from_zone": "hand", "to_zone": "library", "to_pos": "1", "reason": "put_on_top"}
    scry = {"owner": "me", "from_zone": "library", "to_zone": "library", "from_pos": "0", "to_pos": "bottom",
            "reason": "scry"}
    ram = {"actor": "me", "owner": "me", "from_zone": "hand", **on_stack, "paid_count": 1 / 8, "paid_mine": 1.0}
    look = {"actor": "me", "owner": "me", "from_zone": "library"}
    hand = {"owner": "opp", "from_zone": "hand", "reason": "effect"}
    return {
        "move: the opponent's draw, hidden from seat 0": (
            move("Lightning Bolt", 1, "library", "hand", "draw", from_pos=0),
            [tok("move", card_state="hidden", **hidden_draw)],
            [flip(tok("move", "Lightning Bolt", **hidden_draw))]),
        "move: a card put back second from the top (Brainstorm), hidden from seat 1": (
            move("Lightning Bolt", 0, "hand", "library", "put_on_top", to_pos=1),
            [tok("move", "Lightning Bolt", **put_back)],
            [flip(tok("move", card_state="hidden", **put_back))]),
        "move: a scry to the bottom, hidden from seat 1": (
            move("Island", 0, "library", "library", "scry", from_pos=0, to_pos="bottom"),
            [tok("move", "Island", **scry)],
            [flip(tok("move", card_state="hidden", **scry))]),
        "move: a mill from deep in the library (8+)": (
            move("Forest", 1, "library", "graveyard", "mill", from_pos=9),
            [tok("move", "Forest", owner="opp", from_zone="library", to_zone="graveyard", from_pos="8+",
                 reason="mill")], None),
        "move: a permanent spell enters tapped in slot 2": (
            move("Llanowar Elves", 0, "stack", "battlefield", slot=2, tapped=True),
            [tok("move", "Llanowar Elves", owner="me", from_zone="stack", to_zone="battlefield", slot="2",
                 tapped=1.0)], None),
        "move: a token made untapped in slot 8+": (
            move("Eldrazi Spawn", 1, None, "battlefield", slot=9, tapped=False),
            [tok("move", "Eldrazi Spawn", owner="opp", from_zone="nowhere", to_zone="battlefield", slot="8+",
                 untapped=1.0)], None),
        "move: a token sacrificed ceases to exist": (
            move("Blood", 0, "battlefield", None, "sacrifice", slot=1),
            [tok("move", "Blood", owner="me", from_zone="battlefield", to_zone="nowhere", slot="1",
                 reason="sacrifice")], None),
        "move: a revealed search shows to both": (
            move("Llanowar Elves", 1, "library", "hand", "search", reveal=True),
            [tok("move", "Llanowar Elves", owner="opp", from_zone="library", to_zone="hand", reason="search",
                 reveal=1.0)], None),
        "move: a Plot, paid with two Mountains": (
            move("Highway Robbery", 0, "hand", "exile", "plot", paid_with=[("Mountain", 1, 0), ("Mountain", 2, 0)]),
            [tok("move", "Highway Robbery", paid=("Mountain", "Mountain"), owner="me", from_zone="hand",
                 to_zone="exile", reason="plot", paid_count=2 / 8, paid_mine=1.0)], None),
        "cast: two targets give two tokens, each with the payment": (
            cast("Ram Through", 0, [("perm", "Llanowar Elves", 1, 0), ("perm", "Kitchen Imp", 2, 1)],
                 paid_with=[("Forest", 1, 0)]),
            [tok("cast", "Ram Through", "Llanowar Elves", ("Forest",), ref_kind="perm", ref_owner="me",
                 ref_slot="1", **ram),
             tok("cast", "Ram Through", "Kitchen Imp", ("Forest",), ref_kind="perm", ref_owner="opp", ref_slot="2",
                 **ram)], None),
        "cast: a player target": (
            cast("Lightning Bolt", 1, [("player", 0)], paid_with=[("Mountain", 1, 1)]),
            [tok("cast", "Lightning Bolt", paid=("Mountain",), actor="opp", owner="opp", from_zone="hand",
                 **on_stack, ref_kind="player", ref_owner="me", paid_count=1 / 8, paid_theirs=1.0)], None),
        "cast: no target": (
            cast("Brainstorm", 0),
            [tok("cast", "Brainstorm", actor="me", owner="me", from_zone="hand", **on_stack)], None),
        "cast: a copy has no from_zone": (
            cast("Chain Lightning", 1, [("player", 0)], frm=None, copy=True),
            [tok("cast", "Chain Lightning", actor="opp", owner="opp", **on_stack, ref_kind="player",
                 ref_owner="me", copy=1.0)], None),
        "cast: an Omen is the card's other face": (
            cast("Sagu Wildling", 0, spell="Roost Seek"),
            [tok("cast", "Sagu Wildling", actor="me", owner="me", from_zone="hand", **on_stack, other_face=1.0)],
            None),
        "cast: a spell targets a spell": (
            cast("Counterspell", 1, [("stack", "Lightning Bolt", 0, 1)]),
            [tok("cast", "Counterspell", "Lightning Bolt", actor="opp", owner="opp", from_zone="hand", **on_stack,
                 ref_kind="stack", ref_owner="me")], None),
        "cast: a spell targets the second of two alike": (
            cast("Counterspell", 1, [("stack", "Lightning Bolt", 0, 2)]),
            [tok("cast", "Counterspell", "Lightning Bolt", actor="opp", owner="opp", from_zone="hand", **on_stack,
                 ref_kind="stack", ref_owner="me", ref_slot="2")], None),
        "cast: a flashback targets a graveyard card": (
            cast("Dread Return", 0, [("card", "Kitchen Imp", 1, "graveyard")], frm="graveyard"),
            [tok("cast", "Dread Return", "Kitchen Imp", actor="me", owner="me", from_zone="graveyard", **on_stack,
                 ref_kind="card", ref_owner="opp")], None),
        "ability: a permanent's trigger targets a player": (
            ability("Jagged Barrens", 1, True, [("player", 0)], slot=1),
            [tok("ability", "Jagged Barrens", actor="opp", owner="opp", slot="1", ref_kind="player",
                 ref_owner="me", triggered=1.0)], None),
        "ability: activated from a hand (slot None), paid": (
            ability("Lórien Revealed", 0, False, paid_with=[("Island", 1, 0)]),
            [tok("ability", "Lórien Revealed", paid=("Island",), actor="me", owner="me", paid_count=1 / 8,
                 paid_mine=1.0)], None),
        "resolve: a spell": (
            ev("resolve", card="Lightning Bolt", controller=1, spell=True),
            [tok("resolve", "Lightning Bolt", actor="opp", owner="opp", spell=1.0)], None),
        "resolve: an ability": (
            ev("resolve", card="Jagged Barrens", controller=1, spell=False),
            [tok("resolve", "Jagged Barrens", actor="opp", owner="opp")], None),
        "countered": (
            ev("countered", card="Lightning Bolt", controller=0, slot=1),
            [tok("countered", "Lightning Bolt", actor="me", owner="me")], None),
        "countered: the second of two alike": (
            ev("countered", card="Lightning Bolt", controller=0, slot=2),
            [tok("countered", "Lightning Bolt", actor="me", owner="me", slot="2")], None),
        "fizzle": (
            ev("fizzle", card="Vampire's Kiss", controller=1),
            [tok("fizzle", "Vampire's Kiss", actor="opp", owner="opp")], None),
        "look: the looker sees its cards, the other seat sees them hidden": (
            ev("look", owner=0, looker=0, cards=["Island", "Ponder"]),
            [tok("look", "Island", from_pos="0", **look), tok("look", "Ponder", from_pos="1", **look)],
            [flip(tok("look", card_state="hidden", from_pos="0", **look)),
             flip(tok("look", card_state="hidden", from_pos="1", **look))]),
        "look: at an empty library gives one token with no card": (
            ev("look", owner=1, looker=1, cards=[]),
            [tok("look", actor="opp", owner="opp", from_zone="library")], None),
        "reveal: a hand has no positions": (
            ev("reveal", owner=1, cards=["Kitchen Imp", "Swamp"], zone="hand", reason="effect"),
            [tok("reveal", "Kitchen Imp", **hand), tok("reveal", "Swamp", **hand)], None),
        "reveal: a library's top": (
            ev("reveal", owner=0, cards=["Forest"], zone="library", reason="explore"),
            [tok("reveal", "Forest", owner="me", from_zone="library", from_pos="0", reason="explore")], None),
        "shuffle": (
            ev("shuffle", owner=1),
            [tok("shuffle", owner="opp")], None),
        "choice: a mulligan, before the game": (
            ev("choice", player=1, what="mulligan", value=2, turn=0, phase=None),
            [tok("choice", actor="opp", what="mulligan", value_num=0.2, turn=0.0, phase="na")], None),
        "choice: a color": (
            ev("choice", player=0, what="color", value="G"),
            [tok("choice", actor="me", what="color", value_cat="color:G")], None),
        "choice: the card type creature": (
            ev("choice", player=0, what="card_type", value="creature"),
            [tok("choice", actor="me", what="card_type", value_cat="card_type:creature")], None),
        "choice: the mode creature, not the card type": (
            ev("choice", player=1, what="mode", value="creature"),
            [tok("choice", actor="opp", what="mode", value_cat="mode:creature")], None),
        "choice: an x past the cap": (
            ev("choice", player=0, what="x", value=12),
            [tok("choice", actor="me", what="x", value_num=1.0)], None),
        "choice: a payment made, with what paid": (
            ev("choice", player=1, what="pay", value=True, paid_with=[("Island", 1, 1), ("Island", 2, 1)]),
            [tok("choice", paid=("Island", "Island"), actor="opp", what="pay", value_cat="true",
                 paid_count=2 / 8, paid_theirs=1.0)], None),
        "choice: a payment declined": (
            ev("choice", player=0, what="pay", value=False, paid_with=[]),
            [tok("choice", actor="me", what="pay", value_cat="false")], None),
        "life: damage": (
            ev("life", player=0, amount=-3, total=17, reason="damage"),
            [tok("life", actor="me", reason="damage", amount=-3 / 20, total=17 / 20)], None),
        "life: a loss (Vampire's Kiss), not damage": (
            ev("life", player=1, amount=-2, total=18, reason="loss"),
            [tok("life", actor="opp", reason="loss", amount=-2 / 20, total=18 / 20)], None),
        "life: a gain past the caps": (
            ev("life", player=1, amount=25, total=45, reason="gain"),
            [tok("life", actor="opp", reason="gain", amount=1.0, total=2.0)], None),
        "damage: from a permanent to a permanent": (
            ev("damage", source=IMP, target=("Llanowar Elves", 2, 0), amount=2),
            [tok("damage", "Kitchen Imp", "Llanowar Elves", owner="opp", slot="1", ref_kind="perm",
                 ref_owner="me", ref_slot="2", amount=2 / 20)], None),
        "damage: from a spell, by name": (
            ev("damage", source="Lightning Bolt", target=IMP, amount=3),
            [tok("damage", "Lightning Bolt", "Kitchen Imp", ref_kind="perm", ref_owner="opp", ref_slot="1",
                 amount=3 / 20)], None),
        "attack: tapping": (
            ev("attack", attacker=IMP, tapped=True),
            [tok("attack", "Kitchen Imp", actor="opp", owner="opp", slot="1", tapped=1.0)], None),
        "attack: with vigilance": (
            ev("attack", attacker=ELF, tapped=False),
            [tok("attack", "Llanowar Elves", actor="me", owner="me", slot="1", untapped=1.0)], None),
        "block": (
            ev("block", blocker=ELF, attacker=IMP),
            [tok("block", "Llanowar Elves", "Kitchen Imp", actor="me", owner="me", slot="1", ref_kind="perm",
                 ref_owner="opp", ref_slot="1")], None),
        "block: the dropped menace block (D-76) has no blocker": (
            ev("block", blocker=None, attacker=IMP),
            [tok("block", ref="Kitchen Imp", ref_kind="perm", ref_owner="opp", ref_slot="1")], None),
        "combat_damage: to a player": (
            ev("combat_damage", source=IMP, target=("player", 0), amount=1),
            [tok("combat_damage", "Kitchen Imp", owner="opp", slot="1", ref_kind="player", ref_owner="me",
                 amount=1 / 20)], None),
        "combat_damage: to a permanent": (
            ev("combat_damage", source=ELF, target=IMP, amount=1),
            [tok("combat_damage", "Llanowar Elves", "Kitchen Imp", owner="me", slot="1", ref_kind="perm",
                 ref_owner="opp", ref_slot="1", amount=1 / 20)], None),
        "mana: tapped for two": (
            ev("mana", source=("Priest of Titania", 1, 0), produced=["G", "G"], tapped=True),
            [tok("mana", "Priest of Titania", actor="me", owner="me", slot="1", mana_G=0.5, tapped=1.0)], None),
        "mana: without tapping": (
            ev("mana", source=("Barrels of Blasting Jelly", 1, 1), produced=["R"], tapped=False),
            [tok("mana", "Barrels of Blasting Jelly", actor="opp", owner="opp", slot="1", mana_R=0.25,
                 untapped=1.0)], None),
        "tap: an untap by an effect": (
            ev("tap", perm=("Forest", 2, 0), tapped=False, reason="quirion_ranger"),
            [tok("tap", "Forest", owner="me", slot="2", reason="quirion_ranger", untapped=1.0)], None),
        "stats: a flipped creature": (
            stats(("Delver of Secrets", 1, 0), "Insectile Aberration", power=3, toughness=2,
                  keywords=["deathtouch", "flying"], counters={"+1/+1": 2, "-1/-1": 3}, goaded=1, skip_untap=True),
            [tok("stats", "Delver of Secrets", owner="me", slot="1", other_face=1.0, creature=1.0, power=3 / 20,
                 toughness=2 / 20, kw_deathtouch=1.0, kw_flying=1.0, **{"ctr_+1/+1": 2 / 8}, ctr_other=3 / 8,
                 goaded=1.0, skip_untap=1.0)], None),
        "stats: an Aura on its host": (
            stats(("Rancor", 1, 0), attached=IMP),
            [tok("stats", "Rancor", "Kitchen Imp", owner="me", slot="1", ref_kind="perm", ref_owner="opp",
                 ref_slot="1", attached=1.0)], None),
        "initiative": (ev("initiative", player=1), [tok("initiative", actor="opp")], None),
        "dungeon": (ev("dungeon", player=0), [tok("dungeon", actor="me")], None),
        "turn": (ev("turn", player=1), [tok("turn", actor="opp")], None),
        "pass": (ev("pass", player=0), [tok("pass", actor="me")], None),
        "room": (ev("room", player=0, room="Forge"), [tok("room", actor="me", room="Forge")], None),
        "phase": (ev("phase", phase="draw"), [tok("phase", phase="draw")], None),
    }


def test_every_kind_from_both_seats():
    vocab, cases = _vocab(), _cases()
    assert {event["kind"] for event, _r0, _r1 in cases.values()} == set(T.KINDS), "a record kind has no case"
    wrong = []
    for name, (event, rows0, rows1) in cases.items():
        for seat, rows in ((0, rows0), (1, rows1 or [flip(r) for r in rows0])):
            got = T.tokenize(record.seat_view(event, seat), seat, vocab)
            if got != rows:
                wrong.append(f"{name}, seat {seat}:\n  got  {got}\n  want {rows}")
    assert not wrong, "\n".join(wrong)


def test_a_yes_or_no_choice_is_true_or_false():
    """Every `what` the engine records that is neither categorical nor counted is a yes or no (pay, a "may")."""
    vocab = _vocab()
    yes_no = [w for w in T.CHOICES if w not in T.CHOICE_VALUES and w not in T.CHOICE_NUMBERS]
    assert "pay" in yes_no
    for what in yes_no:
        for value in (True, False):
            got = T.tokenize(ev("choice", player=0, what=what, value=value), 0, vocab)
            assert got == [tok("choice", actor="me", what=what, value_cat="true" if value else "false")], what


def test_disabled_kinds_get_no_token_and_no_index():
    vocab = _vocab()
    log = [ev("turn", player=0), ev("phase", phase="upkeep"), ev("pass", player=0), ev("shuffle", owner=0),
           ev("pass", player=1), ev("look", owner=0, looker=0, cards=["Island", "Forest"])]
    tape = T.RecordTape().extend(log, 0, vocab)
    assert tape.n_events == 3 and list(tape.event_idx) == [0, 1, 2, 2]
    assert [r[T.CAT_FIELDS.index("kind")] for r in tape.arrays()["cat"]] == [
        T.KINDS.index(k) for k in ("turn", "shuffle", "look", "look")]
    every = T.RecordTape().extend(log, 0, vocab, T.KINDS)
    assert every.n_events == 6 and list(every.event_idx) == [0, 1, 2, 3, 4, 5, 5]
    assert tuple(k for k in record.KINDS if k not in ("pass", "phase")) == T.DEFAULT_MEMORY_KINDS


@pytest.mark.parametrize("event, error", [
    (ev("teleport"), ValueError),
    (move("Island", 0, "library", "hand", "teleport"), ValueError),
    (move("Island", 0, "library", "sideboard", "draw"), ValueError),
    (move("Black Lotus", 0, "library", "graveyard", "mill"), KeyError),
    (cast("Lightning Bolt", 0, [("emblem", "Lightning Bolt")]), ValueError),
    (ev("choice", player=0, what="wish", value=True), ValueError),
    (ev("choice", player=0, what="pay", value="yes"), ValueError),
    (ev("choice", player=0, what="color", value="P"), ValueError),
    (stats(("Kitchen Imp", 1, 1), power=1, toughness=1, keywords=["banding"]), ValueError),
    (ev("room", player=0, room="Hall of Mirrors"), ValueError),
    (ev("mana", source=ELF, produced=["P"], tapped=True), KeyError),
], ids=["kind", "reason", "zone", "card name", "target shape", "what", "yes-no value", "color", "keyword", "room",
        "mana symbol"])
def test_unknown_values_raise(event, error):
    with pytest.raises(error):
        T.tokenize(event, 0, _vocab())


def test_an_unknown_kind_raises_even_when_disabled():
    with pytest.raises(ValueError, match="unknown record kind"):
        T.RecordTape().extend([ev("teleport")], 0, _vocab(), kinds=())


# --- real games: the leak swap and the names -----------------------------------------------------------------------

GAMES = (("dmir_terror", "rakdos_madness"), ("spy_combo", "elves"), ("mono_blue_terror", "jund_wildfire"))
PUBLIC = frozenset({"battlefield", "graveyard", "exile", "stack", None})  # the owner's ruling (2026-12-24), restated


@functools.lru_cache(maxsize=None)
def _games(horizon=12):
    """The omniscient record of one random-legal game per GAMES pair (random mulligans too)."""
    decklists, _v, ctxs, _t = _pool()
    logs = []
    for seed, seats in enumerate(GAMES):
        rng, pick, log = random.Random(seed), random.Random(seed + 100), []

        def choose(state, seats=seats, pick=pick):
            pend = state.pending_resolution
            if pend is not None and pend["kind"] in A.PREGAME_KINDS:
                return A.RandomMulligan(pick).decide(state)
            dec = A._build_decision(state, state.active_idx, ctxs[seats[state.active_idx]], horizon)
            i = int(pick.choice(list(np.flatnonzero(dec.full_mask))))
            if A._is_pass(i, dec.fixed_table):
                return None
            return A._executor_for(state, i, dec.fixed_table, dec.identities)

        game.run_multiplayer_game([decklists[d] for d in seats], rng, seed % 2, choose, horizon=horizon,
                                  combat_enabled=True, record_log=log)
        logs.append(log)
    return tuple(logs)


def _swap(log, seat, own):
    """(the omniscient record with cards replaced by another name, how many): own=False replaces every card `seat`
    may not see (a move between hidden zones of the other player's, not revealed; another player's look); own=True
    replaces the seat's own such moves, which it does see."""
    out, n = copy.deepcopy(log), 0
    for e in out:
        if e["kind"] == "move" and not e["reveal"] and e["from_zone"] not in PUBLIC and e["to_zone"] not in PUBLIC \
                and (e["owner"] == seat) == own:
            e["card"], n = ("Island" if e["card"] != "Island" else "Mountain"), n + 1
        elif e["kind"] == "look" and (e["looker"] == seat) == own:
            e["cards"], n = ["Island" if c != "Island" else "Mountain" for c in e["cards"]], n + len(e["cards"])
    return out, n


def test_cards_a_seat_may_not_see_never_reach_its_tokens():
    vocab = _vocab()
    swapped = 0
    for log in _games():
        for seat in (0, 1):
            base = T.RecordTape().extend(log, seat, vocab, T.KINDS).arrays()
            unseen, n = _swap(log, seat, own=False)
            got = T.RecordTape().extend(unseen, seat, vocab, T.KINDS).arrays()
            assert all(np.array_equal(base[k], got[k]) for k in base), f"seat {seat} sees a card it may not"
            swapped += n
            seen, m = _swap(log, seat, own=True)  # control: the same swap on what the seat does see shows
            changed = T.RecordTape().extend(seen, seat, vocab, T.KINDS).arrays()
            assert m == 0 or not np.array_equal(base["card"], changed["card"])
    assert swapped > 0, "the games hid no card: the swap tested nothing"


def test_real_records_tokenize_within_the_schema():
    vocab = _vocab()
    real, cs = T.CAT_VALUES["card_state"].index("real"), T.CAT_FIELDS.index("card_state")
    for log in _games():
        before = copy.deepcopy(log)
        for seat in (0, 1):
            a = T.RecordTape().extend(log, seat, vocab, T.KINDS).arrays()
            assert log == before, "tokenizing changed the record (a seat_view may be the event itself)"
            assert ((a["cat"] >= 0) & (a["cat"] < np.array(T.CAT_SIZES))).all()
            assert (a["card"][a["cat"][:, cs] == real] > 0).all(), "a real card got the padding index"
            assert np.isfinite(a["dense"]).all() and (a["paid_flat"] > 0).all()


def test_every_name_the_record_can_hold_is_in_the_vocab():
    """Every card, every token and pseudo-card (The Initiative, Undercity) and every other face (a back face, an
    Omen; aliased to its front's index)."""
    names = set(game.CARD_DEFS) | {cd.name for cd in roster.TOKEN_DEFS}
    for cd in game.CARD_DEFS.values():
        spec = game.EFFECT_REGISTRY.get(cd.effect_id, {})
        names |= {spec[face]["card_def"].name for face in ("transform", "omen", "adventure")
                  if "card_def" in spec.get(face, {})}
    assert names - set(_vocab().name_to_index) == set()


# --- the schema ----------------------------------------------------------------------------------------------------

def test_the_schema_follows_from_the_engine():
    from rl.league.league_runner import HORIZON
    sizes = dict(zip(T.CAT_FIELDS, T.CAT_SIZES))
    assert len(T.CAT_FIELDS) == 18 and sizes == {f: len(v) for f, v in T.CAT_VALUES.items()}
    assert T.CAT_VALUES["kind"] == record.KINDS
    assert T.CAT_VALUES["reason"][:-1] == tuple(sorted(r for r in record.REASONS if r is not None))
    assert T.CHOICES == record.CHOICES and T.CAT_VALUES["what"][:-1] == tuple(sorted(record.CHOICES))
    assert T.CAT_VALUES["phase"][:-1] == tuple(p.value for p in Phase)
    assert T.CAT_VALUES["room"][:-1] == tuple(ROOM_NAMES)
    assert set(T.CHOICE_VALUES) | set(T.CHOICE_NUMBERS) <= set(record.CHOICES)
    assert sizes["value_cat"] == 2 + len(COLORS) + len(CHOOSABLE_CARD_TYPES) + len(T.MODES) + 1
    modes = {m for s in game.EFFECT_REGISTRY.values() for k in ("cast_modes", "x_cast_modes") for m in s.get(k, ())}
    assert tuple(sorted(modes)) == T.MODES
    assert all(v[-1] == "na" for f, v in T.CAT_VALUES.items() if f not in ("kind", "card_state", "ref_kind"))
    assert T.CAT_VALUES["card_state"][-1] == T.CAT_VALUES["ref_kind"][-1] == "none"
    assert set(KEYWORD_VOCAB) | {"deathtouch", "lifelink"} == set(T.RECORD_KEYWORDS)
    assert len(T.DENSE_FIELDS) == len(set(T.DENSE_FIELDS)) == (
        6 + len(COUNTER_VOCAB) + 1 + len(T.RECORD_KEYWORDS) + len(T.BITS) + len(POOL_COLORS) + 3)
    assert T.TURN_CAP == HORIZON


def test_the_schema_hash_moves_with_every_vocabulary():
    h = T.schema_hash
    assert h(T.CAT_VALUES, T.DENSE_FIELDS, T.SCALES) == T.SCHEMA_HASH
    kinds = list(T.KINDS)
    kinds[0], kinds[1] = kinds[1], kinds[0]
    variants = [
        h({**T.CAT_VALUES, "kind": tuple(kinds)}, T.DENSE_FIELDS, T.SCALES),
        h({**T.CAT_VALUES, "reason": ("a_new_reason",) + T.CAT_VALUES["reason"]}, T.DENSE_FIELDS, T.SCALES),
        h(T.CAT_VALUES, T.DENSE_FIELDS[:-1], T.SCALES),
        h(T.CAT_VALUES, T.DENSE_FIELDS, {**T.SCALES, "turn": 60}),
    ]
    assert T.SCHEMA_HASH not in variants and len(set(variants)) == len(variants)


# --- the tape, its window and its padding --------------------------------------------------------------------------

def _tape():
    """Events 0 .. 3: a turn (1 token), a cast with two targets paid by a Forest (2), a Plot paid by two Mountains
    (1), a look at two cards (2); a pass between them, disabled."""
    return T.RecordTape().extend([
        ev("turn", player=0),
        cast("Ram Through", 0, [("perm", "Llanowar Elves", 1, 0), ("perm", "Kitchen Imp", 2, 1)],
             paid_with=[("Forest", 1, 0)]),
        ev("pass", player=0),
        move("Highway Robbery", 0, "hand", "exile", "plot", paid_with=[("Mountain", 1, 0), ("Mountain", 2, 0)]),
        ev("look", owner=0, looker=0, cards=["Island", "Forest"]),
    ], 0, _vocab())


def test_the_tape_stores_and_windows_its_tokens():
    tape, names = _tape(), _vocab().name_to_index
    assert (tape.n_tokens, tape.n_events) == (6, 4) and list(tape.event_idx) == [0, 1, 1, 2, 3, 3]
    a = tape.arrays()
    assert list(a["paid_flat"]) == [names["Forest"]] * 2 + [names["Mountain"]] * 2
    assert list(a["paid_offsets"]) == [0, 0, 1, 2, 4, 4]
    assert T.window(tape, 4, 512) == (0, 6)
    assert T.window(tape, 4, 2) == (3, 6)  # events 2 and 3
    assert T.window(tape, 2, 1) == (1, 3)  # event 1, both its tokens
    lo, hi = T.window(tape, np.array([0, 1, 2, 4]), 2)
    assert list(lo) == [0, 0, 0, 3] and list(hi) == [0, 1, 3, 6]
    with pytest.raises(ValueError):
        tape.append(T.tokenize(ev("turn", player=1), 0, _vocab()), 2)


def test_the_tape_grows_and_pickles_trimmed():
    tape, vocab = _tape(), _vocab()
    rows = T.tokenize(cast("Lightning Bolt", 1, [("player", 0), ("player", 1)], paid_with=[("Mountain", 1, 1)]), 0,
                      vocab)
    for i in range(40):
        tape.append(rows, 4 + i)
    a = tape.arrays()
    assert tape.n_tokens == 86 and tape.n_events == 44 and len(a["paid_flat"]) == 4 + 80
    assert [tuple(c) for c in a["cat"][-2:]] == [r.cat for r in rows]
    back = pickle.loads(pickle.dumps(tape))
    assert back.n_events == 44 and all(np.array_equal(v, back.arrays()[k]) for k, v in a.items())
    assert len(back._tok["card"]) == 86, "pickling keeps only the stored tokens"
    back.append(rows, 44)
    assert back.n_tokens == 88 and list(back.event_idx[-3:]) == [43, 44, 44]


def test_pad_tapes_pads_and_pools_the_paid_lists():
    tape, short, empty = _tape(), T.RecordTape().extend([ev("turn", player=1)], 0, _vocab()), T.RecordTape()
    b = T.pad_tapes([tape, empty, short], "cpu")
    assert b.cat.shape == (3, 6, len(T.CAT_FIELDS)) and b.dense.shape == (3, 6, len(T.DENSE_FIELDS))
    assert b.cat.dtype == b.card.dtype == b.ref.dtype == b.paid_flat.dtype == b.paid_offsets.dtype == torch.int64
    assert b.dense.dtype == torch.float32 and b.pad.dtype == torch.bool
    assert b.pad.tolist() == [[False] * 6, [True] * 6, [False] + [True] * 5]
    assert b.event_idx[0].tolist() == [0, 1, 1, 2, 3, 3] and (b.event_idx[1:, 1:] == T.PAD_EVENT_IDX).all()
    assert torch.equal(b.cat[0], torch.from_numpy(tape.arrays()["cat"]).long())
    weight = torch.randn(_vocab().size, 5)
    weight[0] = 0.0
    pooled = F.embedding_bag(b.paid_flat, weight, b.paid_offsets, mode="mean", padding_idx=0).view(3, 6, 5)
    names = _vocab().name_to_index
    forest, mountain = weight[names["Forest"]], weight[names["Mountain"]]
    for j, want in enumerate([0 * forest, forest, forest, mountain, 0 * forest, 0 * forest]):
        assert torch.allclose(pooled[0, j], want)
    assert (pooled[1:] == 0).all()
    tail = T.pad_tapes([tape], "cpu", start=3)
    assert tail.event_idx.tolist() == [[2, 3, 3]] and tail.paid_offsets.tolist() == [0, 2, 2]
    assert tail.paid_flat.tolist() == [names["Mountain"]] * 2 and torch.equal(tail.cat[0], b.cat[0, 3:])
