"""Per-card, per-token feature extraction for the attention-based observation
encoding: full per-card fidelity, not a fixed per-(name, slot) scheme. Two
independent pieces per token:

1. A card VOCABULARY INDEX (CardVocab), looked up by the consuming network
   into a learned nn.Embedding, so it can tell two cards with identical
   stats apart.
2. A STATIC structured feature vector (mana cost, card type, base power/
   toughness, keywords, plus what the card DOES -- mana production, effect
   capabilities, decision kinds it creates, subtypes), deterministic, no
   learning, always available even for a card the embedding table has never
   trained on. Everything past the printed-stats block is derived from
   EFFECT_REGISTRY and CardDef.extra, so a new card is covered the moment
   it's registered. Remaining feature collisions are genuine near-
   functional-duplicate pairs (Llanowar/Fyndhorn Elves).

   ponytail: derived presence/absence only. A hand-authored semantic vector
   per card would separate the residual duplicate pairs -- add if that's
   shown to cost real play strength.

What the card DOES beyond that -- the engine primitives its code reaches, the amounts in its own code, and categorical
extras such as tron_type -- comes from rl.model.card_behavior, derived from the code itself (so Cast Down and Unexpected
Fangs, or Lightning Bolt and Galvanic Blast, no longer share a vector).

Dynamic per-instance state (tapped, damage, blocked-as-attacker, targeted by
something on the stack, etc.) is a separate per-token concern -- see
_token_row, combined with the static vector into one row by build_token_set.

Multiplicity: attention is a weighted mean, so identical tokens would be invisible as a COUNT (6 Mountains = 1
Mountain). Every token also carries how many copies of itself the observation holds (MULTIPLICITY, filled by
_fill_multiplicity as build_token_set's last step); tokens are never merged, so each copy stays pointer-addressable.
"""

import json
import math
import os

import numpy as np

import game
from game.cards import has_creature_type
from rl.model.card_behavior import BEHAVIOR_FEATURE_DIM, behavior_features

# Keyword vocabulary, scanned from the registry rather than hand-listed, so a
# keyword added to a future card is covered without editing this file.
KEYWORD_VOCAB = tuple(sorted({
    kw for spec in game.EFFECT_REGISTRY.values() if "keywords" in spec for kw in spec["keywords"]
}))

CARD_TYPES = tuple(game.CardType)

# --- derived card-behavior vocabularies (see module docstring) -------------
# Scanned from the registry/catalog, so a card introducing a new capability,
# decision kind or subtype widens the feature vector automatically -- which
# changes STATIC_FEATURE_DIM and invalidates existing checkpoints.

# Every spec key any card's registry entry carries ("mana", "etb_trigger",
# "flashback", "cost_reduction", ...) as a presence multi-hot.
SPEC_KEY_VOCAB = tuple(sorted({key for spec in game.EFFECT_REGISTRY.values() for key in spec}))

# Pending-resolution kinds a card can create -- its behavioral signature
# ("choose_any_target" reads as removal, "search_fetch" as a tutor, etc.).
PENDING_KIND_VOCAB = tuple(sorted({
    kind for spec in game.EFFECT_REGISTRY.values() for kind in spec.get("pending_kinds", ())
}))

# Every printed subtype (creature, land, artifact, enchantment and spell types). Load-bearing: Priest of Titania taps
# for {G} per ELF, so the elves deck's core engine is invisible without this.
SUBTYPE_VOCAB = tuple(sorted({
    subtype for card_def in game.CARD_DEFS.values() for subtype in card_def.extra.get("subtypes", ())
}))

# The creature types among them: the subtypes printed on creature cards. A Changeling (702.73a) is every creature
# type and no other subtype (game.cards.has_creature_type), so its subtype columns must tell the two apart, and the
# engine keeps no list of creature types.
# ponytail: derived from the catalog. Exact while no subtype is printed on both a creature and a non-creature card; a
# land creature (Dryad Arbor's Forest) or a Kindred spell breaks that, so the assert fails loudly. Then use the
# comprehensive rules' creature-type list (205.3m) instead.
CREATURE_TYPES = frozenset(
    s for c in game.CARD_DEFS.values() if c.card_type == game.CardType.CREATURE for s in c.extra.get("subtypes", ()))
_NON_CREATURE_SUBTYPES = frozenset(
    s for c in game.CARD_DEFS.values() if c.card_type != game.CardType.CREATURE for s in c.extra.get("subtypes", ()))
assert not CREATURE_TYPES & _NON_CREATURE_SUBTYPES, (
    f"subtypes printed on creature and non-creature cards alike: {sorted(CREATURE_TYPES & _NON_CREATURE_SUBTYPES)}; "
    "CREATURE_TYPES can no longer be derived from the catalog")

# CardDef.extra flags that change how a card plays. "artifact" is load-
# bearing: affinity_reduction counts artifacts (including artifact lands),
# so without it Island and Seat of the Synod look identical to the encoder.
# "changeling" marks a card that is every creature type (the subtype columns
# show those types too); "enchantment" an Enchantment Creature (Nyxborn
# Hydra, game.cards.is_enchantment), which Ancestral Mask counts. Other
# extra keys are per-card ability costs, already covered as registry spec
# keys.
EXTRA_FLAG_VOCAB = ("artifact", "basic", "defender", "indestructible", "devoid", "changeling", "enchantment")

# Mana specs whose amount depends on the board rather than being fixed
# ("count"/"count_all" scale with a creature count, "tron" with Urza pieces).
_BOARD_SCALED_MANA = ("count", "count_all", "tron")

# Derived from the card pool, not a magic number: the largest single cost component any card has (8 generic today), so
# no printed cost saturates and a cost-reduction delta (<= the printed generic) is always within [0, 1].
MANA_PIP_CAP = max([n for cd in game.CARD_DEFS.values() for n in (cd.cast_cost or {}).values()] + [1])
POWER_TOUGHNESS_CAP = 10

MANA_FEATURE_DIM = 1 + len(game.POOL_COLORS) + 3
STATIC_FEATURE_DIM = (
    len(game.POOL_COLORS) + 1 + len(CARD_TYPES) + 2 + len(KEYWORD_VOCAB)
    + MANA_FEATURE_DIM + len(SPEC_KEY_VOCAB) + len(PENDING_KIND_VOCAB)
    + len(EXTRA_FLAG_VOCAB) + len(SUBTYPE_VOCAB)
    + BEHAVIOR_FEATURE_DIM
)


def _mana_features(spec):
    """What mana this card's mana ability produces, from the registry's
    `mana` spec: produces-mana at all, which colors, whether the amount is
    board-scaled, whether it enters tapped, whether it can filter.

    The color lives at a different place per spec kind: ("fixed", "W") and
    ("count", "G", predicate) each name one color, ("flexible", {...}) and
    ("fixed_multi", ("B","R")) name a set, ("tron",) carries no payload (Urza
    lands produce {C})."""
    mana = spec.get("mana")
    colors = ()
    if mana is not None:
        kind = mana[0]
        if kind in ("fixed", "count", "count_all"):
            colors = (mana[1],)
        elif kind in ("flexible", "fixed_multi"):
            colors = tuple(mana[1])
        else:  # "tron": colorless
            colors = ("C",)
    return (
        [1.0 if mana is not None else 0.0]
        + [1.0 if color in colors else 0.0 for color in game.POOL_COLORS]
        + [
            1.0 if mana is not None and mana[0] in _BOARD_SCALED_MANA else 0.0,
            1.0 if spec.get("enters_tapped") else 0.0,
            1.0 if "filter_mana" in spec else 0.0,
        ]
    )


class CardVocab:
    """name -> stable integer index, built once from the union of every
    decklist and every token CardDef a training run needs to recognize.
    Index 0 is reserved as a padding/unknown sentinel, never assigned to a
    real card.

    token_card_defs: real CardDef objects (e.g. game.BLOOD_TOKEN_CARD_DEF)
    for tokens (Blood, Robot, ...) that can appear on the battlefield but are
    never a game.CARD_DEFS entry."""

    def __init__(self, decklists, token_card_defs=(), vocab_path=None):
        """vocab_path: optional JSON file persisting name -> index across
        separate runs/deck rosters. Append-only: an index already given to a
        name is never reassigned. New names get the next free indices in
        stable sorted order. vocab.size reflects the full persisted
        vocabulary, not just this call's decklists. Omitting vocab_path
        gives fresh, non-persisted behavior."""
        self.card_def_by_name = dict(game.CARD_DEFS)
        for card_def in token_card_defs:
            self.card_def_by_name[card_def.name] = card_def
        needed_names = {name for decklist in decklists for name, *_rest in decklist} | {cd.name for cd in token_card_defs}

        self.name_to_index = {}
        if vocab_path is not None and os.path.exists(vocab_path):
            with open(vocab_path) as f:
                self.name_to_index = json.load(f)

        new_names = sorted(needed_names - set(self.name_to_index))
        next_index = max(self.name_to_index.values(), default=0) + 1
        for name in new_names:
            self.name_to_index[name] = next_index
            next_index += 1
        self.size = max(self.name_to_index.values(), default=0) + 1  # +1 for the padding/unknown sentinel at index 0

        if vocab_path is not None and new_names:
            os.makedirs(os.path.dirname(vocab_path) or ".", exist_ok=True)
            with open(vocab_path, "w") as f:
                json.dump(self.name_to_index, f, indent=2, sort_keys=True)

        # A card's other face: a double-faced back face (Delver of Secrets ->
        # Insectile Aberration; a transformed permanent's card_def swaps to it,
        # game.resolution.execute_may_reveal) and an omen half (Sagu Wildling
        # -> Roost Seek; the spell on the stack carries it). Features must
        # resolve those names too. Register each such CardDef and alias its vocab
        # index to its front face's, so the embedding table size is unaffected
        # and the agent perceives it as the front identity plus that face's own
        # static features (and, for a flipped creature, live power/toughness).
        # Done after the persist write so aliases never enter the persisted vocab.
        for front_def in list(self.card_def_by_name.values()):
            registry_spec = game.EFFECT_REGISTRY.get(front_def.effect_id, {})
            for face in ("transform", "omen"):
                spec = registry_spec.get(face)
                if not spec or "card_def" not in spec:
                    continue
                back = spec["card_def"]
                self.card_def_by_name[back.name] = back
                self.name_to_index.setdefault(back.name, self.name_to_index.get(front_def.name, 0))

    def index(self, name):
        return self.name_to_index.get(name, 0)

    def card_def(self, name):
        return self.card_def_by_name[name]


def static_card_features(card_def):
    """Deterministic structured feature vector for `card_def` (a real
    CardDef, not a name -- see CardVocab.card_def). Two halves: printed
    stats (mana cost, card type, base power/toughness, keywords) then what
    the card does (mana production, effect-capability multi-hot, decision
    kinds, extra flags, subtypes). Same for every copy of a card; never
    touches game state, so cacheable per name (_STATIC_FEATURE_CACHE)."""
    cost = card_def.cast_cost or {}
    spec = game.EFFECT_REGISTRY.get(card_def.effect_id, {})
    out = []
    for color in game.POOL_COLORS:
        out.append(min(cost.get(color, 0), MANA_PIP_CAP) / MANA_PIP_CAP)
    out.append(min(cost.get("generic", 0), MANA_PIP_CAP) / MANA_PIP_CAP)
    for card_type in CARD_TYPES:
        out.append(1.0 if card_def.card_type == card_type else 0.0)
    out.append(min(card_def.extra.get("power", 0), POWER_TOUGHNESS_CAP) / POWER_TOUGHNESS_CAP)
    out.append(min(card_def.extra.get("toughness", 0), POWER_TOUGHNESS_CAP) / POWER_TOUGHNESS_CAP)
    card_keywords = spec.get("keywords", ())
    for kw in KEYWORD_VOCAB:
        out.append(1.0 if kw in card_keywords else 0.0)

    out += _mana_features(spec)
    for key in SPEC_KEY_VOCAB:
        out.append(1.0 if key in spec else 0.0)
    card_kinds = spec.get("pending_kinds", ())
    for kind in PENDING_KIND_VOCAB:
        out.append(1.0 if kind in card_kinds else 0.0)
    for flag in EXTRA_FLAG_VOCAB:
        out.append(1.0 if card_def.extra.get(flag) else 0.0)
    subtypes = card_def.extra.get("subtypes", ())
    for subtype in SUBTYPE_VOCAB:
        # a Changeling is every creature type in every zone (702.73a), and gains no other subtype
        has = has_creature_type(card_def, subtype) if subtype in CREATURE_TYPES else subtype in subtypes
        out.append(1.0 if has else 0.0)
    out += behavior_features(card_def)  # what the card's code DOES: primitives, amounts, categorical extras
    assert len(out) == STATIC_FEATURE_DIM
    return out


_STATIC_FEATURE_CACHE = {}  # name -> static_card_features(vocab.card_def(name))


def cached_static_card_features(name, vocab):
    cached = _STATIC_FEATURE_CACHE.get(name)
    if cached is None:
        cached = static_card_features(vocab.card_def(name))
        _STATIC_FEATURE_CACHE[name] = cached
    return cached


# ---------------------------------------------------------------------------
# Tokenization: turn each public zone (battlefield/graveyard/stack/exile,
# both seats) plus my own hand into a variable-length list of per-token
# feature rows. My own hand is not hidden information from myself; the
# opponent's hand and both libraries stay hidden (aggregate count only). See
# module docstring for the static/dynamic split; DYNAMIC_FEATURE_DIM below
# is this function's per-instance half.
# ---------------------------------------------------------------------------

# "revealed": cards a pending resolution is currently holding -- looked at or
# revealed by the deciding player but sitting in no tokenized zone while the
# decision runs (begin_scry_surveil parks them in pending["remaining"];
# begin_tuck_to_library holds the bounced card in pending["tuck_card"]; Delver
# of Secrets' top card stays in the library, which is never tokenized, and
# begin_may_reveal points at it in pending["revealed_card"]; Lead the
# Stampede, Ancient Stirrings, Malevolent Rumble and the Undercity's Throne
# hold every card they look at or reveal, picked or not). Tokenized for the
# deciding seat only (build_token_set's active_idx gate).
ZONES = ("battlefield", "graveyard", "stack", "exile", "hand", "revealed")
# Counter kinds any card in the pool can put on a permanent. Hand-listed
# (counters are set by card code, not scannable). _counter_features carries a
# catch-all bit for any kind absent from this tuple. +1/+1 and -0/-1 are also
# reflected in effective power/toughness but counted here too since the raw
# counters are separately visible. "charge"/"lifelink" reach the network no other way.
COUNTER_VOCAB = ("+1/+1", "-0/-1", "charge", "lifelink")
COUNTER_CAP = 8  # covers Everflowing Chalice's animate threshold of 7 charge counters
AURA_COUNT_CAP = 3

# cost_reduction_delta (1, own-hand tokens only), then MULTIPLICITY_FEATURE_DIM copy-count features (how many
# identical cards the observation holds -- see MULTIPLICITY below), untapped, tapped,
# effective_power, effective_toughness, blocked_as_attacker,
# committed_as_blocker, is_attacking, summoning_sick, auras_attached,
# is_attached, damage_assigned, damage_to_assign, targeted_by_mine, targeted_by_theirs, three "revealed"
# disposition bits (decision_focus / revealed_kept / revealed_disposed),
# counters (len(COUNTER_VOCAB) + 1 catch-all), zone one-hot, side flag --
# see _token_row for what each slot means.
HAND_FEATURE_DIM = 1

# MULTIPLICITY. Attention (self-attention and the pooling heads alike) is a weighted MEAN over tokens, and identical
# tokens have identical rows, so without help n copies of a card are indistinguishable from one copy: the policy
# could not tell 6 Mountains from 1, or 4 Elves from 1. Each token therefore carries how many copies of itself the
# observation holds, two ways:
#   copies_same_card   tokens with the same card (same static identity, vocab index, zone and side), whatever their
#                      state -- the card's total count (3 tapped + 2 untapped Mountains: every Mountain reads 5)
#   copies_same_state  tokens identical in EVERY feature -- how many are in exactly this state (the 3 tapped read 3)
# Encoded as log(n)/log(COPIES_CAP), so a lone card reads 0 and resolution is finest at the small counts that decide
# games. Tokens are NOT merged: each copy stays individually addressable by the pointer head. build_token_set fills
# the columns in a final pass over the whole set (they depend on the other tokens); _token_row leaves zeros.
MULTIPLICITY_FEATURE_DIM = 2
COPIES_CAP = 20
MULTIPLICITY_START = STATIC_FEATURE_DIM + HAND_FEATURE_DIM  # first copy-count column in a token row

# LINKS. A token set has no edges: an Aura on creature A looks the same as one on creature B (each creature only
# knows "I have an aura"), two spells on the stack don't say which target belongs to which, and which blocker blocks
# which attacker is invisible. Each such relationship -- aura -> host, stack entry -> target, blocker -> attacker --
# becomes an EDGE that is given a SLOT: the edge's source token carries a one-hot in link_src[slot], its destination
# token the same slot in link_dst[slot]; a token in several edges carries several. Matching slots is how attention can
# tell which pairs belong together. Slots are assigned by a canonical sort of the edges on perspective-free token
# content, never by token order or object id, so the encoding stays order-invariant and identical from either seat
# (identical edges tie, but a tie is a symmetric position: swapping their slots gives the same multiset of rows).
# More than LINK_SLOTS edges saturate into the last slot. A player target has no token: the stack entry gets
# targets_player_mine / targets_player_theirs instead (relative to the viewer).
LINK_SLOTS = 12
LINK_FEATURE_DIM = 2 * LINK_SLOTS + 2
LINK_START = MULTIPLICITY_START + MULTIPLICITY_FEATURE_DIM  # link_src[0..L), link_dst[0..L), targets_player x2
DYNAMIC_FEATURE_DIM = (HAND_FEATURE_DIM + MULTIPLICITY_FEATURE_DIM + LINK_FEATURE_DIM + 14 + 3 + len(COUNTER_VOCAB)
                       + 1 + len(ZONES) + 1)

# Slot count AFTER the targeted_by_mine/targeted_by_theirs pair (revealed-
# disposition bits + counters block + zone one-hot + side flag). Two test
# modules address the targeting bits by counting back from the row's end, so
# anything inserted after the targeting pair must be added here too.
SLOTS_AFTER_TARGETING = 3 + len(COUNTER_VOCAB) + 1 + len(ZONES) + 1


def _counter_features(permanent):
    """Per-counter-kind counts (normalized) plus one catch-all bit for a kind
    outside COUNTER_VOCAB. All zero for a non-battlefield token."""
    counters = {} if permanent is None else permanent.counters
    out = [min(counters.get(kind, 0), COUNTER_CAP) / COUNTER_CAP for kind in COUNTER_VOCAB]
    out.append(1.0 if any(k not in COUNTER_VOCAB and n for k, n in counters.items()) else 0.0)
    return out
TOKEN_FEATURE_DIM = STATIC_FEATURE_DIM + DYNAMIC_FEATURE_DIM

PER_CREATURE_POWER_CAP = 20  # clamp before normalizing to [0,1]; 20 covers this card subset's creatures
PER_CREATURE_TOUGHNESS_CAP = 20


# The off-battlefield row memo (P7 step 4, docs/experiments/2026-12-27_p7_throughput.md design item 5). A row that is
# not on the battlefield (hand, graveyard, exile, stack, revealed) is a pure function of its name, zone and side and the
# six flags below: everything state-dependent (tapped, power, toughness, combat, counters, auras) is battlefield-only,
# and the static block is a function of the name alone (cached_static_card_features is keyed the same way). So
# _token_row builds each such row once per process and hands out copies: _fill_multiplicity and _fill_links write into
# rows. Battlefield rows are never memoized: they read power and toughness through continuous effects. None turns the
# memo off: tests/support/corpus.py builds every captured decision both ways and requires them bitwise equal (G7).
_OFF_BATTLEFIELD_ROWS = {}


def _token_row(name, zone, is_mine, vocab, permanent=None, owner_idx=None, enchanting_auras=None, state=None,
                targeted_by_mine=False, targeted_by_theirs=False, cost_reduction_delta=0.0,
                decision_focus=False, revealed_kept=False, revealed_disposed=False):
    """One token's full feature row: static card identity/stats + dynamic
    per-instance state (mostly zero outside battlefield).

    owner_idx: this permanent's true seat (0 or 1) -- not derivable from
    is_mine, which is relative to whichever seat's perspective is being
    built; blocked_by lookups need the actual owning seat.

    targeted_by_mine/targeted_by_theirs: is this token's object currently a
    declared target of something on the stack, by the perspective seat /
    its opponent (see _stack_target_map), as declared rather than whether it
    will still resolve. Applies to battlefield permanents, graveyard cards,
    and stack entries (a spell can target another spell). False for zones
    nothing in this pool targets (exile, revealed hand).

    cost_reduction_delta: (printed_generic - effective_generic) / MANA_PIP_CAP
    for an own-hand token with a live registry "cost_reduction" spec
    (rl.decision.agent._hand_cost_reduction_deltas computes it), zero
    otherwise. Reduces only generic pips, so this plus the static block's
    printed cost reconstructs a card's true current cost.

    decision_focus/revealed_kept/revealed_disposed: only set on a
    "revealed"-zone token. A scry/surveil reveals n cards and walks them one
    at a time; these mark which card the current keep/dispose applies to
    vs. already-sorted vs. not-yet-reached. Mutually exclusive.

    An off-battlefield row (permanent None) is a copy of the memo's (_OFF_BATTLEFIELD_ROWS, above)."""
    if permanent is not None or _OFF_BATTLEFIELD_ROWS is None:
        return _build_token_row(name, zone, is_mine, vocab, permanent, owner_idx, enchanting_auras, state,
                                targeted_by_mine, targeted_by_theirs, cost_reduction_delta, decision_focus,
                                revealed_kept, revealed_disposed)
    key = (name, zone, is_mine, targeted_by_mine, targeted_by_theirs, cost_reduction_delta, decision_focus,
           revealed_kept, revealed_disposed)
    row = _OFF_BATTLEFIELD_ROWS.get(key)
    if row is None:
        row = _OFF_BATTLEFIELD_ROWS[key] = _build_token_row(
            name, zone, is_mine, vocab, None, None, None, None, targeted_by_mine, targeted_by_theirs,
            cost_reduction_delta, decision_focus, revealed_kept, revealed_disposed)
    return row.copy()


def _build_token_row(name, zone, is_mine, vocab, permanent, owner_idx, enchanting_auras, state, targeted_by_mine,
                     targeted_by_theirs, cost_reduction_delta, decision_focus, revealed_kept, revealed_disposed):
    """_token_row's row built from scratch (its docstring has the arguments)."""
    row = list(cached_static_card_features(name, vocab))
    row.append(cost_reduction_delta)
    row += [0.0] * MULTIPLICITY_FEATURE_DIM  # filled by _fill_multiplicity once the whole token set exists
    row += [0.0] * LINK_FEATURE_DIM          # filled by _fill_links, likewise
    untapped = tapped = eff_power = eff_toughness = blocked_attacker = committed_blocker = 0.0
    attacking = sick = auras_attached = is_attached = damage_assigned = damage_to_assign = 0.0
    if permanent is not None:
        untapped = 0.0 if permanent.tapped else 1.0
        tapped = 1.0 if permanent.tapped else 0.0
        own_blocked_by = state.players[owner_idx].blocked_by
        # gang-blocking: blocked_by values are lists of blockers; flatten to a flat set.
        other_committed_blockers = {b for bs in state.players[1 - owner_idx].blocked_by.values() for b in bs}
        # SIGNED, in [-1, 1]: power can go below zero (-3/-0 effects) and a later pump acts on the true value, so the
        # sign is kept rather than clamped to 0 (the only token feature that is not in [0, 1]).
        eff_power = max(min(game.permanent_power(state, permanent, enchanting_auras=enchanting_auras),
                            PER_CREATURE_POWER_CAP), -PER_CREATURE_POWER_CAP) / PER_CREATURE_POWER_CAP
        remaining_t = max(game.permanent_toughness(state, permanent, enchanting_auras=enchanting_auras)
                           - permanent.damage_marked, 0)
        eff_toughness = min(remaining_t, PER_CREATURE_TOUGHNESS_CAP) / PER_CREATURE_TOUGHNESS_CAP
        blocked_attacker = 1.0 if permanent in own_blocked_by else 0.0
        committed_blocker = 1.0 if permanent in other_committed_blockers else 0.0
        # NOT implied by blocked_as_attacker: an unblocked attacker is absent
        # from blocked_by entirely, so without this bit a creature dealing
        # lethal damage looked identical to one sitting at home. attackers is
        # keyed by the attacking player's PlayerState (owner_idx), not the
        # perspective seat.
        attacking = 1.0 if permanent in state.players[owner_idx].attackers else 0.0
        sick = 1.0 if permanent.summoning_sick else 0.0  # gates attacking (CR 302.6) and tapping for mana
        # ponytail: two scalars (count + attached?), not the real token-to-
        # token edge -- can't say WHICH creature a given Aura is on. Add a
        # pointer edge if a card in this pool ever needs that distinction.
        auras_attached = min(len(enchanting_auras or ()), AURA_COUNT_CAP) / AURA_COUNT_CAP
        is_attached = 1.0 if permanent.flags.get("enchanting") is not None else 0.0
        # The attacking player's division of a blocked attacker's combat damage, while it is being made (510.1c): the
        # points on each blocker so far, and on the attacker the points it has left. The pointer mask does not show
        # them: every blocker stays a legal pick until the last point.
        pending = state.pending_resolution
        if pending is not None and pending["kind"] == "assign_combat_damage":
            damage_assigned = min(pending["amounts"].get(permanent, 0), PER_CREATURE_POWER_CAP) / PER_CREATURE_POWER_CAP
            if permanent is pending["attacker"]:
                damage_to_assign = min(pending["remaining"], PER_CREATURE_POWER_CAP) / PER_CREATURE_POWER_CAP
    row += [untapped, tapped, eff_power, eff_toughness, blocked_attacker, committed_blocker,
            attacking, sick, auras_attached, is_attached, damage_assigned, damage_to_assign]
    row += [1.0 if targeted_by_mine else 0.0, 1.0 if targeted_by_theirs else 0.0]
    row += [1.0 if decision_focus else 0.0, 1.0 if revealed_kept else 0.0, 1.0 if revealed_disposed else 0.0]
    row += _counter_features(permanent)
    row += [1.0 if zone == z else 0.0 for z in ZONES]
    row.append(1.0 if is_mine else 0.0)
    assert len(row) == TOKEN_FEATURE_DIM
    # float32 array, not the built-up list: one array per token instead of
    # TOKEN_FEATURE_DIM separate float objects keeps pickling/IPC cheap.
    return np.asarray(row, dtype=np.float32)


def _fill_multiplicity(tokens):
    """Final pass of build_token_set: writes each token's copies_same_card / copies_same_state (see MULTIPLICITY)
    into its row, in place. Rows are float32 arrays; a None row (include_rows=False) is skipped."""
    rows = [row for _idx, row, _ident in tokens if row is not None]
    if not rows:
        return
    tail = len(ZONES) + 1  # zone one-hot + side flag: with the static block and vocab index, a card's "who and where"
    end = MULTIPLICITY_START + MULTIPLICITY_FEATURE_DIM
    card_keys, state_keys = [], []
    for (idx, row, _ident) in (t for t in tokens if t[1] is not None):
        card_keys.append((idx, row[:STATIC_FEATURE_DIM].tobytes(), row[-tail:].tobytes()))
        masked = row.copy()
        masked[MULTIPLICITY_START:end] = 0.0
        state_keys.append((idx, masked.tobytes()))
    card_n, state_n = {}, {}
    for k in card_keys:
        card_n[k] = card_n.get(k, 0) + 1
    for k in state_keys:
        state_n[k] = state_n.get(k, 0) + 1
    scale = math.log(COPIES_CAP)
    for row, ck, sk in zip(rows, card_keys, state_keys):
        row[MULTIPLICITY_START] = min(math.log(card_n[ck]) / scale, 1.0)
        row[MULTIPLICITY_START + 1] = min(math.log(state_n[sk]) / scale, 1.0)


def _link_edges(state, my_seat_idx, by_identity):
    """[(kind, source token index, destination token index)] for every relationship that has a token at both ends,
    plus {token index: set of 'mine'/'theirs'} for stack entries targeting a PLAYER.
    kinds: 0 aura -> host, 1 stack entry -> target, 2 blocker -> attacker."""
    edges, player_targets = [], {}
    for player in state.players:
        for perm in player.battlefield:
            host = perm.flags.get("enchanting")
            if host is not None and id(perm) in by_identity and id(host) in by_identity:
                edges.append((0, by_identity[id(perm)], by_identity[id(host)]))
    for entry in state.stack:
        src = by_identity.get(id(entry))
        for kind, obj in entry.get("targets", ()):
            if kind == "player":
                if src is not None:
                    player_targets.setdefault(src, set()).add("mine" if obj == my_seat_idx else "theirs")
            elif src is not None and id(obj) in by_identity:
                edges.append((1, src, by_identity[id(obj)]))
    for owner in state.players:
        for attacker, blockers in owner.blocked_by.items():
            for blocker in blockers:
                if id(blocker) in by_identity and id(attacker) in by_identity:
                    edges.append((2, by_identity[id(blocker)], by_identity[id(attacker)]))
    return edges, player_targets


def _fill_links(state, my_seat_idx, tokens):
    """Final pass of build_token_set (after _fill_multiplicity): writes link slots and player-target flags, in place."""
    by_identity = {id(ident): i for i, (_idx, row, ident) in enumerate(tokens) if ident is not None and row is not None}
    edges, player_targets = _link_edges(state, my_seat_idx, by_identity)
    # Edges are numbered by sorting on token CONTENT, never token order. Primary key: content with the
    # perspective-dependent columns (side flag, targeted-by bits; counted from the row's end, see
    # SLOTS_AFTER_TARGETING) blanked, so both seats order the same edges identically. Secondary key: the rows as they
    # are, so edges that differ only in perspective (my aura on my creature vs. an identical aura on theirs) are still
    # ordered by content instead of by whichever token happens to come first. What remains tied is truly identical
    # edges, and swapping those changes nothing.
    targeted_mine_col, targeted_theirs_col = -SLOTS_AFTER_TARGETING - 2, -SLOTS_AFTER_TARGETING - 1

    def content(row, neutral):
        r = row.copy()
        r[LINK_START:LINK_START + LINK_FEATURE_DIM] = 0.0
        if neutral:
            r[-1] = 0.0
            r[targeted_mine_col] = r[targeted_theirs_col] = 0.0
        return r.tobytes()

    keyed = sorted(((kind, content(tokens[s][1], True), content(tokens[d][1], True),
                     content(tokens[s][1], False), content(tokens[d][1], False)), s, d) for kind, s, d in edges)
    for rank, (_key, s, d) in enumerate(keyed):
        slot = min(rank, LINK_SLOTS - 1)
        tokens[s][1][LINK_START + slot] = 1.0
        tokens[d][1][LINK_START + LINK_SLOTS + slot] = 1.0
    for src, who in player_targets.items():
        tokens[src][1][LINK_START + 2 * LINK_SLOTS] = 1.0 if "mine" in who else 0.0
        tokens[src][1][LINK_START + 2 * LINK_SLOTS + 1] = 1.0 if "theirs" in who else 0.0


def _stack_target_map(state):
    """Every current stack entry's declared targets, split by object vs
    player:

    obj_controllers: id(target_object) -> set of controller seat indices
    targeting that object. Covers permanent, graveyard-card, and stack-entry
    targets uniformly via one id()-keyed lookup.

    player_controllers: player_idx -> set of controller seat indices
    targeting that player. Kept separate since no token exists for "the
    player" as an object -- rl.decision.agent._scalar_features reads this
    half directly.

    Keyed by id(), not the object itself: a raw stack-entry dict is
    unhashable, so id()-as-int is the one representation safe across all
    target kinds."""
    obj_controllers = {}
    player_controllers = {0: set(), 1: set()}
    for entry in state.stack:
        controller = entry["controller"]
        for kind, obj in entry.get("targets", ()):
            if kind == "player":
                player_controllers[obj].add(controller)
            else:
                obj_controllers.setdefault(id(obj), set()).add(controller)
    return obj_controllers, player_controllers


def build_token_set(state, my_seat_idx, vocab, include_rows=True, hand_cost_reduction=None):
    """Every public-zone card for both seats, plus my own hand, as a flat
    list of (vocab_index, feature_row, identity) triples -- one shared,
    side-flagged token set so a joint Set Transformer can let tokens from
    both sides attend to each other. Order is not meaningful but is
    deterministic given the same state.

    include_rows=False skips _token_row entirely (feature_row is None);
    identities/vocab_index stay real and complete. Used by
    rl.decision.agent._build_decision's forced-decision check, which only
    needs identities for legality and never runs the network.

    hand_cost_reduction: optional {card name: cost_reduction_delta} for my
    hand only. Defaults to 0.0 for any name absent from the dict.

    identity: the live Permanent for a battlefield token, the exact
    CardInstance for a graveyard card, the raw stack-entry dict for a stack
    token, the CardDef for a revealed opponent hand card (see the hand-reveal
    block below), else None (exile, and every own-hand token -- a shared/
    interned CardDef identity there would risk a Mesmeric-Fiend-style reveal
    matching one of my own identically-named hand cards). The pointer-
    network action head (rl.model.deck) matches a legal target back to its
    row via this field, always by object identity (id()-keyed for
    choose_graveyard_card/choose_cast_copy/choose_stack_target, since a
    stack entry is an unhashable dict), so same-named graveyard copies or
    simultaneous same-named spells are each individually addressable.

    Every token's rows also carry copies_same_card / copies_same_state, filled in a last pass over the whole set
    (_fill_multiplicity; skipped with include_rows=False) and the link slots that pair up auras with hosts, stack entries
    with their targets and blockers with attackers (_fill_links, see LINKS).

    Every token also carries dynamic targeted-by-mine/targeted-by-theirs
    bits (_token_row, _stack_target_map). A player-targeted burn spell has
    no token to carry that bit; rl.decision.agent._scalar_features surfaces
    it as a scalar instead. Own-hand tokens never carry either bit.

    The opponent's hand and both libraries are excluded and stay hidden;
    their aggregate size is a scalar instead. Two exceptions: a hand a
    card's effect reveals (Mesmeric Fiend) is tokenized only for the
    duration of that choose_graveyard_card pick, and my own hand, tokenized
    unconditionally above."""
    opponent_seat_idx = 1 - my_seat_idx
    enchanting_by_target = game.enchanting_by_target(state) if include_rows else {}  # scanned once, reused per token

    obj_controllers, _player_controllers = _stack_target_map(state) if include_rows else ({}, None)  # player half handled by rl.decision.agent._scalar_features

    def _targeted(obj):
        controllers = obj_controllers.get(id(obj), ())
        return my_seat_idx in controllers, opponent_seat_idx in controllers

    # The hand-reveal block below tokenizes my hand (with pointer-addressable
    # CardDef identities) when a choose_graveyard_card pending is over it --
    # skip it in the own-hand loop below to avoid double-tokenizing.
    pending_over_my_hand = (
        state.pending_resolution is not None
        and state.pending_resolution["kind"] == "choose_graveyard_card"
        and state.pending_resolution["graveyard"] is state.players[my_seat_idx].hand
    )

    tokens = []
    for seat_idx in (my_seat_idx, opponent_seat_idx):
        is_mine = seat_idx == my_seat_idx
        player = state.players[seat_idx]
        for p in player.battlefield:
            if not include_rows:
                tokens.append((vocab.index(p.card_def.name), None, p))
                continue
            auras = enchanting_by_target.get(id(p), ())
            tm, tt = _targeted(p)
            tokens.append((vocab.index(p.card_def.name),
                            _token_row(p.card_def.name, "battlefield", is_mine, vocab, permanent=p, owner_idx=seat_idx,
                                       enchanting_auras=auras, state=state, targeted_by_mine=tm, targeted_by_theirs=tt),
                            p))
        for inst in player.graveyard:
            # identity = the exact CardInstance, so two same-named graveyard
            # cards are distinct pointer targets (MTG 400.7).
            if not include_rows:
                tokens.append((vocab.index(inst.name), None, inst))
                continue
            tm, tt = _targeted(inst)
            tokens.append((vocab.index(inst.name),
                            _token_row(inst.name, "graveyard", is_mine, vocab, targeted_by_mine=tm, targeted_by_theirs=tt),
                            inst))
        # An impulse card (player.impulse: still playable by its owner) is face up in exile too, so public (406.3, D-60).
        for card_def, _tag in (*player.exile, *player.impulse):
            row = _token_row(card_def.name, "exile", is_mine, vocab) if include_rows else None
            tokens.append((vocab.index(card_def.name), row, None))
        if is_mine and not pending_over_my_hand:
            # My own hand: never hidden from myself, tokenized unconditionally.
            # identity=None throughout -- see docstring for the shared/interned
            # CardDef object risk.
            for card_def in player.hand:
                if not include_rows:
                    tokens.append((vocab.index(card_def.name), None, None))
                    continue
                delta = (hand_cost_reduction or {}).get(card_def.name, 0.0)
                row = _token_row(card_def.name, "hand", True, vocab, cost_reduction_delta=delta)
                tokens.append((vocab.index(card_def.name), row, None))
    for entry in state.stack:
        is_mine = entry["controller"] == my_seat_idx
        if not include_rows:
            tokens.append((vocab.index(entry["card_def"].name), None, entry))
            continue
        tm, tt = _targeted(entry)  # a spell/ability can itself be targeted, e.g. Counterspell
        tokens.append((vocab.index(entry["card_def"].name),
                        _token_row(entry["card_def"].name, "stack", is_mine, vocab, targeted_by_mine=tm, targeted_by_theirs=tt),
                        entry))  # pointer-addressable: choose_stack_target picks this exact entry

    # Mesmeric Fiend reuses choose_graveyard_card to exile a nonland card
    # from the opponent's hand, and real MTG reveals that hand to the
    # caster -- so tokenize it here with a real CardDef identity (skipped
    # above via pending_over_my_hand if the pick is over my own hand).
    # Cards a pending resolution is holding outside every real zone -- see
    # ZONES' "revealed" comment. Gated on active_idx so the opponent's
    # observation shows none of this.
    pending = state.pending_resolution
    if pending is not None and state.active_idx == my_seat_idx:
        # (cards, focus, kept, disposed) per pending kind: every card the pick shows its decider, picked or not (owner,
        # 2026-12-28). A walk (scry, surveil, Lead the Stampede's keep/bottom) focuses its front card and marks each
        # card it has passed kept or disposed. An ordering (ponder, and the bottoms of Lead the Stampede and Ancient
        # Stirrings) has no focus, since it places by name, any remaining card; the cards already placed are marked
        # kept. A card a pick has put into the hand is a hand token by then (D-89), so it is not repeated here.
        groups = ()
        kind = pending["kind"]
        if kind in ("scry", "surveil") or (kind == "select_to_hand" and pending["remaining"]):
            remaining = pending["remaining"]
            groups = ((remaining[:1], True, False, False), (remaining[1:], False, False, False),
                      (pending["kept"], False, True, False), (pending["disposed"], False, False, True))
        elif kind == "select_to_hand":  # ordering the bottom: disposed holds the cards still to place
            groups = ((pending["disposed"], False, False, False), (pending["ordered"] or (), False, True, False))
        elif kind in ("ponder", "ancient_stirrings"):
            groups = ((pending["remaining" if kind == "ponder" else "revealed"], False, False, False),
                      (pending["ordered"] or (), False, True, False))
        elif kind in ("malevolent_rumble", "throne_reveal"):  # one pick among every revealed card
            groups = ((pending["revealed"], False, False, False),)
        elif kind == "tuck_position":
            groups = (((pending["tuck_card"],), True, False, False),)
        elif kind == "may_reveal":  # Delver of Secrets: the top card its controller just looked at
            groups = (((pending["revealed_card"],), True, False, False),)
        # AUTHORIZED SIMPLIFICATION (D-98): a library search (search_fetch) shows the searcher only the names it can
        # pick, its "Choose: X" rows, not the whole library it looks at (701.23a) -- approved by the owner 2026-12-28.
        for cards, focus, kept, disposed in groups:
            for card_def in cards:
                # identity=None: interned library CardDefs, and the actions
                # here (keep/dispose, Tuck: <position>, Reveal top card)
                # aren't pointers.
                row = _token_row(card_def.name, "revealed", True, vocab, decision_focus=focus,
                                 revealed_kept=kept, revealed_disposed=disposed) if include_rows else None
                tokens.append((vocab.index(card_def.name), row, None))

    if pending is not None and pending["kind"] == "choose_graveyard_card":
        hand_owner = next((i for i, pl in enumerate(state.players) if pending["graveyard"] is pl.hand), None)
        if hand_owner is not None:
            for card_def in pending["graveyard"]:
                # Hand cards are still CardDefs (interned), so identity = the
                # CardDef; two same-named nonland hand cards are
                # indistinguishable, acceptable since no pool card reveals such a pair.
                row = _token_row(card_def.name, "hand", hand_owner == my_seat_idx, vocab) if include_rows else None
                tokens.append((vocab.index(card_def.name), row, card_def))
    if include_rows:
        _fill_multiplicity(tokens)
        _fill_links(state, my_seat_idx, tokens)
    return tokens
