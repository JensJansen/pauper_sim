"""Per-seat decision dispatch -- routes a decision to the right sub-model:
pregame (mulligan keep/bottom) goes to the deck's mulligan decider, everything
else to its main DeckNetwork policy.

A SeatAgent bundles a seat's main policy, its pregame decider (a MulliganNet or
AlwaysKeep), and its deck_ctx. It owns the mulligan-vs-policy routing but not
reward attribution -- the rollout keeps that, since the mulligan reward is a
whole-game bandit and the PPO reward is per-decision terminal-flushed.
`decide()` returns a DecisionResult carrying the executor plus whichever
transition (PPO or mulligan) the caller should record, or None to record
nothing (a forced move, an AlwaysKeep pregame pick, or a non-recording eval
play). It is `begin()` (everything before the main network's forward), the
forward (_forward) and `complete()` (everything after), so a caller can run
the forward of several games' decisions itself.

This module also owns the decision-side primitives (_build_decision,
_forward, _finish and the token/mask/feature builders they need), kept out of
rl.training.train to avoid a circular import.

A memory network (rl.model.arch's memory arm) also reads the game's public
record at every real decision: its SeatAgent keeps one _RecordCache per seat
and game, which tokenizes the seat's own view of the record events since its
last decision and embeds only those. A memory network's DecisionResult
carries the seat's record tape for the rollout buffer, so ppo_update can
replay what each decision read.

A facts network (test C: SetTransformer(facts=True)) is handed three facts of
the game instead: its SeatAgent keeps one rl.model.facts.FactsTracker per seat
and game, which reads the seat's own view of the record events since its last
decision, and appends the facts vector to the decision's scalar features. They
ride in the buffer and every replay with the scalars.

A hold network (SetTransformer(holds=True), docs/experiments/2026-12-31_holds_v2.md)
keeps one rl.decision.holds.Hold per seat and game, and its own copy of the
deck's table with the two hold rows appended. At a priority window its seat's
hold passes (holds.HELD), begin() passes before anything is built."""

import math
from collections import namedtuple

import numpy as np
import torch
import torch.nn.functional as F

import drl_env
import game
from rl.decision import holds as holds_mod
from rl.decision.action_bridge import any_pointer_legal, execute_pointer_choice, pointer_kind, pointer_legal_mask
from rl.model.arch import RECORD_SUM_SCALE, RecordMemory, pad_token_batch
from rl.model.deck import COUNT_CAP
from rl.model.facts import FactsTracker
from rl.model.features import MANA_PIP_CAP, TOKEN_FEATURE_DIM, _stack_target_map, build_token_set
from rl.model import mulligan as mulligan_mod
from rl.model.record_tokens import RecordTape, pad_tapes, window

LIFE_CAP = 200  # life totals above this saturate; below it the ratio is exact, so every scalar is in [0, 1]
LIFE_FINE_CAP = 20  # a fine-resolution copy of each life total, so that life 0 to 20 spans all of [0, 1]
DECK_SIZE_CAP = 60  # every decklist in data/ is exactly 60 cards (see rl.model.features's own cap-then-normalize idiom)
OPPONENT_HAND_SIZE_CAP = 12  # generous headroom over the 7-card cleanup limit for a mid-turn multi-draw hand


def _count_scalar(n):
    return math.log1p(n) / math.log1p(COUNT_CAP)


def _side_counts(state, player_idx):
    """The exact-count block for one side (layout: rl.model.deck.COUNT_SCALARS_PER_SIDE): permanents of each card
    type, untapped permanents of each card type, graveyard, exile (impulse cards included, D-60), stack entries it
    controls. The type is the permanent's CURRENT type (Station/Bestow overrides honored via Permanent.card_type)."""
    pl = state.players[player_idx]
    out = []
    for only_untapped in (False, True):
        for t in game.CardType:
            out.append(_count_scalar(sum(1 for p in pl.battlefield if p.card_type == t and not (only_untapped and p.tapped))))
    out.append(_count_scalar(len(pl.graveyard)))
    out.append(_count_scalar(len(pl.exile) + len(pl.impulse)))
    out.append(_count_scalar(sum(1 for e in state.stack if e["controller"] == player_idx)))
    return out


def _scalar_features(state, seat_idx, horizon):
    """Non-tokenized globals: turn number, lands-played, mulligans, am-I-
    turn-player, my/opponent floating mana pool, phase one-hot, my/opponent
    life (/LIFE_CAP), my/opponent life again at fine resolution
    (/LIFE_FINE_CAP), my/opponent library size, opponent's hand size, whether the stack
    currently targets me/the opponent as a player, am-I-on-the-play, the
    opponent's mulligans-taken / cleanup-discard-turns, who holds the initiative
    and which Undercity room each dungeon marker is in, then the exact
    zone/type counts (_side_counts for me, for the opponent, and my hand
    size). Length matches rl.model.deck.SCALAR_FEATURE_DIM.

    state.mana_pool proxies to state.players[state.active_idx]; read
    unconditionally since _for_player guarantees active_idx == seat_idx for
    the duration of _read. other.mana_pool reads the other seat's own
    PlayerState directly. My own hand size is in the exact counts even though
    build_token_set tokenizes my hand card-by-card: the token encoder cannot
    count by itself (rl.model.deck's EXACT COUNTS note)."""
    def _read(s):
        me = s.players[seat_idx]
        other = s.players[1 - seat_idx]
        _obj_controllers, player_controllers = _stack_target_map(s)
        out = [
            min(s.turn_number / horizon, 1.0),
            1.0 if s.lands_played_this_turn > 0 else 0.0,
            min(s.mulligans_taken, 7) / 7,
            1.0 if s.active_idx == s.turn_player_idx else 0.0,
        ]
        for color in game.POOL_COLORS:
            out.append(min(s.mana_pool.get(color, 0), 8) / 8)
        for color in game.POOL_COLORS:
            out.append(min(other.mana_pool.get(color, 0), 8) / 8)
        for phase in game.turn.Phase:
            out.append(1.0 if phase == s.phase else 0.0)
        out.append(min(max(me.life_total, 0), LIFE_CAP) / LIFE_CAP)
        out.append(min(max(other.life_total, 0), LIFE_CAP) / LIFE_CAP)
        # the fine copies (rl.model.deck.LIFE_FINE_AT): life 0 to 20 spans all of [0, 1]
        out.append(min(max(me.life_total, 0), LIFE_FINE_CAP) / LIFE_FINE_CAP)
        out.append(min(max(other.life_total, 0), LIFE_FINE_CAP) / LIFE_FINE_CAP)
        out.append(min(len(me.library), DECK_SIZE_CAP) / DECK_SIZE_CAP)
        out.append(min(len(other.library), DECK_SIZE_CAP) / DECK_SIZE_CAP)
        out.append(min(len(other.hand), OPPONENT_HAND_SIZE_CAP) / OPPONENT_HAND_SIZE_CAP)
        out.append(1.0 if player_controllers[seat_idx] else 0.0)
        out.append(1.0 if player_controllers[1 - seat_idx] else 0.0)
        # on_the_play, opponent mulligans taken, and opponent cleanup
        # discards this turn -- all public information, capped at 7 to stay
        # in [0, 1].
        out.append(1.0 if me.on_the_play else 0.0)
        out.append(min(other.mulligans_taken, 7) / 7)
        out.append(min(other.cleanup_discard_turns, 7) / 7)
        for idx in (seat_idx, 1 - seat_idx):  # rl.model.deck's INITIATIVE AND DUNGEON note
            out.append(1.0 if s.initiative_idx == idx else 0.0)
            out += [1.0 if s.players[idx].dungeon_room == room else 0.0 for room in game.ROOM_NAMES]
        # exact counts the token encoder cannot recover on its own (rl.model.deck's EXACT COUNTS note)
        out += _side_counts(s, seat_idx) + _side_counts(s, 1 - seat_idx) + [_count_scalar(len(me.hand))]
        return out
    return drl_env._for_player(state, seat_idx, _read)


def _hand_cost_reduction_deltas(state, seat_idx):
    """{card name: cost_reduction_delta} for every distinct card in
    seat_idx's hand with a live "cost_reduction" registry spec
    (drl_env._effective_cast_cost, which reduces only generic pips). Lets
    build_token_set reconstruct a card's true current cost from its printed
    cost plus this delta. Cards with no reduction are absent, read back as
    0.0 via dict.get.

    Deduped by CardDef object, which for hand cards is the same as deduping
    by name."""
    def _read(s):
        out = {}
        for card_def in set(s.players[seat_idx].hand):
            cost = card_def.cast_cost
            if cost is None or game.EFFECT_REGISTRY.get(card_def.effect_id, {}).get("cost_reduction") is None:
                continue
            effective = drl_env._effective_cast_cost(s, card_def)
            delta = cost.get("generic", 0) - effective.get("generic", 0)
            if delta:
                out[card_def.name] = delta / MANA_PIP_CAP
        return out
    return drl_env._for_player(state, seat_idx, _read)


# A decision's forward-free part: enough to tell whether it's forced and, if
# not, to run the policy forward. full_mask is the raw-width (n_fixed +
# raw_token_count) legal mask stored in the buffer and re-padded by
# ppo_update. sole_action is the lone legal index when n_legal == 1 (for a hold
# network also Pass's when Pass and a hold row are the only legal actions:
# rl.decision.holds' AGENT RESTRICTION), else None.
_Decision = namedtuple("_Decision", "tokens scalar full_mask identities fixed_table n_fixed n_legal sole_action")


def _raise_all_false(state, seat):
    """An all-False mask means the engine reached a decision state the action
    space can't represent. Raises with the pending kind, board context, AND
    (2026-08-23, after a production crash that took real effort to trace
    from "pay_cost" alone) the full pending_resolution dict, hand,
    battlefield, and mana pool -- a mid-payment strand (the most likely
    cause per game.mana's STRANDING INVARIANT) is otherwise nearly
    impossible to pin to a specific card from the pending kind by itself.
    Non-fields (on_complete callables etc.) are dropped from the dumped
    pending dict since they aren't printable/useful; card objects are
    reduced to names, matching game.resolution._core._loggable's own
    convention, instead of letting Categorical sample uniformly over
    illegal positions and crash downstream with a misleading error."""
    pend = state.pending_resolution
    pend_dump = {k: v for k, v in pend.items() if k != "on_complete"} if pend else None
    hand = [c.name for c in state.hand]
    battlefield = [(p.card_def.name, p.tapped, dict(p.flags), p.summoning_sick) for p in state.battlefield]
    # WHAT THE ENGINE CURRENTLY BELIEVES is available, not just raw board
    # state -- a second all-False crash (2026-08-23) needed this to
    # distinguish "genuinely nothing left to pay with" (plan_payment
    # overestimated at cast time -- a DIFFERENT bug than the mid-payment
    # strand this function was first built to catch) from "something's
    # available but the mask still says no" (a real mid-payment-strand bug,
    # this function's original purpose).
    raise RuntimeError(
        f"all-False action mask for pending kind {pend['kind'] if pend else None!r} "
        f"(phase={state.phase} seat={seat} turn={state.turn_number} "
        f"active_idx={state.active_idx} turn_player={state.turn_player_idx})\n"
        f"  pending_resolution={pend_dump!r}\n"
        f"  mana_pool={dict(state.mana_pool)!r}\n"
        f"  hand={hand!r}\n"
        f"  battlefield(name,tapped,flags,summoning_sick)={battlefield!r}\n"
        f"  mana_ability_options={game.mana_ability_options(state)!r}\n"
        f"  available_mana_units={game.available_mana_units(state)!r}"
    )


def _executor_for(state, action_idx, fixed_table, identities):
    """The zero-arg callable that applies action_idx: a fixed-table entry's own
    execute closure, or execute_pointer_choice on the chosen permanent (pointer
    half, indexed past the fixed table)."""
    if action_idx < len(fixed_table):
        execute_fn = fixed_table[action_idx][2]
        return (lambda state=state, execute_fn=execute_fn: execute_fn(state))
    chosen = identities[action_idx - len(fixed_table)]
    return (lambda state=state, chosen=chosen: execute_pointer_choice(state, chosen))


def _is_pass(action_idx, fixed_table):
    """Pass, or one of a hold network's hold rows (passes too: rl.decision.holds)."""
    return action_idx < len(fixed_table) and fixed_table[action_idx][0] in holds_mod.PASS_LABELS


def _build_decision(state, seat, deck_ctx, horizon, hold_ctx=None):
    """Everything a decision needs that doesn't require the (expensive)
    policy forward: the token set + scalar features and the legal-action
    mask (fixed half via one drl_env.legal_action_mask sweep, pointer half
    via pointer_legal_mask). A FORCED decision (n_legal == 1) skips the
    network entirely.

    hold_ctx: a hold network's (its table: the deck's with the two hold rows
    appended; the deck's Pass row index; rl.decision.holds.rows' three flags for
    this window) from SeatAgent._hold_window, else None. The engine's rows are
    swept as ever. Each hold row is legal where the engine's Pass is and rows
    allows it, and Pass stays legal only where rows allows it too (not at a
    check-in). A decision with only Pass and a hold row legal is forced, as Pass
    (rl.decision.holds' AGENT RESTRICTION).

    Two-pass token set: the mask only needs each token's identity, not its
    full dynamic feature row, so the first pass asks for identities only
    (include_rows=False). The real per-token rows + scalar features are only
    built once a forward pass will actually consume them (sole is None); a
    forced decision leaves dec.tokens/dec.scalar as None."""
    vocab, fixed_table = deck_ctx
    cheap_tokens = build_token_set(state, seat, vocab, include_rows=False)
    identities = [identity for _idx, _row, identity in cheap_tokens]

    fixed_mask = np.asarray(drl_env.legal_action_mask(state, fixed_table), dtype=bool)
    if hold_ctx is not None:
        fixed_table, pass_row, (keep_pass, until_main, until_end) = hold_ctx
        engine_pass = bool(fixed_mask[pass_row])
        fixed_mask = np.append(fixed_mask, [engine_pass and until_main, engine_pass and until_end])
        fixed_mask[pass_row] = engine_pass and keep_pass
    pointer_mask = pointer_legal_mask(state, identities) if any_pointer_legal(state) else [False] * len(identities)
    full_mask = np.concatenate([fixed_mask, np.asarray(pointer_mask, dtype=bool)])

    legal = np.flatnonzero(full_mask)
    if legal.size == 0:
        _raise_all_false(state, seat)
    sole = int(legal[0]) if legal.size == 1 else None
    if hold_ctx is not None and legal.size == 2 and fixed_mask[pass_row] and fixed_mask[-2:].any():
        sole = pass_row  # Pass and a hold row only: forced, a plain Pass (rl.decision.holds' AGENT RESTRICTION)
    if sole is not None:
        return _Decision(None, None, full_mask, identities, fixed_table, len(fixed_table), int(legal.size), sole)
    hand_cost_reduction = _hand_cost_reduction_deltas(state, seat)
    tokens = build_token_set(state, seat, vocab, hand_cost_reduction=hand_cost_reduction)
    scalar = _scalar_features(state, seat, horizon)
    return _Decision(tokens, scalar, full_mask, identities, fixed_table, len(fixed_table), int(legal.size), sole)


def _padded_full_mask(full_mask_np, n_fixed, n_padded_tokens, device):
    """Widen a decision's raw full_mask (n_fixed + raw_token_count) to the
    padded token width the network's logits span (n_fixed + n_padded_tokens),
    padding the extra slots False. Same convention ppo_update uses to
    rebuild a minibatch mask."""
    out = torch.zeros((n_fixed + n_padded_tokens,), dtype=torch.bool, device=device)
    out[:n_fixed] = torch.as_tensor(full_mask_np[:n_fixed], dtype=torch.bool, device=device)
    ptr = full_mask_np[n_fixed:]
    out[n_fixed:n_fixed + len(ptr)] = torch.as_tensor(ptr, dtype=torch.bool, device=device)
    return out


def _resolve_pointer_identity(state, obj):
    """A pointer candidate's identity object -> {name, slot, controller} for
    decision-weight logging. Only a live battlefield Permanent has a `slot`;
    none of the possible object shapes carry their owner directly, so
    controller is resolved by membership search -- necessary because a
    single choose_graveyard_card decision can offer candidates from either
    side's graveyard (e.g. Rooftop Percher pools both)."""
    if obj is None:
        return None
    if isinstance(obj, dict):  # a real stack entry (game/effects/stack.py's push_to_stack)
        card_def = obj.get("card_def")
        return {"name": card_def.name if card_def else None, "slot": None, "controller": obj.get("controller")}
    if isinstance(obj, game.Permanent):
        for i, p in enumerate(state.players):
            if obj in p.battlefield:
                return {"name": obj.name, "slot": obj.slot, "controller": i}
        return {"name": obj.name, "slot": obj.slot, "controller": None}
    for i, p in enumerate(state.players):
        if obj in p.graveyard or obj in p.hand:
            return {"name": obj.name, "slot": None, "controller": i}
    return {"name": getattr(obj, "name", None), "slot": None, "controller": None}


def _log_decision_weights(state, dec, dist, value, action_idx, full_mask_t):
    """Opt-in instrumentation (state.event_log is not None -- --log eval/
    matchup runs only): logs the top-5 candidate actions by post-mask
    probability, the one actually taken, and the critic's value estimate --
    all read off the forward pass _forward already ran, adding no extra
    inference call.

    entropy is dist.entropy() (nats), the true full-distribution entropy over
    every legal action, not derivable from the top-5 truncation below."""
    if state.event_log is None:
        return
    probs = dist.probs[0]
    legal_idx = full_mask_t[0].nonzero(as_tuple=True)[0]
    top = torch.topk(probs[legal_idx], min(5, legal_idx.numel()))
    candidates = []
    for idx, prob in zip(legal_idx[top.indices].tolist(), top.values.tolist()):
        if idx < dec.n_fixed:
            candidates.append({"index": idx, "probability": prob, "fixed_label": dec.fixed_table[idx][0], "pointer_identity": None})
        else:
            token_idx = idx - dec.n_fixed
            identity = dec.identities[token_idx] if token_idx < len(dec.identities) else None
            candidates.append({"index": idx, "probability": prob, "fixed_label": None,
                                "pointer_identity": _resolve_pointer_identity(state, identity)})
    state.log_event(
        "decision_weights", network="main", chosen_index=action_idx, value_estimate=float(value.item()),
        entropy=float(dist.entropy().item()), candidates=candidates, pointer_kind=pointer_kind(state),
    )


def _prev_pointer_tensors(prev_pointer, device):
    """(vocab_idx [1], row [1, F]) tensors for DeckNetwork's prev_pointer, or None when there is none."""
    if prev_pointer is None:
        return None
    vocab_idx, row = prev_pointer
    return (torch.as_tensor([vocab_idx], dtype=torch.long, device=device),
            torch.as_tensor(row, dtype=torch.float32, device=device).unsqueeze(0))


def _stack_hidden(net, hiddens, device):
    """[1, rows, hidden] for DeckNetwork's GRU from each row's state (None = a fresh zero state); None when every row
    is fresh, which is what a batch of one passes for a seat's first decision."""
    if all(h is None for h in hiddens):
        return None
    zero = net.initial_hidden(1, device)
    return torch.cat([zero if h is None else h for h in hiddens], dim=1)


def _stack_prev_pointers(pointers, device):
    """DeckNetwork's prev_pointer for rows of (card index, feature row) or None: (vocab_idx [rows], rows [rows, F]),
    vocab 0 and a zero row where a row has none (prev_pointer_embedding zeroes those); None when no row has one."""
    if all(p is None for p in pointers):
        return None
    rows = np.stack([np.zeros(TOKEN_FEATURE_DIM, np.float32) if p is None else p[1] for p in pointers])
    return (torch.as_tensor([0 if p is None else p[0] for p in pointers], dtype=torch.long, device=device),
            torch.as_tensor(rows, dtype=torch.float32, device=device))


def _stack_records(records):
    """One RecordMemory for rows of RecordMemory (S = 1 each, SeatAgent.begin's), or None for a baseline network's
    rows. Several are padded to the longest window: k and v with zero keys and values past each row's own, which its
    hi masks out (SetTransformer._read_record reads keys lo <= j < hi only), lo, hi, now and window_sum stacked."""
    if records[0] is None:
        return None
    if len(records) == 1:
        return records[0]
    n_keys = max(r.k.shape[2] for r in records)

    def padded(t):
        return F.pad(t, (0, 0, 0, n_keys - t.shape[2]))

    return RecordMemory(torch.cat([padded(r.k) for r in records]), torch.cat([padded(r.v) for r in records]),
                        torch.cat([r.lo for r in records]), torch.cat([r.hi for r in records]),
                        torch.cat([r.now for r in records]), torch.cat([r.window_sum for r in records]))


def _forward(net, steps, device):
    """The main network's forward over prepared decisions of ONE network (PendingDecisions from SeatAgent.begin: a
    seat's one, or several games' at once) as one batch: this deck's encoder + net, then the legal masks. Returns, per
    decision in order, (masked_logits [1, actions], value [1], hidden [1, 1, hidden], full_mask [1, actions]), its
    actions the n_fixed + max(tokens, 1) a batch of one has; _finish takes the rest.

    A decision's inputs are its PendingDecision's: hidden, this seat's recurrent state (DeckNetwork's GRU), returned
    advanced; prev_action, this seat's previous recorded action index, or None at game start; prev_pointer, (card
    index, feature row) of the token that action pointed at, or None. A forced decision never gets here: it runs no
    forward and is recorded in no buffer, so ppo_update's replay (which derives prev_action from the preceding
    recorded one) must not advance either for it. record: None for a baseline network (the encoder then runs exactly
    as it did before the memory arm), or a memory network's RecordMemory (S = 1), read by SeatAgent.begin after the
    forced-move return, so a forced decision does no record work (and a pregame decision never gets here).

    One decision builds exactly the tensors a batch of one always has. Several are padded to the longest token set
    (padding is masked out of attention, pooling and the pointer head) and, for a memory network, to the longest
    record window (_stack_records); their outputs then differ from a batch of one's only by rounding (the P7 plan's
    allowance, logits within 1e-5: rl.training.batched.Shadow checks it)."""
    decs = [s.dec for s in steps]
    n_fixed = decs[0].n_fixed
    vocab_idx, features, key_padding_mask, _identities = pad_token_batch([d.tokens for d in decs], device=device)
    side_flag = features[:, :, -1]
    width = vocab_idx.shape[1]
    full_mask = torch.stack([_padded_full_mask(d.full_mask, n_fixed, width, device) for d in decs])
    with torch.inference_mode():
        record = _stack_records([s.record for s in steps])
        mine_summary, theirs_summary, token_reps = net.encoder(vocab_idx, features, key_padding_mask, side_flag,
                                                               memory=record)
        scalar_t = torch.as_tensor([d.scalar for d in decs], dtype=torch.float32, device=device)
        logits, value, hidden = net(mine_summary, theirs_summary, scalar_t, token_reps,
                                    full_mask[:, n_fixed:], hidden=_stack_hidden(net, [s.hidden for s in steps], device),
                                    prev_action=net.prev_action_symbols([s.prev_action for s in steps], device),
                                    prev_pointer=_stack_prev_pointers([s.prev_pointer for s in steps], device))
        masked_logits = logits.masked_fill(~full_mask, -1e8)
    out = []
    for i, d in enumerate(decs):
        w = n_fixed + max(len(d.tokens), 1)
        out.append((masked_logits[i:i + 1, :w], value[i:i + 1], hidden[:, i:i + 1], full_mask[i:i + 1, :w]))
    return out


def _finish(state, dec, masked_logits, value, hidden, full_mask, greedy=False):
    """The rest of one decision after its forward (its row of _forward's output): sample
    (or argmax when greedy), log the decision's weights when the game logs
    events, build the buffer entry and the executor. Returns (executor,
    buffer_entry, is_pass, hidden, action_idx, chosen_pointer): the seat's
    next hidden state, previous action and previous pointer are the last
    three."""
    with torch.inference_mode():
        dist = torch.distributions.Categorical(logits=masked_logits)
        action = masked_logits.argmax(dim=-1) if greedy else dist.sample()
        logp = dist.log_prob(action)
        action_idx = int(action.item())
        _log_decision_weights(state, dec, dist, value, action_idx, full_mask)
    # Clone out of inference_mode: this hidden state carries into the next
    # decision's forward, and inference-mode tensors can't enter an autograd
    # graph.
    hidden = hidden.clone()

    buffer_entry = (dec.tokens, dec.scalar, dec.full_mask, action_idx, float(logp.item()), float(value.item()))
    chosen_pointer = None
    if action_idx >= dec.n_fixed:  # a pointer pick: remember WHICH token, not just that it was a pointer
        chosen_vocab, chosen_row, _identity = dec.tokens[action_idx - dec.n_fixed]
        chosen_pointer = (int(chosen_vocab), np.asarray(chosen_row, dtype=np.float32))
    return (_executor_for(state, action_idx, dec.fixed_table, dec.identities), buffer_entry,
            _is_pass(action_idx, dec.fixed_table), hidden, action_idx, chosen_pointer)


# --- the agent: one dispatch, no attribution ---

# Pregame pending kinds owned by the mulligan decider, never the main policy.
# SeatAgent.decide intercepts these before the main net's fixed table is
# consulted, letting the fixed table drop its mulligan actions entirely.
PREGAME_KINDS = ("mulligan_decision", "mulligan_bottom")

# executor: zero-arg callable applying the chosen action (None => Pass).
# ppo_entry: main-policy buffer entry to record, or None (forced move / pregame).
# mull_entry: mulligan transition to record, or None (not a pregame decision,
#   or AlwaysKeep). Its reward slot is filled at game end.
# is_pass: True if the chosen action is a Pass (executor is None).
# memory: (tape, now) beside a memory network's ppo_entry -- the seat's
#   RecordTape (the same object at every decision of its game) and the count
#   of enabled record events it had read -- for the rollout buffer; else None
#   (the default, so 4-field constructions such as ProbeAgent's still work).
DecisionResult = namedtuple("DecisionResult", "executor ppo_entry mull_entry is_pass memory", defaults=(None,))
HELD_PASS = DecisionResult(None, None, None, True)  # a hold network's held window: a pass, nothing built

# A main-policy decision SeatAgent.begin left for its forward: the state, the
# seat, the prepared decision (_build_decision, not forced) and the forward's
# other inputs, this seat's recurrent state as of now and, for a memory
# network, the RecordMemory it read (else None).
PendingDecision = namedtuple("PendingDecision", "state seat dec hidden prev_action prev_pointer record")


class _RecordCache:
    """One seat's game record as a memory network reads it, built up over one
    game (SeatAgent keeps one per seat, created at the seat's first real
    decision and dropped by reset()).

    cursor: the next state.record_log entry to read. tape: the seat's record
    tokens, its own view only (RecordTape.extend applies game.record.seat_view
    for this seat; the omniscient event never reaches the tokenizer). k, v:
    [1 + tokens, heads, d_model / heads], BOS first and then every token's key
    and value; rows: [tokens, d_model], their normalized rows (the window sum).

    Each of those is a row-by-row function of its own token (the encoder's
    memory_rows), and the weights are fixed for a game (reset() runs per game,
    and rollout workers rebuild their nets per round), so embedding the new
    tokens a few at a time gives the RecordMemory that recomputing the whole
    record gives (record_memory, as ppo_update does):
    tests/component/agent_pipeline/test_memory_cache.py pins that."""

    def __init__(self, encoder, seat, vocab):
        self.encoder, self.seat, self.vocab = encoder, seat, vocab
        self.cursor = 0
        self.tape = RecordTape()
        with torch.inference_mode():
            self.k, self.v = encoder.bos_kv()  # [1, heads, d_model / heads] each: key 0 of every window
            self.rows = self.k.new_zeros(0, encoder.d_model)

    def read(self, record_log):
        """This decision's RecordMemory (S = 1, one step): tokenize the record
        entries since the last call and embed only their tokens, then window
        the newest memory_events enabled events, as rl.model.arch's
        RecordMemory lays them out: k and v hold BOS and the window's tokens,
        so lo = 0, hi = the window's length and now = the enabled events read."""
        if record_log is None:
            raise RuntimeError("this agent reads the game record: run the game with record_log=[]")
        enc, tape = self.encoder, self.tape
        n_old = tape.n_tokens
        tape.extend(record_log[self.cursor:], self.seat, self.vocab, enc.memory_kinds)
        self.cursor = len(record_log)
        device = self.k.device
        with torch.inference_mode():
            if tape.n_tokens > n_old:
                k, v, rows = enc.memory_rows(enc.embed_record(pad_tapes([tape], device, start=n_old))[0])
                # ponytail: one copy of the cache per decision that brings new tokens (~3 a decision); preallocate
                # with capacity doubling if the gate's timing shows it
                self.k, self.v, self.rows = torch.cat([self.k, k]), torch.cat([self.v, v]), torch.cat([self.rows, rows])
            lo, hi = (int(i) for i in window(tape, tape.n_events, enc.memory_events))
            k, v = (t[:1 + hi] if lo == 0 else torch.cat([t[:1], t[1 + lo:1 + hi]]) for t in (self.k, self.v))

            def grid(n):
                return torch.tensor([[n]], device=device)

            return RecordMemory(k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0), grid(0), grid(hi - lo),
                                grid(tape.n_events), (self.rows[lo:hi].sum(0) / RECORD_SUM_SCALE).view(1, 1, -1))


class AlwaysKeep:
    """Trivial pregame decider: always keeps the opening hand, trains
    nothing. mulligan_bottom is unreachable under keep-always (0 mulligans
    never opens a bottom), so it asserts rather than guess if ever asked."""

    def decide(self, state):
        pend = state.pending_resolution
        assert pend is not None and pend["kind"] == "mulligan_decision", (
            f"AlwaysKeep only handles mulligan_decision; got {pend['kind'] if pend else None!r} "
            "(mulligan_bottom is unreachable under keep-always)"
        )
        return (lambda state=state: game.execute_mulligan_keep(state))


class RandomMulligan:
    """Baseline pregame decider: uniform-random keep/mulligan (respecting the
    London cap) and uniform-random bottom-card choice. Trains nothing -- a
    pure-noise floor to evaluate a trained MulliganNet against. Unlike
    AlwaysKeep, mulligan_bottom is reachable here, so both pending kinds are
    handled. Takes an rng for reproducibility under a seeded caller."""

    def __init__(self, rng):
        self.rng = rng

    def decide(self, state):
        pend = state.pending_resolution
        if pend["kind"] == "mulligan_decision":
            mull_legal = state.mulligans_taken < game.HAND_SIZE_LIMIT
            if mull_legal and self.rng.random() < 0.5:
                return (lambda state=state: game.execute_mulligan_take(state))
            return (lambda state=state: game.execute_mulligan_keep(state))
        name = self.rng.choice(game.bottom_options(state))
        return (lambda state=state, name=name: game.execute_bottom_option(state, name))


class MulliganZeroLands:
    """Baseline pregame decider: mulligans a 0-land hand, keeps anything
    else. Checked fresh at every decision, so a post-mulligan redraw that's
    still 0 lands mulligans again too. Trains nothing -- an opponent-side
    floor that removes the one unambiguous hand-quality mistake, so a game
    the opponent loses reflects the training net's decision quality rather
    than the opponent tanking on an unkeepable hand. Bottom-card choice is
    uniform-random, same as RandomMulligan. Takes an rng for the bottom
    pick."""

    def __init__(self, rng):
        self.rng = rng

    def decide(self, state):
        pend = state.pending_resolution
        if pend["kind"] == "mulligan_decision":
            mull_legal = state.mulligans_taken < game.HAND_SIZE_LIMIT
            no_lands = all(c.card_type.name != "LAND" for c in state.hand)
            if mull_legal and no_lands:
                return (lambda state=state: game.execute_mulligan_take(state))
            return (lambda state=state: game.execute_mulligan_keep(state))
        name = self.rng.choice(game.bottom_options(state))
        return (lambda state=state, name=name: game.execute_bottom_option(state, name))


class SeatAgent:
    """One seat's decision-maker: main policy (DeckNetwork) + pregame decider
    (a MulliganNet, or a simple non-network decider like AlwaysKeep/
    RandomMulligan) + deck_ctx (vocab, fixed_table) + this seat's live
    recurrent state for the game currently being played -- and, when the
    main policy is a memory network, each seat's _RecordCache of the game's
    public record, or for a facts network each seat's FactsTracker (both read
    the record: uses_record), or for a hold network each seat's Hold (which
    reads only the state)."""

    def __init__(self, main, mulligan, deck_ctx):
        self.main = main            # DeckNetwork (None only in decide()'s pregame-only unit tests)
        self.mulligan = mulligan    # MulliganNet, or a simple decider (AlwaysKeep/RandomMulligan)
        self.deck_ctx = deck_ctx
        self.vocab = deck_ctx[0]
        self.hidden = {}            # seat -> that seat's GRU state this game; see reset()
        self.prev_action = {}       # seat -> its own last RECORDED action index this game
        self.prev_pointer = {}      # seat -> (card index, feature row) of the token that action pointed at, or None
        self.record = {}            # seat -> that seat's _RecordCache this game (a memory network only)
        self.facts = {}             # seat -> that seat's FactsTracker this game (a facts network only)
        self.holds = {}             # seat -> that seat's rl.decision.holds.Hold this game (a hold network only)
        # A hold network's own table (the deck's, the two hold rows appended) and the deck's Pass row index; None for
        # every other network, whose decisions use deck_ctx's table as ever.
        self.hold_table = self.hold_pass_row = None
        if main is not None and main.encoder.holds:
            self.hold_table = list(deck_ctx[1]) + list(holds_mod.HOLD_ROWS)
            self.hold_pass_row = holds_mod.pass_index(deck_ctx[1])

    @property
    def uses_record(self):
        """True when the main policy reads the game record: a memory network
        (its record reader) or a facts network (its facts tracker).
        collect_rollout then plays the game with record_log=[] (else None,
        as for every baseline)."""
        return self.main is not None and (self.main.encoder.memory or self.main.encoder.facts)

    def _memory_callable(self, state, seat):
        """A zero-argument callable (a memory network only) that reads
        `seat`'s record, through that seat's cache for this game (created at
        its first call), and returns the decision's RecordMemory; begin()
        calls it after the forced-move return. A record_log of None raises:
        the agent would otherwise play blind."""
        def memory():
            cache = self.record.get(seat)
            if cache is None:
                cache = self.record[seat] = _RecordCache(self.main.encoder, seat, self.vocab)
            return cache.read(state.record_log)
        return memory

    def _with_facts(self, dec, state, seat):
        """dec, with `seat`'s facts appended to its scalar features for a
        facts network (through that seat's tracker for this game, created at
        its first call); dec itself for every other network. A record_log of
        None raises, as for a memory network."""
        if not self.main.encoder.facts:
            return dec
        tracker = self.facts.get(seat)
        if tracker is None:
            tracker = self.facts[seat] = FactsTracker(seat)
        return dec._replace(scalar=dec.scalar + tracker.read(state.record_log, self.vocab))

    def _hold_window(self, state, seat):
        """A hold network's seat (rl.decision.holds): (its Hold's answer at this window, the decision's hold_ctx for
        _build_decision). The answer is None at a decision that isn't priority; at holds.HELD the window is passed with
        nothing built (no legal mask, no token set, no forward), and hold_ctx is None. (None, None) for every other
        network. Creates the seat's Hold at its first priority window."""
        if self.hold_table is None:
            return None, None
        window = None
        if holds_mod.is_priority(state):
            hold = self.holds.get(seat)
            if hold is None:
                hold = self.holds[seat] = holds_mod.Hold()
            window = hold.at_window(state, seat)
            if window == holds_mod.HELD:
                return window, None
        return window, (self.hold_table, self.hold_pass_row, holds_mod.rows(state, seat, window == holds_mod.CHECKIN))

    def _note_choice(self, state, seat, dec, action_idx):
        """A hold network's seat, after a priority decision it was asked (a forced one included): its hold moves
        with the choice (rl.decision.holds.Hold.chose). Every other decision and network: nothing."""
        if self.hold_table is not None and holds_mod.is_priority(state):
            self.holds[seat].chose(dec.fixed_table[action_idx][0] if action_idx < dec.n_fixed else None)

    def reset(self):
        """Clears the recurrent state, the record caches, the facts trackers and the holds. Must be called
        at the start of every game -- collect_rollout's game loop does this.
        Not optional: a SeatAgent is reused across games (LeaguePool caches
        loaded snapshots by path), so without this the GRU would carry one
        game's state into the next, and ppo_update -- which replays every
        episode from a zero state -- would recompute hidden states that never
        occurred; a record cache or a facts tracker would read the new game's
        record from the old game's cursor, and a hold its old step and stack."""
        self.hidden = {}
        self.prev_action = {}
        self.prev_pointer = {}
        self.facts = {}
        self.record = {}
        self.holds = {}

    def decide(self, state, seat, horizon, device, greedy=False):
        """One decision for `seat`: begin(), the one-row forward, complete()."""
        step = self.begin(state, seat, horizon, greedy=greedy)
        if isinstance(step, DecisionResult):
            return step
        return self.complete(step, _forward(self.main, [step], device)[0], greedy=greedy)

    def begin(self, state, seat, horizon, greedy=False):
        """Everything of `seat`'s decision before the main network's forward.
        A pregame decision (the mulligan decider's), a forced move or a hold
        network's held window comes back finished, as a DecisionResult; any
        other as a PendingDecision, the forward's inputs, for complete()."""
        pend = state.pending_resolution
        if pend is not None and pend["kind"] in PREGAME_KINDS:
            # Anything that isn't a real MulliganNet is a simple decider
            # (AlwaysKeep, RandomMulligan, ...) satisfying only the narrower
            # decide(state) contract.
            if not isinstance(self.mulligan, mulligan_mod.MulliganNet):
                return DecisionResult(self.mulligan.decide(state), None, None, is_pass=False)
            # MulliganNet: capture its transition (reward slot filled later
            # by the rollout) via a local sink list.
            sink = []
            executor = mulligan_mod.decide(self.mulligan, self.vocab, state, seat, sink.append, greedy=greedy)
            return DecisionResult(executor, None, sink[0] if sink else None, is_pass=False)
        window, hold_ctx = self._hold_window(state, seat)
        if window == holds_mod.HELD:  # a hold network's held window: nothing built, as a forced move
            return HELD_PASS
        dec = _build_decision(state, seat, self.deck_ctx, horizon, hold_ctx)
        if dec.sole_action is not None:  # forced: no forward, no record read, the recurrent state unchanged
            self._note_choice(state, seat, dec, dec.sole_action)
            return DecisionResult(_executor_for(state, dec.sole_action, dec.fixed_table, dec.identities), None, None,
                                  _is_pass(dec.sole_action, dec.fixed_table))
        # Keyed by seat, not one state per agent: a mirror pairing puts this
        # same object on both seats, and a single shared state would leak
        # seat 0's hidden information into seat 1's conditioning and break
        # ppo_update's per-seat episode replay. The record caches likewise:
        # each seat's holds only that seat's view of the record, and so do
        # the facts trackers.
        record = None
        if self.main.encoder.memory:
            with torch.inference_mode():
                record = self._memory_callable(state, seat)()
        dec = self._with_facts(dec, state, seat)
        return PendingDecision(state, seat, dec, self.hidden.get(seat), self.prev_action.get(seat),
                               self.prev_pointer.get(seat), record)

    def complete(self, step, forward_out, greedy=False):
        """The rest of a PendingDecision, given its forward's output (its row of
        _forward's, whose batch may hold other games' decisions): the choice, the seat's new recurrent state, previous
        action and pointer. Returns the DecisionResult."""
        executor, ppo_entry, is_pass, hidden, action_idx, chosen_pointer = _finish(
            step.state, step.dec, *forward_out, greedy=greedy)
        seat = step.seat
        self.hidden[seat], self.prev_action[seat], self.prev_pointer[seat] = hidden, action_idx, chosen_pointer
        self._note_choice(step.state, seat, step.dec, action_idx)
        if step.record is None:
            return DecisionResult(executor, ppo_entry, None, is_pass)
        tape = self.record[seat].tape  # the forward just read it: the tape now ends at this decision
        return DecisionResult(executor, ppo_entry, None, is_pass, (tape, tape.n_events))
