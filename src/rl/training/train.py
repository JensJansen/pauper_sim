"""Self-play rollout collection for the token/attention architecture -- the
piece that trains a DeckNetwork. GAE/PPO-update math lives in rl.training.ppo;
ProcessPoolExecutor plumbing lives in rl.training.rollout_parallel; both
build on the game loop (collect_rollout) and buffer type (RolloutBuffer)
defined here.

League training (rl.league.league_runner._run_session) drives collect_rollout
via _make_league_pairing/collect_rollout_league, which resamples an
opponent from rl.league.league.LeaguePool every game -- mirror self-play and
cross-deck matchups both fall out of what LeaguePool samples. Each seat
keeps its own recurrent state (SeatAgent keys hidden state by seat): two
seats sharing a net are one policy, never one history.

The per-game GRU state lives on the SeatAgent and is cleared once per game
by the loop below -- load-bearing, since ppo_update replays every episode
from a zero state.

Reward attribution: 0.0 if drl_env._lost(state, seat), else
reward_fn(state, done, horizon), _for_player-flipped at the true end."""

import torch

import drl_env
import game
from rl.model import mulligan as mulligan_mod
from rl.decision.agent import SeatAgent, AlwaysKeep


# Decisions one seat may take within a SINGLE turn before collect_rollout
# treats the priority round as non-progressing and raises -- `horizon`
# bounds turns, not decisions within one, so this is what stops a
# legal-but-non-progressing action from hanging forever. ~80x the largest
# legitimate turn ever measured here (61 decisions across 140 games).
MAX_DECISIONS_PER_TURN = 5000


def _non_progressing_report(state, seat, n_decisions):
    """The message the turn guard raises -- a full diagnostic (attacking
    creatures, eligible blockers, existing block assignments), not just a
    count, since a loop like this is rare and policy-dependent and
    re-catching one can cost hours."""
    pend = state.pending_resolution
    lines = [
        f"non-progressing priority round: {n_decisions} decisions in turn {state.turn_number} "
        f"(limit {MAX_DECISIONS_PER_TURN}). Some action is legal but makes no progress.",
        f"  phase={getattr(state.phase, 'value', state.phase)} "
        f"pending={pend['kind'] if pend else None} seat={seat} active={state.active_idx} "
        f"turn_player={state.turn_player_idx} stack={len(state.stack)} "
        f"battlefield={len(state.battlefield)}",
    ]
    try:  # diagnostics must never mask the failure they describe
        from game.effects.stats import creature_keywords
        from game.effects.combat import creature_block_eligible

        def desc(p):
            kws = ",".join(sorted(creature_keywords(state, p))) or "-"
            return f"{p.card_def.name}(slot {p.slot}, {kws})"

        opp = state.opponent
        lines.append(f"  attackers: {[desc(a) for a in (opp.attackers or ())]}")
        lines.append(f"  eligible_blockers: {[desc(p) for p in state.battlefield if creature_block_eligible(state, p)]}")
        lines.append("  blocked_by: " + str({
            f"{a.card_def.name}#{a.slot}": [f"{b.card_def.name}#{b.slot}" for b in bs]
            for a, bs in (opp.blocked_by or {}).items()}))
    except Exception as exc:  # noqa: BLE001
        lines.append(f"  (combat detail unavailable: {type(exc).__name__}: {exc})")
    return "\n".join(lines)


class RolloutBuffer:
    """Main-policy transitions, one list per field, each seat's episode stored
    contiguously and ending done=True. memory[i] is transition i's (tape, now)
    for a memory network (rl.decision.agent's DecisionResult.memory: every
    step of an episode holds the SAME RecordTape, and now is the count of
    enabled record events that decision had read), else None."""

    def __init__(self):
        self.token_lists, self.scalar, self.mask, self.action, self.logp, self.value, self.reward, self.done = (
            [], [], [], [], [], [], [], [],
        )
        self.memory = []

    def __len__(self):
        return len(self.token_lists)

    def add(self, token_list, scalar, mask, action, logp, value, reward, done, memory=None):
        self.token_lists.append(token_list)
        self.scalar.append(scalar)
        self.mask.append(mask)
        self.action.append(action)
        self.logp.append(logp)
        self.value.append(value)
        self.reward.append(reward)
        self.done.append(done)
        self.memory.append(memory)

    def extend(self, other):
        """Appends every transition from another buffer -- pools both seats
        (mirror self-play) or merges per-game league buffers. A memory
        entry's tape is shared, not copied."""
        for i in range(len(other)):
            self.add(other.token_lists[i], other.scalar[i], other.mask[i], other.action[i],
                     other.logp[i], other.value[i], other.reward[i], other.done[i], memory=other.memory[i])

    def clear(self):
        self.__init__()


def _reward_for(state, seat, reward_fn, horizon, done):
    """Per-seat reward, computed seat-relative (drl_env._for_player flips
    state.active_idx to `seat`) on every call, terminal or not -- lets a
    reward_fn be dense. No external loser gate: reward_fn itself decides win
    vs loss vs no-winner."""
    return drl_env._for_player(state, seat, lambda s: reward_fn(s, done, horizon))


# Per-seat DECISION primitives live in rl.decision.agent -- collect_rollout
# drives them through SeatAgent.decide. _reward_for stays here (attribution).


def _make_on_mana_burn(agents, record, record_as):
    """Builds the on_mana_burn hook game.run_multiplayer_game consults --
    a top-level function so it's unit-testable independent of a full game."""
    def on_mana_burn(state, seat):
        """Answers whether anything was legally castable with the floating
        pool. Checks only fixed-table rows that could have spent
        state.mana_pool (Cast/Activate rows via game.mana.plan_payment) --
        excludes "Play land:" and "Tap " rows, and Pass. Skips the sweep
        for an untracked seat (nobody reads its mana_mistake_burn)."""
        if not record or record_as[seat] is None:
            return True
        fixed_table = agents[seat].deck_ctx[1]
        mask = drl_env._for_player(state, seat, lambda s: drl_env.legal_action_mask(s, fixed_table))
        return any(
            legal and name != "Pass"
            and not name.startswith("Play land:") and not name.startswith("Tap ")
            for legal, (name, _l, _e) in zip(mask, fixed_table)
        )
    return on_mana_burn


def _wants_mana_mistake(reward_fns, record_as):
    """True when at least one tracked seat's reward_fn opts in via
    consumes_mana_mistake=True -- lets collect_rollout skip building the
    on_mana_burn hook when nothing would read the signal."""
    return any(
        record_as[s] is not None and getattr(reward_fns[s], "consumes_mana_mistake", False)
        for s in (0, 1)
    )


def _charge_fns_for(reward_fns):
    """Per-seat charge_single_pip_burn attribute (or None) from
    with_dense_mana_burn_penalty -- same opt-in-attribute pattern as
    _wants_mana_mistake, one level more specific since collect_rollout needs
    to call it."""
    return [getattr(reward_fns[s], "charge_single_pip_burn", None) for s in (0, 1)]


def _wants_single_pip_burn_hook(charge_fns, record_as):
    """True when at least one tracked seat's reward_fn exposes
    charge_single_pip_burn -- lets collect_rollout skip wiring the
    on_single_pip_burn hook otherwise."""
    return any(charge_fns[s] is not None and record_as[s] is not None for s in (0, 1))


def _winner_only_burn_for(reward_fns):
    """Per-seat "does this reward_fn charge mana burn to the winner only"
    flag (with_dense_mana_burn_penalty tags its closure with
    mana_burn_winner_only when refund_on_loss=True). When True,
    collect_rollout defers that seat's per-Tap charges and applies them at
    game end only if it won -- see deferred_charges below."""
    return [bool(getattr(reward_fns[s], "mana_burn_winner_only", False)) for s in (0, 1)]


def _constant_pairing(agents, decklists, reward_fns, record_as):
    """A pairing that yields the SAME layout every game -- mirror, cross-matchup,
    or a fixed A-vs-B matchup. (League resampling is _make_league_pairing.)"""
    def pairing(rng):
        return agents, decklists, reward_fns, record_as
    return pairing


class _GameRun:
    """One game of collect_rollout, from its layout to the terminal flush: the
    agents' reset, the per-seat attribution state, choose_action (the turn
    guard and pool reading in before_decision, the agent's decision, its
    recording in after_decision), the mana-burn hooks with their deferred
    winner-only charges, and finish(), which credits the outcome to the
    buckets. collect_rollout drives it through game.run_multiplayer_game; the
    batched collector (P7) is to drive the same object through
    game.game_coroutine, so this attribution code exists once. Only start()
    draws from the game's rng, after the pairing's own draws."""

    def __init__(self, layout, horizon, device, record, greedy):
        agents, decklists, reward_fns, record_as = layout[:4]
        self.agents, self.decklists, self.reward_fns, self.record_as = agents, decklists, reward_fns, record_as
        # The pairing's optional fifth element (_make_league_pairing's opponent
        # choice), stamped onto this game's state by finish().
        self.choice = layout[4] if len(layout) > 4 else None
        self.horizon, self.device, self.record, self.greedy = horizon, device, record, greedy
        # Clear every agent's recurrent state before the game starts (the
        # ONE place this happens -- LeaguePool hands back the same agent
        # game after game). Deduped by identity since a mirror pairing
        # puts one agent on both seats. Guarded by hasattr since not
        # every agent type defines reset().
        for agent in {id(a): a for a in agents}.values():
            if hasattr(agent, "reset"):
                agent.reset()
        self.game_buffers = [RolloutBuffer(), RolloutBuffer()]  # per-game per-seat, kept contiguous
        self.pending = [None, None]
        self.pending_mem = [None, None]  # pending[seat]'s DecisionResult.memory, recorded beside it
        self.mull_game = [[], []]
        self.charge_fns = _charge_fns_for(reward_fns)
        # Per-seat bookkeeping for charge_single_pip_burn: open_taps
        # holds (buffer_index, pips) for every single-pip Tap recorded
        # since that seat's last phase clear, reset on each clear.
        self.open_taps = [[], []]
        # prev_single_pip_sum: sum(mana_pool_single_pip) at the START of
        # this seat's last choose_action call -- an increase since then
        # can only be that seat's own immediately preceding action.
        self.prev_single_pip_sum = [0, 0]
        # deferred_charges[seat]: (buffer_index, share) for burn charges
        # not yet written, for a winner-only reward_fn -- whole-game
        # scoped (not reset per phase clear), applied or dropped at the
        # terminal flush once the outcome is known.
        self.deferred_charges = [[], []]
        self.winner_only_burn = _winner_only_burn_for(reward_fns)
        # Turn-decision guard state: [turn_number_being_counted, count].
        self.turn_watch = [None, 0]
        self.current_sum = None  # before_decision's pool reading, for after_decision (one decision at a time)
        self.stratify = None     # set by start()

    def start(self, rng, stratify_0land_pct, stratify_7land_pct, event_log):
        """This game's draws from rng after the pairing's, in collect_rollout's
        order -- the starting player, then (only when a stratify rate is set)
        the stratify roll -- and every game.run_multiplayer_game argument
        that isn't the loop's own (rng, choose_action, horizon, combat)."""
        agents, record_as = self.agents, self.record_as
        starting_idx = rng.randint(0, 1)
        # THE RECORD SWITCH: the engine keeps the public game record only
        # when an agent of this game reads it (a memory or facts network's
        # SeatAgent), so a baseline-only game runs with record_log None,
        # exactly as before the record existed. getattr: not every agent
        # type defines uses_record.
        record_log = [] if any(getattr(a, "uses_record", False) for a in agents) else None
        stratify = None
        if stratify_0land_pct > 0.0 or stratify_7land_pct > 0.0:
            recorded_seats = [s for s in (0, 1) if record_as[s] is not None]
            if len(recorded_seats) == 1:
                roll = rng.random()
                if roll < stratify_0land_pct:
                    stratify = (recorded_seats[0], 0)
                elif roll < stratify_0land_pct + stratify_7land_pct:
                    stratify = (recorded_seats[0], 7)
        self.stratify = stratify
        wants_mana_mistake = _wants_mana_mistake(self.reward_fns, record_as)
        wants_single_pip_hook = _wants_single_pip_burn_hook(self.charge_fns, record_as)
        return {
            "decklists": self.decklists, "starting_player_idx": starting_idx, "event_log": event_log,
            "on_mana_burn": _make_on_mana_burn(agents, self.record, record_as) if wants_mana_mistake else None,
            "on_single_pip_burn": self.on_single_pip_burn if wants_single_pip_hook else None,
            "stratify": stratify, "record_log": record_log,
        }

    def before_decision(self, state):
        """The turn guard and the pool reading every decision starts with;
        returns the deciding seat."""
        seat = state.active_idx
        turn_watch = self.turn_watch
        # NON-PROGRESSING-LOOP GUARD: `horizon` bounds turn_number,
        # which doesn't advance inside a priority round, so a
        # legal-but-non-progressing action would otherwise spin
        # forever, growing the buffer until the worker dies. Capping
        # a priority round in the ENGINE would be a real rules
        # deviation, so the guard lives in the harness instead.
        # MAX_DECISIONS_PER_TURN is ~80x the largest legitimate turn
        # ever measured here.
        if state.turn_number != turn_watch[0]:
            turn_watch[0], turn_watch[1] = state.turn_number, 0
        turn_watch[1] += 1
        if turn_watch[1] > MAX_DECISIONS_PER_TURN:
            raise RuntimeError(_non_progressing_report(state, seat, turn_watch[1]))
        self.current_sum = sum(state.players[seat].mana_pool_single_pip.values())
        return seat

    def after_decision(self, state, seat, dr):
        """Records `seat`'s DecisionResult dr; returns what choose_action
        returns (the executor, or None for a pass)."""
        agents, reward_fns, record_as, horizon = self.agents, self.reward_fns, self.record_as, self.horizon
        game_buffers, pending, pending_mem, mull_game = self.game_buffers, self.pending, self.pending_mem, self.mull_game
        open_taps, prev_single_pip_sum, charge_fns = self.open_taps, self.prev_single_pip_sum, self.charge_fns
        current_sum = self.current_sum
        if self.record and record_as[seat] is not None:
            # Mulligan transition: whole-game bandit reward, filled at game end.
            if dr.mull_entry is not None:
                mull_game[seat].append(dr.mull_entry)
            # Main-policy transition: ppo_entry is None for a forced
            # decision or pregame (mulligan-owned) -- record nothing,
            # leaving `pending` for the last real decision's terminal reward.
            if dr.ppo_entry is not None:
                if pending[seat] is not None:
                    reward = _reward_for(state, seat, reward_fns[seat], horizon, False)
                    # pending[seat] (about to be appended) was a
                    # single-pip Tap iff the pool grew since last
                    # look AND the fixed-table label says so.
                    if charge_fns[seat] is not None and current_sum > prev_single_pip_sum[seat]:
                        prev_action_idx = pending[seat][3]
                        fixed_table = agents[seat].deck_ctx[1]
                        if prev_action_idx < len(fixed_table) and fixed_table[prev_action_idx][0].startswith("Tap"):
                            open_taps[seat].append((len(game_buffers[seat]), 1))
                    game_buffers[seat].add(*pending[seat], reward, False, memory=pending_mem[seat])
                pending[seat], pending_mem[seat] = dr.ppo_entry, dr.memory
            prev_single_pip_sum[seat] = current_sum
        return None if dr.is_pass else dr.executor

    def choose_action(self, state):
        """game.run_multiplayer_game's choose_action: the seat's agent decides,
        and the decision is recorded."""
        seat = self.before_decision(state)
        dr = self.agents[seat].decide(state, seat, self.horizon, self.device, greedy=self.greedy)
        return self.after_decision(state, seat, dr)

    def on_single_pip_burn(self, state, seat, amount):
        game_buffers, open_taps, record_as, charge_fns = self.game_buffers, self.open_taps, self.record_as, self.charge_fns
        deferred_charges, winner_only_burn = self.deferred_charges, self.winner_only_burn
        taps, open_taps[seat] = open_taps[seat], []
        if charge_fns[seat] is None or record_as[seat] is None or not taps:
            return
        # charge_single_pip_burn reads/mutates PlayerState fields for
        # `amount` (already applied by _empty_mana_pools). Called
        # even when this burn is 0 so credited/charged_total stay in sync.
        charge = charge_fns[seat](state.players[seat])
        if charge <= 0:
            return
        total_pips = sum(pips for _, pips in taps)
        distributed = 0.0
        for k, (idx, pips) in enumerate(taps):
            # last tap absorbs the rounding remainder so shares sum to
            # EXACTLY `charge`, never more.
            share = charge - distributed if k == len(taps) - 1 else charge * pips / total_pips
            # Winner-only seats bank the share instead of spending it now.
            if winner_only_burn[seat]:
                deferred_charges[seat].append((idx, share))
            else:
                game_buffers[seat].reward[idx] -= share
            distributed += share

    def finish(self, state, on_game_end, game_logs, event_log, buffers_by_deck, mull_by_deck):
        """After the game: the state's stamps and game_over event, on_game_end,
        the event log, then (record=True) each recorded seat's terminal flush
        into its bucket."""
        record_as, reward_fns, horizon = self.record_as, self.reward_fns, self.horizon
        game_buffers, pending, pending_mem, mull_game = self.game_buffers, self.pending, self.pending_mem, self.mull_game
        deferred_charges = self.deferred_charges
        # TRAINING-ONLY bookkeeping stamped onto state (like on_mana_burn),
        # read by on_game_end without widening its call signature:
        # mulligan_stratified lets collect_rollout_league exclude a
        # stratified game's outcome from PFSP's opponent-difficulty signal,
        # and pairing_choice is the pairing's choice for THIS game (None when
        # it gives none), which an interleaving collector must credit to it.
        state.mulligan_stratified = self.stratify is not None
        state.pairing_choice = self.choice
        # The engine's own win-check sets state.winner/state.turn_won/state.is_draw
        # with no log_event of its own -- log it here (the same choke
        # point every other state change uses) so a consumer of
        # game_logs never has to reconstruct the outcome by replaying
        # deltas. mana_burnt_total*/single_pip are whole-game cumulative
        # diagnostics, seat-indexed.
        state.log_event(
            "game_over", winner=state.winner, turn_won=state.turn_won, drawn=state.is_draw,
            mana_burnt_total=[p.mana_burnt_total for p in state.players],
            mana_burnt_total_single_pip=[p.mana_burnt_total_single_pip for p in state.players],
        )
        if on_game_end is not None:
            on_game_end(state)
        if game_logs is not None:
            game_logs.append(event_log)
        if self.record:
            for seat in (0, 1):
                bucket = record_as[seat]
                if bucket is None:
                    continue
                if pending[seat] is not None:  # terminal flush for this seat's last real decision
                    reward = _reward_for(state, seat, reward_fns[seat], horizon, True)
                    game_buffers[seat].add(*pending[seat], reward, True, memory=pending_mem[seat])
                # Winner-only mana burn: spend this seat's banked
                # charges iff it won; on a loss they're simply dropped
                # (bit-for-bit identical to burning nothing -- a
                # terminal refund would not be, see
                # with_dense_mana_burn_penalty's docstring). Ordered
                # after the terminal add (index must exist) and before
                # the extend below (which copies values, not references).
                if deferred_charges[seat] and state.winner == seat:
                    for idx, share in deferred_charges[seat]:
                        game_buffers[seat].reward[idx] -= share
                if len(game_buffers[seat]):  # append this seat's whole (contiguous) trajectory to its bucket
                    buffers_by_deck.setdefault(bucket, RolloutBuffer()).extend(game_buffers[seat])
                if mull_game[seat]:  # attribute the game's outcome to this seat's mulligan picks (bandit)
                    r = mulligan_mod.mulligan_reward(state.winner == seat)
                    for entry in mull_game[seat]:
                        entry[5] = r
                    mull_by_deck.setdefault(bucket, []).extend(mull_game[seat])


def collect_rollout(pairing, n_games, horizon, rng, device="cpu", record=True, greedy=False, game_logs=None,
                     on_game_end=None, stratify_0land_pct=0.0, stratify_7land_pct=0.0):
    """The ONE game loop. Plays n_games real self-play games
    (game.run_multiplayer_game); a per-game `pairing(rng)` supplies that
    game's layout, and the SeatAgents it returns own the mulligan-vs-policy
    dispatch. This function owns only ATTRIBUTION (bandit mulligan reward +
    per-decision terminal-flush PPO reward) and bucketing, both in _GameRun.

    pairing(rng) -> (agents, decklists, reward_fns, record_as[, choice]):
      agents[seat]      -- SeatAgent making seat `seat`'s decisions
      decklists[seat]   -- that seat's decklist (for run_multiplayer_game)
      reward_fns[seat]  -- that seat's reward_fn (may be None when record=False)
      record_as[seat]   -- the deck-name bucket to record this seat's
                           transitions into, or None for a frozen-snapshot /
                           off-policy opponent, or eval.
      choice            -- optional: what the pairing chose for this game
                           (_make_league_pairing's opponent), stamped onto
                           the game's state as state.pairing_choice before
                           on_game_end; None when the pairing gives none.

    record=False -> pure play (eval / log generation), buffers nothing.
    greedy=True -> deterministic argmax (eval). game_logs: optional list,
    one engine event_log appended per game. on_game_end: optional
    on_game_end(state) callback, fired once per game right after it ends.
    This function stays pairing-agnostic (no knowledge of leagues/pools) --
    the league-specific use (LeaguePool PFSP stat updates) is wired in by
    the caller.

    stratify_0land_pct=0.0, stratify_7land_pct=0.0 (both default, no extra
    rng draw when both are 0.0): a TRAINING-ONLY knob that, with the given
    per-game probability, forces the single recorded seat's opening hand to
    0 or 7 lands (game.state.build_shuffled_library's force_land_count).
    Mutually exclusive per game. Exists because both tails are naturally
    rare -- a flooded 7-land hand occurs on the order of 0.001% of natural
    deals, so without forcing it, a batch essentially never contains one for
    the net to learn hand quality isn't monotonic in land count. Left
    unstratified if more than one seat (or zero) is recorded.

    Returns (buffers_by_deck, mull_by_deck, games_played): dicts keyed by
    the deck-name buckets from record_as. A mirror routes both seats to one
    bucket; a live cross-deck opponent routes its own seat to its own
    bucket. Each seat's trajectory is appended to its bucket contiguously
    and ends done=True, so GAE never bootstraps across a trajectory
    boundary.

    Dense mana-burn charges (with_dense_mana_burn_penalty) are normally
    written into the buffer as they happen. For a WINNER-ONLY seat
    (refund_on_loss=True) they are instead deferred for the whole game and
    applied at the terminal flush only if that seat won -- see
    _GameRun's deferred_charges.

    The game record: a game runs with the engine's public record on
    (record_log=[]) iff one of its agents reads it (SeatAgent.uses_record, a
    memory or facts network), else with record_log None, exactly as before the record
    existed. A memory network's transitions carry their DecisionResult.memory
    (tape, now) in the buffer's memory list, kept in pending_mem beside
    pending until the transition is added; every other transition carries
    None."""
    buffers_by_deck = {}   # bucket -> RolloutBuffer (main PPO transitions)
    mull_by_deck = {}      # bucket -> list of mulligan transitions (bandit)
    games_played = 0

    # Batch-of-1 inference: torch's intra-op threading is pure overhead here
    # (~1.66x measured). Forced to 1 thread for the game loop; restored after.
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for _ in range(n_games):
            run = _GameRun(pairing(rng), horizon, device, record, greedy)
            event_log = [] if game_logs is not None else None
            setup = run.start(rng, stratify_0land_pct, stratify_7land_pct, event_log)
            state = game.run_multiplayer_game(rng=rng, choose_action=run.choose_action, horizon=horizon,
                                              combat_enabled=True, **setup)
            run.finish(state, on_game_end, game_logs, event_log, buffers_by_deck, mull_by_deck)
            games_played += 1
    finally:
        torch.set_num_threads(prev_threads)
    return buffers_by_deck, mull_by_deck, games_played


def collect_rollout_league(training_deck_name, live_nets, mulligan_nets, deck_ctxs, decklists_by_name,
                            pool, reward_fn, horizon, n_games, rng, device="cpu", record=True, game_logs=None,
                            checkpoint_rate=0.0, pfsp=True, stratify_0land_pct=0.0, in_flight=1):
    """League collection: builds a pairing that resamples the opponent from
    `pool` before every game, then runs collect_rollout (in_flight=1, the
    default: one game at a time) or, with in_flight > 1, training's batched
    collector rl.training.batched.collect_rollout_batched with that many
    games in flight (P7; per-game random streams, so the same rng plays
    different games than collect_rollout does, from the same distribution;
    game_logs is refused there: a logged run plays one game at a time). Returns
    (buffers_by_deck, mull_by_deck, games_played, outcomes) keyed by deck
    name -- the training deck's bucket, plus (for a game whose opponent was
    another deck's current live net) that deck's own bucket. A frozen-
    snapshot opponent is off-policy and records nothing.

    outcomes: one (opponent_deck_name, snapshot_id_or_None, training_deck_won,
    was_stratified) tuple per game that reached a winner, for the caller to
    feed into pool.record_outcome -- a horizon-timeout game is excluded
    rather than counted as a loss. The opponent and the training seat are
    read from the game's own state.pairing_choice (see collect_rollout), so
    each game is credited to the opponent it played. was_stratified (from
    state.mulligan_stratified, see collect_rollout) is True iff this game's
    training seat had its opening hand forced -- the caller (
    rl.league.league_runner._run_session) must skip record_outcome for
    those, or a forced-bad-hand loss permanently biases PFSP's
    opponent-difficulty estimate for whatever opponent happened to be
    sampled, unrelated to that opponent's real difficulty. Neither this
    function nor its parallel-worker twin write to `pool` themselves; only
    the one authoritative pool object (rl.league.league_runner._run_session)
    gets updated, after collection.

    live_nets / mulligan_nets / deck_ctxs / decklists_by_name: dicts keyed
    by deck name over the whole roster. mulligan_nets=None -> every seat
    uses AlwaysKeep. checkpoint_rate, pfsp: forwarded to
    _make_league_pairing/pool.sample_opponent verbatim. stratify_0land_pct:
    forwarded to collect_rollout verbatim -- only ever takes effect when the
    opponent this game is a frozen snapshot (the one case where exactly one
    seat is recorded), see collect_rollout's own docstring."""
    outcomes = []
    pairing = _make_league_pairing(training_deck_name, live_nets, mulligan_nets, deck_ctxs,
                                    decklists_by_name, pool, reward_fn, checkpoint_rate=checkpoint_rate, pfsp=pfsp)

    def on_game_end(state):
        if state.winner is None:  # horizon timeout or a draw, nobody won -- exclude, don't count as a loss
            return
        choice = state.pairing_choice
        opp_name = choice["opponent_deck_name"]
        snapshot_path = choice["snapshot_path"]
        training_seat = choice["training_seat"]
        snap_id = None
        if snapshot_path is not None:
            snap_id = next((sid for sid, path in pool.snapshots[opp_name] if path == snapshot_path), None)
        outcomes.append((opp_name, snap_id, state.winner == training_seat, state.mulligan_stratified))

    if in_flight == 1:
        buffers_by_deck, mull_by_deck, played = collect_rollout(
            pairing, n_games, horizon, rng, device=device, record=record, game_logs=game_logs, on_game_end=on_game_end,
            stratify_0land_pct=stratify_0land_pct)
    else:
        if game_logs is not None:
            raise ValueError("event logging needs one game at a time: in_flight=1")
        from rl.training.batched import collect_rollout_batched  # here: batched imports this module
        buffers_by_deck, mull_by_deck, played = collect_rollout_batched(
            pairing, n_games, horizon, rng, in_flight, device=device, record=record, on_game_end=on_game_end,
            stratify_0land_pct=stratify_0land_pct)
    return buffers_by_deck, mull_by_deck, played, outcomes


def _make_league_pairing(training_deck_name, live_nets, mulligan_nets, deck_ctxs, decklists_by_name, pool, reward_fn,
                          checkpoint_rate=0.0, pfsp=True):
    """Builds a pairing closure: samples one opponent per game, randomizes
    which seat the training deck takes, wraps each side as a SeatAgent, and
    sets record_as -- the training deck's name for its seat; the
    opponent's name only if it's a mirror or another deck's live net
    (salvage); None for a frozen snapshot (off-policy).

    checkpoint_rate, pfsp: forwarded to pool.sample_opponent verbatim.

    Each call returns collect_rollout's layout plus its fifth element, the
    game's choice {'opponent_deck_name', 'snapshot_path', 'training_seat'},
    a new dict per game, which collect_rollout stamps onto that game's state
    as state.pairing_choice (collect_rollout_league's on_game_end reads it:
    which opponent the game was against, whatever other game is in flight)."""
    training_net = live_nets[training_deck_name]
    training_ctx = deck_ctxs[training_deck_name]
    training_decklist = decklists_by_name[training_deck_name]

    def _mull(name):
        return mulligan_nets[name] if mulligan_nets is not None else AlwaysKeep()

    def pairing(rng):
        opp_name, snapshot_path = pool.sample_opponent(training_deck_name, rng, checkpoint_rate=checkpoint_rate, pfsp=pfsp)
        is_self = snapshot_path is None and opp_name == training_deck_name
        opp_is_live = snapshot_path is None and not is_self  # another deck's current net -> salvageable

        train_agent = SeatAgent(training_net, _mull(training_deck_name), training_ctx)
        if is_self:
            opp_agent = train_agent  # true mirror: same net + mulligan on both seats
        elif snapshot_path is None:
            opp_agent = SeatAgent(live_nets[opp_name], _mull(opp_name), deck_ctxs[opp_name])
        else:
            # A frozen snapshot loads as a whole frozen SeatAgent (deck +
            # its era-matched mulligan/encoder).
            opp_agent = pool.load_snapshot_agent(snapshot_path, deck_ctxs[opp_name])

        training_seat = rng.randint(0, 1)  # randomized so the training net isn't always seat 0/1
        opp_seat = 1 - training_seat
        agents = [None, None]
        decklists = [None, None]
        reward_fns = [None, None]
        record_as = [None, None]
        agents[training_seat], agents[opp_seat] = train_agent, opp_agent
        decklists[training_seat], decklists[opp_seat] = training_decklist, decklists_by_name[opp_name]
        reward_fns[training_seat] = reward_fns[opp_seat] = reward_fn
        record_as[training_seat] = training_deck_name
        if is_self:
            record_as[opp_seat] = training_deck_name  # mirror -> both seats pooled into the training bucket
        elif opp_is_live:
            record_as[opp_seat] = opp_name             # another deck's live net -> salvage under its own name
        # else: frozen snapshot -> record_as[opp_seat] stays None (off-policy)
        choice = {"opponent_deck_name": opp_name, "snapshot_path": snapshot_path, "training_seat": training_seat}
        return agents, decklists, reward_fns, record_as, choice

    return pairing


def batch_size_for_iteration(cumulative_games, horizon_games=50_000, start=4, cap=16, n_steps=6):
    """Minibatch size for this point in the run, in EPISODES (see
    rl.training.ppo.ppo_update). Small, granular minibatches early in
    training, doubling toward `cap` as training progresses -- more frequent,
    noisier steps while the policy is far from converged, larger smoother
    steps as it approaches it. n_steps doublings spread evenly across the
    run (a step schedule, not continuous growth).

    Tracked against CUMULATIVE games/deck (progress.json's
    cumulative_games_per_deck), not a session-local iteration count, since a
    real run spans many separate process invocations."""
    if horizon_games <= 0:
        return cap
    progress = min(1.0, cumulative_games / horizon_games)
    doublings = int(progress * n_steps)
    return min(start * (2 ** doublings), cap)


def ent_coef_schedule(cumulative_games, start=0.02, floor=0.005, horizon_games=50_000):
    """PPO entropy-bonus coefficient, linearly annealed from `start` down to
    `floor` over `horizon_games` cumulative games/deck, then held at
    `floor` -- replaces a fixed ent_coef for the whole life of a run, since a
    policy that locks in low entropy early has no exploratory margin left to
    adapt when the self-play opponent pool later shifts.

    start/floor/horizon_games are first estimates, not swept.
    horizon_games matches batch_size_for_iteration's own."""
    if horizon_games <= 0:
        return floor
    progress = min(1.0, cumulative_games / horizon_games)
    return start + (floor - start) * progress
