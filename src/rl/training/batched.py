"""Training's collection with several games in flight (P7, docs/experiments/2026-12-27_p7_throughput.md): the batched
twin of rl.training.train.collect_rollout, used only by training's collection (collect_rollout_league with
in_flight > 1). Every other path plays one game at a time through collect_rollout.

Up to `in_flight` games advance through game.game_coroutine at once. A game runs until one of its seats needs a
main-network forward; its pregame and forced decisions are taken on the way, as SeatAgent.decide takes them. When
every live game is waiting, the waiting decisions are grouped by network and each group gets one forward
(rl.decision.agent._forward over its rows), then each game completes its decision and runs on. The attribution is
collect_rollout's own: each game is a train._GameRun, and games are finished in game order, so the buckets come out
laid out as collect_rollout lays them out.

What makes a game here the game played alone (tests/component/agent_pipeline/test_batched.py):
- its own random streams: two seeds per game, all drawn from `rng` up front, one for a random.Random (the pairing,
  the seats, the starting player, the shuffles, the engine) and one for torch's generator, whose state is swapped in
  around everything the game does (its policy and mulligan samples) and out again. Seeded the same way, the
  sequential path plays the same game: torch.manual_seed(the torch seed), then collect_rollout(pairing, 1, horizon,
  random.Random(the game seed), ...);
- its own SeatAgent objects over the shared networks: a copy of each distinct agent of its layout (a mirror's one
  agent stays one agent for both seats), since an agent holds per-seat recurrent state and record caches and a pairing
  can hand back the same agent object game after game (a frozen snapshot from LeaguePool's cache, a constant
  pairing's agents): the plan's hazard 1;
- its own pairing choice, stamped onto its own state by _GameRun.finish (hazard 2).
The one difference allowed is rounding: a forward over several rows rounds differently from a batch of one (logits
within ALLOWANCE, the owner's), so a choice at a near tie can come out differently. Event logging is refused: a
logged run uses collect_rollout."""
import copy
import random

import torch

import game
from rl.decision.agent import DecisionResult, SeatAgent, _forward
from rl.training.train import _GameRun

# The owner's rounding allowance for batched inference (2026-12-27; docs/experiments/2026-12-27_p7_throughput.md,
# "The equivalence allowance"): logits, values, log-probabilities and recurrent states may differ from a batch of one by
# at most this much, absolutely; tokens, scalars, masks, actions, rewards and done flags not at all. Measured worst case
# 4.8e-6 (logits, batches of 16, this machine, torch 2.11.0). If another CPU or torch build moves it past this, it is
# re-measured and brought back to the owner, never widened here.
ALLOWANCE = 1e-5


class _Game:
    """One game in flight: its _GameRun, state and coroutine, its torch generator state while it is swapped out, and
    the decision it waits on (the seat, its agent, the PendingDecision), or step None."""
    __slots__ = ("index", "run", "state", "gen", "torch_state", "seat", "agent", "step")


def _own_agents(agents):
    """Per-game SeatAgents over the shared networks: a copy of each distinct agent, reset, so no two games in flight
    share recurrent state or record caches; an agent on both seats (a mirror) stays one agent. Only a plain SeatAgent
    is accepted: a subclass that overrides decide() would be bypassed by begin()/complete(). The copy shares its
    networks and mulligan decider. ponytail: MulliganNet and AlwaysKeep hold no per-game state; RandomMulligan's rng
    would be shared across games in flight (training never uses it); copy the decider if one ever holds state."""
    copies, out = {}, []
    for a in agents:
        if id(a) not in copies:
            if not isinstance(a, SeatAgent) or type(a).decide is not SeatAgent.decide:
                raise TypeError(f"the batched collector plays SeatAgents only, got {type(a).__name__}")
            c = copy.copy(a)
            c.reset()  # rebinds the copy's per-seat dicts: the original's are untouched
            copies[id(a)] = c
        out.append(copies[id(a)])
    return out


def _advance(g, action, horizon, greedy):
    """Runs game g on from `action` (the answer to the decision it waited on; None starts it) to the next decision that
    needs a forward (sets g.seat, g.agent and g.step; returns False) or to its end (returns True)."""
    run = g.run
    while True:
        try:
            req = g.gen.send(action)
        except StopIteration:
            g.step = None
            return True
        seat = run.before_decision(req)
        agent = run.agents[seat]
        step = agent.begin(req, seat, horizon, greedy=greedy)
        if isinstance(step, DecisionResult):  # pregame or forced: taken here, no forward
            action = run.after_decision(req, seat, step)
            continue
        g.seat, g.agent, g.step = seat, agent, step
        return False


def _start(index, seeds, pairing, horizon, device, record, greedy, stratify_0land_pct, stratify_7land_pct):
    """Game `index` set up and run to its first forward (or its end): the pairing, the game's own agents, _GameRun.start,
    then game.run_multiplayer_game's own setup (new_multiplayer_game_state and the two hooks) with its coroutine driven
    here. Returns (the _Game, ended)."""
    game_seed, torch_seed = seeds[index]
    rng = random.Random(game_seed)
    g = _Game()
    g.index, g.seat, g.agent, g.step = index, None, None, None
    torch.set_rng_state(torch.Generator().manual_seed(torch_seed).get_state())
    agents, *rest = pairing(rng)
    g.run = _GameRun((_own_agents(agents), *rest), horizon, device, record, greedy)
    setup = g.run.start(rng, stratify_0land_pct, stratify_7land_pct, None)
    state = game.new_multiplayer_game_state(setup["decklists"], setup["starting_player_idx"], rng, event_log=None,
                                            stratify=setup["stratify"], record_log=setup["record_log"])
    state.on_mana_burn = setup["on_mana_burn"]
    state.on_single_pip_burn = setup["on_single_pip_burn"]
    g.state = state
    g.gen = game.game_coroutine(state, horizon=horizon, combat_enabled=True)
    ended = _advance(g, None, horizon, greedy)
    g.torch_state = torch.get_rng_state()
    return g, ended


def collect_rollout_batched(pairing, n_games, horizon, rng, in_flight, device="cpu", record=True, greedy=False,
                            on_game_end=None, stratify_0land_pct=0.0, stratify_7land_pct=0.0, shadow=None):
    """collect_rollout's contract (its pairing, attribution, stratify and return value: (buffers_by_deck,
    mull_by_deck, games_played)) with up to `in_flight` games in flight; module docstring. on_game_end fires once per
    game, in game order. The global torch generator's state is put back on return.

    shadow: None, or a Shadow, which checks every batched forward against the batch-of-1 forward (G4)."""
    if in_flight < 1:
        raise ValueError(f"in_flight must be at least 1, got {in_flight}")
    buffers_by_deck, mull_by_deck = {}, {}
    seeds = [(rng.getrandbits(63), rng.getrandbits(63)) for _ in range(n_games)]
    prev_threads = torch.get_num_threads()
    outer_state = torch.get_rng_state()
    torch.set_num_threads(1)  # as collect_rollout: a worker process is the unit of parallelism
    try:
        upcoming = list(range(n_games - 1, -1, -1))  # pop() gives the next game
        live, ended, emit = [], {}, 0
        while upcoming or live:
            while upcoming and len(live) < in_flight:
                g, done = _start(upcoming.pop(), seeds, pairing, horizon, device, record, greedy,
                                 stratify_0land_pct, stratify_7land_pct)
                if done:
                    ended[g.index] = g
                else:
                    live.append(g)
            groups = {}  # id(network) -> its waiting games, in live order
            for g in live:
                groups.setdefault(id(g.agent.main), []).append(g)
            live = []
            for waiting in groups.values():
                net = waiting[0].agent.main
                steps = [g.step for g in waiting]
                outs = _forward(net, steps, device)
                if shadow is not None:
                    shadow.check(net, steps, outs, device)
                for g, out in zip(waiting, outs):
                    torch.set_rng_state(g.torch_state)
                    dr = g.agent.complete(g.step, out, greedy=greedy)
                    done = _advance(g, g.run.after_decision(g.state, g.seat, dr), horizon, greedy)
                    g.torch_state = torch.get_rng_state()
                    if done:
                        ended[g.index] = g
                    else:
                        live.append(g)
            while emit in ended:  # finish in game order, so the buckets are laid out as collect_rollout's
                g = ended.pop(emit)
                g.run.finish(g.state, on_game_end, None, None, buffers_by_deck, mull_by_deck)
                emit += 1
    finally:
        torch.set_num_threads(prev_threads)
        torch.set_rng_state(outer_state)
    return buffers_by_deck, mull_by_deck, n_games


class Shadow:
    """G4's shadow mode: every row of every batched forward is recomputed through the batch-of-1 forward, from the same
    PendingDecision, and compared. Its mask must be equal and its logits (over the legal actions), value and next
    hidden state within `tol`; its greedy choice must be the same unless the batch-of-1 logits' top two are within
    `tol` (a near tie, counted). `problems` lists the first violations; `ok` is True while there are none."""

    def __init__(self, tol=ALLOWANCE, keep=20):
        self.tol, self.keep = tol, keep
        self.rows = self.batched_rows = self.near_ties = 0
        self.max_logit = self.max_value = self.max_hidden = 0.0
        self.problems, self.n_problems = [], 0

    @property
    def ok(self):
        return self.n_problems == 0

    def _problem(self, msg):
        self.n_problems += 1
        if len(self.problems) < self.keep:
            self.problems.append(msg)

    def check(self, net, steps, outs, device):
        for i, (step, out) in enumerate(zip(steps, outs)):
            (logits, value, hidden, mask), (r_logits, r_value, r_hidden, r_mask) = out, _forward(net, [step], device)[0]
            self.rows += 1
            self.batched_rows += len(steps) > 1
            if mask.shape != r_mask.shape or not torch.equal(mask, r_mask):
                self._problem(f"row {i} of {len(steps)}: the mask differs from the batch-of-1 mask")
                continue
            legal = r_mask[0]
            d_logit = (logits[0, legal] - r_logits[0, legal]).abs().max().item()
            d_value = (value - r_value).abs().max().item()
            d_hidden = (hidden - r_hidden).abs().max().item()
            self.max_logit, self.max_value = max(self.max_logit, d_logit), max(self.max_value, d_value)
            self.max_hidden = max(self.max_hidden, d_hidden)
            if max(d_logit, d_value, d_hidden) > self.tol:
                self._problem(f"row {i} of {len(steps)}: logits {d_logit:.2e}, value {d_value:.2e}, "
                              f"hidden {d_hidden:.2e} from the batch-of-1 forward")
            if int(logits[0].argmax()) != int(r_logits[0].argmax()):
                top = r_logits[0, legal].topk(min(2, int(legal.sum())))
                gap = float(top.values[0] - top.values[1]) if top.values.numel() == 2 else float("inf")
                if gap <= self.tol:
                    self.near_ties += 1
                else:
                    self._problem(f"row {i} of {len(steps)}: the greedy choice differs, top-two gap {gap:.2e}")

    def summary(self):
        return {"rows": self.rows, "batched_rows": self.batched_rows, "max_logit_diff": self.max_logit,
                "max_value_diff": self.max_value, "max_hidden_diff": self.max_hidden, "near_ties": self.near_ties,
                "problems": self.n_problems, "first_problems": self.problems}
