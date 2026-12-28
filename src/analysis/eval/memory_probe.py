"""The memory probes of the memory arm (docs/PLAN.md section 4 item 1): do the arm's networks decode what only the game
record holds better than the baselines' networks do?

  python analysis/eval/memory_probe.py --arms small_v2_mem,small_v2_mem_b --baselines small_v2,small_v2_b \\
      --ids 257,258,259 [--games 300] [--workers 6] [--stage play|fit|all] [--layer gru_out|trunk_out] \
      [--out ../logs/memory_probe.json]

Run from src/. --stage play plays, labels and replays the games and writes one .npz per chunk of games into the
directory named like --out without its suffix (../logs/memory_probe/); --stage fit reads them back, fits the
regressions and writes the per-network metrics, the intervals and the verdict to --out; all (the default) does both.
--layer picks the vector the regressions read: gru_out (the default, the registered protocol) or trunk_out, the GRU's
input from the trunk (an unregistered floor, owner 2026-12-27: the decision alone, no recurrence; a baseline's sees
only the board, an arm's the board and the record summary), whose verdict goes to --out with _trunk_out before the
suffix. Chunk files from before trunk_out was saved hold only gru_out.
Play uses every worker: keep it off a training window.

THE REGISTERED PROTOCOL (docs/PLAN.md section 4 item 1, verbatim):

     - **Memory probes, registered 2026-12-25 before any result.** In arm-by-baseline games at ids 257 to 259, played
       as for S, all four networks of a seat's deck (both arm runs, both baselines) are run at every decision of that
       seat, so each is probed on the same decisions. A logistic regression (L2 strength by cross-validation, a 70/30
       split by game) reads the GRU output, the vector every head reads. The targets, each held only by the record:
       - revealed hand cards: for each name that entered the opponent's hand in view, is it still there (AUROC);
       - the top card after Brainstorm (`dmir_terror`): the card the seat put on top, while it stays there
         (accuracy);
       - the opponent's casts: which names it cast in its last turn, read during the seat's own turn (mean AUROC).
       The arm decodes a target better when its mean minus the baselines' has a 95% bootstrap interval over games
       above zero, and worse when below. The record is credited if the arm decodes at least two targets better and
       none worse. Details, registered the same day:
       - revealed hand cards are judged by name (a card of that name is in the hand);
       - the AUROC is pooled for revealed hand cards and averaged per name for the casts, with one regression per
         deck, pooled over decks;
       - a name counts only with at least 20 examples of each class in training and 5 in test, the same names for
         all four networks;
       - the Brainstorm target includes the second card put back, once it reaches the top;
       - the L2 strength runs from 1e-3 to 1e2, chosen by 5-fold cross-validation grouped by game, on log-loss;
       - the interval comes from 2,000 bootstrap resamples of the test games.

IMPLEMENTATION (the memory arm's design, approved by the owner on 2026-12-25, then what it left open):

Play. S's own games: compare_arms' matchups (deck d of arm A on seat 0 against deck d of baseline B, at the same
snapshot id), play_matchups' chunks of CHUNK_GAMES games on matchup_seed(0, d, d, chunk), greedy, the league
HORIZON, plain SeatAgents. collect_rollout runs with record=True and a side-effect-free terminal reward
(flat_win_loss_reward: no mana-burn hooks), so the play is the same as compare_arms' record=False play (the test pins
it record for record). The arm's memory network turns the game record on (collect_rollout's switch). A decide wrapper
notes len(state.record_log) at each real decision; each game keeps its omniscient record. _play is this step, with the
labels and the rebuilt tapes; record_trace.py plays the same games through it.

Replay. Each seat-episode (deck d, id i) is replayed teacher-forced through all four deck-d networks at id i:
unit_health.replay_activations, which restarts the GRU per episode and takes prev_action and prev_pointer from the
stored actions. A memory network reads the seat's own record tape, built from the omniscient record exactly as its
agent's cache builds it (record_tokens.RecordTape.extend: game.record.seat_view, then tokenize, over its memory_kinds;
checked against the acting arm network's own tapes), so the acting network's replay equals its live forward. Kept:
the GRU output h (gru_out, its 128 units in float16) at the decisions that carry an example, the GRU's input from the
trunk at the same rows (trunk_out, 128 units, float16; read only by --layer trunk_out), and the labels.

Labels, pure functions of the omniscient record prefix at a decision (_Tracker; tested on hand-built records):
- revealed_hand (T1): the names n of every move into the opponent's hand this seat saw (seat_view(e, seat)["card"] ==
  n); label: a card named n is in the opponent's hand now. Hands are rebuilt from the omniscient record: + a move to
  a hand, - a move from one, - a cast from one (a cast is recorded without a move).
- brainstorm_top (T2): the seat's known library prefix, from the omniscient positions: insert at to_pos when within
  the prefix or just below it, delete at from_pos when within it, leave it on a move to or from the bottom, and clear
  it on its shuffle or on a library move with no position (a search, a mulligan, the cards a scry keeps on top: which
  went where is hidden), then insert as above. Entries placed with reason put_on_top (only Brainstorm's
  begin_put_on_top_from_hand) are marked. Example: the top entry is marked; label: its name. Any deck that put a card
  on top would give examples; in the 4-deck league only dmir_terror plays Brainstorm.
  One choice the approved design did not state: game.record stores a move of several cards (a draw of 3, a mill of 2) as one
  event per card with positions before the whole move, the next card one below, and marks no group, so a run of
  moves with the same owner, zones, reason, turn and phase whose int positions rise by one is read as one move: its
  k-th card leaves from from_pos - k of the prefix as it stands (_continues). Read one at a time, Thought Scour
  milling the two cards Brainstorm put back would leave the second one on top.
- opponent_casts (T3): at the seat's own-turn decisions (the turn player of the latest recorded event), once the
  opponent has had a turn: for each nonland name of the opponent's decklist, did the opponent cast it (cast events,
  copy False, by the opponent) in the opponent's most recent turn.

Fit (per network run, deck and target, the three ids pooled: each game is read by the four networks of its id).
- The split, by deal: a game is train when the blake2b hash of its deal (deck, chunk, game) falls under TRAIN_SHARE
  (so about 70/30, the same for all four networks), and the 5 CV folds come from a second hash of the deal, inside
  train. matchup_seed ignores the id and the pairing, so a deal's 12 games (4 pairings x 3 ids) start from one seed:
  game 0 of a chunk always deals alike, a later one while the chunk's earlier games drew from the RNG alike. Every
  game of a deal falls on one side, which keeps identical openings out of both (the coordinator, for the owner,
  2026-12-26). The bootstrap still resamples test games.
- Features: h, standardized with the mean and standard deviation of that target's train rows.
- Logistic regression in torch by L-BFGS, scikit-learn's convention: minimize 1/2 |w|^2 + C * the summed log-loss,
  the intercept unpenalized; C in C_GRID (1e-3 to 1e2 by decades), chosen by the least 5-fold CV log-loss.
  revealed_hand and opponent_casts: one binary model per (deck, name), fitted jointly per (C, fold), so each name
  gets its own C; brainstorm_top: one multinomial model per deck over the names, one C.
- Names: a (deck, name) counts with at least MIN_TRAIN examples of each class in train and MIN_TEST in test
  (example counts, so the same names for all four networks). For the multinomial brainstorm_top a class is a name,
  kept with MIN_TRAIN train and MIN_TEST test examples; the others' examples are dropped; it needs two classes.
- Metrics on test: revealed_hand, the AUROC pooled over every test (decision, name) example of every deck;
  brainstorm_top, the accuracy; opponent_casts, the mean over (deck, name) of the AUROC.

Read. RESAMPLES bootstrap resamples of the test games (pooled over decks, numpy seed 0), the classifiers fixed:
diff = mean(arm networks) - mean(baselines) per resample, its 95% percentile interval. A (deck, name) whose resample
lacks a class leaves opponent_casts' mean for that resample. Better: lower bound > 0; worse: upper bound < 0. The
record is credited if 2 or more targets are better and none is worse. A target with no kept example has no interval:
neither better nor worse."""
import argparse
import collections
import hashlib
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F

import game
from analysis.eval import unit_health
from evaluation import history, play
from evaluation.matchups import available_decks
from game import record
from repo_paths import CHECKPOINTS_DIR
from rl.decision.agent import SeatAgent
from rl.league import league_runner
from rl.model.record_tokens import RecordTape
from rl.rewards import flat_win_loss_reward
from rl.training.train import RolloutBuffer, _constant_pairing, collect_rollout

SEED = 0  # play_matchups' default, which compare_arms uses: these are S's games
TRAIN_SHARE = 0.7
FOLDS = 5
C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2)
MIN_TRAIN, MIN_TEST = 20, 5  # examples of each class a name needs
RESAMPLES = 2000
TARGETS = ("revealed_hand", "brainstorm_top", "opponent_casts")
METRICS = {"revealed_hand": "pooled AUROC", "brainstorm_top": "accuracy", "opponent_casts": "mean AUROC per name"}


# ---- labels: pure functions of the omniscient record prefix -------------------------------------------------------------

def _continues(e, prev):
    """Is move `e` the next card of `prev`'s move? (module docstring: a move of several cards is one event per card)."""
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


class _Tracker:
    """What the three labels read for one seat, updated event by event over the omniscient record (module docstring)."""

    def __init__(self, seat):
        self.seat, self.opp = seat, 1 - seat
        self.hands = [collections.Counter(), collections.Counter()]  # by player: card name -> copies in hand
        self.revealed = set()  # names that entered the opponent's hand in this seat's view
        self.library = []      # the seat's known library prefix, from the top: [name, put on top by Brainstorm]
        self.opp_turn = None   # the opponent's most recent turn number
        self.opp_casts = set()
        self.tp = None         # the turn player at the latest event
        self._prev, self._card = None, 0  # the previous event; the index of this card within its move

    def see(self, e):
        self._card = self._card + 1 if _continues(e, self._prev) else 0
        self._prev, self.tp, kind = e, e["tp"], e["kind"]
        if kind == "move":
            self._move(e)
        elif kind == "cast":
            if e["from_zone"] == "hand":
                self.hands[e["controller"]][e["card"]] -= 1
            if e["controller"] == self.opp and not e["copy"] and e["turn"] == self.opp_turn:
                self.opp_casts.add(e["card"])
        elif kind == "turn" and e["player"] == self.opp:
            self.opp_turn, self.opp_casts = e["turn"], set()
        elif kind == "shuffle" and e["owner"] == self.seat:
            self.library.clear()

    def _move(self, e):
        owner, name = e["owner"], e["card"]
        if e["from_zone"] == "hand":
            self.hands[owner][name] -= 1
        if e["to_zone"] == "hand":
            self.hands[owner][name] += 1
            if owner == self.opp and record.seat_view(e, self.seat)["card"] is not None:
                self.revealed.add(name)
        if owner != self.seat:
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
                lib.insert(q, [name, e["reason"] == "put_on_top"])

    def examples(self, nonland):
        """(revealed_hand [(name, in hand)], brainstorm_top name or None, opponent_casts [(name, cast)]) at this point."""
        t1 = [(n, self.hands[self.opp][n] > 0) for n in sorted(self.revealed)]
        t2 = self.library[0][0] if self.library and self.library[0][1] else None
        t3 = [(n, n in self.opp_casts) for n in nonland] if self.tp == self.seat and self.opp_turn is not None else []
        return t1, t2, t3


def seat_examples(record_log, seat, lengths, nonland):
    """The examples (_Tracker.examples) at each real decision of `seat`: lengths holds len(record_log) at each, in order;
    nonland the opponent decklist's nonland names."""
    tracker, out, done = _Tracker(seat), [], 0
    for n in lengths:
        for e in record_log[done:n]:
            tracker.see(e)
        done = n
        out.append(tracker.examples(nonland))
    return out


# ---- play: S's games, labelled and replayed ------------------------------------------------------------------------------

class _Recorder(SeatAgent):
    """A SeatAgent that notes (seat, len(state.record_log)) at each of its real decisions, into a list it shares."""

    def __init__(self, main, mulligan, deck_ctx, sink):
        super().__init__(main, mulligan, deck_ctx)
        self.sink = sink

    def decide(self, state, seat, horizon, device, greedy=False):
        if state.record_log is None:
            raise RuntimeError("memory_probe: this game keeps no record (a pairing needs a memory network)")
        n = len(state.record_log)
        result = super().decide(state, seat, horizon, device, greedy=greedy)
        assert len(state.record_log) == n, "a decision must not add to the record its labels are read at"
        if result.ppo_entry is not None:
            self.sink.append((seat, n))
        return result


def _nonland(decklist):
    return sorted({name for name, _qty in decklist if game.CARD_DEFS[name].card_type != game.CardType.LAND})


def _seat_tape(record_log, seat, lengths, vocab, kinds):
    """(tape, now at each decision): the seat's record tape as its agent's cache builds it (rl.decision.agent)."""
    tape, nows, done = RecordTape(), [], 0
    for n in lengths:
        tape.extend(record_log[done:n], seat, vocab, kinds)
        done = n
        nows.append(tape.n_events)
    return tape, nows


def _same_prefix(live, rebuilt):
    """Whether the live tape holds the rebuilt one's tokens, field for field, before any later event's (its cache may
    have read past the episode's last stored decision)."""
    a, b, n = live.arrays(), rebuilt.arrays(), rebuilt.n_tokens
    return (all(np.array_equal(a[k][:len(v)], v) for k, v in b.items())
            and (live.n_tokens == n or live.event_idx[n] >= rebuilt.n_events))


def _play(arm, base, deck, ident, chunk, n_games, networks, dirs):
    """One chunk of S's games (module docstring), played and labelled, its seats' record tapes rebuilt and checked
    against the acting arm network's own. Returns (nets {name: (deck net, mulligan net)}, vocab, seat_bufs [the two
    seats' RolloutBuffers], memory {memory_kinds: [per seat, [(tape, now) per transition]]}, rows [(game, seat, t1,
    t2, t3) per decision, seat 0's first, in game order], keep [the indices of rows with an example], games [(record
    log, [(seat, len(record_log)) per real decision]) per game]). play_chunk replays them; so does record_trace."""
    decklists, vocab, deck_ctxs, _tables = play._pool()
    nets = {name: play._load(dirs[name], deck, ident) for name in networks}
    sink, games = [], []
    agents = [_Recorder(*nets[name], deck_ctxs[deck], sink) for name in (arm, base)]

    def on_game_end(state):
        games.append((state.record_log, list(sink)))
        sink.clear()

    reward = flat_win_loss_reward()
    pairing = _constant_pairing(agents, [decklists[deck]] * 2, [reward] * 2, ["seat0", "seat1"])
    buffers, _mull, _played = collect_rollout(pairing, n_games, league_runner.HORIZON,
                                              random.Random(play.matchup_seed(SEED, deck, deck, chunk)), device="cpu",
                                              record=True, greedy=True, on_game_end=on_game_end)
    nonland = _nonland(decklists[deck])
    kinds = {net.encoder.memory_kinds for net, _m in nets.values() if net.encoder.memory}
    seat_bufs, memory, rows = [], {k: [] for k in kinds}, []
    for seat in (0, 1):
        buf = buffers.get(f"seat{seat}", RolloutBuffer())
        seat_bufs.append(buf)
        mem = {k: [] for k in kinds}
        for g, (log, decisions) in enumerate(games):
            lengths = [n for s, n in decisions if s == seat]
            for k in kinds:
                tape, nows = _seat_tape(log, seat, lengths, vocab, k)
                mem[k] += [(tape, now) for now in nows]
            for t1, t2, t3 in seat_examples(log, seat, lengths, nonland):
                rows.append((g, seat, t1, t2, t3))
        assert all(len(m) == len(buf) for m in mem.values()) and sum(r[1] == seat for r in rows) == len(buf), \
            "the wrapper's decisions and the buffer's transitions must match"
        for k in kinds:
            memory[k].append(mem[k])
    acting = nets[arm][0].encoder  # seat 0's network: its own tapes are in the buffer
    if acting.memory:
        live, rebuilt = seat_bufs[0].memory, memory[acting.memory_kinds][0]
        pairs = {(id(a), id(b)): (a, b) for (a, _), (b, _) in zip(live, rebuilt)}
        assert [m[1] for m in live] == [m[1] for m in rebuilt] and all(_same_prefix(*p) for p in pairs.values()), \
            "the rebuilt record tapes must match the acting arm network's own"
    keep = [i for i, (_g, _s, t1, t2, t3) in enumerate(rows) if t1 or t2 is not None or t3]
    return nets, vocab, seat_bufs, memory, rows, keep, games


def play_chunk(arm, base, deck, ident, chunk, n_games, networks, dirs):
    """One chunk of S's games (_play), replayed through every network of `networks` (league names, dirs[name] its
    directory). Returns the arrays play_task saves: h (gru_out) and trunk (trunk_out), each [networks, kept rows,
    hidden] float16, and, per kept row, its game (index in the chunk), seat and decision (its index among the chunk's
    decisions, seat 0's first, in game order), plus each target's examples (row, vocab index, label)."""
    nets, vocab, seat_bufs, memory, rows, keep, _games = _play(arm, base, deck, ident, chunk, n_games, networks, dirs)
    h, trunk = [], []
    keep_idx = torch.as_tensor(keep, dtype=torch.long)
    for name in networks:
        net = nets[name][0].eval()
        if net.encoder.memory:
            for buf, mem in zip(seat_bufs, memory[net.encoder.memory_kinds]):
                buf.memory = mem
        acts = unit_health.replay_activations(net, seat_bufs)
        h.append(acts["gru_out"][keep_idx].to(torch.float16).numpy())
        trunk.append(acts["trunk_out"][keep_idx].to(torch.float16).numpy())
    return {"h": np.stack(h), "trunk": np.stack(trunk), **label_arrays(rows, keep, vocab)}


def label_arrays(rows, keep, vocab):
    """Per kept row (_play's rows at keep): its game, seat and decision, and each target's examples (row, vocab index,
    label), as play_chunk saves them."""
    idx = vocab.name_to_index
    out = {"game": np.array([rows[i][0] for i in keep], np.int16), "seat": np.array([rows[i][1] for i in keep], np.int8),
           "decision": np.array(keep, np.int32)}
    for target in TARGETS:
        ex = []
        for r, i in enumerate(keep):
            _g, _s, t1, t2, t3 = rows[i]
            if target == "brainstorm_top":
                ex += [(r, idx[t2], 1)] if t2 is not None else []
            else:
                ex += [(r, idx[n], label) for n, label in (t1 if target == "revealed_hand" else t3)]
        a = np.array(ex, np.int64).reshape(-1, 3)
        out[f"{target}_row"], out[f"{target}_name"], out[f"{target}_label"] = a[:, 0], a[:, 1], a[:, 2].astype(bool)
    return out


def _task_path(data_dir, arm, base, deck, ident, chunk):
    return Path(data_dir) / f"{arm}__{base}__{deck}__{ident}__{chunk}.npz"


def play_task(task):
    """Worker: play_chunk for one task, saved to its .npz; returns (path, games, kept rows)."""
    data_dir, arm, base, deck, ident, chunk, n_games, networks, dirs = task
    torch.set_num_threads(1)
    arrays = play_chunk(arm, base, deck, ident, chunk, n_games, networks, dirs)
    path = _task_path(data_dir, arm, base, deck, ident, chunk)
    np.savez_compressed(path, **arrays)
    return str(path), n_games, len(arrays["game"])


def tasks_of(arms, baselines, decks, ids, games):
    """(arm, baseline, deck, id, chunk, games in it): play_matchups' chunks of every arm-by-baseline matchup."""
    n_chunks = -(-games // play.CHUNK_GAMES)
    return [(a, b, d, i, c, min(play.CHUNK_GAMES, games - c * play.CHUNK_GAMES))
            for a in arms for b in baselines for d in decks for i in ids for c in range(n_chunks)]


# ---- fit and read -------------------------------------------------------------------------------------------------------

def _unit(key, salt=""):
    return int.from_bytes(hashlib.blake2b(f"{salt}{key}".encode(), digest_size=8).digest(), "big") / 2.0 ** 64


def is_train(deal):
    """The 70/30 split by deal (module docstring): a pure function of the game's deal key, so the same for every
    network."""
    return _unit(deal) < TRAIN_SHARE


def fold_of(deal):
    """A train game's cross-validation fold, 0 .. FOLDS - 1, from a second hash of its deal key."""
    return int(_unit(deal, "fold|") * FOLDS)


def _objective(X, Y, M, W, b, C):
    """Each model's 1/2 |w|^2 + C * summed log-loss, divided by C * its example count, summed over the models."""
    z = X @ W + b
    if M is None:  # multinomial
        n = max(len(Y), 1)
        return (F.cross_entropy(z, Y, reduction="sum") / n + (W ** 2).sum() / (2 * C * n)).sum()
    n = M.sum(0).clamp(min=1)
    loss = F.binary_cross_entropy_with_logits(z, Y, reduction="none").masked_fill(~M, 0.0).sum(0)
    return (loss / n + (W ** 2).sum(0) / (2 * C * n)).sum()


def fit_logistic(X, Y, M, C, n_out):
    """L2 logistic regression(s) by L-BFGS (module docstring). Binary: Y [n, n_out] float and M [n, n_out] bool (the rows
    each of the n_out independent models has), C a float or an [n_out] tensor. Multinomial: Y [n] long class indices, M
    None, C a float. Returns (W [features, n_out], b [n_out])."""
    W = torch.zeros(X.shape[1], n_out, dtype=X.dtype, device=X.device, requires_grad=True)
    b = torch.zeros(n_out, dtype=X.dtype, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=300, tolerance_grad=1e-6, tolerance_change=1e-10, history_size=20,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = _objective(X, Y, M, W, b, C)
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


def _log_loss(X, Y, M, W, b):
    """Summed validation log-loss: per model [n_out] (binary), or one (multinomial)."""
    z = X @ W + b
    if M is None:
        return F.cross_entropy(z, Y, reduction="sum").reshape(1)
    return F.binary_cross_entropy_with_logits(z, Y, reduction="none").masked_fill(~M, 0.0).sum(0)


def choose_c(X, Y, M, fold, n_out):
    """The C of C_GRID with the least FOLDS-fold cross-validated log-loss (fold: each row's fold, grouped by game): one per
    model for binary Y, all fitted jointly per (C, fold); one for multinomial Y. Returns a tensor ([n_out] or [1])."""
    loss = torch.zeros(len(C_GRID), 1 if M is None else n_out, dtype=torch.float64, device=X.device)
    for f in range(FOLDS):
        tr, va = fold != f, fold == f
        if not va.any() or not tr.any():
            continue
        for i, C in enumerate(C_GRID):
            W, b = fit_logistic(X[tr], Y[tr], None if M is None else M[tr], C, n_out)
            loss[i] += _log_loss(X[va], Y[va], None if M is None else M[va], W, b).double()
    return torch.tensor(C_GRID, dtype=X.dtype, device=X.device)[loss.argmin(0)]


def auroc_of(scores, labels, groups, device):
    """Each group's AUROC (the chance a positive outscores a negative, ties counting half) as a function of example
    weights: scores, labels (bool) and groups (0 .. n_groups - 1) numpy [n] -> f(weights [B, n] float64 tensor) ->
    [B, n_groups], nan where a group lacks a class. The sort is done once, so each resample costs one pass."""
    order = np.lexsort((scores, groups))
    s, g = scores[order], groups[order]
    new = np.r_[True, (g[1:] != g[:-1]) | (s[1:] != s[:-1])]  # a block: one group's examples of one score
    block_group = g[new]
    first = np.r_[True, block_group[1:] != block_group[:-1]]  # a group's first block
    group_first = np.maximum.accumulate(np.where(first, np.arange(len(block_group)), 0))
    order_t, block_t, group_t, first_t = (torch.as_tensor(a, device=device) for a in (
        order, np.cumsum(new) - 1, block_group, group_first))
    y = torch.as_tensor(labels[order], dtype=torch.float64, device=device)
    n_blocks, n_groups = len(block_group), int(groups.max()) + 1

    def per(index, values, n):
        return torch.zeros(len(values), n, dtype=values.dtype, device=device).index_add_(1, index, values)

    def auroc(weights):
        w = weights[:, order_t]
        pos, neg = per(block_t, w * y, n_blocks), per(block_t, w * (1 - y), n_blocks)
        below = neg.cumsum(1) - neg  # every negative before the block in sort order
        below = below - below[:, first_t]  # ... in its own group
        return per(group_t, pos * (below + 0.5 * neg), n_groups) / (per(group_t, pos, n_groups) * per(group_t, neg, n_groups))
    return auroc


def _resampled(target, ex, scores, counts, chunk_elems=2e7):
    """The target's metric (module docstring) under each resample of the test games, counts [B, test games] -> [B],
    B at a time within a memory budget."""
    device = counts.device
    games = torch.as_tensor(ex["game"], device=device)
    if target == "brainstorm_top":
        correct = torch.as_tensor(scores, dtype=torch.float64, device=device)

        def metric(w):
            return (w * correct).sum(1) / w.sum(1)
    else:
        auroc = auroc_of(scores, ex["label"], np.zeros(len(scores), np.int64) if target == "revealed_hand"
                         else ex["group"], device)

        def metric(w):
            return torch.nanmean(auroc(w), dim=1)
    step = max(1, int(chunk_elems // max(len(scores), 1)))
    return torch.cat([metric(counts[b:b + step][:, games]) for b in range(0, len(counts), step)]).cpu().numpy()


def verdict(intervals):
    """{target: (lo, hi) or None} -> the registered rule: better (lo > 0), worse (hi < 0), credited (2+ better, none
    worse)."""
    better = [t for t, iv in intervals.items() if iv is not None and iv[0] > 0]
    worse = [t for t, iv in intervals.items() if iv is not None and iv[1] < 0]
    return {"better": better, "worse": worse, "credited": len(better) >= 2 and not worse}


def _load_rows(data_dir, tasks, n_networks, layer="h"):
    """Every task's arrays, concatenated per deck: {deck: {"h" (the saved array `layer`: "h", gru_out, or "trunk",
    trunk_out), "key" (each row's game key), "deal" (its deal key), target examples}}."""
    parts = collections.defaultdict(list)
    for arm, base, deck, ident, chunk, _n in tasks:
        with np.load(_task_path(data_dir, arm, base, deck, ident, chunk)) as z:
            parts[deck].append((f"{arm}|{base}|{deck}|{ident}|{chunk}", f"{deck}|{chunk}", dict(z)))
    out = {}
    for deck, chunks in parts.items():
        offset, h, keys, deals, ex = 0, [], [], [], {t: [] for t in TARGETS}
        for prefix, deal, z in chunks:
            assert z[layer].shape[0] == n_networks, "a task file from another set of networks"
            h.append(z[layer])
            keys += [f"{prefix}|{g}" for g in z["game"]]
            deals += [f"{deal}|{g}" for g in z["game"]]
            for t in TARGETS:
                ex[t].append(np.stack([z[f"{t}_row"] + offset, z[f"{t}_name"], z[f"{t}_label"]], 1))
            offset += len(z["game"])
        out[deck] = {"h": np.concatenate(h, 1), "key": keys, "deal": deals,
                     **{t: np.concatenate(ex[t]) if ex[t] else np.zeros((0, 3), np.int64) for t in TARGETS}}
    return out


def _design(examples, train_row, target):
    """(rows, names, Y, M) of one deck's examples [n, 3] (row, name, label), names kept by the count rule: binary Y [rows,
    names] float with M marking each row's examples, or (multinomial) Y [rows] class indices and M None."""
    if not len(examples):
        return None
    rows, ri = np.unique(examples[:, 0], return_inverse=True)
    names, ni = np.unique(examples[:, 1], return_inverse=True)
    tr = train_row[rows][ri]
    if target == "brainstorm_top":
        counts = np.stack([np.bincount(ni[tr], minlength=len(names)), np.bincount(ni[~tr], minlength=len(names))])
        kept = (counts[0] >= MIN_TRAIN) & (counts[1] >= MIN_TEST)
        if kept.sum() < 2:
            return None
        sel = kept[ni]
        new = np.cumsum(kept) - 1
        return rows[ri[sel]], names[kept], new[ni[sel]], None
    y = examples[:, 2].astype(bool)
    by = np.zeros((4, len(names)), np.int64)  # train pos, train neg, test pos, test neg
    for k, mask in enumerate((tr & y, tr & ~y, ~tr & y, ~tr & ~y)):
        by[k] = np.bincount(ni[mask], minlength=len(names))
    kept = (by[0] >= MIN_TRAIN) & (by[1] >= MIN_TRAIN) & (by[2] >= MIN_TEST) & (by[3] >= MIN_TEST)
    if not kept.any():
        return None
    sel = kept[ni]
    rows2, ri2 = np.unique(examples[sel, 0], return_inverse=True)
    new = np.cumsum(kept) - 1
    Y = np.zeros((len(rows2), int(kept.sum())), np.float32)
    M = np.zeros_like(Y, dtype=bool)
    Y[ri2, new[ni[sel]]], M[ri2, new[ni[sel]]] = y[sel], True
    return rows2, names[kept], Y, M


def fit_target(target, data, networks, device):
    """Fits one target's regressions for every network and deck. Returns (test examples {"game", "label", "group"},
    {network: test scores} -- an AUROC's logits, or brainstorm_top's 1/0 correct --, {deck: [kept names]}, counts)."""
    ex = {"game": [], "label": [], "group": []}
    scores = {name: [] for name in networks}
    kept_names, n_train, groups = {}, 0, 0
    for deck in sorted(data):
        d = data[deck]
        train_row = np.array([is_train(k) for k in d["deal"]])
        design = _design(d[target], train_row, target)
        if design is None:
            continue
        rows, names, Y, M = design
        kept_names[deck] = [int(n) for n in names]
        tr = train_row[rows]
        trt = torch.as_tensor(tr, device=device)
        fold = torch.as_tensor([fold_of(d["deal"][r]) for r in rows[tr]], device=device)
        Yt = torch.as_tensor(Y, device=device)
        Mt = None if M is None else torch.as_tensor(M, device=device)
        n_out = len(names)
        for r, name in enumerate(networks):
            X = torch.as_tensor(d["h"][r][rows], dtype=torch.float32, device=device)
            mu, sd = X[trt].mean(0), X[trt].std(0).clamp(min=1e-6)
            X = (X - mu) / sd
            Mtr = None if Mt is None else Mt[trt]
            C = choose_c(X[trt], Yt[trt], Mtr, fold, n_out)
            W, b = fit_logistic(X[trt], Yt[trt], Mtr, C if Mt is not None else float(C[0]), n_out)
            z = X[~trt] @ W + b
            if Mt is None:
                scores[name].append((z.argmax(1) == Yt[~trt]).double().cpu().numpy())
            else:
                scores[name].append(z[Mt[~trt]].double().cpu().numpy())
        test_rows = rows[~tr]
        game_keys = [d["key"][r] for r in test_rows]
        if M is None:
            ex["game"].append(game_keys)
            ex["label"].append(np.ones(len(test_rows), bool))
            ex["group"].append(np.zeros(len(test_rows), np.int64))
        else:
            mt = M[~tr]
            ri, ni = np.nonzero(mt)  # row-major: the order z[Mt[~tr]] takes
            ex["game"].append([game_keys[i] for i in ri])
            ex["label"].append(Y[~tr][ri, ni].astype(bool))
            ex["group"].append(groups + ni)
            groups += n_out
        n_train += int(tr.sum())
    if not kept_names:
        return None
    ex = {"game": sum(ex["game"], []), "label": np.concatenate(ex["label"]), "group": np.concatenate(ex["group"])}
    return ex, {n: np.concatenate(s) for n, s in scores.items()}, kept_names, n_train


def read(fits, arms, baselines, device, resamples=RESAMPLES, seed=0):
    """The bootstrap read of every fitted target (module docstring): per-network metrics, the diff, its interval and
    the verdict."""
    test_games = sorted({g for f in fits.values() if f is not None for g in f[0]["game"]})
    index = {g: i for i, g in enumerate(test_games)}
    n = max(len(test_games), 1)
    counts = torch.as_tensor(np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=resamples),
                             dtype=torch.float64, device=device)
    ones = torch.ones(1, n, dtype=torch.float64, device=device)
    out, intervals = {}, {}
    for target, fit in fits.items():
        if fit is None:
            out[target], intervals[target] = {"metric": METRICS[target], "examples": 0}, None
            continue
        ex, scores, kept, n_train = fit
        ex = {**ex, "game": np.array([index[g] for g in ex["game"]])}
        point = {name: float(_resampled(target, ex, s, ones)[0]) for name, s in scores.items()}
        boot = {name: _resampled(target, ex, s, counts) for name, s in scores.items()}
        diff = np.mean([boot[a] for a in arms], 0) - np.mean([boot[b] for b in baselines], 0)
        lo, hi = (float(x) for x in np.nanpercentile(diff, [2.5, 97.5]))
        intervals[target] = (lo, hi)
        out[target] = {"metric": METRICS[target], "networks": point,
                       "diff": float(np.mean([point[a] for a in arms]) - np.mean([point[b] for b in baselines])),
                       "interval": [lo, hi], "better": lo > 0, "worse": hi < 0, "kept_names": kept,
                       "examples": {"train_rows": n_train, "test": len(ex["label"])}}
    return out, verdict(intervals), len(test_games)


PROBE_LAYERS = {"gru_out": "h", "trunk_out": "trunk"}  # --layer: the saved array it reads


def fit_stage(data_dir, tasks, arms, baselines, out_path, device, layer="gru_out"):
    networks = list(arms) + list(baselines)
    data = _load_rows(data_dir, tasks, len(networks), PROBE_LAYERS[layer])
    decklists, vocab, _ctxs, _tables = play._pool()
    # the labels' names are decklist names; a card's other face shares its vocab index (Sagu Wildling, Roost Seek)
    by_index = {vocab.name_to_index[n]: n for dl in decklists.values() for n, _qty in dl}
    fits = {t: fit_target(t, data, networks, device) for t in TARGETS}
    targets, rule, n_test = read(fits, arms, baselines, device)
    for t in targets.values():
        t["kept_names"] = {d: [by_index[i] for i in names] for d, names in t.get("kept_names", {}).items()}
    summary = {"arms": list(arms), "baselines": list(baselines), "networks": networks, "layer": layer, "test_games": n_test,
               "targets": targets, **rule}
    for target, t in targets.items():
        if "interval" not in t:
            print(f"  {target:16s} no name passed the example counts")
            continue
        nets = "  ".join(f"{n} {v:.3f}" for n, v in t["networks"].items())
        print(f"  {target:16s} {t['metric']:20s} {nets}  diff {t['diff']:+.4f} [{t['interval'][0]:+.4f}, "
              f"{t['interval'][1]:+.4f}]  {'BETTER' if t['better'] else 'WORSE' if t['worse'] else '-'}")
    print(f"  better: {rule['better']}  worse: {rule['worse']}  -> the record is {'' if rule['credited'] else 'NOT '}credited")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(summary, indent=1))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", required=True, help="comma list of the arm's leagues")
    ap.add_argument("--baselines", required=True, help="comma list of the baseline leagues")
    ap.add_argument("--ids", required=True, help="comma list of snapshot ids")
    ap.add_argument("--games", type=int, default=300, help="games per (pairing, deck, id), as compare_arms")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--stage", choices=("play", "fit", "all"), default="all")
    ap.add_argument("--layer", choices=tuple(PROBE_LAYERS), default="gru_out",
                    help="the vector the regressions read (module docstring)")
    ap.add_argument("--out", default="../logs/memory_probe.json")
    args = ap.parse_args(argv)
    arms, baselines = args.arms.split(","), args.baselines.split(",")
    ids = [int(i) for i in args.ids.split(",")]
    networks = arms + baselines
    dirs = {name: str(CHECKPOINTS_DIR / name) for name in networks}
    decks = sorted(set.intersection(*(set(available_decks(dirs[n])) for n in networks)))
    for name in networks:  # fail before playing, as compare_arms does
        for d in decks:
            for i in ids:
                history.snapshot_path(dirs[name], d, i)
    tasks = tasks_of(arms, baselines, decks, ids, args.games)
    data_dir = Path(args.out).with_suffix("")
    if args.stage in ("play", "all"):
        data_dir.mkdir(parents=True, exist_ok=True)
        jobs = [(str(data_dir), *t, networks, dirs) for t in tasks]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            done = list(ex.map(play_task, jobs))
        print(f"played {sum(d[1] for d in done)} games over {len(done)} chunks; {sum(d[2] for d in done)} rows kept "
              f"in {data_dir}")
    if args.stage in ("fit", "all"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        out = Path(args.out)
        if args.layer != "gru_out":
            out = out.with_name(f"{out.stem}_{args.layer}{out.suffix}")
        fit_stage(data_dir, tasks, arms, baselines, out, device, args.layer)


if __name__ == "__main__":
    main()
