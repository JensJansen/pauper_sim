"""Deck-specific mulligan model + its trainer.

The mulligan is a near-bandit: one pregame decision (keep/mulligan each
round, plus which cards to bottom on a keep) whose reward is the whole
game's outcome, unlike the main in-game policy whose terminal reward has to
survive ~100 steps of GAE discounting to reach the mulligan choice.

This model owns the pregame phase (rl.decision.agent.SeatAgent routes
mulligan_decision / mulligan_bottom decisions here) and is trained on its
own reward, decoupled from the main PPO update:

    reward(seat) = WIN_REWARD if seat won else LOSS_REWARD

Symmetric +/-1, matching the main deck net's flat_win_loss_reward. No
per-mulligan-count penalty; mulligans_taken remains a net input (_scalars,
below).

Its heads are value estimates of that reward, learned by Monte Carlo
regression (update, below), and it chooses by them:
  - keep_head: Q(keep), Q(mulligan) for this hand;
  - the bottom pointer: Q of bottoming each candidate card name;
  - value_head: V of the decision, logged as its value estimate.
Each Q is regressed (squared error) on the outcome of the game its choice was
made in, for the choice taken; V likewise. The choice is the largest Q; in
training (greedy=False) it is instead a uniformly random legal choice EPSILON
of the time, so every choice keeps being tried and estimated.

Until 2026-12-27 the heads were policy logits trained by REINFORCE with an
entropy bonus of 1.0 (owner-approved change, 2026-12-27). Against a +/-1
reward that bonus settles the policy at pi ~ exp(Q), which can never be more
than 88% sure even of a choice that always wins: every league's net
mulliganed about 40% of good hands in training and kept about half its
0-landers in greedy play. At 0.01 it collapsed to always keeping (2026-08).
Exploring by EPSILON keeps both choices estimated without capping how sure
the choice may be.

The parameter names and shapes are the REINFORCE net's
(tests/component/agent_pipeline's pins), so every earlier mulligan.pt and
snapshot loads. Greedy play takes the argmax of keep_head and of the bottom
scores under both trainers, so an earlier net plays greedy games exactly as
before; its sampled play and logged probabilities follow this file.

It reads the same structured, self-attended hand representation the main
policy sees at every in-game decision (rl.model.features.build_token_set's
rows run through this deck's own SetTransformer). See MulliganNet's
docstring for the encoder-sharing mechanics.
"""
from __future__ import annotations

import game
import torch
import torch.nn as nn

from rl.model.arch import pad_token_batch
from rl.model.features import build_token_set

HAND = game.HAND_SIZE_LIMIT  # 7 -- London mulligan cap and hand-size normalizer
WIN_REWARD = 1.0
LOSS_REWARD = -1.0
EPSILON = 0.1  # training only: a uniformly random legal choice this often, else the largest Q (owner, 2026-12-27)

# Bumped whenever what MulliganNet's trunk reads changes shape-compatibly (a
# shape/param-count mismatch already fails loudly via load_state_dict; a
# same-shape representation change would not). Registered as a buffer so it
# rides state_dict()/load_state_dict() -- an old checkpoint lacking the key
# fails strict loading loudly instead of silently loading weights trained
# against a different input distribution.
HAND_REPR_VERSION = 3  # 3: tokens gained copy-count columns and the summary gained a sum-pooled half


def mulligan_reward(won):
    """This seat's terminal reward for its pregame decisions: WIN_REWARD if
    it won, LOSS_REWARD otherwise."""
    return WIN_REWARD if won else LOSS_REWARD


class MulliganNet(nn.Module):
    """One per deck. Reads its deck's own SetTransformer forward over the
    hand's token set (encode() below), pools to one hand summary, then a
    small trunk feeds three heads: Q(keep)/Q(mulligan), a value V, and a
    pointer query that scores bottom candidates (their Q) against the
    encoder's post-attention per-card representations (token_reps) -- the
    same pointer mechanism rl.model.deck.DeckNetwork uses for its targeting
    head.

    The encoder is held as a plain reference, not a registered child, so
    this net's optimizer never trains it -- the main PPO update owns it.
    encode() wraps the encoder forward in torch.no_grad() so the mulligan
    update's backward pass reaches the trunk/heads but stops at the
    encoder. Consequence: PPO moves the encoder's weights between mulligan
    updates, so this net's input representation is non-stationary under it."""

    N_SCALAR = 2  # mulligans_taken/HAND, on_the_play

    def __init__(self, encoder, hidden=64):
        super().__init__()
        # Plain reference, not a registered child -- see class docstring.
        object.__setattr__(self, "encoder", encoder)
        d = encoder.d_model
        self.trunk = nn.Sequential(
            nn.Linear(encoder.summary_dim + self.N_SCALAR, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.keep_head = nn.Linear(hidden, 2)     # [Q(keep), Q(mulligan)]
        self.value_head = nn.Linear(hidden, 1)    # V, logged as the value estimate
        self.bottom_query = nn.Linear(hidden, d)  # scores bottom candidates: their Q
        self.d_model = d
        self.register_buffer("hand_repr_version", torch.tensor(HAND_REPR_VERSION))  # see HAND_REPR_VERSION comment

    def encode(self, vocab_idx, features, key_padding_mask, side_flag):
        """Runs this deck's shared encoder forward, wrapped in no_grad (see
        class docstring). Returns (mine_summary [B,summary_dim], token_reps [B,T,d]);
        theirs_summary is discarded -- pregame there is no opponent board/
        hand to summarize."""
        with torch.no_grad():
            mine_summary, _theirs_summary, token_reps = self.encoder(
                vocab_idx, features, key_padding_mask, side_flag)
        return mine_summary, token_reps

    def trunk_out(self, mine_summary, scalars):
        return self.trunk(torch.cat([mine_summary, scalars], dim=-1))  # [B, hidden]

    def decision(self, mine_summary, scalars):
        """Returns ([B,2] Q(keep)/Q(mulligan), [B] V)."""
        h = self.trunk_out(mine_summary, scalars)
        return self.keep_head(h), self.value_head(h).squeeze(-1)

    def bottom(self, mine_summary, scalars, cand_reps, cand_mask):
        """Score each bottom candidate. cand_reps [B,K,d] -- each candidate's
        OWN post-attention token representation (gathered from encode()'s
        token_reps, one row per distinct hand card name -- see mulligan.decide/
        update for how the row is picked), cand_mask [B,K] bool (real
        candidate). Returns ([B,K] masked Q of bottoming each, [B] V)."""
        h = self.trunk_out(mine_summary, scalars)
        query = self.bottom_query(h).unsqueeze(1)              # [B, 1, d]
        scores = torch.bmm(query, cand_reps.transpose(1, 2)).squeeze(1) / (self.d_model ** 0.5)
        return scores.masked_fill(~cand_mask, -1e8), self.value_head(h).squeeze(-1)


# --- collection (runs during self-play, in the main process or a worker) ---

def _scalars(state, seat):
    return [min(state.mulligans_taken, HAND) / HAND, 1.0 if state.players[seat].on_the_play else 0.0]


def choose(q, greedy):
    """Index of the largest entry of q ([1,K]; an illegal entry is -1e8), and
    the policy's probability of each index: one-hot when greedy, else
    1 - EPSILON on it plus EPSILON spread evenly over the legal entries. A
    non-greedy pick is one draw from that distribution."""
    legal = (q[0] > -1e7).float()
    probs = torch.zeros_like(legal)
    probs[int(q.argmax(-1).item())] = 1.0
    if greedy:
        return int(probs.argmax().item()), probs
    probs = (1 - EPSILON) * probs + EPSILON * legal / legal.sum()
    return int(torch.multinomial(probs, 1).item()), probs


def _candidate(i, q, probs, label):
    return {"index": i, "probability": float(probs[i]), "value": float(q[0, i]), "fixed_label": label,
            "pointer_identity": None}


def _log_keep_or_mulligan(state, q, value, action, probs):
    """Opt-in instrumentation (state.event_log is not None) for the
    keep-vs-mulligan choice: each option's policy probability and Q
    ("value"). Caller skips this entirely when the choice was forced."""
    if state.event_log is None:
        return
    candidates = [_candidate(i, q, probs, label) for i, label in enumerate(("Keep", "Mulligan"))]
    state.log_event("decision_weights", network="mulligan_keep", chosen_index=action,
                     value_estimate=float(value.item()), candidates=candidates, pointer_kind=None)


def _log_bottom_pick(state, scores, value, chosen, cands, probs):
    """Same instrumentation for a bottom-card pick: one candidate per unique
    card name in hand, the top 5 by Q. Skipped when len(cands) <= 1."""
    if state.event_log is None:
        return
    top = torch.topk(scores[0], min(5, len(cands))).indices.tolist()
    candidates = [_candidate(i, scores, probs, cands[i]) for i in top]
    state.log_event("decision_weights", network="mulligan_bottom", chosen_index=chosen,
                     value_estimate=float(value.item()), candidates=candidates, pointer_kind=None)


def decide(net, vocab, state, seat, record, greedy=False):
    """Make the pending mulligan-phase decision with `net`, append a
    plain-data transition via record(entry), and return the zero-arg
    executor that applies it. Called by rl.decision.agent.SeatAgent.decide
    when the pending kind is mulligan_decision / mulligan_bottom. Explores
    during training (choose, EPSILON); greedy=True takes the largest Q, for
    evaluation. `record` gets a tuple whose reward slot is filled in later at
    game end; pass a no-op to just evaluate.

    Builds the same per-card token set (rl.model.features.build_token_set)
    and runs it through the same encoder forward (net.encode) any in-game
    decision uses -- pregame, every zone but my own hand is empty. tokens
    (not a pooled vector) is what gets recorded, so update()'s regression
    reruns the real encoder forward against current weights."""
    pend = state.pending_resolution
    tokens = build_token_set(state, seat, vocab)  # pregame: my hand is the only nonempty zone
    scalars = _scalars(state, seat)
    vocab_idx, features, key_padding_mask, _identities = pad_token_batch([tokens])
    side_flag = features[:, :, -1]
    sc = torch.tensor([scalars], dtype=torch.float32)
    with torch.inference_mode():
        mine_summary, token_reps = net.encode(vocab_idx, features, key_padding_mask, side_flag)
        if pend["kind"] == "mulligan_decision":
            q, value = net.decision(mine_summary, sc)
            mull_legal = state.mulligans_taken < HAND
            if not mull_legal:
                q = q.clone()
                q[0, 1] = -1e8  # after seven mulligans only "keep" would be legal; the engine no longer asks then
            action, probs = choose(q, greedy)
            if mull_legal:
                _log_keep_or_mulligan(state, q, value, action, probs)
            record(["decision", tokens, scalars, mull_legal, action, None])
            if action == 0:
                return lambda: game.execute_mulligan_keep(state)
            return lambda: game.execute_mulligan_take(state)

        # mulligan_bottom: pick one card NAME to bottom, scored against its
        # own post-attention token representation (one row per distinct
        # name, the first hand token whose vocab index matches). Duplicate-
        # named hand cards are feature-identical post-attention, so any one
        # of them stands for the whole group.
        cands = game.bottom_options(state)  # sorted unique names in hand
        cand_pos = [next(i for i, t in enumerate(tokens) if t[0] == vocab.index(n)) for n in cands]
        cand_reps = token_reps[:, cand_pos, :]
        cm = torch.ones((1, len(cand_pos)), dtype=torch.bool)
        scores, value = net.bottom(mine_summary, sc, cand_reps, cm)
        k, probs = choose(scores, greedy)
        name = cands[k]
        if len(cands) > 1:
            _log_bottom_pick(state, scores, value, k, cands, probs)
        record(["bottom", tokens, scalars, cand_pos, k, None])
        return lambda: game.execute_bottom_option(state, name)


# --- the update (runs in the main process, after collection) ---

def update(net, optimizer, transitions):
    """One regression step over a batch of transitions (each: [kind, tokens,
    scalars, extra, action, reward]). tokens is the exact build_token_set
    output recorded at collection time; pad_token_batch + net.encode rebuild
    mine_summary/token_reps against the current weights (still no-grad past
    the encoder -- see MulliganNet.encode). The taken choice's Q and the
    decision's V are each fit to the game's reward by squared error:

        loss = (sum (Q[taken] - r)^2 + 0.5 * sum (V - r)^2) / n

    A forced keep (after seven mulligans; the engine no longer asks for one) is
    a keep like any other: its Q(keep) is fit too. Returns a small stats dict; a no-op on an empty batch."""
    dec = [t for t in transitions if t[0] == "decision"]
    bot = [t for t in transitions if t[0] == "bottom"]
    if not dec and not bot:
        return {"n": 0}

    device = next(net.parameters()).device
    q_loss = torch.zeros((), device=device)
    value_loss = torch.zeros((), device=device)
    n = 0

    def fit(q, value, batch):
        actions = torch.tensor([t[4] for t in batch], dtype=torch.long, device=device)
        rewards = torch.tensor([t[5] for t in batch], dtype=torch.float32, device=device)
        q_taken = q.gather(1, actions.unsqueeze(1)).squeeze(1)
        return ((q_taken - rewards) ** 2).sum(), ((value - rewards) ** 2).sum()

    if dec:
        vocab_idx, features, key_padding_mask, _identities = pad_token_batch([t[1] for t in dec], device=device)
        mine_summary, _token_reps = net.encode(vocab_idx, features, key_padding_mask, features[:, :, -1])
        sc = torch.tensor([t[2] for t in dec], dtype=torch.float32, device=device)
        ql, vl = fit(*net.decision(mine_summary, sc), dec)
        q_loss, value_loss, n = q_loss + ql, value_loss + vl, n + len(dec)

    if bot:
        vocab_idx, features, key_padding_mask, _identities = pad_token_batch([t[1] for t in bot], device=device)
        mine_summary, token_reps = net.encode(vocab_idx, features, key_padding_mask, features[:, :, -1])
        sc = torch.tensor([t[2] for t in bot], dtype=torch.float32, device=device)
        K = max(len(t[3]) for t in bot)
        d = token_reps.shape[-1]
        # Padded with row-index 0 (always a valid row); cmask blanks its score to -1e8 regardless.
        cand_pos = torch.tensor([t[3] + [0] * (K - len(t[3])) for t in bot], dtype=torch.long, device=device)
        cmask = torch.tensor([[True] * len(t[3]) + [False] * (K - len(t[3])) for t in bot], dtype=torch.bool, device=device)
        cand_reps = torch.gather(token_reps, 1, cand_pos.unsqueeze(-1).expand(-1, -1, d))
        ql, vl = fit(*net.bottom(mine_summary, sc, cand_reps, cmask), bot)
        q_loss, value_loss, n = q_loss + ql, value_loss + vl, n + len(bot)

    loss = (q_loss + 0.5 * value_loss) / n
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return {"n": n, "loss": float(loss.item()), "q_loss": float(q_loss.item() / n),
            "value_loss": float(value_loss.item() / n)}
