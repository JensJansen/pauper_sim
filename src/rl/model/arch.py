"""Shared perception stack: Set Transformer encoder + FiLM conditioning over
rl.model.features's per-token representation. Card identity embeddings, a
self-attention encoder over the variable-length token set, and a FiLM
conditioner. No trunk, critic, or action head here -- those are per-deck
(rl.model.deck).

Every function takes a PADDED batch (shape (batch, max_tokens, ...)) plus a
boolean key_padding_mask (True = padding), the standard
nn.MultiheadAttention contract. pad_token_batch is the single place that
does the padding.

The memory arm (SetTransformer(memory=True)) adds a reader of the game's
public record: rl.model.record_tokens turns each record event into token
rows, embed_record and record_memory turn those into per-head keys and
values, and forward(memory=...) runs one cross-attention block over them.
With memory=False (every baseline) none of it is built and nothing changes.

The facts arm (SetTransformer(facts=True), test C) builds nothing here: the
flag tells rl.decision.agent.SeatAgent to append the seat's facts
(rl.model.facts) to its scalar features and rl.model.deck.DeckNetwork to read
them.

Holds (SetTransformer(holds=True), docs/experiments/2026-12-31_holds_v2.md) build
nothing here either: the flag tells rl.model.deck.DeckNetwork to add the two hold
rows to its action head and rl.decision.agent.SeatAgent to keep each seat's hold
(rl.decision.holds).
"""

import contextlib
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from rl.model.facts import FACT_KINDS
from rl.model.features import TOKEN_FEATURE_DIM
from rl.model.record_tokens import CAT_SIZES, DEFAULT_MEMORY_KINDS, DENSE_FIELDS, KINDS, SCHEMA_HASH


def pad_token_batch(token_lists, device="cpu"):
    """token_lists: one list per batch element of (vocab_index, feature_row,
    identity) triples (a build_token_set(...) result per game/step). Returns
    (vocab_idx [B, T] long, features [B, T, TOKEN_FEATURE_DIM] float,
    key_padding_mask [B, T] bool -- True at padded positions, identities --
    list of lists, batch element b's (Permanent or None) per padded
    position t, index-aligned with the tensors above, used by the pointer
    action head to map a legal target back to its row). T is the longest
    token list in this batch, not a fixed constant."""
    batch_size = len(token_lists)
    max_len = max((len(tl) for tl in token_lists), default=1)
    max_len = max(max_len, 1)  # an empty-board batch element still needs one padded slot
    # Fill numpy buffers first, convert to torch once for the whole batch (much
    # faster than one tensor write per token, same float32 output either way).
    vocab_idx_np = np.zeros((batch_size, max_len), dtype=np.int64)
    features_np = np.zeros((batch_size, max_len, TOKEN_FEATURE_DIM), dtype=np.float32)
    pad_mask_np = np.ones((batch_size, max_len), dtype=bool)
    identities = [[None] * max_len for _ in range(batch_size)]
    for b, tl in enumerate(token_lists):
        n = len(tl)
        if n == 0:
            continue
        vocab_idx_np[b, :n] = [idx for idx, _row, _identity in tl]
        features_np[b, :n] = [row for _idx, row, _identity in tl]
        pad_mask_np[b, :n] = False
        identities[b][:n] = [identity for _idx, _row, identity in tl]
    vocab_idx = torch.from_numpy(vocab_idx_np).to(device)
    features = torch.from_numpy(features_np).to(device)
    key_padding_mask = torch.from_numpy(pad_mask_np).to(device)
    return vocab_idx, features, key_padding_mask, identities


SUM_SCALE = 8.0  # a typical token count: keeps the sum-pooled half of a summary near unit scale
HEAD_DIM = 16  # attention heads are d_model // HEAD_DIM (the default 64 -> 4 heads), so a checkpoint's head count is implied by its d_model
RECORD_SUM_SCALE = 128.0  # the record's SUM_SCALE: a decision's window holds ~165 record tokens on average


def encoder_kwargs_from_state_dict(state_dict):
    """The SetTransformer constructor kwargs (d_model, n_layers, dim_feedforward, n_heads) a DeckNetwork state_dict was
    saved with, read off its tensor shapes -- the encoder analogue of checkpoint.trunk_hidden_from_deck_checkpoint.
    A default-sized checkpoint yields exactly SetTransformer's own defaults.

    A memory encoder's state_dict also holds its memory buffers (SetTransformer's docstring): then the kwargs also carry
    memory=True, memory_events and memory_kinds (in record_tokens.KINDS order). Its memory_schema must equal this code's
    record_tokens.SCHEMA_HASH, or this raises ValueError: a renamed or reordered record vocabulary would otherwise load
    silently with a different meaning.

    A facts encoder's state_dict also holds facts_on (SetTransformer's docstring): then the kwargs carry facts=True, and
    a hold encoder's holds_on: then they carry holds=True."""
    d_model = state_dict["encoder.embedding.weight"].shape[1]
    n_layers = 0
    while f"encoder.encoder.layers.{n_layers}.linear1.weight" in state_dict:
        n_layers += 1
    assert n_layers, "state_dict has no encoder.encoder.layers.* -- not a DeckNetwork state_dict?"
    kwargs = {"d_model": d_model, "n_layers": n_layers, "n_heads": d_model // HEAD_DIM,
              "dim_feedforward": state_dict["encoder.encoder.layers.0.linear1.weight"].shape[0]}
    if "encoder.facts_on" in state_dict:
        kwargs["facts"] = True
    if "encoder.holds_on" in state_dict:
        kwargs["holds"] = True
    if "encoder.memory_schema" not in state_dict:
        return kwargs
    schema = int(state_dict["encoder.memory_schema"])
    if schema != SCHEMA_HASH:
        raise ValueError(f"memory checkpoint built against record schema {schema}, this code is {SCHEMA_HASH}")
    kinds = state_dict["encoder.memory_kind_mask"].tolist()
    return {**kwargs, "memory": True, "memory_events": int(state_dict["encoder.memory_window"]),
            "memory_kinds": tuple(k for k, on in zip(KINDS, kinds) if on)}


def sinusoid(pos, d):
    """The fixed sinusoid position code of Vaswani et al. (base 10000, not learned): [..., d] for integer positions
    pos [...]. Column 2i is sin(pos / 10000^(2i/d)), column 2i+1 its cos."""
    angle = pos.to(torch.float32).unsqueeze(-1) * 10000.0 ** (-torch.arange(0, d, 2, device=pos.device) / d)
    return torch.stack([angle.sin(), angle.cos()], dim=-1).flatten(-2)


class RecordMemory(NamedTuple):
    """The game record as SetTransformer.forward(memory=...) reads it, from record_memory or from the agent's per-game
    cache. Row s is one episode (one seat's game) and its `steps` decisions are the forward's rows s*steps .. s*steps +
    steps - 1, episode-major like DeckNetwork's seq.

    k, v: [S, heads, 1 + R, d_model / heads], the keys and values of [BOS ; the episode's R record tokens].
    lo, hi, now: [S, steps] long. Step t reads BOS (key 0) and the record tokens j (key 1 + j) with lo <= j < hi; now is
    its query position (the count of enabled events so far).
    window_sum: [S, steps, d_model], the sum of the window's normalized rows (memory_rows) / RECORD_SUM_SCALE."""
    k: torch.Tensor
    v: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    now: torch.Tensor
    window_sum: torch.Tensor


class SetTransformer(nn.Module):
    """Card-identity embedding + linear projection into d_model, a stack of
    self-attention encoder layers (tokens attend to each other, so an
    attacker's threat depends on what can block it), then two independent
    Pooling-by-Multihead-Attention (PMA) heads: one learned query pools the
    "mine" tokens (trunk input), one pools the "theirs" tokens (FiLM
    conditioning input). Both sides share one joint self-attention stack so
    tokens can attend across the mine/theirs boundary before pooling splits
    the result back into two summaries.

    Each side's summary is the attention pool CONCATENATED with a plain sum of
    that side's token representations (scaled by SUM_SCALE): a weighted mean
    cannot represent how many tokens there are (n identical cards pool like
    one), a sum can. summary_dim = 2 * d_model is the width consumers
    (DeckNetwork's trunk and FiLM, the mulligan net) are built against;
    token_reps stay d_model wide.

    Pre-norm (norm_first=True) + residual connections for training
    stability under an RL objective.

    THE MEMORY ARM (memory=True). The encoder also reads the game's public
    record, the seat's own view of it (rl.model.record_tokens tokenizes it):
    - embed_record: a 2-layer token MLP (dim_feedforward wide) over each
      record token's categorical fields, dense columns and three card
      embeddings (the card, the target or host, the mean of what paid for
      it), all from this encoder's own `embedding`, plus a sinusoid of the
      token's event index;
    - record_memory: keys and values of [learned BOS ; those tokens], and
      each decision's window sum;
    - forward(memory=...): one pre-norm cross-attention block (n_heads heads,
      a dim_feedforward ReLU FFN) after the self-attention layers and before
      the pools. Every card token and one learned record query, each plus a
      sinusoid of "now", attend over BOS and the decision's window of the
      newest memory_events enabled events. The block's card rows replace the
      encoded tokens (so the pools and token_reps read them), and
      mine_summary gains [record query's row | window sum / RECORD_SUM_SCALE]:
      memory_dim = 2 * d_model more columns.
    theirs_summary stays summary_dim wide, and forward(memory=None) skips the
    block, so the mulligan net (which never passes memory) keeps its widths
    and reads the same function of the state as a baseline encoder.

    memory_kinds: the record kinds the tokenizer reads (any order; kept in
    record_tokens.KINDS order). memory_events: the window length, in enabled
    events. Both are saved as buffers (memory_window, memory_kind_mask), with
    the tokenizer's SCHEMA_HASH (memory_schema), so every checkpoint and
    state_dict carries them; encoder_kwargs_from_state_dict reads them back.

    With memory=False (every baseline) none of the above is built: the
    module tree, the parameter names, the constructor's RNG draws and the
    forward are exactly those of the encoder before the memory arm.

    THE FACTS (facts=True, test C: rl.model.facts). No module: the flag tells
    rl.decision.agent.SeatAgent to append the seat's facts to its scalar
    features and rl.model.deck.DeckNetwork to read them (facts_dim =
    FACT_KINDS * vocab_size columns after the scalars). Saved as a buffer
    (facts_on), so encoder_kwargs_from_state_dict reads it back. With
    facts=False nothing is registered.

    HOLDS (holds=True: rl.decision.holds). No module: the flag tells
    rl.model.deck.DeckNetwork to add the two hold rows and
    rl.decision.agent.SeatAgent to keep each seat's hold. Saved as a buffer
    (holds_on), read back as facts_on is. With holds=False nothing is
    registered."""

    def __init__(self, vocab_size, d_model=64, n_heads=4, n_layers=2, dim_feedforward=128, dropout=0.0,
                 memory=False, memory_events=512, memory_kinds=DEFAULT_MEMORY_KINDS, facts=False,
                 holds=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.input_proj = nn.Linear(d_model + TOKEN_FEATURE_DIM, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=dim_feedforward, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        # nested-tensor fast path doesn't support norm_first=True; disable explicitly to silence torch's warning.
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers, enable_nested_tensor=False)

        self.mine_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.theirs_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.mine_pool = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.theirs_pool = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

        self.d_model = d_model
        self.summary_dim = 2 * d_model  # [attention pool | sum pool]

        kinds = set(memory_kinds)
        if kinds - set(KINDS):
            raise ValueError(f"memory_kinds: {sorted(kinds - set(KINDS))} are not record kinds")
        self.memory = bool(memory)
        self.memory_dim = 2 * d_model if memory else 0  # mine_summary's extra [record query | window sum]
        self.memory_events = int(memory_events)
        self.memory_kinds = tuple(k for k in KINDS if k in kinds)
        self.facts = bool(facts)
        self.facts_dim = FACT_KINDS * vocab_size if facts else 0  # the facts block after the scalar features
        if facts:  # a buffer, not a module: no parameter and no RNG draw, so the modules above are a baseline's
            self.register_buffer("facts_on", torch.tensor(True))
        self.holds = bool(holds)
        if holds:  # a buffer, as facts_on
            self.register_buffer("holds_on", torch.tensor(True))
        if not memory:
            return
        # Registered only here, after every module above, so a memory=False encoder is the baseline's exactly.
        self.rec_cat = nn.Embedding(sum(CAT_SIZES), dim_feedforward)  # every categorical field at its own offset, summed
        self.rec_dense = nn.Linear(len(DENSE_FIELDS), dim_feedforward)
        self.rec_card = nn.Linear(d_model, dim_feedforward, bias=False)
        self.rec_ref = nn.Linear(d_model, dim_feedforward, bias=False)
        self.rec_paid = nn.Linear(d_model, dim_feedforward, bias=False)
        self.rec_out = nn.Linear(dim_feedforward, d_model)
        self.mem_norm_q = nn.LayerNorm(d_model)
        self.mem_norm_kv = nn.LayerNorm(d_model)
        self.mem_norm_ff = nn.LayerNorm(d_model)
        self.mem_q = nn.Linear(d_model, d_model)
        self.mem_kv = nn.Linear(d_model, 2 * d_model)
        self.mem_o = nn.Linear(d_model, d_model)
        self.mem_ff1 = nn.Linear(d_model, dim_feedforward)
        self.mem_ff2 = nn.Linear(dim_feedforward, d_model)
        self.mem_bos = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.mem_query = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.mem_heads = n_heads
        self.register_buffer("rec_cat_offsets", torch.tensor((0, *CAT_SIZES[:-1])).cumsum(0), persistent=False)
        self.register_buffer("memory_window", torch.tensor(self.memory_events))
        self.register_buffer("memory_kind_mask", torch.tensor([k in self.memory_kinds for k in KINDS]))
        self.register_buffer("memory_schema", torch.tensor(SCHEMA_HASH))

    def embed_record(self, batch):
        """E [S, R, d_model] for a record_tokens.RecordBatch (pad_tapes): every token through the token MLP -- its
        categorical fields' rec_cat rows (summed), rec_dense of its dense columns, and rec_card, rec_ref and rec_paid of
        the card's, the target's and the paid pool's embedding; ReLU; rec_out -- plus sinusoid(event index). The three
        embeddings are this encoder's own `embedding` (shared with the state tokens), whose index 0 is zero: a HIDDEN
        or NONE card adds nothing, and a paid pool is the mean over its paid objects (an empty one is zero)."""
        n_seq, n_rows = batch.card.shape
        emb = self.embedding
        paid = F.embedding_bag(batch.paid_flat, emb.weight, batch.paid_offsets, mode="mean", padding_idx=0)
        h = (self.rec_cat(batch.cat + self.rec_cat_offsets).sum(dim=-2) + self.rec_dense(batch.dense)
             + self.rec_card(emb(batch.card)) + self.rec_ref(emb(batch.ref))
             + self.rec_paid(paid.view(n_seq, n_rows, self.d_model)))  # not -1: a record may hold no token yet
        return self.rec_out(torch.relu(h)) + sinusoid(batch.event_idx, self.d_model)

    def memory_rows(self, E):
        """(k [..., heads, d/heads], v [..., heads, d/heads], normalized rows [..., d]) of embedded record tokens
        E [..., d]: mem_norm_kv, then mem_kv split into heads. Every step is row by row, so rows computed a few at a
        time (the agent's per-game cache) are the same function as rows computed over a whole record (record_memory)."""
        rows = self.mem_norm_kv(E)
        k, v = self.mem_kv(rows).unflatten(-1, (2, self.mem_heads, -1)).unbind(-3)
        return k, v, rows

    def bos_kv(self):
        """(k, v), each [1, heads, d/heads]: memory_rows of the learned BOS token, key 0 of every window. Every query
        may attend to it, so an empty window still has somewhere to look."""
        k, v, _rows = self.memory_rows(self.mem_bos)
        return k, v

    def record_memory(self, E, pad, lo, hi, now):
        """The RecordMemory of embedded records E [S, R, d] (embed_record; pad [S, R] True at padding) for decisions
        with windows lo, hi and query positions now ([S, steps] long; see RecordMemory). k and v are memory_rows of
        [BOS ; E]; window_sum is one prefix sum over the normalized rows, read at hi and at lo."""
        k, v, rows = self.memory_rows(torch.cat([self.mem_bos.expand(E.shape[0], 1, -1), E], dim=1))
        prefix = F.pad(rows[:, 1:].masked_fill(pad[..., None], 0.0).cumsum(dim=1), (0, 0, 1, 0))  # [:, j]: rows < j
        window_sum = torch.take_along_dim(prefix, hi[..., None], 1) - torch.take_along_dim(prefix, lo[..., None], 1)
        return RecordMemory(k.transpose(1, 2), v.transpose(1, 2), lo, hi, now, window_sum / RECORD_SUM_SCALE)

    def _read_record(self, encoded, memory):
        """The memory block over the encoded card tokens [S * steps, T, d] (episode-major): every card token and the
        record query attend over BOS and their decision's window, through mem_o, then a residual ReLU FFN, all
        pre-norm. Returns (card rows [S * steps, T, d], the record query's row [S * steps, d]).

        On CUDA only the memory-efficient attention kernel may run: the math fallback takes ~1.9 GB a PPO chunk and on
        Windows spills silently into system RAM, so a missing kernel raises instead of falling back."""
        n_seq, steps = memory.now.shape
        rows, n_tokens, d = encoded.shape
        x = torch.cat([encoded.reshape(n_seq, steps, n_tokens, d), self.mem_query.expand(n_seq, steps, 1, d)], dim=2)
        q = self.mem_q(self.mem_norm_q(x) + sinusoid(memory.now, d)[:, :, None])
        q = q.reshape(n_seq, steps * (n_tokens + 1), self.mem_heads, -1).transpose(1, 2)
        key = torch.arange(memory.k.shape[2], device=x.device) - 1  # each key's record token index; BOS is -1
        allowed = (key == -1) | ((key >= memory.lo[..., None]) & (key < memory.hi[..., None]))  # [S, steps, 1 + R]
        mask = allowed[:, :, None].expand(-1, -1, n_tokens + 1, -1).reshape(n_seq, 1, steps * (n_tokens + 1), -1)
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION) if q.is_cuda else contextlib.nullcontext():
            attn = F.scaled_dot_product_attention(q, memory.k, memory.v, attn_mask=mask)
        y = x + self.mem_o(attn.transpose(1, 2).reshape(n_seq, steps, n_tokens + 1, d))
        y = (y + self.mem_ff2(torch.relu(self.mem_ff1(self.mem_norm_ff(y))))).reshape(rows, n_tokens + 1, d)
        return y[:, :n_tokens], y[:, n_tokens]

    def forward(self, vocab_idx, features, key_padding_mask, side_flag, memory=None):
        """side_flag: [B, T] float, 1.0 for "mine" tokens, 0.0 for "theirs"
        (rl.model.features.build_token_set's last feature column, passed
        separately so pooling's mine/theirs mask stays explicit).

        Returns (mine_summary [B, summary_dim], theirs_summary [B, summary_dim],
        token_reps [B, T, d_model]). token_reps is exposed for the
        pointer-network action head (rl.model.deck), which scores actions
        against these post-attention representations.

        memory: None (the only value for memory=False; the mulligan net's
        call), or a memory encoder's RecordMemory for these B = S * steps rows,
        laid out episode-major. With it the memory block runs between the
        self-attention layers and the pools (class docstring), token_reps are
        its card rows, and mine_summary is summary_dim + memory_dim wide, the
        record's [query row | window sum] last.

        A batch element with ALL tokens padded would give MultiheadAttention
        an all-True padding row, producing a NaN softmax -- guarded by
        unmasking one dummy position for any such row before pooling. The same
        goes for a side (mine/theirs) with no real tokens (including a row with
        no real tokens at all): its pooled summary is overwritten with zeros,
        so it never depends on which token sits first or on padding content."""
        x = self.embedding(vocab_idx)
        x = torch.cat([x, features], dim=-1)
        x = self.input_proj(x)

        safe_mask = key_padding_mask.clone()
        all_padded = safe_mask.all(dim=1)
        if all_padded.any():
            safe_mask[all_padded, 0] = False

        encoded = self.encoder(x, src_key_padding_mask=safe_mask)
        if memory is not None:
            encoded, record_query = self._read_record(encoded, memory)

        batch_size = vocab_idx.shape[0]
        mine_mask = safe_mask | (side_flag < 0.5)
        theirs_mask = safe_mask | (side_flag >= 0.5)
        mine_all_masked = mine_mask.all(dim=1)
        theirs_all_masked = theirs_mask.all(dim=1)
        if mine_all_masked.any():
            mine_mask = mine_mask.clone()
            mine_mask[mine_all_masked, 0] = False
        if theirs_all_masked.any():
            theirs_mask = theirs_mask.clone()
            theirs_mask[theirs_all_masked, 0] = False

        mine_q = self.mine_query.expand(batch_size, -1, -1)
        theirs_q = self.theirs_query.expand(batch_size, -1, -1)
        mine_summary, _ = self.mine_pool(mine_q, encoded, encoded, key_padding_mask=mine_mask)
        theirs_summary, _ = self.theirs_pool(theirs_q, encoded, encoded, key_padding_mask=theirs_mask)
        # A side with no tokens (e.g. the opponent's empty board early on) was unmasked at position 0 above only to
        # keep the softmax finite; that position is whichever token happens to be first, so the pooled value is an
        # order-dependent summary of the WRONG side. Its summary is zero instead: "nothing there".
        # Emptiness is judged from the ORIGINAL padding mask: safe_mask/mine_mask above had a dummy position unmasked,
        # which for a row with no real tokens at all would otherwise count as a (padding) "theirs" token.
        mine_empty = (key_padding_mask | (side_flag < 0.5)).all(dim=1)
        theirs_empty = (key_padding_mask | (side_flag >= 0.5)).all(dim=1)
        mine_summary = mine_summary.masked_fill(mine_empty[:, None, None], 0.0)
        theirs_summary = theirs_summary.masked_fill(theirs_empty[:, None, None], 0.0)
        # Sum pool over each side's REAL tokens (padding and the other side contribute exactly zero; where() rather
        # than a multiply so a non-finite padded activation could never leak in).
        real = ~key_padding_mask
        mine_sum = encoded.masked_fill(~(real & (side_flag >= 0.5))[:, :, None], 0.0).sum(dim=1) / SUM_SCALE
        theirs_sum = encoded.masked_fill(~(real & (side_flag < 0.5))[:, :, None], 0.0).sum(dim=1) / SUM_SCALE
        mine = torch.cat([mine_summary.squeeze(1), mine_sum], dim=-1)
        if memory is not None:
            mine = torch.cat([mine, record_query, memory.window_sum.reshape(batch_size, -1)], dim=-1)
        return mine, torch.cat([theirs_summary.squeeze(1), theirs_sum], dim=-1), encoded


class FiLM(nn.Module):
    """MLP: conditioning vector -> per-layer (gamma, beta) pairs that
    modulate a trunk's hidden activations (gamma * h + beta), one pair per
    trunk layer width in `layer_dims`."""

    def __init__(self, condition_dim, layer_dims, hidden=64):
        super().__init__()
        self.layer_dims = list(layer_dims)
        total_out = sum(d * 2 for d in self.layer_dims)
        self.net = nn.Sequential(
            nn.Linear(condition_dim, hidden), nn.Tanh(), nn.Linear(hidden, total_out),
        )

    def forward(self, condition):
        raw = self.net(condition)
        out = []
        i = 0
        for d in self.layer_dims:
            gamma = 1.0 + raw[:, i:i + d]  # centered at 1.0: identity modulation at init
            beta = raw[:, i + d:i + 2 * d]
            out.append((gamma, beta))
            i += 2 * d
        return out
