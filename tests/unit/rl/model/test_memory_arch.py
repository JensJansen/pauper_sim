"""The memory arm's encoder (rl.model.arch.SetTransformer(memory=True)).

Memory off is exactly the baseline encoder: the same module tree, parameter names, constructor RNG draws and forward.
So every frozen reference snapshot loads strict and plays exactly as it did before the arm existed. (The fixed-seed
encoder pin, tests/component/encoder/test_l10_golden.py, is untouched.) Memory on: the kwargs round trip through the
state_dict's buffers, a record-schema change fails loudly, the mulligan net keeps its widths and inputs, a decision
reads only BOS and its own window, and the K/V rows the agent caches are the same function as record_memory's.

PINNED holds, per reference snapshot and seat, the outputs at the golden BUSY position (game.scenario), computed by the
code before the memory arm (2026-12-25): (value, sum and |sum| of the logits, the mulligan net's keep and mulligan
logits, its value). The position's token rows are test_l10_golden.py's, so if that test fails too, the inputs moved,
not the network. Regenerate both only on purpose (owner sign-off); a mismatch prints the new tuple."""
import functools
import json
import warnings

import numpy as np
import pytest
import torch

from game.scenario import BUSY, build
from rl.decision.agent import _scalar_features
from rl.league.league_runner import HORIZON, build_deck_net
from rl.model.arch import (RECORD_SUM_SCALE, RecordMemory, SetTransformer, encoder_kwargs_from_state_dict,
                           pad_token_batch, sinusoid)
from rl.model.deck import SCALAR_FEATURE_DIM
from rl.model.features import TOKEN_FEATURE_DIM, build_token_set
from rl.model.mulligan import MulliganNet
from rl.model.record_tokens import CAT_SIZES, DENSE_FIELDS, SCHEMA_HASH, RecordBatch
from rl.roster import build_pool
from support.paths import REPO

V = 30
SMALL = {"d_model": 16, "n_heads": 2, "n_layers": 1, "dim_feedforward": 32}

PINNED = {
    "small_v2_2026-12-25/dmir_terror/snapshot_104.pt": ((-0.878431, 7.582254, 86.901154, 0.185987, 0.049837, -0.257486),
                                                         (0.596149, 4.743182, 88.551239, 0.262009, 0.001907, -0.207281)),
    "small_v2_2026-12-25/dmir_terror/snapshot_259.pt": ((-0.865662, 2.022641, 126.339104, 0.191090, 0.057015, -0.295235),
                                                         (0.728122, 3.600717, 96.819153, 0.300864, -0.037340, -0.142185)),
    "small_v2_2026-12-25/elves/snapshot_104.pt": ((-0.182963, 2.322306, 37.090809, 0.142351, -0.078575, -0.135990),
                                                   (-0.560563, -0.830365, 46.201374, 0.031581, 0.002454, -0.119683)),
    "small_v2_2026-12-25/elves/snapshot_259.pt": ((-0.047469, -0.660840, 42.998062, 0.223325, -0.134434, -0.038952),
                                                   (-0.409280, -3.888887, 64.328880, 0.132600, -0.068051, -0.048318)),
    "small_v2_2026-12-25/mono_red_rally/snapshot_104.pt": ((-0.926746, -0.108402, 50.084351, 0.093401, -0.207256, -0.068865),
                                                            (-0.368512, 4.166760, 63.509815, 0.107048, -0.298024, 0.144039)),
    "small_v2_2026-12-25/mono_red_rally/snapshot_259.pt": ((-0.892474, 8.116611, 72.178452, 0.007137, -0.087459, -0.145838),
                                                            (-0.422311, 23.618511, 119.926910, 0.153707, -0.275322, 0.025670)),
    "small_v2_2026-12-25/rakdos_madness/snapshot_104.pt": ((-0.772681, -1.644557, 61.542236, 0.206341, -0.091107, -0.376965),
                                                            (-0.251613, -4.319473, 71.884804, 0.257311, -0.132883, -0.393814)),
    "small_v2_2026-12-25/rakdos_madness/snapshot_259.pt": ((-0.774210, -4.492022, 90.603409, 0.149934, -0.081988, -0.213256),
                                                            (-0.284243, -7.056194, 107.507515, 0.184005, -0.100186, -0.248003)),
    "small_v2_b_2026-12-25/dmir_terror/snapshot_104.pt": ((-0.924731, 7.479143, 58.882484, -0.009742, -0.143514, -0.373298),
                                                           (0.634216, -3.912834, 50.570251, 0.041552, -0.080492, 0.056084)),
    "small_v2_b_2026-12-25/dmir_terror/snapshot_259.pt": ((-0.959187, 10.739459, 80.316902, -0.021707, -0.084631, -0.393899),
                                                           (0.703538, -8.085049, 59.848305, 0.075301, -0.112919, -0.156770)),
    "small_v2_b_2026-12-25/elves/snapshot_104.pt": ((0.086756, 3.997087, 115.976944, 0.115489, -0.175944, -0.157113),
                                                     (0.172149, 4.966741, 124.076561, 0.123794, -0.229544, -0.060093)),
    "small_v2_b_2026-12-25/elves/snapshot_259.pt": ((0.088715, 10.914253, 105.791016, 0.171392, -0.252193, 0.194894),
                                                     (-0.283184, 9.993930, 146.931046, 0.132732, -0.222734, 0.045947)),
    "small_v2_b_2026-12-25/mono_red_rally/snapshot_104.pt": ((-0.868813, 19.405521, 86.328499, 0.175624, -0.038186, 0.035354),
                                                              (-0.785304, 13.172437, 74.416031, 0.207701, -0.009734, 0.030085)),
    "small_v2_b_2026-12-25/mono_red_rally/snapshot_259.pt": ((-0.816343, 29.583017, 110.625099, 0.183749, -0.004500, 0.032612),
                                                              (-0.600583, 27.969030, 114.083611, 0.222329, 0.002555, 0.008937)),
    "small_v2_b_2026-12-25/rakdos_madness/snapshot_104.pt": ((-0.796514, -2.628894, 91.710175, 0.130935, -0.094843, -0.395938),
                                                              (-0.571328, -2.521079, 94.620125, 0.157459, -0.148342, -0.424832)),
    "small_v2_b_2026-12-25/rakdos_madness/snapshot_259.pt": ((-0.673960, -0.799393, 106.711197, 0.146318, -0.109580, -0.296287),
                                                              (-0.767060, 0.403244, 110.512405, 0.142037, -0.135399, -0.265943)),
}


@functools.lru_cache(maxsize=None)
def _pool():
    return build_pool()  # cwd=src/ (tests/unit's conftest), once per session


def _record_batch(gen, lens, n_rows=12, vocab=V):
    """A hand-built record_tokens.RecordBatch: random fields, 0 to 2 paid objects a token, real tokens first."""
    cat = torch.stack([torch.randint(0, n, (len(lens), n_rows), generator=gen) for n in CAT_SIZES], dim=-1)
    counts = torch.randint(0, 3, (len(lens) * n_rows,), generator=gen)
    return RecordBatch(cat=cat, dense=torch.rand(len(lens), n_rows, len(DENSE_FIELDS), generator=gen),
                       card=torch.randint(0, vocab, (len(lens), n_rows), generator=gen),
                       ref=torch.randint(0, vocab, (len(lens), n_rows), generator=gen),
                       paid_flat=torch.randint(1, vocab, (int(counts.sum()),), generator=gen),
                       paid_offsets=torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)[:-1]]),
                       event_idx=torch.arange(n_rows).expand(len(lens), n_rows).clone(),
                       pad=torch.arange(n_rows)[None] >= torch.tensor(lens)[:, None])


def _state_tokens(gen, rows, n_tokens=5, vocab=V):
    """(vocab_idx, features, padding mask, side flag) for `rows` decisions: both sides present, row 0 padded after 3."""
    features = torch.rand(rows, n_tokens, TOKEN_FEATURE_DIM, generator=gen)
    features[:, :, -1] = (torch.arange(n_tokens) % 2).float()
    pad = torch.zeros(rows, n_tokens, dtype=torch.bool)
    pad[0, 3:] = True
    return torch.randint(1, vocab, (rows, n_tokens), generator=gen), features, pad, features[:, :, -1]


def _flat(outputs):
    return torch.cat([t.flatten(1) for t in outputs], dim=1)


def test_memory_off_is_the_baseline_and_memory_on_only_adds_after_it():
    torch.manual_seed(0)
    base = SetTransformer(V)
    torch.manual_seed(0)
    mem = SetTransformer(V, memory=True)
    assert (base.memory, base.memory_dim, mem.memory, mem.memory_dim) == (False, 0, True, 128)
    memory_names = ("rec_", "mem_", "memory_")
    assert not any(n.startswith(memory_names) for n, _ in [*base.named_parameters(), *base.named_buffers()])
    base_sd, mem_sd = base.state_dict(), mem.state_dict()
    assert all(k.startswith(memory_names) for k in set(mem_sd) - set(base_sd)) and set(base_sd) <= set(mem_sd)
    # registered after every baseline module, so the baseline part draws the same initial weights
    assert all(torch.equal(t, mem_sd[k]) for k, t in base_sd.items())


def test_the_pins_cover_every_reference_snapshot():
    listed = {f"{m.parent.name}/{s['file']}" for m in (REPO / "reference_agents").glob("*/MANIFEST.json")
              for s in json.loads(m.read_text())["snapshots"]}
    assert listed == set(PINNED)


@pytest.mark.parametrize("name", sorted(PINNED))
def test_a_reference_snapshot_loads_strict_and_plays_as_before(name):
    _decklists, vocab, _ctxs, tables = _pool()
    saved = torch.load(REPO / "reference_agents" / name, weights_only=True, map_location="cpu")
    deck = name.split("/")[1]
    net = build_deck_net(vocab.size, len(tables[deck]), saved["trunk_hidden"],
                         encoder_kwargs_from_state_dict(saved["state_dict"]))
    net.load_state_dict(saved["state_dict"], strict=True)
    mull = MulliganNet(net.encoder, hidden=saved["mulligan_hidden"])
    mull.load_state_dict(saved["mulligan_state_dict"], strict=True)
    net.eval()
    mull.eval()
    state, got = build(**BUSY), []
    for seat in (0, 1):
        vi, ft, mask, _ = pad_token_batch([build_token_set(state, seat, vocab)])
        scalars = torch.tensor([_scalar_features(state, seat, HORIZON)], dtype=torch.float32)
        with torch.no_grad():
            mine, theirs, reps = net.encoder(vi, ft, mask, ft[:, :, -1])
            logits, value, _hidden = net(mine, theirs, scalars, reps, ~mask)
            keep, m_value = mull.decision(mull.encode(vi, ft, mask, ft[:, :, -1])[0], torch.tensor([[0.0, 1.0]]))
        got.append((value.item(), logits.sum().item(), logits.abs().sum().item(), *keep[0].tolist(), m_value.item()))
    np.testing.assert_allclose(got, PINNED[name], rtol=1e-5, atol=1e-5, err_msg=f"{name} now gives {got}")


def test_memory_kwargs_round_trip_through_the_state_dict():
    net = build_deck_net(V, 5, encoder={"memory": True, "memory_events": 64, "memory_kinds": ["life", "cast", "move"]})
    kw = encoder_kwargs_from_state_dict(net.state_dict())
    assert kw == {"d_model": 64, "n_layers": 2, "n_heads": 4, "dim_feedforward": 128,
                  "memory": True, "memory_events": 64, "memory_kinds": ("move", "cast", "life")}  # record_tokens.KINDS order
    twin = build_deck_net(V, 5, encoder=kw)
    twin.load_state_dict(net.state_dict(), strict=True)
    assert (twin.encoder.memory_events, twin.encoder.memory_kinds) == (64, ("move", "cast", "life"))
    with pytest.raises(ValueError, match="not record kinds"):
        SetTransformer(V, memory=True, memory_kinds=["move", "casts"])


def test_a_record_schema_mismatch_raises():
    sd = build_deck_net(V, 5, encoder={**SMALL, "memory": True}).state_dict()
    sd["encoder.memory_schema"] = torch.tensor(SCHEMA_HASH ^ 1)
    with pytest.raises(ValueError, match=f"record schema {SCHEMA_HASH ^ 1}, this code is {SCHEMA_HASH}"):
        encoder_kwargs_from_state_dict(sd)


def test_the_mulligan_net_reads_a_memory_encoder_as_it_reads_a_baseline_one():
    torch.manual_seed(0)
    base = SetTransformer(V, **SMALL)
    torch.manual_seed(0)
    mem = SetTransformer(V, **SMALL, memory=True)  # same baseline-part weights (registration order, test above)
    m_base, m_mem = MulliganNet(base), MulliganNet(mem)
    m_mem.load_state_dict(m_base.state_dict(), strict=True)
    assert m_mem.trunk[0].in_features == base.summary_dim + MulliganNet.N_SCALAR == 2 * SMALL["d_model"] + 2
    vi, ft, pad, _side = _state_tokens(torch.Generator().manual_seed(1), rows=3)
    scalars = torch.tensor([[0.0, 1.0]] * 3)
    for got, want in zip(m_mem.decision(m_mem.encode(vi, ft, pad, ft[:, :, -1])[0], scalars),
                         m_base.decision(m_base.encode(vi, ft, pad, ft[:, :, -1])[0], scalars)):
        assert torch.equal(got, want)


def test_a_memory_network_needs_memory_for_its_main_policy():
    net = build_deck_net(V, 5, (16, 16), {**SMALL, "memory": True})
    vi, ft, pad, side = _state_tokens(torch.Generator().manual_seed(2), rows=2)
    mine, theirs, reps = net.encoder(vi, ft, pad, side)
    with pytest.raises(AssertionError, match="needs memory="):
        net(mine, theirs, torch.zeros(2, SCALAR_FEATURE_DIM), reps, ~pad)


def test_the_arm_adds_the_specified_parameters():
    def count(net):
        return sum(p.numel() for p in net.parameters())
    added = count(build_deck_net(V, 5, encoder={"memory": True})) - count(build_deck_net(V, 5))
    d, ff = 64, 128  # the default d_model and dim_feedforward
    token_mlp = (sum(CAT_SIZES) + len(DENSE_FIELDS) + 3 * d) * ff + ff + ff * d + d  # first layer (one bias), rec_out
    block = 3 * 2 * d + (d * d + d) + (d * 2 * d + 2 * d) + (d * d + d) + (d * ff + ff) + (ff * d + d) + 2 * d
    trunk = 2 * d * 128  # the trunk's first layer (128 wide) reads memory_dim = 2 * d more inputs
    want = token_mlp + block + trunk  # the design's breakdown, part by part; the record vocabularies set the first term
    assert added == want, f"the memory arm adds {added} parameters, the per-part formula gives {want}"


def test_a_decision_reads_bos_and_its_own_window_only():
    gen = torch.Generator().manual_seed(3)
    net = build_deck_net(V, 5, (16, 16), {**SMALL, "memory": True}).eval()
    enc = net.encoder
    batch = _record_batch(gen, lens=[12])
    E = enc.embed_record(batch).detach()
    lo, hi = torch.tensor([[2, 5, 0]]), torch.tensor([[7, 12, 0]])  # the third decision's window is empty: BOS only
    vi, ft, pad, side = _state_tokens(gen, rows=3)

    def encoded(E_):  # per decision: the encoder's outputs, which the GRU would carry on to later steps
        with torch.no_grad():
            return enc(vi, ft, pad, side, memory=enc.record_memory(E_, batch.pad, lo, hi, hi))

    mine, theirs, reps = encoded(E)
    assert mine.shape == (3, 4 * SMALL["d_model"]) and theirs.shape == (3, 2 * SMALL["d_model"])
    _logits, value, _h = net(mine, theirs, torch.zeros(3, SCALAR_FEATURE_DIM), reps, ~pad, seq=(1, 3))
    assert torch.isfinite(_flat((mine, theirs, reps))).all() and torch.isfinite(value).all()
    for row, want in ((0, [False, False, False]), (3, [True, False, False]), (6, [True, True, False]),
                      (11, [False, True, False])):
        moved = E.clone()
        moved[0, row] += torch.randn(SMALL["d_model"], generator=gen)  # not a constant: LayerNorm would erase that
        changed = (_flat(encoded(moved)) - _flat((mine, theirs, reps))).abs().amax(dim=1)
        assert (changed > 1e-6).tolist() == want, f"record row {row}"


def test_rows_computed_a_few_at_a_time_equal_record_memory():
    enc = SetTransformer(V, **SMALL, memory=True)
    batch = _record_batch(torch.Generator().manual_seed(4), lens=[10, 7])
    E = enc.embed_record(batch)
    lo, hi = torch.tensor([[3], [0]]), torch.tensor([[9], [7]])
    memory = enc.record_memory(E, batch.pad, lo, hi, hi)
    assert isinstance(memory, RecordMemory)  # forward(memory=...)'s contract: the shapes its docstring gives
    S, heads, keys, d_head = memory.k.shape
    assert (S, keys, heads * d_head) == (2, 1 + batch.cat.shape[1], SMALL["d_model"]) and memory.v.shape == memory.k.shape
    assert memory.lo.shape == memory.hi.shape == memory.now.shape == (2, 1)
    assert memory.window_sum.shape == (2, 1, SMALL["d_model"])
    k_bos, v_bos = enc.bos_kv()
    parts = [enc.memory_rows(E[0, i:i + 3]) for i in range(0, 10, 3)]  # the agent's cache adds a few rows a decision
    torch.testing.assert_close(memory.k[0], torch.cat([k_bos, *(p[0] for p in parts)]).transpose(0, 1))
    torch.testing.assert_close(memory.v[0], torch.cat([v_bos, *(p[1] for p in parts)]).transpose(0, 1))
    rows = torch.cat([p[2] for p in parts])
    torch.testing.assert_close(memory.window_sum[0, 0], rows[3:9].sum(0) / RECORD_SUM_SCALE)
    torch.testing.assert_close(memory.window_sum[1, 0], enc.memory_rows(E[1, :7])[2].sum(0) / RECORD_SUM_SCALE)


def test_sinusoid_is_the_fixed_transformer_position_code():
    pos, d = torch.tensor([[0, 1], [7, 300]]), 8
    code = sinusoid(pos, d)
    assert code.shape == (2, 2, d)
    rate = 10000.0 ** (-np.arange(0, d, 2) / d)
    for p_, row in zip(pos.flatten().tolist(), code.reshape(-1, d)):
        want = np.stack([np.sin(p_ * rate), np.cos(p_ * rate)], axis=-1).reshape(-1)  # column 2i sin, 2i + 1 cos
        np.testing.assert_allclose(row.numpy(), want, rtol=1e-5, atol=1e-5)


def test_the_paid_pool_is_a_mean_and_the_shared_embeddings_row_zero_stays_zero():
    enc = SetTransformer(V, **SMALL, memory=True)
    one = _record_batch(torch.Generator().manual_seed(5), lens=[1], n_rows=1)
    paid = [[3, 7], [7, 3], [3, 0], [3], []]  # 0 (no card) is left out of the mean, and an empty pool is zero
    counts = torch.tensor([len(p) for p in paid])
    batch = RecordBatch(cat=one.cat.expand(1, 5, -1), dense=one.dense.expand(1, 5, -1),
                        card=torch.zeros(1, 5, dtype=torch.long), ref=torch.zeros(1, 5, dtype=torch.long),
                        paid_flat=torch.tensor([i for p in paid for i in p]), paid_offsets=counts.cumsum(0) - counts,
                        event_idx=torch.zeros(1, 5, dtype=torch.long), pad=torch.zeros(1, 5, dtype=torch.bool))
    E = enc.embed_record(batch)[0]
    torch.testing.assert_close(E[0], E[1])
    torch.testing.assert_close(E[2], E[3])
    assert not torch.allclose(E[3], E[4])
    E.sum().backward()
    assert enc.embedding.weight.grad[0].abs().max() == 0, "the record must not train the padding / hidden card row"
    assert (enc.embedding.weight.grad[[3, 7]].abs().sum(dim=1) > 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_on_cuda_only_the_memory_efficient_kernel_runs():
    torch.manual_seed(6)
    enc = SetTransformer(V, memory=True)
    gen = torch.Generator().manual_seed(6)
    batch = _record_batch(gen, lens=[40, 25], n_rows=40)
    lo, hi = torch.tensor([[0, 10, 30], [0, 5, 20]]), torch.tensor([[8, 30, 40], [3, 20, 25]])
    vi, ft, pad, side = _state_tokens(gen, rows=6)

    def run(device):
        enc.to(device)
        b = RecordBatch(*(t.to(device) for t in batch))
        memory = enc.record_memory(enc.embed_record(b), b.pad, lo.to(device), hi.to(device), hi.to(device))
        out = enc(vi.to(device), ft.to(device), pad.to(device), side.to(device), memory=memory)
        enc.zero_grad()
        sum(t.sum() for t in out).backward()
        return [t.detach().cpu() for t in out], enc.mem_kv.weight.grad.cpu().clone()  # clone: .to() moves grads

    cpu, cpu_grad = run("cpu")
    gpu, gpu_grad = run("cuda")
    for a, b in zip(cpu, gpu):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(cpu_grad, gpu_grad, atol=1e-4, rtol=1e-4)
    enc.double()  # float64 is outside the efficient kernel: it must raise, never fall back to the math kernel
    b = RecordBatch(*(t.cuda().double() if t.is_floating_point() else t.cuda() for t in batch))
    with warnings.catch_warnings(), pytest.raises(RuntimeError, match="No available kernel"):
        warnings.simplefilter("ignore")  # torch explains each kernel it skipped
        memory = enc.record_memory(enc.embed_record(b), b.pad, lo.cuda(), hi.cuda(), hi.cuda())
        enc(vi.cuda(), ft.cuda().double(), pad.cuda(), side.cuda().double(), memory=memory)
