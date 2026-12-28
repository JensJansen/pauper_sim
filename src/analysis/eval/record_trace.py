"""Where does the record fail, interpretation or use? Tests A and B of docs/experiments/2026-12-27_record_interpretation.md
(the plan, its registered rules and the owner's answers).

  python analysis/eval/record_trace.py --arms small_v2_mem,small_v2_mem_b --baselines small_v2,small_v2_b \\
      --ids 257,258,259 [--games 300] [--workers 6] [--stage play|a2|a1|b|report|all] [--wide] \\
      [--decks a,b] [--chunks 0,1] [--out ../logs/record_trace_2026-12-27] \\
      [--floor ../logs/memory_2026-12-25/memory_probe_floor]

Run from src/. --decks and --chunks restrict the tasks (the pilot: --decks dmir_terror --ids 259 --chunks 0).

play: the memory probe's own games (memory_probe._play, every task of memory_probe.tasks_of), each checked against
the probe's saved chunk in --floor: the labels equal, and every network's trunk and GRU outputs at the kept rows
bitwise equal, so these are the probe's games and the probe's replay. Each network replays every seat-episode
(unit_health.replay_episode). Saved per task, into --out/data/ under memory_probe's file names, at the kept rows in
float16: `direct` (the record's direct route, mine[:, 128:256]: the record query's row and the window sum; the
memory networks, the arms, only), `mine` (mine[:, :128], the board route's pools) and `theirs` (every network), and
the labels as memory_probe saves them. For dmir_terror, A1's edit, per memory network: at each Brainstorm the two
put-back tokens' cards are swapped in a copy of the seat's tape (put_backs, swapped), and the episode is replayed
with the true and the edited tape up to the last decision the edit covers (covered: from the first decision that
sees both tokens, while the T2 label is the position-0 card and no later put-back is in view). Per covered decision:
each stage's change (L2), its edited array, the policy's KL (true to edited, over the legal actions) and greedy
flip, and the value's change. Per network and stage, SCALE_SAMPLES distances between consecutive decisions of an
episode, for the scale. B's data, per task, in a pickle: every seat-episode's tape and each kept row's episode and
`now`.

a2: memory_probe's fit (fit_target, its registered protocol) at direct, mine and theirs; each network's bootstrap
interval, and at mine and theirs the arm-minus-baseline difference (memory_probe.read). The trunk and GRU results
are the probe's own JSONs, reused (owner, 2026-12-27).

a1: per memory network and stage, a T2 probe (memory_probe's multinomial fit) on the unedited train rows, applied to
the edited arrays of test-game decisions whose old and new top cards are both kept classes. The follow rate (its
prediction is the new top card) with a bootstrap interval over test games, the verdict by the registered rule
(follows at 50% or more, does not at 10% or less, partial between), and beside it the scaled changes, the flip rate,
the KL and the value change.

b: fresh readers (Reader), supervised, the probe's split: per deck, one reader per fact and one on all its facts;
the learning rate chosen from LRS by the least loss on fold 0 of the train games, early stopping on it; a learning
curve at CURVE of the train games; the positive control, the T2 reader through A1's edits. --wide: the wider
reader of a failed fact's rerun (d_model 128, dim_feedforward 256), to b_wide.json.

report: summary.json, the registered rules applied, and every JSON copied beside the plan doc."""
import argparse
import collections
import copy
import json
import pickle
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from analysis.eval import memory_probe as mp
from analysis.eval import unit_health
from evaluation import history, play
from evaluation.matchups import available_decks
from repo_paths import CHECKPOINTS_DIR
from rl.model import record_tokens
from rl.model.arch import SetTransformer
from rl.model.record_tokens import pad_tapes, window

STAGES = ("direct", "mine", "theirs", "trunk", "h")  # A1's arrays, in pipeline order; direct is the arms' only
SCALE_SAMPLES = 200
FOLLOWS, DOES_NOT, CONTROL = 0.5, 0.1, 0.9  # A1's registered rule
T2_PASS, T3_PASS = 0.9, 0.95  # B's registered rule
FAIL_LINE = {"brainstorm_top": 0.296, "opponent_casts": 0.855, "revealed_hand": 0.849}  # the best agent's, registered
LRS = (3e-4, 1e-3, 3e-3)
CURVE = (0.25, 0.5)
PATIENCE, MAX_EPOCHS, BATCH_EPISODES = 3, 50, 16
DOC_DIR = Path(__file__).resolve().parents[3] / "docs" / "experiments" / "2026-12-27_record_interpretation"
PROBE_JSONS = {"gru_out": "../logs/memory_2026-12-25/memory_probe.json",
               "trunk_out": "../logs/memory_2026-12-25/memory_probe_floor_trunk_out.json"}


# ---- the edit ----------------------------------------------------------------------------------------------------------

def put_backs(tape):
    """[(i, j)]: the token indices of each Brainstorm put-back in `tape` (handlers_library._finish_put_on_top: one move
    event per card, positions 0 then 1): moves of the seat's own cards from hand to library, reason put_on_top, at
    positions 0 and 1, of two different cards."""
    a = tape.arrays()
    cat, card = a["cat"], a["card"]
    col, index = record_tokens._COL, record_tokens._INDEX

    def field(f, v):
        return cat[:, col[f]] == index[f][v]
    put = (field("kind", "move") & field("owner", "me") & field("from_zone", "hand") & field("to_zone", "library")
           & field("reason", "put_on_top"))
    top, second = put & field("to_pos", "0"), put & field("to_pos", "1")
    return [(int(i), int(i) + 1) for i in np.flatnonzero(top[:-1] & second[1:]) if card[i] != card[i + 1]]


def swapped(tape, i, j):
    """A copy of `tape` with tokens i and j's cards exchanged."""
    out = copy.deepcopy(tape)
    card = out._tok["card"]
    card[i], card[j] = card[j], card[i]
    return out


def covered(tape, nows, t2, i, j, next_i=None):
    """The steps (indices into nows) put-back (i, j)'s edit covers: from the first decision that sees both tokens
    (now past token j's event), while the step's T2 label (t2, vocab indices, -1 for none) is token i's card and
    put-back next_i (a token index, or None) is not yet in view."""
    ev, card = tape.event_idx, tape.arrays()["card"]
    after = np.inf if next_i is None else ev[next_i]
    steps = []
    for t, now in enumerate(nows):
        if now <= ev[j]:
            continue
        if now > after or t2[t] != card[i]:
            break
        steps.append(t)
    return steps


# ---- play ---------------------------------------------------------------------------------------------------------------

def _replay(net, buf, start, end, steps=None):
    """replay_episode with the GRU's input from the trunk and its output caught: {stage: [steps, 128]}, the logits
    under the full legal-action mask (-inf elsewhere) and the value."""
    got = {}
    layers = net.encoder.encoder.layers
    # replay_activations hooks these two layers, and a hooked TransformerEncoderLayer skips PyTorch's fused fast path
    # (about 2e-6 apart): the same no-op hooks make these arrays the probe's, bit for bit
    hooks = [net.gru.register_forward_pre_hook(lambda _m, inp: got.__setitem__("trunk", inp[0][0, :, :net.hidden_size])),
             net.gru.register_forward_hook(lambda _m, _inp, out: got.__setitem__("h", out[0][0])),
             *(layer.linear1.register_forward_hook(lambda *_a: None) for layer in {layers[0], layers[len(layers) - 1]})]
    try:
        with torch.no_grad():
            mine, theirs, _reps, _pad, logits, value, mask = unit_health.replay_episode(net, buf, start, end, steps)
    finally:
        for hook in hooks:
            hook.remove()
    w = net.encoder.summary_dim
    out = {"mine": mine[:, :w], "theirs": theirs, "trunk": got["trunk"], "h": got["h"],
           "logits": logits.masked_fill(~mask, float("-inf")), "value": value}
    if net.encoder.memory:
        out["direct"] = mine[:, w:w + net.encoder.memory_dim]
    return out


def _policy_change(a, b):
    """(KL(a || b) over the legal actions, greedy flip, value change b - a) per step of two _replay outputs."""
    la, lb = F.log_softmax(a["logits"], -1), F.log_softmax(b["logits"], -1)
    legal = torch.isfinite(a["logits"])
    kl = torch.where(legal, la.exp() * (la - lb), torch.zeros_like(la)).sum(-1)
    return kl, a["logits"].argmax(-1) != b["logits"].argmax(-1), b["value"] - a["value"]


def _task_paths(out_dir, task):
    arm, base, deck, ident, chunk = task[:5]
    npz = mp._task_path(Path(out_dir) / "data", arm, base, deck, ident, chunk)
    return npz, npz.with_suffix(".b.pkl")


def play_task(job):
    """Worker: one task's games, checked, replayed and edited (module docstring); returns a timing line."""
    out_dir, floor_dir, task, arms, networks, dirs = job
    arm, base, deck, ident, chunk, n_games = task
    torch.set_num_threads(1)
    t0 = time.time()
    nets, vocab, seat_bufs, memory, rows, keep, _games = mp._play(arm, base, deck, ident, chunk, n_games, networks, dirs)
    labels = mp.label_arrays(rows, keep, vocab)
    with np.load(mp._task_path(floor_dir, arm, base, deck, ident, chunk)) as z:
        floor = dict(z)
    for k, v in labels.items():
        assert np.array_equal(v, floor[k]), f"{task}: {k} differs from the probe's chunk: not the probe's games"
    (kinds,) = memory  # every memory network reads the same kinds: one tape a seat-episode
    n0, kept = len(seat_bufs[0]), {row: r for r, row in enumerate(keep)}
    idx = torch.as_tensor(keep, dtype=torch.long)
    t2 = np.array([-1 if r[3] is None else vocab.name_to_index[r[3]] for r in rows])
    rng = np.random.default_rng(chunk)
    saved = {"direct": [], "mine": [], "theirs": []}
    scale = np.full((len(arms), len(STAGES), SCALE_SAMPLES), np.nan, np.float32)
    edits = collections.defaultdict(list)
    for r, name in enumerate(networks):
        net = nets[name][0].eval()
        assert net.encoder.memory == (name in arms), "the arms are the memory networks, the baselines are not"
        if net.encoder.memory:
            for buf, mem in zip(seat_bufs, memory[kinds]):
                buf.memory = mem
        parts, gaps = collections.defaultdict(list), collections.defaultdict(list)
        ep = 0
        for seat, buf in enumerate(seat_bufs):
            for start, end in unit_health.episode_spans(buf):
                rep = _replay(net, buf, start, end)
                for k in STAGES:
                    if k in rep:
                        parts[k].append(rep[k])
                        gaps[k].append((rep[k][1:] - rep[k][:-1]).norm(dim=-1))
                if net.encoder.memory and deck == "dmir_terror":
                    _edit(net, buf, start, end, memory[kinds][seat], t2[n0 * seat:], n0 * seat, kept, rep,
                          (arms.index(name), ep), edits)
                ep += 1
        full = {k: torch.cat(v)[idx] for k, v in parts.items()}
        for k in ("trunk", "h"):
            assert np.array_equal(full[k].to(torch.float16).numpy(), floor[k][r]), \
                f"{task}: {name}'s {k} differs from the probe's: not the probe's replay"
        for k in saved:
            if k in full:
                saved[k].append(full[k].to(torch.float16).numpy())
        if name in arms:
            for s, k in enumerate(STAGES):
                g = torch.cat(gaps[k]).numpy()
                pick = rng.choice(len(g), min(len(g), SCALE_SAMPLES), replace=False)
                scale[arms.index(name), s, :len(pick)] = g[pick]
    npz, pkl = _task_paths(out_dir, task)
    out = {**labels, **{k: np.stack(v) for k, v in saved.items()}, "scale": scale}
    for k, v in edits.items():
        out[f"edit_{k}"] = np.stack(v) if np.ndim(v[0]) else np.array(v)
    if not edits:
        out["edit_net"] = np.zeros(0, np.int8)
    np.savez_compressed(npz, **out)
    tapes, ep_of, now_of = [], np.zeros(len(keep), np.int32), np.zeros(len(keep), np.int32)
    for seat, buf in enumerate(seat_bufs):
        for start, end in unit_health.episode_spans(buf):
            for t in range(start, end):
                if n0 * seat + t in kept:
                    ep_of[kept[n0 * seat + t]], now_of[kept[n0 * seat + t]] = len(tapes), memory[kinds][seat][t][1]
            tapes.append(memory[kinds][seat][start][0])
    with open(pkl, "wb") as f:
        pickle.dump({"tapes": tapes, "ep": ep_of, "now": now_of}, f, protocol=pickle.HIGHEST_PROTOCOL)
    n_edits = len(out["edit_net"])
    return f"{npz.name}: {len(keep)} rows, {n_edits} edited decisions, {time.time() - t0:.0f} s"


def _edit(net, buf, start, end, seat_mem, t2, row0, kept, true_rep, where, edits):
    """A1 for one memory network and seat-episode (module docstring), appended to edits."""
    net_i, ep = where
    tape = seat_mem[start][0]
    nows = [m[1] for m in seat_mem[start:end]]
    found = put_backs(tape)
    card = tape.arrays()["card"]
    for n, (i, j) in enumerate(found):
        steps = covered(tape, nows, t2[start:end], i, j, found[n + 1][0] if n + 1 < len(found) else None)
        if not steps:
            continue
        last = start + steps[-1] + 1
        edited = swapped(tape, i, j)
        a = _replay(net, buf, start, last)
        b = _replay(net, buf, start, last, [(edited, now) for _tape, now in seat_mem[start:last]])
        assert torch.allclose(a["h"], true_rep["h"][:last - start], atol=1e-5), "a shorter replay drifted"
        kl, flip, dvalue = _policy_change(a, b)
        lo, _hi = window(tape, np.array(nows), net.encoder.memory_events)
        for t in steps:
            edits["net"].append(np.int8(net_i))
            edits["row"].append(np.int32(kept[row0 + start + t]))
            edits["old"].append(np.int32(card[i]))
            edits["new"].append(np.int32(card[j]))
            edits["ep"].append(np.int32(ep))
            edits["i"].append(np.int32(i))
            edits["now"].append(np.int32(nows[t]))
            edits["in_window"].append(bool(lo[t] <= i))
            edits["delta"].append(np.array([float((b[k][t] - a[k][t]).norm()) for k in STAGES], np.float32))
            for k in STAGES:
                edits[k].append(b[k][t].to(torch.float16).numpy())
            edits["kl"].append(np.float32(kl[t]))
            edits["flip"].append(bool(flip[t]))
            edits["dvalue"].append(np.float32(dvalue[t]))


# ---- reading the saved arrays -------------------------------------------------------------------------------------------

def network_intervals(fits, device, resamples=mp.RESAMPLES, seed=0):
    """{target: {network: {"point", "interval"}} or None} for fit_target-shaped fits: memory_probe.read's resampling of
    the test games, per network rather than as a difference."""
    test_games = sorted({g for f in fits.values() if f is not None for g in f[0]["game"]})
    index = {g: i for i, g in enumerate(test_games)}
    n = max(len(test_games), 1)
    counts = torch.as_tensor(np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=resamples),
                             dtype=torch.float64, device=device)
    ones = torch.ones(1, n, dtype=torch.float64, device=device)
    out = {}
    for target, fit in fits.items():
        if fit is None:
            out[target] = None
            continue
        ex, scores, _kept, _n_train = fit
        ex = {**ex, "game": np.array([index[g] for g in ex["game"]])}
        out[target] = {name: {"point": float(mp._resampled(target, ex, s, ones)[0]),
                              "interval": [float(x) for x in np.nanpercentile(mp._resampled(target, ex, s, counts),
                                                                              [2.5, 97.5])]}
                       for name, s in scores.items()}
    return out


def _game_interval(values, games, resamples=mp.RESAMPLES, seed=0):
    """(mean, [2.5, 97.5] percentiles) of per-decision values under resamples of their games."""
    if not len(values):
        return None, None
    keys, g = np.unique(np.asarray(games), return_inverse=True)
    counts = np.random.default_rng(seed).multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=resamples)
    w = counts[:, g]
    boot = (w * values).sum(1) / np.maximum(w.sum(1), 1)
    return float(np.mean(values)), [float(x) for x in np.percentile(boot, [2.5, 97.5])]


def a2_stage(out_dir, tasks, arms, baselines, device):
    networks = list(arms) + list(baselines)
    result = {}
    for layer, nets in (("direct", list(arms)), ("mine", networks), ("theirs", networks)):
        t0 = time.time()
        data = mp._load_rows(Path(out_dir) / "data", tasks, len(nets), layer)
        fits = {t: mp.fit_target(t, data, nets, device) for t in mp.TARGETS}
        result[layer] = {"networks": network_intervals(fits, device)}
        if layer != "direct":
            targets, _rule, _n = mp.read(fits, arms, baselines, device)
            result[layer]["diff"] = {t: {k: v[k] for k in ("diff", "interval", "better", "worse") if k in v}
                                     for t, v in targets.items()}
        print(f"a2 {layer}: {time.time() - t0:.0f} s", flush=True)
    return result


def _load_dmir(out_dir, floor_dir, tasks, n_arms):
    """The dmir_terror tasks' arms' arrays per stage [n_arms, rows, 128], row keys and deals, T2 examples and the edits
    (rows offset, each with its game key)."""
    X, keys, deals, t2, edits, scale, offset = collections.defaultdict(list), [], [], [], collections.defaultdict(list), [], 0
    for task in tasks:
        arm, base, deck, ident, chunk, _n = task
        if deck != "dmir_terror":
            continue
        npz, _pkl = _task_paths(out_dir, task)
        with np.load(npz) as z, np.load(mp._task_path(floor_dir, arm, base, deck, ident, chunk)) as f:
            for k in STAGES:
                X[k].append((z if k in z else f)[k][:n_arms])
            prefix = f"{arm}|{base}|{deck}|{ident}|{chunk}"
            keys += [f"{prefix}|{g}" for g in z["game"]]
            deals += [f"{deck}|{chunk}|{g}" for g in z["game"]]
            t2.append(np.stack([z["brainstorm_top_row"] + offset, z["brainstorm_top_name"],
                                z["brainstorm_top_label"]], 1))
            scale.append(z["scale"])
            if len(z["edit_net"]):
                for k in z.files:
                    if k.startswith("edit_"):
                        edits[k[5:]].append(z[k])
                edits["key"].append(np.array([f"{prefix}|{g}" for g in z["game"][z["edit_row"]]]))
                edits["deck_row"].append(z["edit_row"] + offset)
            offset += len(z["game"])
    return ({k: np.concatenate(v, 1) for k, v in X.items()}, keys, deals, np.concatenate(t2),
            {k: np.concatenate(v) for k, v in edits.items()}, np.concatenate(scale, 2))


def _t2_probe(X, design, train_row, deals, device):
    """memory_probe's T2 fit (standardized, C by grouped CV, L-BFGS) on the design's train rows: returns predict(x
    [n, 128]) -> kept-class indices."""
    rows, _names, Y, _M = design
    tr = train_row[rows]
    Xt = torch.as_tensor(X[rows[tr]], dtype=torch.float32, device=device)
    mu, sd = Xt.mean(0), Xt.std(0).clamp(min=1e-6)
    Xt = (Xt - mu) / sd
    Yt = torch.as_tensor(Y[tr], device=device)
    fold = torch.as_tensor([mp.fold_of(deals[r]) for r in rows[tr]], device=device)
    C = mp.choose_c(Xt, Yt, None, fold, int(Y.max()) + 1)
    W, b = mp.fit_logistic(Xt, Yt, None, float(C[0]), int(Y.max()) + 1)

    def predict(x):
        z = (torch.as_tensor(np.asarray(x, np.float32), device=device) - mu) / sd
        return (z @ W + b).argmax(1).cpu().numpy()
    return predict


def a1_stage(out_dir, floor_dir, tasks, arms, device):
    X, keys, deals, t2, edits, scale = _load_dmir(out_dir, floor_dir, tasks, len(arms))
    assert edits, "no edited decision in these tasks"
    train_row = np.array([mp.is_train(d) for d in deals])
    design = mp._design(t2, train_row, "brainstorm_top")
    assert design is not None, "no T2 class passed the example counts"
    names = design[1]
    test = ~train_row[edits["deck_row"]]
    both = np.isin(edits["old"], names) & np.isin(edits["new"], names)
    result = {"edited_decisions": int(len(edits["net"])), "test_decisions": int(test.sum()),
              "test_decisions_both_kept": int((test & both).sum()),
              "in_window_share": float(edits["in_window"].mean()) if len(edits["net"]) else None, "networks": {}}
    for a, arm in enumerate(arms):
        sel = (edits["net"] == a) & test & both
        res = {"decisions": int(sel.sum()), "games": int(len(set(edits["key"][sel]))), "stages": {}}
        for s, k in enumerate(STAGES):
            predict = _t2_probe(X[k][a], design, train_row, deals, device)
            new = names[predict(edits[k][sel])]
            held = names[predict(X[k][a][edits["deck_row"][sel]])]
            rate, iv = _game_interval((new == edits["new"][sel]).astype(float), edits["key"][sel])
            held_rate, held_iv = _game_interval((held == edits["old"][sel]).astype(float), edits["key"][sel])
            # the owner's two readouts (2026-12-27), beside the registered rule: the chance line, the follow rate of a
            # probe that ignores the edit (its prediction on the true record already the new card), and the follow
            # rate counted only where the probe named the true top card before the edit
            chance, chance_iv = _game_interval((held == edits["new"][sel]).astype(float), edits["key"][sel])
            right = held == edits["old"][sel]
            cond, cond_iv = _game_interval((new[right] == edits["new"][sel][right]).astype(float),
                                           edits["key"][sel][right])
            unit = np.nanmedian(scale[a, s])
            scaled = edits["delta"][sel, s] / unit
            res["stages"][k] = {
                "follow_rate": rate, "interval": iv,
                "verdict": None if rate is None else "follows" if rate >= FOLLOWS else "does not" if rate <= DOES_NOT
                else "partial",
                "chance_follow_rate": chance, "chance_interval": chance_iv,
                "follow_rate_where_right": cond, "where_right_interval": cond_iv, "where_right_decisions": int(right.sum()),
                "unedited_accuracy": held_rate, "unedited_interval": held_iv,
                "scaled_change": [float(x) for x in np.percentile(scaled, [25, 50, 75])] if sel.any() else None,
                "consecutive_median": float(unit)}
        res["policy"] = {
            "flip_rate": _game_interval(edits["flip"][sel].astype(float), edits["key"][sel]),
            "kl": _game_interval(edits["kl"][sel].astype(float), edits["key"][sel]),
            "abs_value_change": _game_interval(np.abs(edits["dvalue"][sel]).astype(float), edits["key"][sel])}
        result["networks"][arm] = res
    return result


# ---- B: fresh readers ---------------------------------------------------------------------------------------------------

class Reader(nn.Module):
    """A fresh memory encoder (its own card table), of which only the record path runs: the record query's row and
    the window sum (the direct route, 2 * d_model wide) into Linear(2 * d_model, 128), ReLU, Linear(128, n_out).
    _read_record runs on zero card rows, and the query's row depends on no card row (each row attends over the record
    alone), so this is the arm's direct route exactly."""

    def __init__(self, vocab_size, n_out, wide=False, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.enc = SetTransformer(vocab_size, memory=True, **({"d_model": 128, "dim_feedforward": 256} if wide else {}))
        d = self.enc.d_model
        self.head = nn.Sequential(nn.Linear(2 * d, 128), nn.ReLU(), nn.Linear(128, n_out))

    def direct(self, tapes, nows):
        """[S * steps, 2 * d_model] for tapes and their decisions' nows (one int array each), episode-major; a step
        past an episode's length reads an empty window."""
        enc, device = self.enc, next(self.parameters()).device
        steps = max(len(n) for n in nows)
        lo, hi, now = (np.zeros((len(tapes), steps), np.int64) for _ in range(3))
        for s, (tape, n) in enumerate(zip(tapes, nows)):
            lo[s, :len(n)], hi[s, :len(n)] = window(tape, n, enc.memory_events)
            now[s, :len(n)] = n
        batch = pad_tapes(tapes, device)
        mem = enc.record_memory(enc.embed_record(batch), batch.pad,
                                *(torch.as_tensor(a, device=device) for a in (lo, hi, now)))
        _cards, query = enc._read_record(batch.dense.new_zeros(len(tapes) * steps, 0, enc.d_model), mem)
        return torch.cat([query, mem.window_sum.reshape(len(tapes) * steps, -1)], -1)

    def forward(self, tapes, nows):
        return self.head(self.direct(tapes, nows))


def _load_b(out_dir, tasks, deck):
    """One deck's B data: tapes, each kept row's episode and now, row keys and deals, and the target examples."""
    tapes, ep, now, keys, deals, ex, offset = [], [], [], [], [], {t: [] for t in mp.TARGETS}, 0
    edits = collections.defaultdict(list)
    for task in tasks:
        arm, base, d, ident, chunk, _n = task
        if d != deck:
            continue
        npz, pkl = _task_paths(out_dir, task)
        with open(pkl, "rb") as f:
            b = pickle.load(f)
        with np.load(npz) as z:
            prefix = f"{arm}|{base}|{deck}|{ident}|{chunk}"
            keys += [f"{prefix}|{g}" for g in z["game"]]
            deals += [f"{deck}|{chunk}|{g}" for g in z["game"]]
            for t in mp.TARGETS:
                ex[t].append(np.stack([z[f"{t}_row"] + offset, z[f"{t}_name"], z[f"{t}_label"]], 1))
            first = z["edit_net"] == 0 if len(z["edit_net"]) else np.zeros(0, bool)  # the edits, once (net 0's)
            for k in ("row", "old", "new", "ep", "i", "now"):
                if len(first):
                    edits[k].append(z[f"edit_{k}"][first] + (offset if k == "row" else len(tapes) if k == "ep" else 0))
        ep.append(b["ep"] + len(tapes))
        now.append(b["now"])
        tapes += b["tapes"]
        offset += len(b["ep"])
    return {"tapes": tapes, "ep": np.concatenate(ep), "now": np.concatenate(now), "key": keys, "deal": deals,
            **{t: np.concatenate(v) for t, v in ex.items()}}, {k: np.concatenate(v) for k, v in edits.items()}


def _spec(designs, targets):
    """One reader's outputs over its rows (the union of the targets' design rows): (rows, [(target, out slice, Y, M)]),
    Y and M aligned to rows: binary Y float with M its examples; multinomial Y long, -1 where the row has none."""
    rows = np.unique(np.concatenate([designs[t][0] for t in targets]))
    at = {r: i for i, r in enumerate(rows)}
    parts, width = [], 0
    for t in targets:
        r, names, Y, M = designs[t]
        u = np.array([at[x] for x in r])
        if M is None:
            Yu = np.full(len(rows), -1, np.int64)
            Yu[u] = Y
            parts.append((t, slice(width, width + len(names)), Yu, None))
        else:
            Yu, Mu = np.zeros((len(rows), len(names)), np.float32), np.zeros((len(rows), len(names)), bool)
            Yu[u], Mu[u] = Y, M
            parts.append((t, slice(width, width + len(names)), Yu, Mu))
        width += len(names)
    return rows, parts, width


def _batches(d, rows, sel, shuffle_rng=None):
    """Episode batches of the spec rows at `sel` (bool over rows): [(row positions, tapes, nows)]."""
    by_ep = collections.defaultdict(list)
    for p in np.flatnonzero(sel):
        by_ep[int(d["ep"][rows[p]])].append(p)
    eps = list(by_ep)
    if shuffle_rng is not None:
        shuffle_rng.shuffle(eps)
    out = []
    for b in range(0, len(eps), BATCH_EPISODES):
        group = eps[b:b + BATCH_EPISODES]
        out.append(([by_ep[e] for e in group], [d["tapes"][e] for e in group],
                    [d["now"][rows[by_ep[e]]].astype(np.int64) for e in group]))
    return out


def _outputs(model, batch):
    """(row positions [n], outputs [n, width]) of one batch, the padded steps dropped."""
    positions, tapes, nows = batch
    z = model(tapes, nows)
    steps = max(len(n) for n in nows)
    flat = [s * steps + t for s, n in enumerate(nows) for t in range(len(n))]
    return np.concatenate(positions), z[torch.as_tensor(flat, device=z.device)]


def _loss(z, pos, parts, device):
    total = z.new_zeros(())
    for _t, sl, Y, M in parts:
        if M is None:
            y = torch.as_tensor(Y[pos], device=device)
            if (y >= 0).any():
                total = total + F.cross_entropy(z[y >= 0, sl], y[y >= 0])
        else:
            m = torch.as_tensor(M[pos], device=device)
            if m.any():
                total = total + F.binary_cross_entropy_with_logits(z[:, sl][m], torch.as_tensor(Y[pos], device=device)[m])
    return total


def _evaluate(model, batches, parts, device):
    """(mean loss over batches, {row position: outputs}) without gradients."""
    model.eval()
    losses, outs = [], {}
    with torch.no_grad():
        for batch in batches:
            pos, z = _outputs(model, batch)
            losses.append(float(_loss(z, pos, parts, device)))
            outs.update(zip(pos.tolist(), z.cpu()))
    model.train()
    return float(np.mean(losses)) if losses else float("inf"), outs


def _train(d, rows, parts, width, train_sel, val_sel, lr, vocab_size, wide, device, log):
    """One reader trained by Adam at lr, stopped early on the fold-0 loss: (model at its best epoch, best loss, epochs)."""
    model = Reader(vocab_size, width, wide).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(0)
    val = _batches(d, rows, val_sel)
    best, best_state, since, epoch = float("inf"), None, 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.time()
        for batch in _batches(d, rows, train_sel, rng):
            pos, z = _outputs(model, batch)
            loss = _loss(z, pos, parts, device)
            opt.zero_grad()
            loss.backward()
            opt.step()
        v, _outs = _evaluate(model, val, parts, device)
        log(f"    lr {lr:g} epoch {epoch}: fold-0 loss {v:.4f} ({time.time() - t0:.0f} s)")
        if v < best:
            best, best_state, since = v, copy.deepcopy(model.state_dict()), 0
        else:
            since += 1
            if since >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best, epoch


def _scores(outs, d, rows, parts, designs, train_row):
    """{target: test scores in fit_target's layout} from a reader's outputs at the test rows."""
    at = {int(r): p for p, r in enumerate(rows)}
    out = {}
    for t, sl, _Y, _M in parts:
        r, _names, Y, M = designs[t]
        test = ~train_row[r]
        z = torch.stack([outs[at[int(x)]][sl] for x in r[test]]).numpy()
        out[t] = (z.argmax(1) == Y[test]).astype(np.float64) if M is None else z[M[test]].astype(np.float64)
    return out


def _test_examples(d, designs, target, train_row, group0):
    """fit_target's test-example layout for one deck's design: ({game, label, group}, groups used)."""
    r, names, Y, M = designs[target]
    test = ~train_row[r]
    keys = [d["key"][x] for x in r[test]]
    if M is None:
        return {"game": keys, "label": np.ones(int(test.sum()), bool), "group": np.zeros(int(test.sum()), np.int64)}, 0
    ri, ni = np.nonzero(M[test])
    return {"game": [keys[i] for i in ri], "label": Y[test][ri, ni].astype(bool), "group": group0 + ni}, len(names)


def b_stage(out_dir, tasks, decks, wide, device, log=print):
    _decklists, vocab, _ctxs, _tables = play._pool()
    results = {"wide": wide, "decks": {}}
    scores = {t: collections.defaultdict(list) for t in mp.TARGETS}
    examples = {t: [] for t in mp.TARGETS}
    groups = dict.fromkeys(mp.TARGETS, 0)
    control = None
    for deck in decks:
        d, edits = _load_b(out_dir, tasks, deck)
        train_row = np.array([mp.is_train(x) for x in d["deal"]])
        designs = {t: mp._design(d[t], train_row, t) for t in mp.TARGETS}
        designs = {t: v for t, v in designs.items() if v is not None}
        fold0 = np.array([mp.fold_of(x) == 0 for x in d["deal"]])
        res = results["decks"][deck] = {"episodes": len(d["tapes"]), "rows": int(len(d["ep"])), "readers": {}}
        runs = [((t,), t) for t in designs] + ([(tuple(designs), "all")] if len(designs) > 1 else [])
        for targets, label in runs:
            rows, parts, width = _spec(designs, targets)
            tr, f0 = train_row[rows] & ~fold0[rows], train_row[rows] & fold0[rows]
            test_batches = _batches(d, rows, ~train_row[rows])
            fits = {}
            for lr in LRS:
                log(f"  b {deck} {label}: lr {lr:g}")
                fits[lr] = _train(d, rows, parts, width, tr, f0, lr, vocab.size, wide, device, log)
            lr = min(fits, key=lambda k: fits[k][1])
            model, best, epochs = fits[lr]
            _l, outs = _evaluate(model, test_batches, parts, device)
            name = "one_fact" if label != "all" else "all_facts"
            for t, s in _scores(outs, d, rows, parts, designs, train_row).items():
                scores[t][name].append(s)
            res["readers"][label] = {"lr": lr, "fold0_loss": {str(k): v[1] for k, v in fits.items()}, "epochs": epochs}
            if label == "all":
                continue
            for frac in CURVE:
                deal_in = np.array([mp._unit(x, "curve|") < frac for x in d["deal"]])
                log(f"  b {deck} {label}: {frac:.0%} of the train games")
                m, _b, ep = _train(d, rows, parts, width, tr & deal_in[rows], f0, lr, vocab.size, wide, device, log)
                _l, outs = _evaluate(m, test_batches, parts, device)
                for t, s in _scores(outs, d, rows, parts, designs, train_row).items():
                    scores[t][f"one_fact_{frac:g}"].append(s)
                res["readers"][label][f"epochs_{frac:g}"] = ep
            if label == "brainstorm_top" and len(edits.get("row", ())):
                control = _control(model, d, edits, designs[label], train_row, device)
        for t in designs:
            ex, n = _test_examples(d, designs, t, train_row, groups[t])
            examples[t].append(ex)
            groups[t] += n
    fits = {}
    for t in mp.TARGETS:
        if not examples[t]:
            fits[t] = None
            continue
        ex = {"game": sum((e["game"] for e in examples[t]), []), "label": np.concatenate([e["label"] for e in examples[t]]),
              "group": np.concatenate([e["group"] for e in examples[t]])}
        full = {k: np.concatenate(v) for k, v in scores[t].items() if len(v) == len(examples[t])}
        fits[t] = (ex, full, None, None)
    results["targets"] = network_intervals(fits, device)
    results["positive_control"] = control
    return results


def _control(model, d, edits, design, train_row, device):
    """The positive control: the T2 reader through A1's edits at test-game decisions whose two cards are kept classes;
    its follow rate (module docstring)."""
    names = design[1]
    sel = ~train_row[edits["row"]] & np.isin(edits["old"], names) & np.isin(edits["new"], names)
    follow, games = [], []
    model.eval()
    with torch.no_grad():
        for k in np.flatnonzero(sel):
            tape = swapped(d["tapes"][edits["ep"][k]], int(edits["i"][k]), int(edits["i"][k]) + 1)
            z = model([tape], [np.array([edits["now"][k]], np.int64)])
            follow.append(float(names[int(z.argmax(1))] == edits["new"][k]))
            games.append(d["key"][edits["row"][k]])
    rate, iv = _game_interval(np.array(follow), games)
    return {"decisions": int(sel.sum()), "follow_rate": rate, "interval": iv,
            "suspect": None if rate is None else rate < CONTROL}


# ---- report -------------------------------------------------------------------------------------------------------------

def report_stage(out_dir, arms, baselines):
    out = Path(out_dir)
    load = {k: json.loads((out / f"{k}.json").read_text()) for k in ("a1", "a2", "b") if (out / f"{k}.json").exists()}
    summary = {"arms": list(arms), "baselines": list(baselines), "fail_line": FAIL_LINE}
    if "b" in load:
        verdicts, climbing = {}, {}
        for t, rule in (("brainstorm_top", T2_PASS), ("opponent_casts", T3_PASS)):
            r = load["b"]["targets"].get(t) or {}
            if "one_fact" not in r:
                verdicts[t] = None
                continue
            full, half = r["one_fact"], r.get("one_fact_0.5")
            verdicts[t] = ("pass" if full["point"] >= rule else "fail" if full["interval"][0] <= FAIL_LINE[t]
                           else "partial")
            # the learning-curve guard: short of the pass line while the full data still beats half of it
            climbing[t] = bool(half and verdicts[t] != "pass" and full["point"] > half["interval"][1])
        r = (load["b"]["targets"].get("revealed_hand") or {}).get("one_fact")
        verdicts["revealed_hand"] = None if r is None else ("gain" if r["interval"][0] > FAIL_LINE["revealed_hand"]
                                                           else "no gain")
        summary["b_verdicts"], summary["b_short_of_data"] = verdicts, climbing
        summary["b_design"] = ("interpretable" if verdicts["brainstorm_top"] == verdicts["opponent_casts"] == "pass"
                               else "the design is the limit" if "fail" in verdicts.values() else "to the owner")
    if "a1" in load:
        summary["a1_verdicts"] = {arm: {k: v["verdict"] for k, v in n["stages"].items()}
                                  for arm, n in load["a1"]["networks"].items()}
    if "b" in load and load["b"].get("positive_control"):
        summary["positive_control_suspect"] = load["b"]["positive_control"]["suspect"]
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    for p in [*(out / f"{k}.json" for k in load), out / "b_wide.json", out / "summary.json"]:
        if p.exists():
            shutil.copy(p, DOC_DIR / p.name)
    for layer, p in PROBE_JSONS.items():
        shutil.copy(p, DOC_DIR / f"probe_{layer}.json")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", required=True, help="comma list of the memory arm's leagues")
    ap.add_argument("--baselines", required=True, help="comma list of the baseline leagues")
    ap.add_argument("--ids", required=True, help="comma list of snapshot ids")
    ap.add_argument("--games", type=int, default=300, help="games per (pairing, deck, id), as the probe")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--stage", choices=("play", "a2", "a1", "b", "report", "all"), default="all")
    ap.add_argument("--decks", help="comma list: only these decks' tasks")
    ap.add_argument("--chunks", help="comma list: only these chunks")
    ap.add_argument("--wide", action="store_true", help="b: the wider reader, to b_wide.json")
    ap.add_argument("--out", default="../logs/record_trace_2026-12-27")
    ap.add_argument("--floor", default="../logs/memory_2026-12-25/memory_probe_floor")
    args = ap.parse_args(argv)
    arms, baselines = args.arms.split(","), args.baselines.split(",")
    ids = [int(i) for i in args.ids.split(",")]
    networks = arms + baselines
    dirs = {name: str(CHECKPOINTS_DIR / name) for name in networks}
    decks = sorted(set.intersection(*(set(available_decks(dirs[n])) for n in networks)))
    if args.decks:
        decks = [d for d in decks if d in args.decks.split(",")]
    for name in networks:
        for d in decks:
            for i in ids:
                history.snapshot_path(dirs[name], d, i)
    tasks = mp.tasks_of(arms, baselines, decks, ids, args.games)
    if args.chunks:
        tasks = [t for t in tasks if t[4] in {int(c) for c in args.chunks.split(",")}]
    out = Path(args.out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stages = ("play", "a2", "a1", "b", "report") if args.stage == "all" else (args.stage,)
    if "play" in stages:
        (out / "data").mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        jobs = [(str(out), args.floor, t, arms, networks, dirs) for t in tasks]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for line in ex.map(play_task, jobs):
                print(line, flush=True)
        print(f"play: {len(tasks)} tasks in {time.time() - t0:.0f} s", flush=True)
    if "a2" in stages:
        (out / "a2.json").write_text(json.dumps(a2_stage(out, tasks, arms, baselines, device), indent=1))
    if "a1" in stages:
        (out / "a1.json").write_text(json.dumps(a1_stage(out, args.floor, tasks, arms, device), indent=1))
    if "b" in stages:
        result = b_stage(out, tasks, decks, args.wide, device, log=lambda m: print(m, flush=True))
        (out / ("b_wide.json" if args.wide else "b.json")).write_text(json.dumps(result, indent=1))
    if "report" in stages:
        report_stage(out, arms, baselines)


if __name__ == "__main__":
    main()
