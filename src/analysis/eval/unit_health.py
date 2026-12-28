"""Unit-level health of a league's networks: are units going inactive, saturating or collapsing in rank as training goes on?

  python analysis/eval/unit_health.py --league small_v2 --ids 26,103,259,519 [--decks a,b] [--games 4] [--seed 0]
                                      [--out FILE.json]

--league is a name under checkpoints/ or a path; --ids are snapshot ids (id k is taken at (k + 1) x 192 games per deck) and the
word `live` stands for the live networks. States are collected ONCE, by playing the league's LIVE networks (each deck as the
recorded seat against every deck, sampled play, --games games per pairing), and then replayed through every requested network, so
every age is measured on the same states. Run it on a new architecture's snapshot at about 5,000 games per deck as the health gate
of docs/PLAN.md section 2; it plays games, so keep it off a training window (6-core budget).

Per layer (per deck, then the mean over decks is printed):
  low_activity_frac  share of units whose mean |activation| is under 2.5% of the layer's mean (the dormant-neuron score of Sokar
                     et al. 2023; a unit that has stopped responding)
  constant_frac      share of units whose standard deviation across states is under 2.5% of the layer's mean (a unit that outputs
                     the same value whatever it sees; dead units are constant too)
  saturated_frac     tanh and GRU layers only: share of units with mean |activation| above 0.95 (pinned at a rail)
  rank_ratio         effective rank / units, where the effective rank is the smallest k whose k largest singular values hold 99%
                     of the total singular-value mass of the mean-centred activations (the features' usable dimensionality)
Layers: trunk_out (the FiLM/tanh trunk's output, the recurrent layer's input), gru_out, ffn_first / ffn_last (the ReLU feed-forward
hidden units of the first and last encoder layer, real tokens only), token_reps (the encoder's output, averaged over each state's
real tokens). A memory network (the memory arm, SetTransformer(memory=True)) adds ffn_memory: the ReLU hidden units of its
record-reading block's feed-forward (mem_ff1), real card tokens only (not the record query's row). It is measured and listed only
for such a network; the gate holds it, like ffn_last, to at most 10% near-inactive units (docs/PLAN.md section 4 item 1)."""
import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from repo_paths import CHECKPOINTS_DIR, SRC_DIR

THRESHOLD = 0.025  # "low activity" / "constant" cut, as a fraction of the layer's mean
SATURATED = 0.95
MASS = 0.99  # share of the singular-value mass the effective rank must hold
LAYERS = ("trunk_out", "gru_out", "ffn_first", "ffn_last", "token_reps")  # every network's
MEMORY_LAYER = "ffn_memory"  # a memory network's only, listed after LAYERS
TANH_LAYERS = ("trunk_out", "gru_out")


def layer_stats(acts, saturated=False):
    """acts: [states, units] float tensor -> the per-layer measures documented above, as plain floats."""
    import torch

    assert acts.ndim == 2 and acts.shape[0] >= 2, f"need a [states >= 2, units] matrix, got {tuple(acts.shape)}"
    mean_abs = acts.abs().mean(0)
    std = acts.std(0)
    out = {
        "units": int(acts.shape[1]),
        "low_activity_frac": float((mean_abs <= THRESHOLD * mean_abs.mean()).float().mean()),
        "constant_frac": float((std <= THRESHOLD * std.mean()).float().mean()),
    }
    sv = torch.linalg.svdvals(acts - acts.mean(0, keepdim=True))
    # A layer with no variation at all has no directions: rank 0 (not 1, and never more than its units).
    out["effective_rank"] = 0 if float(sv.sum()) == 0.0 else min(int((torch.cumsum(sv, 0) / sv.sum() < MASS).sum()) + 1, len(sv))
    out["rank_ratio"] = out["effective_rank"] / acts.shape[1]
    if saturated:
        out["saturated_frac"] = float((mean_abs > SATURATED).float().mean())
    return out


def episode_spans(buf):
    """[(start, end)] of each episode in a RolloutBuffer (it ends where `done` is True)."""
    spans, start = [], 0
    for i, done in enumerate(buf.done):
        if done:
            spans.append((start, i + 1))
            start = i + 1
    return spans


def _episode_memory(encoder, steps):
    """The RecordMemory of one episode (S = 1) as ppo_update builds it: steps are the episode's buffer.memory entries,
    (tape, now) each, every one holding the episode's one tape. Each step reads the window record_tokens.window gives it."""
    import numpy as np
    import torch

    from rl.model.record_tokens import pad_tapes, window

    assert steps and all(m is not None for m in steps), "replaying a memory network needs every step's (tape, now) memory"
    tape = steps[0][0]
    assert all(m[0] is tape for m in steps), "every step of an episode must hold the episode's one tape"
    now = np.array([m[1] for m in steps], dtype=np.int64)
    lo, hi = window(tape, now, encoder.memory_events)
    batch = pad_tapes([tape], "cpu")
    rows = [torch.as_tensor(np.asarray(a, dtype=np.int64))[None] for a in (lo, hi, now)]
    return encoder.record_memory(encoder.embed_record(batch), batch.pad, *rows)


def replay_episode(net, buf, start, end, steps=None):
    """Rows start to end of `buf`, one episode, replayed through `net` exactly as ppo_update does (recurrent state fresh,
    previous action and pointer pick as input; a memory network reads each step's window of the episode's record tape).
    steps: the episode's (tape, now) memory, buf.memory[start:end] by default (record_trace passes an edited copy).
    Returns (mine, theirs, reps, pad, logits, value, mask): the encoder's outputs and padding mask, the network's
    combined logits and value, and the full legal-action mask [steps, fixed + tokens] the logits are read under (the
    forward masks only the pointer part)."""
    import numpy as np
    import torch

    from rl.model.arch import pad_token_batch
    from rl.model.deck import previous_pointer_inputs

    n_steps, n_fixed = end - start, net.non_targeting_head.out_features
    vocab_idx, feats, pad, _identities = pad_token_batch(buf.token_lists[start:end])
    mem = None
    if net.encoder.memory:
        mem = _episode_memory(net.encoder, buf.memory[start:end] if steps is None else steps)
    mine, theirs, reps = net.encoder(vocab_idx, feats, pad, feats[:, :, -1], memory=mem)
    mask = torch.zeros(n_steps, n_fixed + vocab_idx.shape[1], dtype=torch.bool)
    for i, stored in enumerate(buf.mask[start:end]):
        mask[i, :n_fixed] = torch.as_tensor(stored[:n_fixed])
        pointer_part = stored[n_fixed:]
        mask[i, n_fixed:n_fixed + len(pointer_part)] = torch.as_tensor(pointer_part)
    previous = [-1] + [buf.action[j] for j in range(start, end - 1)]
    logits, value, _hidden = net(
        mine, theirs, torch.as_tensor(np.array(buf.scalar[start:end]), dtype=torch.float32), reps, mask[:, n_fixed:],
        seq=(1, n_steps), prev_action=net.prev_action_symbols(previous),
        prev_pointer=previous_pointer_inputs(vocab_idx, feats, previous, (1, n_steps), n_fixed))
    return mine, theirs, reps, pad, logits, value, mask


def replay_activations(net, buffers):
    """Replays every episode of `buffers` through `net` (replay_episode, each step's memory from buffer.memory) and
    returns {layer: [rows, units] tensor} for the layers in the module docstring: LAYERS, then MEMORY_LAYER for a memory
    network."""
    import torch

    memory = net.encoder.memory
    acts = {name: [] for name in LAYERS + ((MEMORY_LAYER,) if memory else ())}
    pending = {}  # this episode's raw feed-forward outputs, cut to its real tokens once its padding mask is known
    layers = net.encoder.encoder.layers

    def ffn_hook(name):
        def hook(_module, _inputs, output):
            pending[name] = torch.relu(output).detach()
        return hook

    hooks = [
        net.gru.register_forward_pre_hook(lambda _m, inputs: acts["trunk_out"].append(inputs[0][0, :, :net.hidden_size].detach())),
        net.gru.register_forward_hook(lambda _m, _inputs, output: acts["gru_out"].append(output[0][0].detach())),
        layers[0].linear1.register_forward_hook(ffn_hook("ffn_first")),
        layers[len(layers) - 1].linear1.register_forward_hook(ffn_hook("ffn_last")),
    ]
    if memory:
        hooks.append(net.encoder.mem_ff1.register_forward_hook(ffn_hook(MEMORY_LAYER)))
    try:
        with torch.no_grad():
            for buf in buffers:
                for start, end in episode_spans(buf):
                    pending.clear()
                    _mine, _theirs, reps, pad, _logits, _value, _mask = replay_episode(net, buf, start, end)
                    real = (~pad).unsqueeze(-1)
                    acts["token_reps"].append((reps * real).sum(1) / real.sum(1).clamp(min=1))
                    for name in ("ffn_first", "ffn_last"):  # real tokens only
                        acts[name].append(pending[name][~pad])
                    if memory:  # [1, steps, tokens + 1, ff]: each step's card rows, then the record query's
                        out = pending[MEMORY_LAYER]
                        acts[MEMORY_LAYER].append(out.reshape(-1, pad.shape[1] + 1, out.shape[-1])[:, :-1][~pad])
    finally:
        for hook in hooks:
            hook.remove()
    return {name: torch.cat([a.reshape(-1, a.shape[-1]) for a in parts]) for name, parts in acts.items()}


def collect_states(league_dir, decks, games_per_pairing, seed):
    """{deck: [RolloutBuffer, ...]}: that deck's seat in games against every deck, all played by the league's live networks. A memory
    league's games keep the game record (collect_rollout's switch), so its buffers carry each step's memory for the replay."""
    import torch

    from evaluation import play
    from rl.decision.agent import SeatAgent
    from rl.rewards import deploy_reward_v6
    from rl.training.train import _constant_pairing, collect_rollout

    decklists, _vocab, deck_ctxs, _tables = play._pool()
    torch.manual_seed(seed)
    out = {deck: [] for deck in decks}
    for i, a in enumerate(decks):
        for j, b in enumerate(decks):
            net_a, mull_a = play._load(league_dir, a)
            net_b, mull_b = play._load(league_dir, b)
            agents = [SeatAgent(net_a, mull_a, deck_ctxs[a]), SeatAgent(net_b, mull_b, deck_ctxs[b])]
            pairing = _constant_pairing(agents, [decklists[a], decklists[b]], [deploy_reward_v6] * 2, [a, None])
            got, _mulligan, _played = collect_rollout(pairing, games_per_pairing, 120, random.Random(seed * 1009 + i * 31 + j),
                                                      device="cpu", record=True)
            out[a].append(got[a])
    return out


def measure(league_dir, ids, decks, states):
    """{id: {deck: {layer: layer_stats}}} for every id (a snapshot id or "live") and deck, on the same states."""
    from evaluation import play

    results = {}
    for ident in ids:
        results[ident] = {}
        for deck in decks:
            net, _mulligan = play._load(league_dir, deck, None if ident == "live" else int(ident))
            net.eval()
            acts = replay_activations(net, states[deck])
            results[ident][deck] = {"states": int(acts["gru_out"].shape[0])}
            for layer, a in acts.items():
                results[ident][deck][layer] = layer_stats(a, saturated=layer in TANH_LAYERS)
    return results


def mean_over_decks(per_deck):
    """{layer: {measure: mean}} from {deck: {layer: stats}}, over the layers the first deck's network has."""
    decks = list(per_deck)
    out = {}
    for layer in (k for k in per_deck[decks[0]] if k != "states"):
        keys = [k for k in per_deck[decks[0]][layer] if k != "units"]
        out[layer] = {k: sum(per_deck[d][layer][k] for d in decks) / len(decks) for k in keys}
    return out


def report_lines(results):
    """The mean-over-decks table, one row per (id, layer)."""
    lines = [f"{'id':>6s}  {'layer':16s} {'low_activity':>12s} {'constant':>9s} {'saturated':>10s} {'rank/units':>11s}"]
    for ident, per_deck in results.items():
        for layer, stats in mean_over_decks(per_deck).items():
            sat = f"{stats['saturated_frac']:10.3f}" if "saturated_frac" in stats else f"{'':>10s}"
            lines.append(f"{ident:>6s}  {layer:16s} {stats['low_activity_frac']:12.3f} {stats['constant_frac']:9.3f} {sat} "
                         f"{stats['rank_ratio']:11.3f}")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--league", required=True, help="a name under checkpoints/, or a path")
    ap.add_argument("--ids", required=True, help="comma list of snapshot ids and/or `live`")
    ap.add_argument("--decks", help="comma list (default: every deck with a live.pt)")
    ap.add_argument("--games", type=int, default=4, help="games per (deck, opponent deck) pairing used to collect states")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="write the full per-deck results here as JSON")
    args = ap.parse_args(argv)

    league_dir = Path(args.league)
    league_dir = (league_dir if league_dir.exists() else CHECKPOINTS_DIR / args.league).resolve()
    out = Path(args.out).resolve() if args.out else None
    os.chdir(SRC_DIR)  # build_pool's data paths are relative to src/
    from evaluation.matchups import available_decks

    decks = args.decks.split(",") if args.decks else available_decks(str(league_dir))
    ids = [i.strip() for i in args.ids.split(",")]
    states = collect_states(str(league_dir), decks, args.games, args.seed)
    results = measure(str(league_dir), ids, decks, states)
    print(f"{league_dir.name}: {sum(len(b) for bufs in states.values() for b in bufs)} states over {len(decks)} decks")
    print("\n".join(report_lines(results)))
    if out:
        out.write_text(json.dumps({"league": league_dir.name, "ids": ids, "decks": decks, "results": results}, indent=1))


if __name__ == "__main__":
    main()
