"""Branches a league: a NEW league directory holding the live networks, mulligan networks, opponent snapshots and progress of an
existing one, optionally with the inactive feed-forward units of the encoder reset (ReDo, Sokar et al. 2023).

  python analysis/eval/branch_league.py --src small_baseline --dst small_br_const
  python analysis/eval/branch_league.py --src small_baseline --dst small_br_reset --reset-dormant [--threshold 0.025] [--games 4] [--seed 0]

--src / --dst are names under checkpoints/ (or paths). The source is never touched and an existing --dst is refused: a branch is a
fresh league that resumes from the source's state, so the source's run stays exactly as it was. Copied per deck: live.pt (network +
Adam state), mulligan.pt, opponent_stats.json and the active snapshot_<id>.pt window; per league: progress.json and session.txt. Not
copied: metrics.jsonl (the branch starts its own record), archive/ and checks/. Snapshot ids continue from the source's, so the
source's snapshot k and the branch's snapshot k + n are n x 192 games apart.

--reset-dormant: for every deck, an encoder feed-forward hidden unit (first and last encoder layer) whose mean |activation| over the
states a source network plays is at most `threshold` x the layer's mean (the dormant-neuron score; see unit_health.py) gets fresh
incoming weights and bias and ZERO outgoing weights, so the network computes exactly what it did, and its Adam moments are zeroed.
That is the reset of Sokar et al. (2023); how many units it hits per deck and layer is printed and written to <dst>/branch.json."""
import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from repo_paths import CHECKPOINTS_DIR, SRC_DIR

COPIED_PER_DECK = ("live.pt", "mulligan.pt", "opponent_stats.json")
COPIED_PER_LEAGUE = ("progress.json", "session.txt")


def copy_league(src_dir, dst_dir):
    """Copies the resumable state of league `src_dir` into the new directory `dst_dir` (see the module docstring); returns the decks."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    assert src_dir.is_dir(), f"no league at {src_dir}"
    assert not dst_dir.exists(), f"{dst_dir} already exists: a branch is always a new league"
    decks = sorted(p.name for p in src_dir.iterdir() if (p / "live.pt").exists())
    assert decks, f"{src_dir} holds no deck with a live.pt"
    for deck in decks:
        (dst_dir / deck).mkdir(parents=True)
        for name in COPIED_PER_DECK:
            if (src_dir / deck / name).exists():
                shutil.copy2(src_dir / deck / name, dst_dir / deck / name)
        for snapshot in (src_dir / deck).glob("snapshot_*.pt"):
            shutil.copy2(snapshot, dst_dir / deck / snapshot.name)
    for name in COPIED_PER_LEAGUE:
        if (src_dir / name).exists():
            shutil.copy2(src_dir / name, dst_dir / name)
    return decks


def dormant_units(acts, threshold):
    """Boolean [units]: mean |activation| over states at most `threshold` x the layer's mean (the low-activity score of unit_health)."""
    mean_abs = acts.abs().mean(0)
    return mean_abs <= threshold * mean_abs.mean()


def reset_units(layer, units, generator):
    """Resets feed-forward hidden units `units` (indices) of one encoder layer: fresh incoming weights and bias drawn like nn.Linear's
    default initialisation, zero outgoing weights. Returns how many were reset."""
    import torch

    units = torch.as_tensor(units, dtype=torch.long)
    if not len(units):
        return 0
    bound = 1.0 / math.sqrt(layer.linear1.in_features)
    with torch.no_grad():
        layer.linear1.weight[units] = (torch.rand(len(units), layer.linear1.in_features, generator=generator) * 2 - 1) * bound
        layer.linear1.bias[units] = (torch.rand(len(units), generator=generator) * 2 - 1) * bound
        layer.linear2.weight[:, units] = 0.0
    return len(units)


def reset_adam_moments(optimizer, layer, units):
    """Zeroes the Adam moments of the entries `reset_units` just replaced (incoming rows, bias entries, outgoing columns)."""
    import torch

    units = torch.as_tensor(units, dtype=torch.long)
    for param, axis in ((layer.linear1.weight, 0), (layer.linear1.bias, 0), (layer.linear2.weight, 1)):
        state = optimizer.state.get(param)
        if not state:
            continue
        for key in ("exp_avg", "exp_avg_sq"):
            state[key].index_fill_(axis, units, 0.0)


def apply_reset(src_dir, dst_dir, decks, threshold, games, seed):
    """Resets the dormant units of every deck's network in `dst_dir` (states are played by the source league's live networks).
    Returns {deck: {layer name: [units reset, units]}}."""
    import torch

    from analysis.eval import unit_health
    from evaluation import play
    from rl import checkpoint as ckpt_io
    from rl.league import league_runner

    _decklists, vocab, _ctxs, tables = play._pool()
    states = unit_health.collect_states(str(src_dir), decks, games, seed)
    generator = torch.Generator().manual_seed(seed)
    report = {}
    for deck in decks:
        path = Path(dst_dir) / deck / "live.pt"
        net = league_runner.build_deck_net(vocab.size, len(tables[deck]), ckpt_io.trunk_hidden_from_deck_checkpoint(str(path)),
                                           ckpt_io.encoder_from_deck_checkpoint(str(path)))
        optimizer = torch.optim.Adam(net.parameters())
        ckpt_io.load_deck_checkpoint(str(path), net, optimizer)
        acts = unit_health.replay_activations(net.eval(), states[deck])
        layers = net.encoder.encoder.layers
        report[deck] = {}
        for name, index in (("ffn_first", 0), ("ffn_last", len(layers) - 1)):
            if name == "ffn_last" and len(layers) == 1:
                break  # one layer: ffn_first IS the last layer
            units = torch.nonzero(dormant_units(acts[name], threshold)).flatten()
            reset_units(layers[index], units, generator)
            reset_adam_moments(optimizer, layers[index], units)
            report[deck][name] = [len(units), units.tolist()]
        ckpt_io.save_deck_checkpoint(str(path), net, optimizer)
    return report


def resolve(name):
    """A league given by path (when that exists) or by name under checkpoints/."""
    path = Path(name)
    return (path if path.exists() else CHECKPOINTS_DIR / name).resolve()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--reset-dormant", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.025)
    ap.add_argument("--games", type=int, default=4, help="games per deck pairing played to collect the states the reset reads")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    src, dst = resolve(args.src), resolve(args.dst)
    decks = copy_league(src, dst)
    meta = {"src": src.name, "dst": dst.name, "when": time.strftime("%Y-%m-%d %H:%M:%S"), "decks": decks, "reset_dormant": args.reset_dormant}
    print(f"branched {src.name} -> {dst.name}: {len(decks)} decks, progress {json.loads((dst / 'progress.json').read_text())}")
    if args.reset_dormant:
        import os

        os.chdir(SRC_DIR)  # build_pool's data paths are relative to src/
        report = apply_reset(src, dst, decks, args.threshold, args.games, args.seed)
        meta.update(threshold=args.threshold, games_per_pairing=args.games, seed=args.seed,
                    reset={d: {k: v[0] for k, v in layers.items()} for d, layers in report.items()})
        for deck, layers in report.items():
            print(f"  {deck:16s} " + "  ".join(f"{name}: {count} units reset" for name, (count, _units) in layers.items()))
    (dst / "branch.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
