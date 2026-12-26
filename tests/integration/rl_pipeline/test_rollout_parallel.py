"""Tests for rl.training.rollout_parallel: the ProcessPoolExecutor multiprocessing
plumbing for league rollout collection (collect_rollout_league_parallel and
its worker, _league_rollout_worker)."""
import pickle
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from rl.league.league_runner import build_deck_net
from rl.model.arch import SetTransformer
from rl.model.deck import DeckNetwork
from rl.model.record_tokens import RecordTape
from rl.roster import build_pool
from rl.training import rollout_parallel as rp
from rl.training.ppo import ppo_update
from rl.training.rollout_parallel import collect_rollout_league_parallel
from rl.training.train import RolloutBuffer

HORIZON = 20


def test_collect_rollout_league_parallel_smoke():
    # ThreadPoolExecutor stands in for the real ProcessPoolExecutor (same
    # submit()/future.result() interface, no spawn/pickling overhead), but
    # _league_rollout_worker's own build_pool() call still runs for real
    # (conftest.py chdir's to src/ for that reason). The encoder crosses the
    # boundary inside the net's own state_dict, as a registered child.
    _decklists, vocab, _deck_ctxs, fixed_tables = build_pool()
    net = DeckNetwork(SetTransformer(vocab.size), non_targeting_n_actions=len(fixed_tables["mono_red_madness"]), trunk_hidden=(24, 24))
    live_nets = {"mono_red_madness": net}
    all_trunk_hidden = {"mono_red_madness": tuple(layer.out_features for layer in net.trunk_layers)}

    tmp_dir = tempfile.mkdtemp()
    try:
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=1) as executor:
            # stratify_0land_pct=1.0: a single-deck roster always resolves
            # to a self-mirror (checkpoint_rate defaults to 0.0 -- never a
            # snapshot), so this can't actually force the hand (both seats
            # get recorded, collect_rollout's own guard blocks it) -- but it
            # DOES prove the kwarg crosses the executor.submit(...) /
            # _league_rollout_worker(...) process boundary without raising
            # (a positional/keyword mismatch there would surface as a
            # TypeError from collect_rollout's own "stratify_0land_pct > 0.0"
            # comparison, unconditionally, before the guard is even reached).
            buffers_by_deck, _mull_by_deck, games_played, outcomes = collect_rollout_league_parallel(
                "mono_red_madness", live_nets, "deploy_reward_v6", tmp_dir, HORIZON,
                n_games=1, executor=executor, n_workers=1, all_trunk_hidden=all_trunk_hidden,
                stratify_0land_pct=1.0,
            )
    finally:
        shutil.rmtree(tmp_dir)

    assert games_played == 1, "one submitted worker task playing one game must report one game played"
    assert "mono_red_madness" in buffers_by_deck and len(buffers_by_deck["mono_red_madness"]) > 0, (
        "the worker's own build_pool()-rebuilt tables and the DeckNetwork rebuilt with all_trunk_hidden's "
        "trunk widths (encoder included, from the net's own state_dict) must together produce a real rollout"
    )
    assert all(np.isfinite(v) for v in buffers_by_deck["mono_red_madness"].value)
    # 0 entries iff that single game hit a horizon timeout (no winner) --
    # excluded rather than recorded as a loss.
    assert len(outcomes) <= 1 and all(o[2] in (True, False) for o in outcomes), (
        "the worker's own outcome (opponent, snapshot_id, won, was_stratified), when present, must cross the "
        "process boundary intact -- this is what feeds PFSP's record_outcome back in the MAIN process, not the "
        "worker's own read-only pool"
    )
    assert all(o[3] is False for o in outcomes), (
        "a single-deck roster is always a self-mirror (both seats recorded) -- stratify_0land_pct=1.0 above must "
        "still never fire here, proving the boundary crossing didn't accidentally also cross the seat-count guard"
    )
    print(f"rl.training.rollout_parallel collect_rollout_league_parallel smoke test: OK ({(time.time() - t0) * 1000:,.0f}ms)")


def test_a_memory_networks_record_tapes_cross_the_worker_boundary_one_per_episode():
    """The memory arm: a memory network's transitions carry (tape, now), and every step of a seat's episode holds the
    same RecordTape. A process pool pickles a worker's whole result once, so pickle's memo ships each tape once: the main
    process gets back one shared tape per episode (pickling the result here stands in for the process boundary). The
    merged buffer then replays through ppo_update's memory path with the policy the worker played (zero learning rate:
    any KL is replay disagreement)."""
    deck = "mono_red_madness"
    _decklists, vocab, _deck_ctxs, fixed_tables = build_pool()
    torch.manual_seed(0)
    # n_heads = d_model // 16: the worker rebuilds the encoder from the state dict, which implies the head count by d_model
    encoder = {"d_model": 32, "n_heads": 2, "n_layers": 1, "dim_feedforward": 64, "memory": True}
    net = build_deck_net(vocab.size, len(fixed_tables[deck]), (24, 24), encoder)
    state_dict = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    tmp_dir = tempfile.mkdtemp()
    try:
        result = rp._league_rollout_worker(deck, {deck: state_dict}, {deck: (24, 24)}, "deploy_reward_v6", tmp_dir,
                                           HORIZON, 2, 1234)
    finally:
        shutil.rmtree(tmp_dir)
    entries_by_deck, _mull, _logs, played, _outcomes = pickle.loads(pickle.dumps(result))
    assert played == 2
    entries = entries_by_deck[deck]
    assert all(len(entry) == 9 for entry in entries), "an entry is the 8 transition fields, then its memory"
    buf = rp._extend_buffer_from_entries(RolloutBuffer(), entries)
    ends = [i + 1 for i, done in enumerate(buf.done) if done]
    episodes = list(zip([0, *ends[:-1]], ends))
    assert len(episodes) == 4, "a one-deck roster plays mirrors: two games, two seats each"
    tapes = []
    for start, end in episodes:
        tape = buf.memory[start][0]
        assert isinstance(tape, RecordTape) and tape.n_tokens > 0
        assert all(m[0] is tape for m in buf.memory[start:end]), "every step of an episode holds the episode's one tape"
        assert all(0 < m[1] <= tape.n_events for m in buf.memory[start:end])
        tapes.append(tape)
    assert len({id(t) for t in tapes}) == 4, "each episode has its own tape"
    net.train()
    out = ppo_update(net, torch.optim.SGD(net.parameters(), lr=0.0), buf, "cpu", n_epochs=1, batch_size=64,
                     target_kl=None)
    assert out[3] < 1e-6, f"the merged buffer's replay disagrees with the worker's play: approx_kl={out[3]:.2e}"
