"""The encoder is run twice per decision: once while playing (batch of 1, inference mode, token list as built) and
again inside ppo_update (episodes padded together into minibatches, grad mode, recurrent state replayed from zero).
PPO is only valid if those two agree: at the moment of the update the new policy equals the old one, so every
importance ratio is exactly 1. ppo_update itself reports the KL it measures; with a zero learning rate the weights
don't move, so that KL is pure replay disagreement.

A memory encoder adds the game record to what must agree. While playing, each decision reads its window of the seat's
record through the agent's per-game cache (rl.decision.agent._RecordCache, a few new tokens embedded at a time); the
update embeds each chunk's whole record tapes at once and reads every step's window through the memory block's band
mask (rl.training.ppo.ppo_update, THE MEMORY REPLAY). memory_events=8 makes the window slide in these short games
(every seat's first decision already follows more than 8 record events), so the band mask's lower edge is exercised;
the default 512 never cuts their records."""
import random

import pytest
import torch

import game
from rl.decision.action_bridge import build_fixed_action_table
from rl.decision.agent import AlwaysKeep, SeatAgent
from rl.league.league_runner import build_deck_net
from rl.model.features import CardVocab
from rl.model.record_tokens import DEFAULT_MEMORY_KINDS, RecordTape
from rl.rewards import flat_win_loss_reward
from rl.roster import TOKEN_DEFS
from rl.training.ppo import ppo_update
from rl.training.train import RolloutBuffer, _constant_pairing, collect_rollout
from component.agent_pipeline.test_memory_cache import SMALL, _window_case
from component.agent_pipeline.test_memory_cache import _pool as _cache_pool
from support.ppo_reference import make_token_buffer, sgd

ENC = {"d_model": 32, "n_heads": 2, "n_layers": 2, "dim_feedforward": 64}
ENCODERS = {"baseline": ENC, "memory": {**ENC, "memory": True}, "memory-window-8": {**ENC, "memory": True, "memory_events": 8}}
TOKENS = TOKEN_DEFS  # every token/pseudo-card the engine can put on a battlefield or the stack


def _play(seed, deck_a, deck_b, n_games=3, horizon=40, encoder="baseline"):
    torch.manual_seed(seed)
    lists = [game.parse_decklist_file(f"../data/{d}.txt") for d in (deck_a, deck_b)]
    vocab = CardVocab(lists, token_card_defs=TOKENS)
    same = deck_a == deck_b
    nets, agents = [], []
    for dl in lists[:1] if same else lists:  # a mirror is ONE network playing both seats (both record into bucket "m")
        table = build_fixed_action_table(dl, token_card_defs=TOKENS)
        net = build_deck_net(vocab.size, len(table), trunk_hidden=(32, 32), encoder=ENCODERS[encoder])
        net.eval()
        nets.append(net)
        agents.append(SeatAgent(net, AlwaysKeep(), (vocab, table)))
    if same:
        agents = agents * 2
    pairing = _constant_pairing(agents, lists, [flat_win_loss_reward()] * 2, ["m", "m" if same else None])
    buffers, _mull, _n = collect_rollout(pairing, n_games, horizon=horizon, rng=random.Random(seed), device="cpu")
    return nets[0], buffers["m"]


def _episodes(buf):
    """The buffer split into one sub-buffer per episode (a trajectory ends at done=True)."""
    out, cur = [], RolloutBuffer()
    for i in range(len(buf)):
        cur.add(buf.token_lists[i], buf.scalar[i], buf.mask[i], buf.action[i], buf.logp[i], buf.value[i], buf.reward[i], buf.done[i],
                memory=buf.memory[i])
        if buf.done[i]:
            out.append(cur)
            cur = RolloutBuffer()
    assert len(cur) == 0, "buffer ends mid-episode"
    return out


def _worst_kl(net, buf, group, **update_kwargs):
    """(largest approx_kl, largest clip fraction, largest per-step |log-ratio|) over every minibatch of `group` whole
    episodes. ppo_update reports only its LAST minibatch's KL, so each group is run as its own update (one minibatch
    each), covering every episode. The KL is a mean over steps; the |log-ratio| is the single worst step, which a
    disagreement confined to a few late steps moves when the mean barely does."""
    net.train()
    opt = torch.optim.SGD(net.parameters(), lr=0.0)  # weights never move: any KL is replay disagreement
    eps = _episodes(buf)
    worst, clip, ratio = 0.0, 0.0, 0.0
    for i in range(0, len(eps), group):
        sub = RolloutBuffer()
        for e in eps[i:i + group]:
            sub.extend(e)
        stats = {}
        out = ppo_update(net, opt, sub, "cpu", n_epochs=1, batch_size=group, target_kl=None, stats_out=stats, **update_kwargs)
        worst, clip, ratio = max(worst, out[3]), max(clip, out[4]), max(ratio, stats["max_abs_log_ratio"])
    return worst, clip, ratio


@pytest.mark.parametrize("encoder", list(ENCODERS))
@pytest.mark.parametrize("decks", [("mono_red_madness", "mono_red_madness"), ("elves", "rakdos_madness")])
@pytest.mark.parametrize("group", [1, 2, 64])
def test_replaying_a_rollout_through_the_update_path_reproduces_the_policy(decks, group, encoder):
    net, buf = _play(0, *decks, encoder=encoder)
    assert len(buf) >= 20, f"only {len(buf)} recorded decisions"
    n_fixed = net.non_targeting_head.out_features
    assert any(a >= n_fixed for a in buf.action), "no pointer pick recorded: the previous-pointer memory went untested"
    kl, clip, ratio = _worst_kl(net, buf, group)
    assert kl < 1e-6, f"replay disagrees with rollout: approx_kl={kl:.2e}"
    assert clip == 0.0
    assert ratio < 1e-5, f"replay disagrees with rollout at some step: max |log-ratio| {ratio:.2e}"


def test_the_previous_pointer_input_is_part_of_what_the_update_replays(monkeypatch):
    """Negative control for the previous-pointer memory: if the update path stopped feeding it, the replay would no
    longer match the rollout (which does feed it)."""
    import rl.training.ppo as ppo_mod
    net, buf = _play(0, "mono_red_madness", "mono_red_madness")
    real = ppo_mod.previous_pointer_inputs
    monkeypatch.setattr(ppo_mod, "previous_pointer_inputs", lambda v, f, p, seq, n: tuple(torch.zeros_like(t) for t in real(v, f, p, seq, n)))
    kl, _clip, _ratio = _worst_kl(net, buf, 64)
    assert kl > 1e-5, f"dropping the previous-pointer input went undetected: approx_kl={kl:.2e}"


def test_the_equivalence_measure_is_sensitive():
    """Negative control: nudge the encoder after collection and the same measure must light up."""
    net, buf = _play(1, "mono_red_madness", "mono_red_madness")
    with torch.no_grad():
        for p in net.encoder.parameters():
            p.add_(0.05 * torch.randn_like(p))
    kl, _clip, _ratio = _worst_kl(net, buf, 64)
    assert kl > 1e-4, f"a perturbed encoder went undetected: approx_kl={kl:.2e}"


def test_the_record_is_part_of_what_the_update_replays(monkeypatch):
    """Negative control for the memory replay: if the update path read an empty record (its keys, values and window sums
    zeroed), the replay would no longer match the rollout, which read the real one."""
    import rl.training.ppo as ppo_mod
    net, buf = _play(0, "mono_red_madness", "mono_red_madness", encoder="memory")
    real = ppo_mod._chunk_memory

    def zeroed(*args):
        m = real(*args)
        return m._replace(k=torch.zeros_like(m.k), v=torch.zeros_like(m.v), window_sum=torch.zeros_like(m.window_sum))

    monkeypatch.setattr(ppo_mod, "_chunk_memory", zeroed)
    kl, _clip, _ratio = _worst_kl(net, buf, 64)
    assert kl > 1e-5, f"zeroing the record in the update path went undetected: approx_kl={kl:.2e}"


def test_a_chunked_memory_update_pairs_each_episode_with_its_own_tape(monkeypatch):
    """max_token_rows splits a minibatch into chunks, longest episode first, so a chunk's episodes are not in the
    minibatch's order: each chunk must read its own episodes' tapes, in its own order."""
    import rl.training.ppo as ppo_mod
    net, buf = _play(0, "mono_red_madness", "mono_red_madness", encoder="memory-window-8")
    sizes, real = [], ppo_mod._chunk_memory
    monkeypatch.setattr(ppo_mod, "_chunk_memory", lambda enc, tapes, *a: sizes.append(len(tapes)) or real(enc, tapes, *a))
    kl, clip, ratio = _worst_kl(net, buf, 64, max_token_rows=12000)  # chunks of 2, 3 and 1 episodes
    assert len(sizes) > 1 and max(sizes) > 1, f"chunks of {sizes} episodes: no chunk of several episodes went through"
    assert kl < 1e-6 and clip == 0.0 and ratio < 1e-5, f"a chunked replay disagrees with rollout: approx_kl={kl:.2e}, " \
                                                       f"max |log-ratio| {ratio:.2e}"


def test_the_update_reads_each_steps_window_and_nothing_older():
    """The update half of the record cache's window test, on the cached half's case (agent_pipeline/test_memory_cache.py's
    _window_case): one seat-episode of two decisions, 20 and then 40 enabled record events read, replayed by ppo_update
    from the game's whole record with memory_events=8, so the second decision reads events 32 to 39. Event 31 is later
    than the first decision and older than the second one's window: perturbing it leaves the update unchanged, to float
    rounding (a window sum is a difference of prefix sums, so a token before the window cancels to rounding, not
    exactly). Event 32 is the second window's oldest: perturbing it moves the update."""
    record, decisions, old, inside = _window_case()
    vocab = _cache_pool()[1]
    torch.manual_seed(1)
    net = build_deck_net(vocab.size, 4, (16, 16), {**SMALL, "memory": True, "memory_events": 8})
    buf = make_token_buffer([2], seed=1)  # one two-step episode of random states and legal actions (n_fixed 4)

    def update(rec):
        tape = RecordTape().extend(rec, 0, vocab)  # what seat 0's cache holds at the game's end
        buf.memory = [(tape, sum(e["kind"] in DEFAULT_MEMORY_KINDS for e in rec[:n])) for n in decisions]
        stats = {}
        out = ppo_update(net, sgd(net), buf, "cpu", n_epochs=1, batch_size=1, target_kl=None, stats_out=stats)
        grad = torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])
        return torch.tensor([*out[:5], stats["max_abs_log_ratio"]]), grad

    base, base_grad = update(record)
    assert [now for _tape, now in buf.memory] == [20, 40]
    record_grad = net.encoder.rec_out.weight.grad
    assert record_grad is not None and record_grad.abs().max() > 0, "the record's token MLP got no gradient: it would never train"
    out, grad = update(old)
    assert (out - base).abs().max() < 1e-6 and (grad - base_grad).abs().max() < 1e-6, \
        f"event 31 is outside both windows, yet the update moved by {(grad - base_grad).abs().max():.2e}"
    out, grad = update(inside)
    assert (grad - base_grad).abs().max() > 1e-6, \
        f"event 32 is in the second window, yet the update moved by only {(grad - base_grad).abs().max():.2e}"


def test_a_memory_update_refuses_a_buffer_without_one_tape_per_episode():
    """Every transition of a memory net's buffer carries its (tape, now), and every step of an episode the same tape:
    an update cannot replay a record it was not given, or one an episode did not play with."""
    torch.manual_seed(0)
    net = build_deck_net(5, 4, trunk_hidden=(16, 16), encoder={"d_model": 8, "n_heads": 2, "n_layers": 1,
                                                                "dim_feedforward": 16, "memory": True})
    buf = make_token_buffer([3, 2])  # no record: memory is None everywhere
    with pytest.raises(ValueError, match="buf.memory"):
        ppo_update(net, sgd(net), buf, "cpu", n_epochs=1, target_kl=None)
    a, b = RecordTape(), RecordTape()
    buf.memory = [(a, 0), (a, 0), (b, 0), (b, 0), (b, 0)]  # the first episode's last step holds the second's tape
    with pytest.raises(AssertionError, match="more than one record tape"):
        ppo_update(net, sgd(net), buf, "cpu", n_epochs=1, target_kl=None)
    buf.memory = [(a, 0)] * 3 + [(b, 0)] * 2
    ppo_update(net, sgd(net), buf, "cpu", n_epochs=1, target_kl=None)  # one tape per episode (empty ones) replays
