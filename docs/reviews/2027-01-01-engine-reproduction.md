# Reproducing the engine review

[Back to the findings](2027-01-01-engine.md) · Engine `90d6358f35753f02d4e9a2ced2ca580619916e60` · Python 3.10.6 · NumPy 2.2.6 · pytest 9.1.0

The Python blocks are independent. I ran each in a separate interpreter with the checkout on the Python path. They use the engine's own fixtures and agents. They do not need the policy package, a GPU, checkpoint access or any existing game logs.

## Running a block

From the parent repository in PowerShell, start a fresh shell and set up the environment once. The environment variables are local to that shell.

```powershell
Set-Location -LiteralPath engine
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:ACTION_CORPUS_NOCACHE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONPATH = "$PWD\src;$PWD\tests"
$env:PYTHONIOENCODING = 'utf-8'
```

Paste the contents of one Python block between the two lines below. This runs the code from standard input.

```powershell
@'
'@ | python -B -
```

## Existing tests

I disabled pytest's cache and excluded the fixture-cache unit tests that create and rename temporary files. The first selection produced the twelve documented failures. The second also exercises selected action and record tests. It returned 2,059 passes and 12 deselections.

```powershell
python -B -m pytest -p no:cacheprovider -q --tb=no --ignore=tests/unit/support/test_cache.py tests/unit tests/oracle --run-oracle
python -B -m pytest -p no:cacheprovider -q --tb=short --ignore=tests/unit/support/test_cache.py --run-oracle -m "not deviation" tests/unit tests/oracle tests/component/record/test_r7_state.py tests/component/record/test_r7_casting.py tests/component/action_space/test_action_bridge.py tests/component/action_space/test_action_table.py tests/component/action_space/test_a7_scenarios.py
```

## Positions A through N

These probes compare current behavior with the expected behavior described in the review. A `DIFF` is one observation, and several observations can have the same cause. On the reviewed commit I got 24 differences. The probes isolate interactions by constructing legal board ingredients, setting phase and combat context, or advancing turns directly. They do not claim every setup was reached from a complete shuffled game. G assumes the current pointer interface for choosing a mana source. N deliberately constructs a crowded board.

```python
import game, random
from oracle.harness import Game, seat, Phase
from game.effects.tokens import create_token, MAP_TOKEN_CARD_DEF, BIRD_ILLUSION_TOKEN_CARD_DEF

def check(label, actual, expected):
    print("OK" if actual == expected else "DIFF", label, repr(actual), "expected", repr(expected))

def pass_pair(g):
    g.pass_()
    g.pass_()

# A. Unblocked combat with damage from two different creatures, then a negative-power blocker.
for block in (False, True):
    g = Game(me=seat(bf=["Llanowar Elves", "Fyndhorn Elves", "Quirion Ranger"]),
             opp=seat(bf=["Island", "Contaminated Aquifer", "Sneaky Snacker"], hand=["Agony Warp"]),
             phase=Phase.DECLARE_BLOCKERS, life=(20, 1))
    x, y, z = g.me.battlefield
    w = g.opp_perm("Sneaky Snacker")
    g.state.record_log = []
    for p in ([x] if block else [x, y, z]):
        game.declare_attacker(g.state, p)
    if block:
        g.state.blocked_by = {x: [w]}
    g.pass_()
    g.cast("Cast Agony Warp", w if block else x, z)
    g.resolve()
    g.enter_phase(Phase.COMBAT_DAMAGE)
    if block:
        check("A blocker damage", x.damage_marked, 0)
    else:
        check("A life and winner", (g.opp.life_total, g.state.winner), (0, 0))

# B. Prototype characteristics must end when the permanent leaves play.
name = "Boulderbranch Golem"
g = Game(me=seat(bf=["Forest"]*2 + ["Urza's Mine"]*3 + ["Urza's Tower"]*2,
                 hand=[name], library=["Forest", "Forest"]),
         opp=seat(bf=["Island"]*4, hand=["Deem Inferior"]))
g.cast("Cast Boulderbranch Golem (prototype)")
g.resolve()
g.give_turn_to(1)
g.cast("Cast Deem Inferior", g.perm(name))
g.resolve("Tuck: 2nd from top")
check("B library cost", g.me.library[1].cast_cost, {"generic": 7})
g.start_turn(0)
g.enter_phase(Phase.MAIN1)
g.state.draw(2)
g.cast("Cast Boulderbranch Golem")
g.resolve()
check("B hand and board", (g.hand_names().count(name), len(g.perms(name))), (0, 1))

# C. Turn player has passed to a Brainstorm caster.
g = Game(me=seat(bf=["Island"], hand=["Brainstorm"], library=["Island"]*5), active=1)
g.pass_()
g.cast("Cast Brainstorm")
g.resolve("Choose: Island", "Choose: Island")
check("C priority", g.state.active_idx, 1)
g = Game(me=seat(bf=["Guttersnipe", "Mountain"], hand=["Lightning Bolt"]),
         opp=seat(bf=["Tolarian Terror"]), active=1)
g.pass_()
g.cast("Cast Lightning Bolt", g.opp_perm("Tolarian Terror"))
check("C stack bottom to top", g.stack_names(), ["Lightning Bolt", "Tolarian Terror", "Guttersnipe"])

# D. Two draws on my turn, one on the other player's turn.
g = Game(me=seat(bf=["Island"]*3, hand=["Mental Note"]*3,
                 gy=["Sneaky Snacker"], library=["Island"]*11))
for _ in range(2):
    g.cast("Cast Mental Note")
    g.resolve()
g.start_turn(1)
g.enter_phase(Phase.UPKEEP)
g.pass_()
g.cast("Cast Mental Note")
g.resolve()
check("D draw count and Snackers in play", (g.me.cards_drawn_this_turn, len(g.perms("Sneaky Snacker"))), (1, 0))

# E. Both counters target the upper of two otherwise equal spells.
g = Game(me=seat(bf=["Island"]*6, hand=["Brainstorm"]*2 + ["Counterspell"]*2))
g.cast("Cast Brainstorm")
g.cast("Cast Brainstorm")
lower, upper = g.state.stack
g.cast("Cast Counterspell", upper)
g.cast("Cast Counterspell", upper)
pass_pair(g)
check("E lower survives first counter", g.state.stack[0] is lower, True)
pass_pair(g)
check("E remaining stack", g.stack_names(), ["Brainstorm"])

# F. Losing an enchantment reduces the Armor bonus before priority.
g = Game(me=seat(bf=["Mountain"]*3, hand=["Breath Weapon"]),
         opp=seat(bf=["Gladecover Scout", "Slippery Bogle",
                      ("Ethereal Armor", {"aura_on": (1, 0)}), ("Rancor", {"aura_on": (1, 1)})]))
g.cast("Cast Breath Weapon")
pass_pair(g)
check("F opposing battlefield at first priority", [p.name for p in g.opp.battlefield], [])

# G. The untap target is the SECOND of the otherwise identical copies.
g = Game(me=seat(bf=["Quirion Ranger", "Forest", "Llanowar Elves", "Llanowar Elves"]))
g.activate("Activate Quirion Ranger (untap)", g.perm("Llanowar Elves", n=1), g.perm("Forest"))
g.do("Tap Llanowar Elves")
check("G sources offered", len(g.targets()), 2)

# H. Bestowed spell on the stack and an affordable X outside the table.
g = Game(me=seat(bf=["Forest", "Forest", "Llanowar Elves"], hand=["Nyxborn Hydra"]),
         opp=seat(bf=["Island"], hand=["Spell Pierce"]))
g.cast("Cast Nyxborn Hydra", "Mode 2", "X=1", g.perm("Llanowar Elves"))
g.pass_()
check("H Pierce can target bestowed Hydra", g.can("Cast Spell Pierce"), True)
g = Game(me=seat(bf=["Priest of Titania"]*2 + ["Llanowar Elves"]*4, hand=["Nyxborn Hydra"]))
assert game.plan_payment(g.state, {"G": 1, "generic": 11}) is not None
g.do("Cast Nyxborn Hydra")
g.do("Mode 1")
check("H X=11 offered", "X=11" in g.labels(), True)

# I. Advance to the upkeep after the permission should have expired.
g = Game(me=seat(bf=["Mountain", "Clockwork Percussionist"], library=["Lightning Bolt", "Mountain"]),
         opp=seat(bf=["Mountain"], hand=["Lightning Bolt"]), active=1, phase=Phase.END)
g.cast("Cast Lightning Bolt", g.perm("Clockwork Percussionist"))
g.resolve()
g.start_turn(0)
g.start_turn(1)
g.enter_phase(Phase.UPKEEP)
g.pass_()
check("I expired permission", "Play from exile: Lightning Bolt" in g.labels(), False)

# J. Inspect the stack immediately after the spell resolves or the land enters.
for name, target in [("Abundant Growth", "Forest"), ("Cartouche of Solidarity", "Gladecover Scout")]:
    g = Game(me=seat(bf=["Forest", "Plains", "Gladecover Scout"], hand=[name], library=["Rancor"]))
    g.cast("Cast " + name, g.perm(target))
    pass_pair(g)
    check("J " + name, g.stack_names(), [name])
g = Game(me=seat(bf=["Mountain"], hand=["Goblin Bushwhacker"]))
g.cast("Cast Goblin Bushwhacker", "Mode 1")
pass_pair(g)
check("J unkicked", g.stack_names(), [])
g = Game(me=seat(hand=["Gingerbread Cabin"]))
g.do("Play land: Gingerbread Cabin")
check("J tapped Cabin", g.stack_names(), [])
g = Game(me=seat(bf=["Llanowar Elves"]), opp=seat(bf=["Avenging Hunter"]), phase=Phase.COMBAT_DAMAGE)
g.state.initiative_idx = 1
g.state.attackers = [g.perm("Llanowar Elves")]
g.combat_damage(then_priority=True)
check("J initiative trigger controller", g.state.stack[-1]["controller"], 1)

# K. Both players mulligan once. Track declarations and first-turn draw-step decisions.
s = game.new_multiplayer_game_state([[("Island", 60)]]*2, 0, random.Random(42))
gen = game.game_coroutine(s, 1, True)
next(gen)
declarations, draw_seats = [], []
while True:
    pending = (s.pending_resolution or {}).get("kind")
    action = None
    if pending == "mulligan_decision":
        declarations.append(s.active_idx)
        action = (lambda: game.execute_mulligan_take(s)) if not s.mulligans_taken else (lambda: game.execute_mulligan_keep(s))
    elif pending == "mulligan_bottom":
        action = lambda: game.execute_bottom_option(s, "Island")
    elif s.phase is Phase.DRAW:
        draw_seats.append(s.active_idx)
    try:
        gen.send(action)
    except StopIteration:
        break
check("K mulligan declaration order", declarations, [0, 1, 0, 1])
check("K first-turn draw seats", draw_seats, [])

# L. A skip-untap effect must preserve an untap by another ability.
g = Game(me=seat(bf=["Quirion Ranger", "Forest", "Llanowar Elves"]),
         opp=seat(bf=["Island"], hand=["Sleep of the Dead"]), active=1)
g.cast("Cast Sleep of the Dead", g.perm("Llanowar Elves"))
g.resolve()
g.pass_()
g.activate("Activate Quirion Ranger (untap)", g.perm("Llanowar Elves"), g.perm("Forest"))
g.resolve()
assert not g.perm("Llanowar Elves").tapped
g.start_turn(0)
check("L Elf tapped", g.perm("Llanowar Elves").tapped, False)

# M. No land is revealed from an empty library.
g = Game(me=seat(bf=["Island", "Refurbished Familiar"]), library_default=0, extra_names=["Fanatical Offering"])
create_token(g.state, MAP_TOKEN_CARD_DEF)
g.activate("Activate Map (explore)", g.perm("Refurbished Familiar"))
g.resolve()
check("M counters", g.perm("Refurbished Familiar").counters.get("+1/+1", 0), 1)

# N. A stress fixture for the token limit.
g = Game(me=seat(bf=["Island", "Murmuring Mystic"], hand=["Brainstorm"]))
for _ in range(20):
    create_token(g.state, BIRD_ILLUSION_TOKEN_CARD_DEF)
g.cast("Cast Brainstorm")
pass_pair(g)
check("N Birds", len(g.perms("Bird Illusion")), 21)
```

## Additional boundary checks

The cache check deliberately calls the engine API without an intervening mask. Cleanup uses the actual turn generator. The life-total example documents a case at the boundary of the project's authorized D-73. The final check calls the engine mulligan interface directly.

```python
from oracle.harness import Game, seat, Phase
from game.catalog.green_cards import abundant_growth_attach
from game.effects.casting import enters_battlefield
from game.turn import _run_turn_gen
import game, random

g = Game(me=seat(bf=["Forest"]))
print("Before grant", game.plan_payment(g.state, {"U": 1}))
a = enters_battlefield(g.state, game.CARD_DEFS["Abundant Growth"])
a.flags["enchanting"] = g.perm("Forest")
abundant_growth_attach(g.state, a)
print("Direct call after grant", game.plan_payment(g.state, {"U": 1}))
game.reset_mana_cache()
print("Same call after reset", game.plan_payment(g.state, {"U": 1}))

g = Game(me=seat(hand=["Mountain"]*6 + ["Kitchen Imp", "Lightning Bolt"], bf=["Mountain"]))
g.me.turns_taken = 0
t = _run_turn_gen(g.state, combat_enabled=True)
next(t)
for _ in range(50):
    if g.pending == "discard":
        break
    t.send(None)
assert g.pending == "discard"
t.send(lambda: game.execute_discard_option(g.state, "Kitchen Imp"))
print("Cleanup", g.state.in_cleanup, g.stack_names(), g.labels())

g = Game(me=seat(bf=["Swamp", "Mountain"], hand=["Vampire's Kiss"]), life=(2,20))
g.cast("Cast Vampire's Kiss", "Target: yourself")
g.resolve()
print("D-73 probe", g.me.life_total, g.state.winner, g.state.turn_won)

s = game.new_multiplayer_game_state([[("Island", 60)]]*2, 0, random.Random(42))
gen = game.game_coroutine(s, 1, True)
next(gen)
for _ in range(7):
    gen.send(lambda: game.execute_mulligan_take(s))
from game.resolution.handlers_mulligan import mulligan_decision_options
print("At seven", s.mulligans_taken, mulligan_decision_options(s))
```

## Forty Dimir games

The seat check only counts transitions where the preceding prompt had a resolving entry and the next prompt has neither a resolving entry nor any pending choice. It misses resolutions followed by intervening trigger choices. A wrong seat with only Pass available can still change the order of public events. The per-card output uses the source card's name, including abilities such as ward or cycling. The Snacker replay prints seat 1's moves from game index 11.

Expected on this revision are 21,640 gameplay decisions, 280 direct returns, 24 incorrect priority prompts in 18 games, all 24 with only Pass, and 80 first-turn draw-step prompts. Agony Warp was cast 14 times. No recorded damage event increased a life total in this sample.

```python
from collections import Counter
from support.pool import build_pool, real_deck_files
from support.agents import SeededRandomAgent
import game, drl_env, random

pool = build_pool(real_deck_files())
c = Counter()
affected = set()
for i in range(40):
    a, b = "dmir_terror", ["elves", "mono_red_rally", "rakdos_madness", "dmir_terror"][i % 4]
    agent = SeededRandomAgent((a, b), pool, 9000+i)
    s = game.new_multiplayer_game_state([pool[0][a], pool[0][b]], (i//4) % 2,
                                        random.Random(8000+i), record_log=[])
    gen = game.game_coroutine(s, 20, True)
    next(gen)
    previous = None
    while True:
        if s.turn_number:
            c["decisions"] += 1
            if s.turn_number == 1 and s.phase is game.Phase.DRAW:
                c["turn one draw prompts"] += 1
            if (previous is not None and s.resolving_entry is None and
                    s.pending_resolution is None and s.active_mana_subdecision is None):
                c["direct returns"] += 1
                if s.active_idx != s.turn_player_idx:
                    affected.add(i)
                    c["wrong seat"] += 1
                    c[previous["card_def"].name] += 1
                    rows = pool[3][(a,b)[s.active_idx]]
                    mask = drl_env.legal_action_mask(s, rows)
                    c["pass only"] += int([r[0] for r,on in zip(rows, mask) if on] == ["Pass"])
        previous = s.resolving_entry
        try:
            gen.send(agent.choose_action(s))
        except StopIteration:
            break
    if i == 11:
        for e in s.record_log:
            if e["turn"] in (12,13) and e["kind"] == "move" and e["owner"] == 1:
                print(e["turn"], e["reason"], e["card"], e["from_zone"], e["to_zone"])
    for e in s.record_log:
        if e["kind"] == "cast" and e["card"] == "Agony Warp":
            c["Agony Warp casts"] += 1
        if e["kind"] == "life" and e["reason"] == "damage" and e["amount"] > 0:
            c["damage increased life"] += 1
print(c, len(affected))
```

## Mask experiment

This is an isolated benchmark prototype for the 11 tables held alive by `pool`. The Python process temporarily binds its own `drl_env.legal_action_mask` to the comparison or candidate function. It does not write source files. The baseline and candidate use the same deck order, seeds, game horizon and agent. The verification pass also warms the dispatch cache. Rows are counted across both recorded and unrecorded runs. The code uses existing private gate annotations and label conventions as a shortcut. A production implementation should attach explicit metadata at table construction, guard the table lifetime, preserve the existing diagnostic for a missing name, and validate across all pending kinds.


```python
import game, drl_env, random, numpy as np, time, collections, statistics, cProfile,pstats
from support.pool import build_pool, real_deck_files
from support.agents import SeededRandomAgent
pool=build_pool(real_deck_files())
keys=sorted(pool[0])
def corpus(log=False,n=22):
    nd=0
    for i in range(n):
        a,b=keys[i%11],keys[(i+4)%11]
        agent=SeededRandomAgent((a,b),pool,9000+i)
        state=game.run_multiplayer_game([pool[0][a],pool[0][b]],random.Random(8000+i),i%2,agent.choose_action,horizon=14,combat_enabled=True,record_log=[] if log else None)
        nd+=agent.decisions
    return nd
from drl_env import _actions_mana as M, _actions_table as T, _actions_resolution as R
from drl_env._actions_common import _GATE_NO_PENDING as no
baseline=drl_env.legal_action_mask
cache={}
def reset():
    M._mana_ability_options_cache=M._mana_source_cache=M._filter_source_cache=None
    game.reset_mana_cache()
def dispatch(state,actions):
    if state.active_mana_subdecision is not None:
        return baseline(state,actions)
    kind=state.pending_resolution['kind'] if state.pending_resolution is not None else None
    key=id(actions),kind,M._mana_timing_legal(state)
    if key not in cache:
        rows=[]
        names={}
        for i,(name,f,_) in enumerate(actions):
            g=getattr(f,'_pending_gate',None)
            if getattr(f,'_mana_subdecision_gate',None) is not None:continue
            if g is no and kind is not None:continue
            if g is not None and g is not no and kind not in g:continue
            if f.__module__ == M.__name__ and not key[2]:continue
            if name.startswith("Choose: "):
                names[name[8:]]=i
            else:rows.append((i,f))
        cache[key]=rows,names
    rows,names=cache[key]
    reset()
    try:
        v=[False]*len(actions)
        for i,f in rows:v[i]=f(state)
        if kind in R._CHOOSE_NAME_PENDING_KINDS:
            for n in R._choose_name_options(state):v[names[n]]=True
        return np.asarray(v,dtype=bool)
    finally:reset()
counts=collections.Counter()
def verify(st,actions):
    ref=baseline(st,actions)
    got=dispatch(st,actions)
    assert np.array_equal(got,ref),[(actions[i][0],ref[i],got[i]) for i in np.where(ref!=got)[0]]
    counts['masks']+=1
    counts['rows']+=len(ref)
    counts['pass_only']+=int(ref.sum()==1 and actions[ref.argmax()][0]=='Pass')
    counts['forced']+=int(ref.sum()==1 and not drl_env.action_bridge.any_pointer_legal(st))
    return ref
drl_env.legal_action_mask=verify
for log in [False,True]:
    print("verification",log,corpus(log),counts)
for log in [False,True]:
    results={'baseline':[],'dispatch':[]}
    for k in range(5):
        for name,fn in [('baseline',baseline),('dispatch',dispatch)][::(-1)**k]:
            drl_env.legal_action_mask=fn
            start=time.perf_counter()
            n=corpus(log)
            results[name].append(time.perf_counter()-start)
    print("record",log,"decisions",n,results,{k:statistics.median(v) for k,v in results.items()})
```

To reproduce the separate profile, use the imports, pool and `corpus` function from the beginning of the block without installing the candidate. Run the following in that same fresh interpreter. The profile is for attribution only. Timing results in the report were collected without the profiler.

```python
for log in (False, True):
    pr = cProfile.Profile()
    print(pr.runcall(corpus, log, 11))
    pstats.Stats(pr).strip_dirs().sort_stats("cumtime").print_stats(29)
```
