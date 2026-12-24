# Methodology Review II: Why the Agents Plateau at Naive Play

### A meta-analysis of the training and evaluation methodology, absolute-quality diagnostics of the 100k v2 agents, and a ranked, costed plan to raise the quality of learning

| | |
|---|---|
| **Status** | D11, D12 and D13 approved by the owner on 2026-12-22. P0 and P1-minimal implemented in commit 41a926d; Phase 3a (section 8) launched 2026-12-23 00:16 local time and read the same day: mechanism without strength (8.1). The owner then made the fine life columns standard (2026-12-23). D14 is open. The original diagnostics ran from scratch scripts outside the repository; they now live in `src/analysis/eval/quality_probe.py` (Appendix B). Other proposals still await owner approval. |
| **Date** | 2026-12-22 |
| **Scope** | The PPO self-play league in `src/rl/` on the 4-deck small league. Agents examined: the live networks of `small_p2c_v2long` (v2 recipe, 100,032 games per deck, finished 2026-11-22) and its snapshots at 5k, 10k, 20k, 40k, 60k and 80k games per deck. |
| **Prepared by** | Claude (AI assistant), at the owner's request |
| **Builds on** | [METHODOLOGY_REVIEW_2026-11.md](METHODOLOGY_REVIEW_2026-11.md), cited as "the first review". Its findings F1 to F13, options O1 to O12 and decisions D1 to D10 are cited by number. |
| **Evidence tags** | **[M]** measured in this repository. **[L]** reported in the literature (Appendix C says how each source was read). **[H]** hypothesis, not tested. **[P]** proposal. |

---

## Contents

1. Executive summary
2. The measurement problem: why naive play has been invisible to the program
3. Diagnostics performed for this review
4. Analysis: a causal account of naive play
5. Comparison with the literature
6. Options, ranked
7. Cost summary
8. Phase 3a: registered, launched and read
9. Limitations of this review
10. Decisions requested
- Appendices A to D: result tables, reproduction notes, bibliography, environment notes

---

## 1. Executive summary

### 1.1 Purpose

The owner reports that training plateaus early at a very naive playstyle. The owner asks for a meta-analysis of the methodology, and for evidence-based ways to raise the *quality* of learning even at extra compute cost. The first review measured strength only against the league's own agents: arms against arms, and runs against their own snapshots. This review asks what the agents can and cannot do in absolute terms, and why. It then asks what would change that, and what each change would cost.

**In one sentence:** the agents play a competent reflex game (develop on curve, attack into open boards, trade when the board favors it, run their deck's engine), but they barely see the life totals. So they do not play the life race. The program's own measurements cannot detect this, because every opponent the agents meet shares the blind spot.

### 1.2 Principal findings

| # | Finding | Tag |
|---|---|---|
| G1 | **Nothing the program measures can see naive play.** Every reading so far is relative: greedy mirror matches between runs, and win rates against a run's own snapshots. A population that shares a blind spot scores 50% against itself however large the blind spot is. The training metrics (explained variance 0.71 to 0.86, small KL and clipping, settled entropy) show only that the optimization is healthy. The plateau of F2 and F13 is a plateau against the agents' own past. The absolute level has never been measured. | [M] |
| G2 | **One-turn tactics are not where the agents lose.** Free lethal (unblockable power at least the opponent's life) is taken in 99.6% [99.0, 99.9] of 847 windows. Three rule overrides were each played by one seat in 1,200 mirror games: take free lethal; chump-block when the unblocked attack is lethal; always attack with everything. They changed 217, 338 and 1,955 decisions, and left that seat's score at 49.9%, 50.4% and 50.0%. On identical shuffles (400 paired games each) they changed the result of 0, 16 and 32 games, for net gains of 0, +4 and 0. | [M] |
| G3 | **The agents barely read the life totals.** At an otherwise unchanged mid-game decision, setting the opponent's life to 1 raises the critic's value by only +0.06 to +0.30 (scale -1 to +1). Yet in the agents' own games the win rate is 0.89 to 0.94 at opponent life 1 to 3, and 0.35 to 0.53 at 18 or more. Under the same change the attack policy's probability of passing moves by at most 0.003. Setting the agent's own life to 1 moves its probability of finishing its blocks by 0.004. The critic is well calibrated overall, yet it underrates nearly won positions exactly where life decides the game: at opponent life 1 to 3, by about 11 points of win probability for `dmir_terror` and 10 for `mono_red_rally` (7 and 10 net of each critic's general bias). | [M] |
| G4 | **An input-conditioning defect is at least part of the cause.** Life enters the network only as two scalars divided by 200 (`LIFE_CAP` in `src/rl/decision/agent.py`), so the whole range 0 to 20 spans 0.1 where a one-hot input spans 1. The optimizer has compensated as far as it could. In every deck the two life columns are among the three largest-norm inputs of the trunk's 198 (norms 2.7 to 6.6, against about 0.46 at initialization and a median of 1.0 to 1.3 for the phase one-hot). Even so, a 20-point life swing moves the trunk less than a change of phase does. Life sensitivity grows slowly and steadily with training (critic response to opponent life 1, in mirror matches: 0.01 to 0.03 at 5k games, 0.02 to 0.07 at 20k, 0.06 to 0.34 at 100k), and the policy's response stays near zero at every age. The token encoder shows the same pattern for counters and effective power and toughness. | [M] |
| G5 | **The agents lean on their last action, not on memory.** Removing the previous-action inputs while keeping the recurrent state drops the subject to 29.8% [27.3, 32.5] (`dmir_terror` 4.3%). Zeroing the recurrent state while keeping the previous action costs only about 5.5 points (44.5% [41.7, 47.3]), an upper bound on what long memory adds. The observation has no field for the decision being asked, so the network infers it from what it did last. | [M] |
| G6 | **Exploration is narrow.** Sampled play, which generates the training data, is only about 4 points weaker than greedy play (46.2% [43.4, 49.1], n = 1,200), so the policy is close to deterministic. | [M] |
| G7 | **Transcripts agree.** The agents run deck mechanics competently: `rakdos_madness` runs a Sneaky Snacker discard-and-return loop. Next to that sit life-blind choices: `dmir_terror`, at 4 life, paid Snuff Out's 4-life alternative cost at probability 0.87, in a position that was already lost. | [M] |
| G8 | **The literature has direct precedents for each gap.** The largest empirical study of PPO design choices recommends observation normalization first. In KataGo, removing the auxiliary targets that predict parts of the outcome cost about 1.65 times the compute for equal strength. A state-of-the-art self-play card-game agent has been shown to be highly exploitable. AlphaStar added exploiter agents to find and close such holes. | [L] |

### 1.3 Principal recommendation

First measure in absolute terms. Then make life visible to the network, then give it a learning signal, and only then add opponents that punish what remains.

1. **P0, the yardstick.** Move this review's probes (counterfactual sensitivity, rule overrides, absolute markers) into `src/analysis/eval/` and read them at every phase. About a day of work; about 1 minute per snapshot for the core probe and about 15 minutes for the full suite.
2. **P1, conditioning.** Give the trunk a well-scaled view of life, within the encoder's [0, 1] contract: one extra column per player, `min(life, 20) / 20`, beside the existing one. Test it from scratch with two runs per arm to 20k games per deck (about 15 hours of machine time, section 8). There is no extra cost per game.
3. **P2 or P3, a life-aware learning signal.** P2: auxiliary heads that predict the life change and the game's end over the next turns (an estimated 2 to 5% more update time). P3: a fixed life-difference prior added to the critic's output (free). Choose on the P1 result.
4. **P4, exploiters.** First as a measurement of exploitability (about 2 to 3.5 hours for all four decks), then as league members (25 to 100% more training compute). Run them only after P1: an exploiter with the same blind spot cannot find it.
5. **Later.** P5 explicit decision context (the network now infers what it is being asked from its previous action). P6 the search headroom pilot (O9), once the critic reads life. P7 throughput (O8), which makes every item cheaper. P8 wider networks (D10), after P1.

### 1.4 Decisions requested

Section 10. In short: D11 (build P0), D12 (run the P1 phase as registered in section 8), D13 (repair the Python environment, which cannot import the engine as installed; Appendix D), and deferring D10.

---

## 2. The measurement problem

### 2.1 What has been measured

Every comparison in the 2026-11 series is between agents of this program. Arms were compared with arms in greedy mirror matches on paired seeds (`compare_arms.py`), and runs with their own snapshots. The training-time metrics measure optimization health:

- explained variance of the value against the lambda-return: 0.71 to 0.86 per deck over the long run;
- KL: 0.006 falling to 0.0008;
- clip fraction: 0.07 falling to 0.008;
- entropy: 0.77 falling to 0.31 to 0.48.

The plateau that prompted both reviews is relative. The baseline's second 50k games gained 3 points against its own 50k snapshot (F2). The long v2 run's curve against a fixed old snapshot was flat over its last 20k games (61.5%, 61.3%, 59.1%; F13).

### 2.2 Why a relative measure cannot see naive play

1. **A shared blind spot costs nothing in self-play.** In a mirror match both seats lack the same skill, so its absence changes no result. It shows only against an opponent that has the skill or exploits its absence. Relative measures see progress only along directions in which one agent of the population differs from another.
2. **Self-play can make progress while missing whole strategy classes.** Czarnecki et al. (2020) describe real games as "spinning tops", with large non-transitive regions. They argue that progress through those regions needs population diversity, not only more training of the same population [L].
3. **A best-response learner with the same architecture inherits the same blind spot.** The best-response test for `elves` (TRAINING_IMPROVEMENT_PLAN.md 2.1) found parity with the league agent (47.6% against 47.8%). That is evidence against weaknesses the architecture *can* represent and learn quickly. It says nothing about inputs the architecture barely reads (section 3.5).
4. **Training metrics describe fit, not play.** A critic can explain most of the outcome variance from features that correlate with winning (board, cards, turn) without representing the variables that decide the game. Section 3.3 shows that this happened here.

So "plateau at naive play" can be literally true while every number the program reads looks healthy.

### 2.3 Absolute yardsticks

| Kind | What it sees | Cost here | Status |
|---|---|---|---|
| Counterfactual probe: change one decision-relevant input, hold everything else, read the change in value and policy | Inputs the networks do not use | About 1 minute for 400 mirror games | Built for this review (3.3, 3.4) |
| Rule override on identical shuffles: one seat follows an explicit rule in one decision class | Whether a simple, nameable improvement exists | About 3 minutes per 1,200 games | Built for this review (3.2) |
| Exploiter: a learned best response against frozen agents | Any weakness the exploiter can represent and find | About 3.5 hours per 20k-game exploiter league [H] | P4 |
| Fixed external opponent: a scripted bot, or the frozen `reference_agents/` | Drift of the absolute level across runs | Scripted bot: days of work. Frozen agents: free, but likely weak. | Proposed in TRAINING_IMPROVEMENT_PLAN.md; never built |
| Human play | Naive play as a player sees it | A play harness outside the webapp repository (standing ruling); the owner's time | TODO.md item |
| Search headroom: policy plus determinized search, against the policy | How much better play the current networks support | About 7 hours for a 200-game pilot [H] | O9; not run |

---

## 3. Diagnostics performed for this review

### 3.1 Setup

- **Agents:** the live networks of `small_p2c_v2long` at 100,032 games per deck, each with its learned mulligan network. Section 3.8 also uses the run's snapshots.
- **Play:** greedy (arg-max) unless stated. The starting player is drawn per game (`src/rl/training/train.py`), so the two seats are symmetric in expectation. Games ran through the repository's own `collect_rollout` loop. The agent was a subclass of `SeatAgent` that repeats its decision step line for line and adds measurements and optional overrides (Appendix B).
- **Samples:** a baseline of 1,600 games over all 16 ordered pairings (100 each; mean 13.0 turns; every game had a winner). Each mirror condition ran 1,200 games (300 per deck): one seat (the "subject") under the condition, the other playing the unmodified greedy policy.
- **Pairing:** the shuffle seed depends only on the pairing and the chunk, not on the condition. A game in which the condition never changes a decision is therefore identical to the baseline game. The first 100 games of each mirror pair with the baseline, which removes deck-shuffle variance from the comparison.
- **Value probes:** every second non-forced decision from turn 4 on. The counterfactual re-runs the deck network on the same encoder outputs and the same recurrent state, with one scalar changed.
- **Wall time:** about 400 mirror games per minute on 6 worker processes. All the probes of this review together took about 45 minutes of machine time.

### 3.2 One-turn tactics

**Attack windows.** These are the seat's declare-attackers decisions when it has eligible attackers; all 16 pairings, both seats. "Open board" means the opponent has no untapped creature.

| Deck | Windows with eligible attackers | No attack | Open board: declared power / eligible power | Free-lethal windows | Taken |
|---|---|---|---|---|---|
| `dmir_terror` | 2,314 | 9.3% | 94.5% | 264 | 99.2% |
| `elves` | 2,457 | 33.1% | 86.9% | 144 | 99.3% |
| `mono_red_rally` | 4,024 | 1.0% | 99.1% | 233 | 100% |
| `rakdos_madness` | 2,090 | 0.1% | 99.97% | 206 | 100% |
| All | | | | 847 | 99.6% [99.0, 99.9] |

**Block windows** ("Done blocking" decisions). The share of attackers blocked was 14.9% (`dmir_terror`), 28.4% (`elves`), 10.8% (`mono_red_rally`) and 6.1% (`rakdos_madness`). In 117 cases (7.3 per 100 games), a seat finished blocking with eligible blockers unused and unblocked power at least its life. Every one of those seats died that turn. In 47 of them (2.9 per 100 games: `elves` 37, `dmir_terror` 7, `mono_red_rally` 3), a simple chump plan with the unused blockers would have kept the seat alive through the turn. The plan assigns the biggest unblocked attackers first; a trampler is reduced only by the blocker's toughness; menace and combat tricks are ignored.

**Rule overrides** (mirror matches: the subject plays the override, its opponent the unmodified policy):

| Override | Rule | Decisions changed (firings) | Subject score, n = 1,200 | Paired, n = 400: baseline to override (results changed, net) |
|---|---|---|---|---|
| lethal | When the free power of all eligible attackers is lethal, declare the strongest eligible attacker | 217 (1,050) | 49.9% [47.1, 52.7] | 48.8% to 48.8% (0, 0) |
| chump | When the unblocked incoming power is at least my life, block the strongest unblocked attacker with my weakest legal blocker | 338 (904) | 50.4% [47.6, 53.2] | 48.8% to 49.8% (16, +4) |
| aggro | Always declare the strongest eligible attacker until none is left | 1,955 (8,739) | 50.0% [47.2, 52.8] | 48.8% to 48.8% (32, 0) |

The lethal override changed only the order of attack declarations. The `elves` agent's frequent decision not to attack (33.1% of windows) cost it nothing measurable: attacking with everything instead gave 50.7% (n = 300) and a paired +2 of 100. The chump override saves the turn, but the saved seat usually loses later. Against themselves, the agents are at least as good as these rules.

### 3.3 The critic

**Calibration is good on-distribution.** Over 126,425 value samples (turn 4 on, all decks), each value bin's mean outcome lies within 0.10 of the bin's midpoint (full table in Appendix A.1). Explained variance against the final outcome rises with the turn: 0.38 at turns 4 to 6, 0.50 at 7 to 9, 0.55 at 10 to 13, 0.59 at 14 to 19 and 0.60 later.

**But the critic barely responds to life.** At decisions where both players have at least 8 life:

| Deck | Value change, opponent's life set to 1 | Value change, own life set to 1 |
|---|---|---|
| `dmir_terror` | +0.121 | -0.137 |
| `elves` | +0.064 | -0.074 |
| `mono_red_rally` | +0.056 | -0.035 |
| `rakdos_madness` | +0.298 | -0.272 |

**What life is worth in the agents' own games.** Win probability by the opponent's life, turn 4 on, all sampled decisions of all pairings:

| Deck | Opp. life 1-3 | 4-7 | 8-12 | 13-17 | 18+ |
|---|---|---|---|---|---|
| `dmir_terror` | 0.94 | 0.84 | 0.78 | 0.63 | 0.44 |
| `elves` | 0.89 | 0.81 | 0.62 | 0.52 | 0.43 |
| `mono_red_rally` | 0.90 | 0.77 | 0.62 | 0.58 | 0.53 |
| `rakdos_madness` | 0.93 | 0.77 | 0.59 | 0.47 | 0.35 |

These differences are confounded (low opponent life comes with a strong board), so they are not the causal effect of life. They do bound its order. Going from opponent life 13–17 to 1–3 comes with 0.31 to 0.46 more win probability, or 0.6 to 0.9 on the value scale. The critic's counterfactual response, measured at states where both players have at least 8 life, is 0.06 to 0.30: three to twelve times smaller.

**Where it matters most, the critic is too pessimistic.** The table gives the mean outcome minus the value, by opponent life:

| Deck | Opp. life 1-3 | 4-7 | 8-12 | 13+ |
|---|---|---|---|---|
| `dmir_terror` | +0.229 | +0.083 | +0.097 | +0.080 |
| `elves` | +0.026 | +0.095 | -0.054 | -0.006 |
| `mono_red_rally` | +0.197 | +0.037 | -0.028 | +0.003 |
| `rakdos_madness` | +0.071 | -0.002 | -0.058 | -0.040 |

Net of their general bias, the critics of `dmir_terror` and `mono_red_rally` underrate near-won positions by about 7 and 10 points of win probability. This residual is measured on-distribution, so it includes anything the critic carries in its recurrent state.

### 3.4 The policy's use of life

**Attacks.** At attack decisions with at least one legal attacker, the probability of "Pass" (stop declaring) is 0.139 (`dmir_terror`), 0.193 (`elves`), 0.021 (`mono_red_rally`) and 0.009 (`rakdos_madness`). Setting the opponent's life to 1 changes it by -0.003, +0.001, +0.001 and +0.001. With the opponent at 1, any unblocked attacker wins, and the policy does not respond. The agents still take free lethal because they attack into open boards by default (94.5% to 99.97% of eligible power), not because they read life.

**Blocks.** At declare-blockers decisions where "Done blocking" is legal (n = 2,686), its probability is 0.204. Setting the agent's own life to 1 changes it by +0.004. When the unblocked power already meets the agent's life (n = 579), the probability is lower, 0.112, and setting life to 1 changes it by +0.001. The policy blocks more against big attacks, but it takes that cue from the board, not from its life total.

### 3.5 Why: how life enters the network

Life enters the network in exactly one place: two of the 70 scalar features, `min(max(life, 0), LIFE_CAP) / LIFE_CAP` with `LIFE_CAP = 200` (`src/rl/decision/agent.py`, lines 86 and 87). No token carries a life total. The cap exists to keep every input in [0, 1], a contract that `tests/component/encoder/test_l0_contract.py` enforces. In play, life lies between 0 and about 20, so each life input moves within [0, 0.1]; a one-hot input (the phase, "am I the turn player") moves by 1. The scalars are concatenated with the 128-dimensional board summary and fed to a linear layer of 128 tanh units (`DeckNetwork.forward`), with no normalization before it.

**The optimizer compensated as far as it could.** The table gives the norms of the first trunk layer's weight columns, as the range over the four decks. Default initialization gives about 0.46 for every column (uniform in plus or minus 1/sqrt(198)). "Life swing" is the column norm times 0.1: how far a 20-point life change moves the layer's 128 pre-activations, as an L2 norm.

| Games per deck | Own-life column | Opponent-life column | Phase one-hot column (median) | Life swing, 20 points |
|---|---|---|---|---|
| 5k | 1.08 to 1.90 | 1.70 to 2.34 | 0.59 to 0.71 | 0.11 to 0.23 |
| 20k | 1.59 to 3.31 | 2.30 to 3.84 | 0.77 to 1.02 | 0.16 to 0.38 |
| 40k | 2.08 to 4.39 | 2.82 to 5.12 | 0.87 to 1.12 | 0.21 to 0.51 |
| 60k | 2.43 to 5.14 | 3.26 to 5.96 | 0.93 to 1.24 | 0.24 to 0.60 |
| 80k | 2.63 to 5.60 | 3.56 to 6.40 | 0.99 to 1.27 | 0.26 to 0.64 |
| 100k | 2.74 to 5.80 | 3.71 to 6.58 | 1.00 to 1.29 | 0.27 to 0.66 |

At 100k the two life columns are the largest-norm inputs of all 198 in three decks. In `mono_red_rally` they rank first and third. The next largest are other small-range scalars (the opponent's mulligans and cleanup discards, both divided by 7, and the opponent's hand size, divided by 12) and a few zone counts. Board-summary columns stayed near their initial size (medians 0.55 to 0.57). The life columns grew by 2.3 to 6.1: about ten times as much as the median scalar column (0.2 to 0.4) and twenty or more times as much as a board-summary column (about 0.1). That is the signature of a strong, consistent gradient pushing against a poorly scaled input.

**Why that is slow.** Adam moves each weight by at most about the learning rate per step, whatever the gradient's size. The long run took about 49,000 optimizer steps per network (estimated from the metrics log: 4 epochs per update, minibatches of 4 to 16 episodes), and its learning rates sum to about 6.3. That sum bounds how far any single weight could have moved. For a 20-point life change to move one unit's pre-activation by 1, that unit's life weight has to reach about 10. At 100k the root-mean-square life weight per unit is 0.24 to 0.58. A tenfold better-scaled life input would be worth a tenfold larger effective learning rate on exactly these inputs, at no cost. The growth also slows as v2's learning-rate decay sets in (the 60k to 100k rows), so the decay that helped strength (F11 to F13) also throttles this slow feature.

**The same pattern in the token encoder.** At 100k, the largest-norm feature columns of the encoder's input projection (`input_proj`; 300 token features) are the counters: lifelink counters 5.4 and 4.8, and +1/+1 counters 4.3 and 3.3 (`dmir_terror` and `mono_red_rally`), both divided by `COUNTER_CAP` = 8. Next come effective power (1.8 and 2.4) and effective toughness (1.5 and 1.9), both divided by 20. The median feature column is 0.36 and 0.38, and initialization gives 0.24. This is weaker evidence than the life columns: a feature that is rarely non-zero, as counters are, can grow a large weight cheaply, while the life inputs are non-zero in every state.

### 3.6 Memory and decision context

Three ablations, 1,200 mirror games each. At every decision the subject lost part of its memory:

| Ablation | Removed at every decision | `dmir_terror` | `elves` | `mono_red_rally` | `rakdos_madness` | Pooled [95%] |
|---|---|---|---|---|---|---|
| No memory | Recurrent state, previous action and previous pointer | 6.3% | 44.3% | 25.3% | 19.0% | 23.8% [21.4, 26.2] |
| No previous action | Previous action and previous pointer (state kept) | 4.3% | 48.3% | 33.3% | 33.3% | 29.8% [27.3, 32.5] |
| No recurrent state | Recurrent state, reset to zero (previous action kept) | 47.3% | 45.0% | 44.7% | 41.0% | 44.5% [41.7, 47.3] |

Three readings:

1. **Long memory matters little.** Zeroing the recurrent state costs about 5.5 points pooled. A zero state is also out of distribution, so 5.5 points is an upper bound on what the state's information is worth. The agents are close to reactive: they decide from the current observation and their last action. O5's no-go result fits this: the critic gained nothing from hidden-card information.
2. **The last action is what matters.** Without it, `dmir_terror` wins 4.3% of games, and `mono_red_rally` and `rakdos_madness` a third. `elves` is unaffected (48.3%). The observation has no field for the pending decision. The scalars carry the phase, not the kind of choice being asked (a target, a payment, the attacker for a chosen blocker, a mode). The network has learned to infer it from the previous-action and previous-pointer inputs. That channel works, but it is implicit, and it is the only one.
3. The deck that collapses most is the one whose spells most often need follow-up choices. `dmir_terror` has the longest recorded episodes, 117 decisions per seat against 61 to 96 for the others (first review, 4.4). That fits reading 2.

### 3.7 Sampled versus greedy play

A subject that samples from its policy, against the greedy policy, scored 46.2% [43.4, 49.1] (n = 1,200; `dmir_terror` 49.0%, `elves` 43.3%, `mono_red_rally` 47.3%, `rakdos_madness` 45.3%). The three greedy-against-greedy override runs, which changed few results, scored 49.9% to 50.4%. So sampling costs about 4 points. Training data comes from sampled play on both seats, so it is generated by a policy only slightly weaker than the one evaluated. The other side of this is that the policy is close to deterministic: entropy is 0.31 to 0.48 per recorded decision at 100k, and the entropy coefficient is held at 0.005 from 50k games. The agents rarely try a different line.

### 3.8 The absolute markers over training

Mirror matches at each age, 100 games per deck, both seats at the same snapshot. "Critic response" is the value change when the opponent's life is set to 1, at decisions where both players have at least 8 life. "Attack response" is the change in P(Pass) at attack decisions under the same change.

| Games per deck | Critic response: `dmir` / `elves` / `MRR` / `rakdos` | Attack response, largest absolute value | Share of attackers blocked: `dmir` / `elves` |
|---|---|---|---|
| 5k | 0.021 / 0.020 / 0.011 / 0.028 | 0.003 | 6.6% / 27.5% |
| 10k | 0.044 / 0.015 / 0.023 / 0.041 | 0.001 | 12.3% / 33.8% |
| 20k | 0.063 / 0.022 / 0.020 / 0.067 | 0.003 | 20.0% / 39.5% |
| 40k | 0.053 / 0.032 / 0.038 / 0.135 | 0.002 | 21.2% / 48.4% |
| 60k | 0.084 / 0.040 / 0.046 / 0.183 | 0.003 | 20.7% / 44.4% |
| 80k | 0.116 / 0.061 / 0.057 / 0.302 | 0.002 | 24.5% / 40.6% |
| 100k | 0.119 / 0.062 / 0.068 / 0.337 | 0.003 | 22.4% / 45.1% |

Three readings:

1. Board play is learned early. Blocking rises until 20k to 40k and is flat afterwards. Over the same span the mirror games' length settles (`mono_red_rally` 9.7 turns at 5k, 13.2 from 40k on).
2. Life is learned slowly and steadily by the critic, at a rate in line with the weight growth of 3.5. It has not reached the attack policy at any age.
3. `rakdos_madness`'s critic learned life fastest (0.337 at 100k). `elves` and `mono_red_rally`, a burn deck, learned it slowest (0.06 to 0.07). In the baseline run of the first review, `rakdos_madness` carried the late gains and `mono_red_rally` stayed below 50% (F2). That is a different run and only four decks, so it is suggestive only.

### 3.9 Transcripts

Two greedy games were logged and read in full (Appendix B):

- **`elves` against `mono_red_rally`.**
  - `mono_red_rally` attacks with everything every turn, at probabilities near 1, whatever the blockers. On turn 11, already losing (value -0.85), it sent six attackers into a board that could block all six. It lost five of them (two were tokens) for three of the defender's.
  - `elves` blocked well, including double blocks. It also declined to attack on turn 10 with a large board while well ahead (P(Pass) 0.92, value +0.68).
  - The burn deck's Chain Lightning went to a Llanowar Elves (0.84), a reasonable target.
  - Mana payments among identical untapped lands are split close to 50/50, as expected for equivalent choices.
- **`dmir_terror` against `rakdos_madness`.**
  - `rakdos_madness` discarded Sneaky Snacker to Grab the Prize, Faithless Looting and Highway Robbery, returning it with its draw-three trigger. That is a non-trivial engine, learned from the terminal reward alone.
  - `dmir_terror` milled itself, killed single Snackers, and countered a Grab the Prize, but cast no creature in 13 turns.
  - At 4 life, facing lethal on board (value -1.01), it cast Snuff Out by paying 4 life (probability 0.87) and lost on the spot. The engine is right to allow the payment (CR 119.4 permits paying life equal to one's life total; the player then loses under CR 704.5a).
  - The critic was also right that the position was lost, which is why nothing teaches the policy otherwise: in a lost position every action's advantage is about zero.

---

## 4. Analysis: a causal account of naive play

### 4.1 The chain

| Step | Claim | Evidence | Tag |
|---|---|---|---|
| 1 | Life is a badly conditioned input: two scalars with a working range of 0.1, entering a linear-tanh layer without normalization. | 3.5 | [M] |
| 2 | The network has been pushing to read it, but slowly. The life weights grew more than any other input's, yet a 20-point swing still moves the trunk less than one phase one-hot. | 3.5, 3.8 | [M] |
| 3 | The critic therefore values positions mostly by correlated board and card features. It is calibrated on-distribution, but its response to life is 3 to 12 times smaller than the outcome gap that goes with the same life difference, and it underrates near-won positions for `dmir_terror` and `mono_red_rally`. | 3.3 | [M] |
| 4 | So the TD errors carry little signal when damage is dealt or taken. Advantage estimation (gamma 1, lambda 0.97) weights the error k recorded decisions ahead by 0.97^k: a mean reach of about 33 decisions, two to three of the seat's turns. A decision whose life consequence shows up later than that is credited only through the critic, and the critic does not see the consequence. | 3.3, PPO settings | [H] |
| 5 | Consistent with step 4, end-of-game tactics (lethal, the chump at lethal), where the terminal reward is close, are already right. Mid-game life play (racing, holding back, burn aimed at the face, paying life) is where the agents look naive, and where the policy shows no response to life. | 3.2, 3.4, 3.9 | [M] for the observations, [H] for the link |
| 6 | Self-play hides the gap: every opponent shares it, sampled play is near-deterministic, and all metrics are relative. | 2.2, 3.7 | [M], [H] |
| 7 | The result is a policy that learns the reflex game early, then improves only as fast as the slow life-reading lets it. That reads as an early plateau at naive play. | 3.8 | [H] |

A second strand runs alongside this chain. The agents are close to reactive (3.6): they decide from the current observation and their last action, and long memory adds at most about 5.5 points. Playing around unseen cards, reading what the opponent holds back, and planning over several turns all need memory. So this is a second ingredient of naive play. This review does not show what limits it: the sparse reward, the input, or the decks.

### 4.2 Why self-play does not correct it

An exploit of life-blindness needs an opponent that plays the life race: one that burns face when the opponent is in range, races when ahead on the clock, and holds blockers when behind. Every agent in this league has the same input conditioning, so none of them learns this quickly. A best-response learner of the same architecture would not either. The best-response parity found for `elves` is what this account predicts. Exploiters are therefore proposed only after the conditioning fix (P4).

### 4.3 What the evidence does not support

| Explanation | Evidence against |
|---|---|
| The agents lose to one-turn tactical blunders. | G2: overrides at three decision classes gain at most 4 games in 400. |
| More self-play at the same settings will fix it. | 3.8: for three decks the critic's life response grows by about 0.01 to 0.02 per 20k games. The policy's response is zero at every age. |
| The critic lacks hidden information. | O5's step-0 test found no value in hidden-card features (first review, section 7). This review's residual is about public information (life). |
| The policy explores too little to find better tactics. | Simple tactical deviations do not help (G2). Exploration may still limit life-aware strategies, but that cannot be separated from step 3 until the input is fixed. |
| Capacity is the binding constraint. | Untested (F1), and not addressed by a wider network: the defect is in input scaling. A wider encoder enlarges the trunk's fan-in, and default initialization then makes each input weight smaller [H]. |

### 4.4 Alternative explanations, and how they were checked

1. **"Life matters little in these matchups."** The agents' own games contradict it: win probability ranges from 0.35 to 0.94 across opponent-life bins (3.3).
2. **"The counterfactual is out of distribution, so it understates sensitivity."** Partly possible. But the policy shows the same insensitivity, the sensitivity grows in step with the life weights, and the on-distribution residual (which involves no perturbation) shows the same miss.
3. **"Life is tracked in the recurrent state, which the counterfactual holds fixed."** The on-distribution residual includes the recurrent state and still shows the miss. Besides, zeroing the recurrent state changes play by at most about 5.5 points (3.6), so the decisions do not lean on it much.
4. **"`rakdos_madness` reads life, so the network can."** Yes, for one deck. Its opponent-life column is the largest of any deck (6.6) and its response the largest (0.34), so the architecture can learn the dependence. Column size alone does not set the response, though: `dmir_terror`'s own-life column is larger than Rakdos's, and its response is smaller. Scaling is one factor, not the whole story.

---

## 5. Comparison with the literature

| Topic | What the literature reports | Bearing here |
|---|---|---|
| Input conditioning in PPO | Andrychowicz et al. (2021), the largest empirical study of on-policy design choices: input normalization is crucial on most environments; "always use observation normalization" (running mean and standard deviation, with clipping). [L] | Life and the other small-range scalars are not normalized (3.5). |
| Auxiliary targets | Wu (2019), KataGo: removing the auxiliary ownership and score targets "resulted in a noticeable drop in learning efficiency", about 1.65 times the compute for equal strength (approximate, from shorter runs). The paper generalizes: "predicting subcomponents of desired targets can greatly improve training." Jaderberg et al. (2017), UNREAL: auxiliary prediction tasks on a shared representation improved data efficiency. [L] | Life change and the game's end are natural subcomponents of the win probability here (P2). |
| Shaping without changing the optimum | Ng, Harada and Russell (1999): a reward term of the form F = gamma Phi(s') - Phi(s) leaves optimal policies unchanged. Wiewiora (2003): this is equivalent to initializing the value function with Phi. [L] | A life-difference potential can be added to the critic's output, leaving the reward untouched (P3). This revisits the first review's exclusion of reward reshaping ("no evidence of need"): the evidence now exists, and the critic-side form does not reshape the reward. |
| Exploitability of self-play card agents | Haluska and Schmid (2024): ByteRL, described as the state-of-the-art agent in Legends of Code and Magic and Hearthstone, plays Legends of Code and Magic in a way that is "highly exploitable". Vinyals et al. (2019), AlphaStar: main exploiters and league exploiters trained against the main agents found and closed weaknesses. Czarnecki et al. (2020): non-transitive structure needs population diversity. [L] | P4, after P1. |
| Search for Magic | Cowling, Ward and Powley (2012): ensemble determinization in Monte Carlo tree search improved play with fixed decks. MageZero (self-reported): AlphaZero-style search for Magic. Both are already in the first review. [L] | P6, after the critic reads life: a life-blind value would mislead a value-guided search. |

---

## 6. Options, ranked

Each option lists its evidence, method, expected effect, cost and risks. "Machine time" means this 6-core machine with 6 workers. Training costs about 10.3 minutes per 1,000 games per deck in the 4-deck league (the long run took 17.2 hours for 100,032 games per deck), so a 20k-game run is about 3.4 hours.

### P0. An absolute-quality suite as a standing yardstick [P]

- **Evidence:** section 2, and this review's probes, which found what no metric in use had shown.
- **Method:** a `src/analysis/eval/quality_probe.py` with a smoke test and a README entry, containing:
  1. a **core probe**: 400 mirror games recording the counterfactual responses of value and policy to life (and, as they are added, to other inputs), the block and attack markers, and calibration;
  2. a **full suite**: the core probe, the three overrides on paired shuffles, and new mid-game overrides. Candidates: "aim burn at the opponent when the damage is lethal or nearly so"; "do not attack into a board where every attacker trades down"; "block when the block kills the attacker and the blocker survives".

  Run the core probe at each cadence point, and the full suite at every phase reading. The absolute markers enter the decision rules (section 8).
- **Cost:** about 1 day of work. Machine time: about 1 minute per core probe and about 15 minutes per full suite (5,200 games).
- **Risks:** Goodhart's law. The probes must stay diagnostics, never training targets.
- **Mandate:** none. Overrides choose among legal actions; nothing changes the game.

### P1. Input conditioning [P]

- **Evidence:** G3, G4, 3.5; literature (section 5, first row).
- **Method, minimal (recommended first):** add one column per player, `min(max(life, 0), 20) / 20`, next to the existing `/ LIFE_CAP` column. This keeps the encoder's [0, 1] contract, keeps the full range visible, and gives the life range 0 to 20 ten times the span. A smooth variant, `1 - exp(-life / 10)`, spends more resolution at low life; it is equally cheap.
- **Branch variant (optional):** existing checkpoints can be extended exactly. Initialize the weights of the two new input columns to zero, and the network computes the same function at the branch point. Every frozen snapshot in a branch league gets the same edit, so the opponents are unchanged too.
- **General variant (later, if P0 shows more under-read inputs):** frozen per-feature standardization of all scalars, and then of the token features (counters, power and toughness). The mean and standard deviation per column are measured once, kept as non-trainable buffers in each checkpoint, and the results clipped to plus or minus 5. This is the Andrychowicz recommendation. It changes the [0, 1] contract, so it is a deliberate owner decision.
- **Expected effect:** [H] the critic's life response at 20k rises from 0.02 to 0.07 to several times that, and the attack policy starts to respond to the opponent's life. The strength gain is unknown. Section 8's rule calls it supported at a pooled 54.0% or more against the control, together with the probe criterion.
- **Cost:** about 10 lines plus tests and documentation (README scalar layout, `test_l0_contract.py`, any pin that counts `SCALAR_FEATURE_DIM`; regenerating a pin needs owner sign-off). The from-scratch test costs about 15 hours of machine time (section 8). No cost per game: the trunk's input grows from 198 to 200.
- **Risks:** checkpoints from before the change no longer load without the zero-column edit, so this needs from-scratch runs or the branch edit.
- **Mandate:** observation only; no game behavior changes.

### P2. Auxiliary prediction heads [P]

- **Evidence:** G3 (the critic misses life dynamics); KataGo (about 1.65 times the compute without auxiliary targets); UNREAL.
- **Method:** small heads on the recurrent output. For each recorded decision they predict (a) the change in the agent's own life and in the opponent's life by the start of the agent's next turn (as classification over a few buckets), and (b) whether the game ends within the agent's next two turns, and who wins. All targets come from later rows of the same episode, whose stored scalars carry both life totals and the turn, so no new data collection is needed. The loss weight is 0.1 to 0.5 of the value loss, chosen on a 5k-game screen.
- **Expected effect:** [H] the shared representation is forced to encode the life race and short-term threats, which the critic and the policy can then use.
- **Cost:** about 150 lines plus tests; an estimated 2 to 5% more update time [H]. A 2-by-2 test costs about 15 hours.
- **Risks:** interference with the policy in the shared trunk (if seen, train the heads in a separate phase, as in phasic policy gradient); weight tuning.

### P3. A life-difference prior in the critic [P]

- **Method:** V(s) = V_net(s) + Phi(s), with Phi(s) = c tanh((own life - opponent life) / k) fixed, or with c learned. This is the critic-side form of potential-based shaping. The reward and the optimal policy are unchanged, and every TD error now responds to damage at once.
- **Cost:** about 20 lines; no compute. A 2-by-2 test costs about 15 hours.
- **Risks:** a prior that is wrong for some deck (life gain, alternative win conditions) biases the advantages until V_net corrects it. V_net needs to read life to do that, so P3 belongs on top of P1, not instead of it.

### P4. Exploiters [P]

- **Evidence:** G1 and 2.2; ByteRL; AlphaStar.
- **Method:**
  1. **Measurement:** per deck, a learner initialized from the main agent's weights trains for 10k to 20k games only against the frozen main agents. Its score against them, minus 50%, is the exploitability.
  2. **League:** main agents spend a share of their games (for example 20%) against current exploiters, and exploiters are periodically reset to the main weights, as AlphaStar did with its main exploiters.
- **Cost:** (1) about 1.7 to 3.4 hours per measurement for all four decks, plus a small league-runner feature to freeze the mains [H]. (2) 25 to 100% more training compute, depending on the share.
- **Order:** after P1. Before it, an exploiter inherits the blind spot (4.2).

### P5. Explicit decision context [P]

- **Evidence:** G5 and 3.6. The network depends on the previous-action inputs to know what it is deciding (removing them drops `dmir_terror` to 4.3%), and the observation carries no field for the pending decision. Every player sees the decision prompt. Making it explicit removes a learned dependency and may speed up the early learning of multi-step actions [H]. The effect on strength is untested.
- **Method:** a one-hot of the pending decision's kind in the scalars, and a token flag for the object the pending decision concerns (the blocker being assigned, the spell being paid for). Optionally, a per-token "legal target now" bit as an input: the mask is currently applied only to the output.
- **Cost:** about a day; the observation layout changes, so new checkpoints and pin regeneration (sign-off). A 2-by-2 test costs about 15 hours.
- **Mandate:** observation only. The decision prompt is public information.

### P6. Search headroom pilot (O9) [P]

- **Order:** after P1 and P2. A critic that ignores life misleads a value-guided search.
- **Cost:** [H] rollouts replay from the game's start at 0.3 to 0.6 seconds each. Search only at combat and casting decisions (about 25 per seat per game), with 16 rollouts for each of about 4 candidates: about 30 seconds per decision, about 12 minutes per game per core. A 200-game pilot needs about 40 core-hours, about 7 hours on 6 workers. Training with search stays out of reach without engine state cloning, which would itself fall under the rules-faithfulness mandate.

### P7. Throughput (O8) [P]

Batched inference over interleaved games, plus incremental observation building: 1.5 to 2 times faster [H] (first review). Every other item gets cheaper with it; P1's 15 hours would become 8 to 10.

### P8. Wider networks (D10) [P]

Defer until P1 has read. A wider network does not fix input conditioning (4.3).

### Not recommended now

| Item | Reason |
|---|---|
| More screens of PPO settings (entropy, clipping, epochs) | The optimization is healthy (first review, 4.1); the evidence points to representation and signal. |
| Curricula that start games from altered states (for example low life totals) | They would change game behavior, which the rules-faithfulness mandate forbids without explicit authorization, and the engine cannot start mid-game. |
| Merging identical mana-payment choices | Touches the owner's 2026-11-18 ruling on payments. Ask first if wanted. |
| Weight averaging, inactive-unit resets | Tested; no help (F4, F10). |
| A critic with hidden information | No-go at step 0 (O5). |

---

## 7. Cost summary

| Item | Engineering | Machine time | Cost per game |
|---|---|---|---|
| P0 suite | About 1 day | Core probe about 1 minute; full suite about 15 minutes | None |
| P1 conditioning, from-scratch test (2 runs per arm, 20k) | About half a day | About 15 hours | None (trunk input 198 to 200) |
| P1 branch check (optional) | Plus a 30-line checkpoint edit | About 15 hours | None |
| P2 auxiliary heads | 1 to 2 days | About 15 hours for a 2-by-2 test | 2 to 5% of update time [H] |
| P3 critic prior | About half a day | About 15 hours for a 2-by-2 test | None |
| P4 exploitability measurement | About a day | 1.7 to 3.4 hours | n/a |
| P4 exploiters in the league | 2 to 3 days | Plus 25 to 100% of training | n/a |
| P5 decision context | About a day, plus pin sign-off | About 15 hours | None |
| P6 search pilot | 3 to 5 days | About 7 hours for 200 games [H] | n/a |
| P7 throughput | 2 to 4 days | Saves 33 to 50% of all later runs [H] | Negative |
| Continuing without change | None | About 17 hours per 100k games per deck | Baseline recipe: at most about 3 points per doubling (first review, 3.4). v2: 58.2% against its own 50k snapshots for the doubling to 100k, but no gain over the last 20k games (F13). |

---

## 8. Phase 3a: registered, launched and read

**Registered and launched** on 2026-12-23 at 00:16 local time, on code commit `41a926d` (P1-minimal behind the per-net `life_fine_columns` flag; P0 as `src/analysis/eval/quality_probe.py`). The rule below was fixed before the launch and is applied literally by `logs/phase3a/summarize_phase3a.py`.

- **Configs:** `training_configs/small_p3a_ca_20k.json` and `small_p3a_cb_20k.json` (arm C), `small_p3a_la_20k.json` and `small_p3a_lb_20k.json` (arm L, `"life_fine_columns": true`). All extend `small_v2.json` and define no `ppo`. They were removed on 2026-12-23, together with the flag, when the fine columns became standard; they remain in the history at `41a926d`.
- **Queue:** `logs/phase3a/run_phase3a.ps1` (strictly sequential, from `src/`, stops at the first failure and writes `logs/phase3a/FAILED`; no retries). Its commands:
  1. training, in the order ca, la, cb, lb: `python analysis/eval/run_lr_decay.py --config ../training_configs/small_p3a_<r>_20k.json --lean 209 --lr-start 2e-4 --lr-end 2e-5 --decay-games 20000` (209 iterations x 96 games = 20,064 games per deck; the last snapshot id is 103, at 19,968 games);
  2. strength, for each (L, C) in (la, ca), (la, cb), (lb, ca), (lb, cb): `python analysis/eval/compare_arms.py --a small_p3a_<L> --b small_p3a_<C> --ids 101,102,103 --games 300 --workers 6 --out ../logs/phase3a/cmp_<L>_<C>_20k.json`, and the same with `--ids 51` (`_10k`) and `--ids 25` (`_5k`);
  3. probes, for each run and each id in 25, 51 and 103: `python analysis/eval/quality_probe.py --league small_p3a_<r> --snapshot <id> --suite core --games 100 --out ../logs/phase3a/probe_<r>_<id>.json`, plus `--suite full` at id 103 (`probe_<r>_103_full.json`);
  4. summary: `python ../logs/phase3a/summarize_phase3a.py`, which writes `logs/phase3a/RESULT.md`.
- **Results land in** `logs/phase3a/` (one log per step, `queue.log` for the timeline).
- **Operational definitions:** 20k = snapshot ids 101 to 103, 10k = id 51, 5k = id 25. Probes at ids 25, 51 and 103. The critic's life response is `critic_life_response` from `quality_probe.py`: the mean of V(opponent's life := 1, in both life representations) minus V, at every second non-forced decision from turn 4 on where both players have at least 8 life, in 100 mirror games per deck. An arm's mean is the average of its two runs.
- **Not covered:** if only the strength criterion holds (strength without mechanism), the registered rule does not say what follows; the summarizer prints that and the owner decides.

The plan as registered:


- **Prerequisite:** D13 (the Python environment, Appendix D).
- **Arms:**
  - C: the v2 recipe (`small_v2.json`, launched through `run_lr_decay.py` as in the README).
  - L: v2 plus P1-minimal (the two fine-resolution life columns).
  - Two runs per arm, from scratch to 20k games per deck, unseeded, 6 workers.
- **Readings at 5k, 10k and 20k:**
  1. S: the pooled mirror score of L against C (`compare_arms.py`, the four L-by-C pairings, 3,600 games each at 20k);
  2. the P0 core probe for each run;
  3. the full P0 suite at 20k.
- **Rule:**
  - L is **supported** if S is at least 54.0% with the interval's lower bound above 50% and at least 3 of 4 decks above 50%, *and* the critic's life response at 20k is at least twice C's in at least 3 of 4 decks.
  - **Mechanism without strength** (the probe criterion alone): continue all four runs to 50k (30k more games each, about 21 hours), or stack P2 or P3 on L.
  - **Neither:** the conditioning hypothesis is rejected as the main limit, and the next candidates are P4's measurement and P2.
  - The 54.0% threshold follows the first review's convention for two runs per arm (run noise of about 3.7 points per single comparison, F8).
- **Machine time:** 4 runs at 3.4 hours, plus about 1 hour of evaluation and 0.5 hours of probes: about 15 hours.

### 8.1 Result (read 2026-12-23)

The queue finished at 14:07 with every step successful; the four training runs took about 3.1 hours each. **Verdict under the registered rule: mechanism without strength.** [M]

| Criterion | Result | Needed |
|---|---|---|
| S at 20k: L against C, four pairings pooled (n = 14,400) | 50.1% [49.3, 50.9] | at least 54.0%, lower bound above 50% |
| Decks above 50% | 3 of 4: `dmir_terror` 52.8%, `elves` 50.1%, `mono_red_rally` 46.9%, `rakdos_madness` 50.6% | at least 3 |
| Critic life response at 20k, L against C, in deck order | 0.350 / 0.041, 0.284 / 0.024, 0.547 / 0.029, 0.670 / 0.056 (8.5 to 19 times) | at least twice C's in 3 of 4 decks |

Readings outside the rule:

1. **The critic learned life almost at once.** L's response was already 0.22 to 0.76 at 5k games, above the v2 100k agents' 0.06 to 0.34 (3.8). L's critic also underrates near-won positions less, in three of four decks.
2. **The policy did not follow.** Setting the opponent's life to 1 moves L's P(Pass) at attack decisions by at most 0.027 (C: under 0.002), and that did not grow from 5k to 20k games. Blocking is unchanged: `elves` passes up 17 to 28 savable chump blocks per 100 mirror games, in both arms. Every override and ablation of the full suite reads the same for both arms.
3. **Seed noise.** L's two runs scored 52.3% and 47.9% against the controls: the spread between runs is larger than the 4-point effect the rule tests for. Reported only: S was 54.3% at 5k and 48.5% at 10k, each read from a single snapshot per run.
4. **Interpretation [H].** Within 20k games, a life-blind critic was not what kept the policy naive. The rules that act on life still change almost nothing in mirror games (G2). Against opponents with the same habits, using life does not win games, so the policy gets no gradient to learn it. That favors measuring exploitability (P4) over P3, whose job (a critic that responds to damage) P1 already did, and over P2.

**Afterwards, on 2026-12-23:**
- Engine `2d37f86` (the oracle fixes) changed every deck's action table and the card features. That invalidated every checkpoint, these runs' included.
- The owner made the fine life columns standard. The `life_fine_columns` flag, the code path for networks without the columns, and the four Phase 3a configs were removed.
- The pre-change checkpoints and reference sets were deleted. The raw outputs stay in `logs/phase3a/`, which is not tracked.

---

## 9. Limitations of this review

1. All probes use one run's agents (`small_p2c_v2long`). Other runs were not probed.
2. The overrides are tested in mirror matches, against the subject's own policy. A rule that is neutral there could matter against other opponents.
3. The counterfactual changes one scalar while holding the recurrent state. It can be out of distribution (4.4).
4. The tactical definitions are approximate. "Free" power accounts for flying and reach, and the savable-chump plan also for trample. Neither accounts for first strike, menace, combat tricks, damage prevention or lifelink.
5. The probes play greedy; training plays sampled (3.7).
6. The trajectory uses 100 mirror games per deck per age. The counterfactual means rest on thousands of decisions, but game-level markers are noisy.
7. The link between life learning and per-deck progress rests on four decks.
8. The literature figures come from the sections stated in Appendix C. The KataGo factor is the paper's own approximate figure.
9. This review does not predict how much strength P1 to P4 would add. Section 8 is built to measure it.

---

## 10. Decisions requested

| # | Question | Recommendation |
|---|---|---|
| D11 | Build the absolute-quality suite (P0) into `src/analysis/eval/`, with a smoke test and a README entry? | Yes. About a day; no training. **Approved 2026-12-22.** |
| D12 | Run Phase 3a (P1-minimal against the v2 recipe, 2 runs per arm to 20k, the rule of section 8)? | Yes, after D13. About 15 hours of machine time. **Approved 2026-12-22.** |
| D13 | Re-install the engine package from the repository's current location (`pip install -e engine` at the repository root)? | Yes. Without it, training and tests cannot import `game` (Appendix D). **Approved 2026-12-22** (resolved as Appendix D item 1 records). |
| D10 (open) | Wider networks under v2? | Defer until Phase 3a has read. |
| D14 | After Phase 3a: P2 or P3 next, and when the P4 exploitability measurement runs? | Phase 3a read mechanism without strength (8.1). Skip P3: the critic already responds to damage. Hold P2. Run P4's exploitability measurement next, on agents trained on the current engine. Open. |

---

## Appendix A. Result tables

### A.1 Calibration (all decks, turn 4 on, n = 126,425)

| Value bin | n | Mean outcome |
|---|---|---|
| -1.0 to -0.8 | 22,128 | -0.928 |
| -0.8 to -0.6 | 11,158 | -0.691 |
| -0.6 to -0.4 | 8,193 | -0.473 |
| -0.4 to -0.2 | 7,738 | -0.203 |
| -0.2 to 0.0 | 7,507 | -0.025 |
| 0.0 to +0.2 | 7,729 | +0.172 |
| +0.2 to +0.4 | 8,020 | +0.347 |
| +0.4 to +0.6 | 9,386 | +0.481 |
| +0.6 to +0.8 | 12,125 | +0.719 |
| +0.8 to +1.0 | 32,441 | +0.945 |

Explained variance against the outcome, per deck: `dmir_terror` 0.488, `elves` 0.538, `mono_red_rally` 0.470, `rakdos_madness` 0.496.

### A.2 Mirror conditions, per deck (n = 300 each)

| Condition | `dmir_terror` | `elves` | `mono_red_rally` | `rakdos_madness` | Pooled [95%] |
|---|---|---|---|---|---|
| lethal | 53.0% | 47.0% | 54.0% | 45.7% | 49.9% [47.1, 52.7] |
| chump | 53.7% | 48.0% | 54.3% | 45.7% | 50.4% [47.6, 53.2] |
| aggro | 52.3% | 50.7% | 51.3% | 45.7% | 50.0% [47.2, 52.8] |
| sampled | 49.0% | 43.3% | 47.3% | 45.3% | 46.2% [43.4, 49.1] |
| no memory (state and previous action cleared) | 6.3% | 44.3% | 25.3% | 19.0% | 23.8% [21.4, 26.2] |
| no previous action (state kept) | 4.3% | 48.3% | 33.3% | 33.3% | 29.8% [27.3, 32.5] |
| no recurrent state (previous action kept) | 47.3% | 45.0% | 44.7% | 41.0% | 44.5% [41.7, 47.3] |

The `rakdos_madness` rows of the three overrides are identical (45.7%) because none of the overrides fired in a way that changed its games: it always attacks with everything and never ended blocking at lethal with blockers left. The pooled greedy-against-greedy level is therefore about 50%, with per-deck draws of plus or minus 3 to 4 points at n = 300.

### A.3 Paired comparisons (the first 100 games of each mirror)

| Condition | Baseline | Condition | Results changed | Net |
|---|---|---|---|---|
| lethal | 48.8% | 48.8% | 0 | 0 |
| chump | 48.8% | 49.8% | 16 | +4 |
| aggro | 48.8% | 48.8% | 32 | 0 |
| sampled | 48.8% | 42.5% | 147 | -25 |
| no memory | 48.8% | 22.0% | 155 | -107 |
| no previous action | 48.8% | 29.5% | 145 | -77 |
| no recurrent state | 48.8% | 44.0% | 157 | -19 |

---

## Appendix B. Reproduction notes

- **Scripts** live in the session scratchpad, outside the repository. They are not part of the repository and may be cleared:
  - `behavior_probe.py`, `behavior_probe2.py` and `behavior_probe3.py`: the instrumented agent, the overrides and the ablations;
  - `analyze.py`, `traj.py`, `lifeoutcome.py`, `paired.py` and `score.py`: the analyses;
  - `weights.py`, `weights2.py` and `weights3.py`: the weight norms;
  - `transcript.py` and `render.py`: the logged games.

  P0 replaced them with a tested module: `src/analysis/eval/quality_probe.py` (tests in `tests/unit/scripts/test_quality_probe.py`). Its core suite at snapshot 104 of `small_p2c_v2long` reproduces the 20k row of the 3.8 table exactly (0.063 / 0.022 / 0.020 / 0.067).
- **Engine import:** the scripts insert `engine/src` into `sys.path`, because the installed editable package points at a path that no longer exists (Appendix D).
- **Seeds:** for pairing (a, b) and chunk start c, the seed is `seed * 100003 + crc32("a|b") % 9973 * 101 + c` (seed 1; chunks of 25 games). Python's salted `hash()` was avoided so that seeds repeat across processes.
- **Counterfactuals:** the life columns are at scalar indices `4 + 2 * len(POOL_COLORS) + len(Phase)` (own life) and the next one (opponent's life). A value of 1/200 represents life 1.
- **Commands** (from the scratchpad):
  - `python behavior_probe2.py --mode none --games 100 --pairings all --workers 6 --out stats_none2.json`
  - `python behavior_probe.py --mode lethal|chump|aggro --games 300 --pairings mirror --workers 6 --out ab_<mode>.json`
  - `python behavior_probe2.py --mode nomem|sampled ...`
  - `python behavior_probe3.py --mode nohidden|noprev ...`
  - `python behavior_probe2.py --mode none --games 100 --pairings mirror --snapshot <id> --out traj_<id>.json`

  Snapshot ids 26, 52, 104, 208, 312 and 416 are about 5k, 10k, 20k, 40k, 60k and 80k games per deck (one snapshot per 192 games).
- **Transcripts:** `transcript.py small_p2c_v2long elves mono_red_rally 7 2` and `transcript.py small_p2c_v2long dmir_terror rakdos_madness 11 1`.

---

## Appendix C. Bibliography and how each source was read

| Topic | Source | Read |
|---|---|---|
| PPO design choices | Andrychowicz et al., [What Matters in On-Policy Reinforcement Learning? A Large-Scale Empirical Study](https://arxiv.org/abs/2006.05990) (ICLR 2021) | Search summaries of the recommendations and of Appendix B.9 for this review; the first review read the recommendations |
| Auxiliary targets | Wu, [Accelerating Self-Play Learning in Go](https://arxiv.org/abs/1902.10565) (KataGo) | Introduction and section 5.2 (Table 2) of the HTML version |
| Auxiliary tasks | Jaderberg et al., Reinforcement Learning with Unsupervised Auxiliary Tasks (UNREAL, ICLR 2017) | From prior knowledge; not re-read |
| Potential-based shaping | Ng, Harada and Russell, Policy Invariance under Reward Transformations (ICML 1999); Wiewiora, Potential-Based Shaping and Q-Value Initialization are Equivalent (JAIR 2003) | From prior knowledge; not re-read |
| Exploitability of card-game agents | Haluska and Schmid, [Learning to Beat ByteRL: Exploitability of Collectible Card Game Agents](https://arxiv.org/abs/2404.16689) (2024) | Abstract |
| League training | Vinyals et al., Grandmaster level in StarCraft II using multi-agent reinforcement learning (Nature 2019) | From prior knowledge; the first review read search summaries |
| Non-transitivity | Czarnecki et al., Real World Games Look Like Spinning Tops (NeurIPS 2020) | From prior knowledge; not re-read |
| Search for Magic | Cowling, Ward and Powley (2012); MageZero | As in the first review (its Appendix H) |
| Phasic policy gradient | Cobbe et al. (2021) | As in the first review |

---

## Appendix D. Environment notes

1. **The engine package does not import.** The editable install of `pauper-sim-engine` records its location as `C:\Users\jens2\OneDrive\Desktop\pauper_sim\engine`, the repository's location before it moved to `Desktop\Programming projects\pauper_sim`. `python -c "import game"` therefore fails from `src/`. The training entry points and the tests import `game`, so nothing can launch until the package is re-installed from the current location (`pip install -e engine` at the repository root). This review's scripts worked around it by putting `engine/src` on `sys.path`. **Resolved on 2026-12-22:** the editable install's `.pth` and `direct_url.json` were repointed to the repository's current location; the package was not re-installed.
2. **The webapp submodule shows local changes** (`src/webapp`: a modified `logs/validation/small_bigA/manifest.json` and 17 untracked league directories under `logs/validation/`). They predate this review (newest 2026-11-22) and were left untouched, per the standing ruling that the webapp repository is not modified.
