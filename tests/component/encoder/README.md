# Component: encoder

**Contract.** The observation the policy sees (`rl/model/features.py` tokenizer + `card_behavior.py` + `rl/model/arch.py`
`SetTransformer`, plus the scalar block in `rl/decision/agent.py`) must (1) reflect the true game state, (2) hide what
must stay hidden, (3) be invariant to everything that is not part of the position (token order, padding, slot numbers,
which chair you sit in), and (4) carry every fact a player needs to decide — including counts and relationships.

| File | What it establishes |
|---|---|
| `test_l0_contract.py` | shapes, finiteness, ranges (everything in [0,1] except the signed `eff_power`), one zone per token, hidden-information rules, boundary values for life and cost reduction |
| `test_l1_oracle.py` | every token and scalar of ~10k real decisions equals an **independent** re-derivation from raw engine state (`support/corpus.py`); every token set rebuilt with the off-battlefield row memo off is bitwise the same (P7's G7, checked at capture); plus a coverage gate on the corpus |
| `test_l2_hidden_symmetry.py` | metamorphic, on the live state: reordering hidden info (both libraries, the opponent's hand) changes no token, scalar or legal action, checked at every decision that searches, looks at or puts cards into a library, and a planted library leak in the tokens or the mask is caught; the other seat's view is the mirror image; slot numbers are not an input |
| `test_l3_static_and_vocab.py` | every card's static vector vs a field-by-field derivation; the behavior block says what a card does; the verified-identical collisions; vocab stability |
| `test_l4_encoder_math.py` | permutation equivariance, padding (incl. garbage), batch-vs-single in train and eval, empty sides, all-padding rows, pooling masks, gradients — synthetic and on real states |
| `test_l5_sensitivity.py` | no dead inputs: every non-side feature column and the card index moves the output |
| `test_l6_identifiability.py` | hand-built boards: relevant facts change the encoding, irrelevant ones don't; seat symmetry |
| `test_l7_pointer_alignment.py` | token *i*'s row describes the object its handle points at; legal pointer counts equal the engine's; agent token/identity lists aligned |
| `test_l9_probes.py` | efficacy: a fresh encoder learns to decode board facts and to point at the strongest permanent (~3 min) |
| `test_l10_golden.py` | pins feature widths, every static vector, and the encoder's output on a fixed position (`ENCODER_UPDATE_GOLDEN=1` regenerates `golden.json` — owner sign-off; last regenerated 2026-12-26 for Lotleth Giant's and Maelstrom Colossus's new features, D-83 and D-90, only `static_hash` changing: coordinator, under the owner's delegation) |
| `test_l11_counting.py` | n identical cards encode differently at every level (token copy counts, both summary halves, exact-count scalars) |
| `test_l12_links.py` | which spell targets which creature / which blocker blocks which attacker / which aura is on which host; canonical, order-independent slot numbering |
| `test_token_order_invariance.py` | the whole `DeckNetwork` is order- and padding-invariant on real decisions |

Equivalence of rollout and update, which depends on the encoder, lives in `tests/component/training/`.

**The memory arm.** `SetTransformer(memory=True)` also reads the game's public record: `rl/model/record_tokens.py`
tokenizes it, the encoder's token MLP embeds it, and one cross-attention block between the self-attention layers and
the pools lets every card token and a record query attend over a learned BOS and the decision's window.
- **Memory off is the baseline (`test_memory_arch.py`'s identity).** With `memory=False` none of it is built: the module tree, the
  parameter names, the constructor's RNG draws and the forward are exactly the baseline encoder's. So
  `test_l10_golden.py` is unchanged, and `tests/unit/rl/model/test_memory_arch.py` loads every frozen reference
  snapshot (`reference_agents/*/MANIFEST.json`) strict and pins its deck-net and mulligan-net outputs at the golden
  position. A new reference set must be pinned there too (none exists at present: the v2 set was void after the
  deviation batch and deleted, 2026-12-28; small_c's and small_c_b's are pinned when they are frozen).
- **Memory on.** The same file covers the memory path: the kwargs round trip through the state_dict's buffers, a
  record-schema mismatch raises, the mulligan net keeps its widths, a decision reads only BOS and its window, the rows
  the agent caches equal `record_memory`'s, and on CUDA only the memory-efficient attention kernel runs.
- **Not covered here.** Every suite in this folder builds `memory=False` encoders.

**Cost.** ~3 minutes (corpus build ~100 s, cached under `tests/.cache/`). The cache key hashes ALL of `src/` (except the web app), the decklists and the corpus builder (`support/cache.py`), so any change that could alter a recorded decision rebuilds it; a stale cache would let the oracle keep agreeing with old code.
Knobs: `ENCODER_CORPUS_GAMES`, `ENCODER_CORPUS_DECKS`, `ENCODER_CORPUS_NOCACHE`; probes: `ENCODER_PROBE_SEED/EPOCHS/ABLATE`.

**Planted bugs.** `mutations.py` — 50 of them. `python tests/support/mutation_sweep.py encoder` (~40 minutes; `--baseline`
first confirms the harness). The last full sweep caught 48/48, before the two newest were added; a sweep of all 50 is
pending (after the training queue, 2026-12-24).

**Known gaps and open items.**
- The corpus uses randomly initialised networks, so trained-agent state distributions are not exercised.
- The oracle reuses the engine's own power/toughness functions (it checks the encoder's plumbing, not the engine's stat rules).
- Probe accuracy for the pointer task is ~0.93 against ~0.96 with the new feature groups zeroed: a small, unexplained cost on a
  ~1,500-state probe; watch it in real training.
- Static vectors still collide for Llanowar/Fyndhorn Elves and Contaminated Aquifer/Ice Tunnel (identical as implemented).
