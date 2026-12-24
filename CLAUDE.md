# Magic: the Gathering engine + RL training harness

## ENGINE SUBMODULE

The rules engine (`game`, `drl_env`) lives in the `engine/` git submodule (github.com/JensJansen/pauper-sim-engine), with
its own `CLAUDE.md` carrying the same two mandates below. Any game-behavior change is made **inside `engine/`** (commit
there first, then commit the bumped pointer here); the mandates below apply to it exactly as written. The doc-parity rule
covers both repos: a change to the engine's observable surface (action-table row order, `drl_env` names) must also update
this repo's README and the `tests/component/action_space` pins in the same change.

## BRANCH CLEANUP (standing instruction)

When merging a branch, delete the merged branch afterward: locally (`git branch -d <branch>`) and on the remote if it
was pushed (`git push origin --delete <branch>`). This applies to the `engine/` submodule too.

## RULES FAITHFULNESS MANDATE (standing instruction — highest priority for game behavior)

Every game-rules decision in this engine MUST be **totally faithful to the real
rules of Magic: the Gathering**, unless the repo owner has **explicitly**
authorized a simplification for that specific case.

- **No silent simplifications, approximations, or "reasonable shortcuts"** for
  any game behavior: targeting, the stack, priority passing, timing/speed,
  costs, zones, combat, replacement/triggered/activated/static abilities,
  state-based actions, layers, copying, counters — all of it.
- **When in doubt, do not assume — ask.** If you are uncertain, have a
  question, or have any doubt about how a rule works or how a specific card
  should behave, stop and ask the owner. A confident guess about a rule is a
  bug, even when it happens to be right.
- **A simplification is legal only when explicitly authorized** by the owner
  for that case. When granted, mark it in the code with a comment recording
  that it is an explicit, owner-authorized deviation (e.g.
  `# AUTHORIZED SIMPLIFICATION: <what> — approved <when/why>`) so it is never
  mistaken for an assumption or drift.
- **An unauthorized deviation** (owner's definition, 2026-12-24) is a known
  deviation that is highly unimpactful, but whose fix would make the training
  of active agents stale in some way (void their checkpoints, or make their
  training imprecise). It may stay for the short term; between experiments, at
  a point the owner chooses, all known unauthorized deviations are fixed
  together, accepting the cost of deleting prior agents or making their
  training imprecise. Only the
  owner puts a deviation in this class; any other deviation that isn't
  authorized is a bug, fixed when found. Each gets a D-id and a row under
  "Unauthorized deviations" in `engine/tests/oracle/REPORT.md`, a test of the
  intended behavior that fails by design, and a comment at the code:
  `# UNAUTHORIZED DEVIATION (D-xx): <what> — recorded <when>`.
- This mandate governs **game/engine behavior only**. Non-gameplay engineering
  (training harness, tooling, performance, action-space encoding) still follows
  normal judgment — but any place those touch *observable game outcomes* is
  game behavior and falls under this mandate.

Known deviations still being resolved are tracked as work items; the goal state
is zero unauthorized deviations.

## COMMENT & DOC PARITY (standing instruction)

After every code change, verify that the surrounding documentation still matches
the code — a comment or doc that describes the old behavior is a bug.

- **Local comments.** Review the comments on and around the lines you changed,
  including the enclosing function/class docstring. Update any that no longer
  describe what the code does.
- **Non-local but related comments.** Comments elsewhere that reference the
  changed behavior — callers, related modules, self-check assertions that
  narrate an invariant, cross-references by name — must be checked and brought
  back into parity too. If in doubt whether a comment is related, grep for the
  symbol/behavior you changed.
- **README.** After each code change, review the related sections of the README
  and update them to match. Do not leave the README describing superseded
  behavior.
