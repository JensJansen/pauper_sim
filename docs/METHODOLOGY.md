# Methodology

How an experiment is set up and read: what the runs so far have shown about measurement. Each experiment's own
decision rule is registered in its file under `experiments/`. Citations such as R11 F8 are the documents listed in
`LEDGER.md`.

## Reading a result

- Identical configurations differ by about 4 to 5 points from run to run (R11 F8). That is larger than most effects:
  a single-seed difference below it can't be read. Use two runs per arm from scratch, or branches from one checkpoint
  for small tweaks.
- Register the decision rule before looking. Read every arm against a control at matched ages, per deck and pooled,
  and report how many decks agree in sign.
- Relative strength can't see a blind spot the whole population shares (R12 G1). Read
  `src/analysis/eval/quality_probe.py` beside every strength reading.
- Never read one snapshot: neighbouring snapshots differ by several points. Pool adjacent ids.

## The health gate, before a full run

A new architecture passes the 5k-game health gate before a full run. `src/analysis/eval/unit_health.py` measures
the unit fractions; `src/analysis/eval/report_metrics.py --gate` reads KL, explained variance and NaN rows from
`metrics.jsonl`, pooled over the decks, before 4,992 games a deck (explained variance over the last 768: the value
at about 5k). Per deck it is shown, not ruled on: the baselines' own `mono_red_rally` sits at 0.65 to 0.69 there
(coordinator, 2026-12-26):

- mean KL per update at most 0.010;
- near-inactive feed-forward units in the last encoder layer at most 10% (for a memory network, in the memory
  block's feed-forward too: `unit_health.py`'s `ffn_memory`);
- saturated trunk units at most 10%;
- critic explained variance at least 0.69;
- no NaN metric rows.

## Running

- Keep evaluation out of the training window: training uses all 6 workers of this 6-core machine.

## Scope

- Experiments run on the 4-deck small league. Expand to more decks only once an improvement is proven on four
  (owner, 2026-12-23).

## Experiment records

- Each experiment gets a file in `experiments/`, named by the date it began. It holds the question, the design, the
  decision rule (registered before any result, each later addition dated), the setup (configs, engine commits, and
  any rules deviation that separates the arms from their control), the runs, the results and the conclusion. Once it
  concludes, its result becomes one line in `LEDGER.md`.
