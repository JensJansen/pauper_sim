# Plan (index)

On 2026-12-26 this document was split into documents that each hold one kind of information:

- `STATUS.md`: where things stand now, and what is running.
- `ROADMAP.md`: the open work in order, the open decisions, the deviation batch, and what is not scheduled.
- `METHODOLOGY.md`: how an experiment is set up and read.
- `experiments/`: one file per experiment, from its registered rule to its result.
- `LEDGER.md`: everything already tried, one line each, and the removed documents its evidence comes from.

Code and documents still cite this file by section. Until each cite is updated, this map resolves it:

| Was | Now |
|---|---|
| The header: the removed documents (R11, R12, TP, OA, CL, TODO) | `LEDGER.md` |
| 1. Where things stand | `STATUS.md`; the baselines and N in `experiments/2026-12-24_v2_baselines.md`; the deviations in `engine/tests/oracle/REPORT.md` |
| 2. How to read an experiment (the health gate included) | `METHODOLOGY.md` |
| 3. Open decisions | `ROADMAP.md` |
| 4, item 1: the memory record, its gate and its rule | `experiments/2026-12-24_memory_record.md` |
| 4, items 2 to 5, Not scheduled, Engine | `ROADMAP.md` |
| 4, the unauthorized deviations | `ROADMAP.md`, the deviation batch; each one in full in `engine/tests/oracle/REPORT.md` |
| 5. Settled | `LEDGER.md`; P4 in full in `experiments/2026-12-25_p4_exploitability.md` |

Delete this file once nothing cites it.
