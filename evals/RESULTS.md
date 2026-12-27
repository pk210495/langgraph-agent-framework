# Eval results

Measured 2026-12-27 on x86_64, 4 CPUs, Python 3.12.3, planner `gold`, quant `local`, 19 questions x 5 runs, filings agent in a separate process over A2A JSON-RPC on localhost.

| metric | value |
|---|---|
| answer accuracy (answerable questions) | 100.0% |
| abstention accuracy (all questions) | 100.0% |
| answers with a citation | 100.0% |
| A2A round trip p50 / p95 | 2.3 / 2.9 ms |
| whole question p50 / p95 | 4.8 / 5.6 ms |
| A2A calls | 90 |

With gold plans these numbers test fetching, calculation, unit checks, abstention and citations, not planning: the plans are hand-written. Planning quality needs `--planner claude`.
