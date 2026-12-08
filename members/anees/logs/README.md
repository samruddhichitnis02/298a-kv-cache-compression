# Run logs (Anees)

Console output of the lab RTX 5090 sessions. The result and summary files these runs wrote are under `results/`.

| File | Runs |
|---|---|
| `queue_800_record_runs.log` | KVzip and SnapKV at four ratios, RestoreKV with 4-bit and 2-bit storage, follow-up questions and RULER, on the 800 validation records |
| `lab_adaptive.log` | RestoreKV on 300 training records at four ratios, the fitted adaptive rule, and the 800-record run with that rule |
| `lab_64k.log` | Check of 64,000-token documents with chunked prefill |
| `lab_smoke.log`, `smoke_hybrid.log`, `smoke_long.log`, `smoke_many.log`, `smoke_timing.log` | Smoke tests of the shared tools before the team's runs |

To list the commands, scores and saved files of a log:

    grep -n "=== \|average \|saved " members/anees/logs/queue_800_record_runs.log
