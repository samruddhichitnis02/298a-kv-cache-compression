# Experiment 03: TriAttention rerun with the new calibration

The same test as experiment 02 (800 LongBench documents, ratios 0.75, 0.8, 0.9 and 0.95). Only the calibration changed: it now uses 32,768 tokens of natural LongBench train-split text instead of five sentences repeated.

## Setup

| | |
|:---|:---|
| Machine | Lab RTX 5090 (32 GB), inside Docker (`pytorch:latest`) |
| Packages | torch 2.7.1, transformers 5.2.0, kvpress 0.5.5 |
| Code version | `625eb98` |
| Calibration | `../../calibration/llama31_8b_stats_trainsplit.pt`: source "LongBench train split", 6 documents, 32,768 tokens, 1,024 heads |
| Run dates | Nov 25, 10:10 pm (calibration) to Nov 26, 4:16 am (last ratio) |

## Commands

Part 1, calibration:

```bash
python members/samruddhi/calibrate_triattention.py \
    --output members/samruddhi/calibration/llama31_8b_stats_trainsplit.pt
```

Part 2, the four ratios ([rerun_part2.sh](rerun_part2.sh)):

```bash
python harness/run_longbench.py --press triattention --compression-ratio <0.75|0.8|0.9|0.95> \
    --triattention-stats members/samruddhi/calibration/llama31_8b_stats_trainsplit.pt \
    --output-dir results/triattention/longbench_trainsplit_calibration
```

## Completion check

| Ratio | Records | Duplicates | Out of memory | Peak GPU |
|:---|:---:|:---:|:---:|:---:|
| 0.75 | 800 | 0 | 0 | 20.9 GB |
| 0.8 | 800 | 0 | 0 | 20.7 GB |
| 0.9 | 800 | 0 | 0 | 20.3 GB |
| 0.95 | 800 | 0 | 0 | 20.1 GB |

The log has no failed runs and ends with `ALL_DONE`. Scores are in the `results/*.summary.json` files.

## Files

| Path | What it is |
|:---|:---|
| `results/` | 4 `.jsonl` files (one line per document) and 4 `.summary.json` files |
| `logs/triattention_recal_part1_calibration.log` | Calibration log |
| `logs/triattention_recal_part2.log` | Log of the four ratio runs |
| `rerun_part2.sh` | The script that ran the four ratios one after another |
