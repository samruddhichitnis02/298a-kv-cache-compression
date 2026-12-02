# Experiment 04: long documents (32K and 64K) with hidden facts

The team test from Anees's brief. A fact (a "needle") is hidden in a very long document, and the model is asked to find it. Each of the 6 setups was run on 80 documents at each length. Compressed setups keep 10% (ratio 0.9). TriAttention uses the new calibration (`../../calibration/llama31_8b_stats_trainsplit.pt`).

## Setup

| | |
|:---|:---|
| Machine | Lab RTX 5090 (32 GB), inside Docker (`pytorch:latest`) |
| Packages | torch 2.7.1, transformers 5.2.0, kvpress 0.5.5 |
| Code version | `4b66c0d` |
| Command | `bash harness/sprint/run_point.sh long` (smoke test: `run_point.sh long smoke`) |
| Run date | Dec 1, 02:26 to 08:53 (container time) |
| Document check codes (sha256) | 32K: `1e1d13247e189dcb`, 64K: `6a1c1d12b50a271c` |

## Smoke test (4,096 tokens, 8 documents per setup)

0 failed runs. Peak GPU memory was 18.1 GB.

| Setup | Score |
|:---|:---:|
| No compression | 100 |
| RestoreKV | 100 |
| KVzip | 100 |
| RDKV | 56.25 |
| SnapKV | 0 |
| TriAttention | 0 |

## Real run

| Length | Setup | Documents | Out of memory | Score | Peak GPU |
|:---|:---|:---:|:---:|:---:|:---:|
| 32K | No compression | 80 | 0 | 98.8 | 22.5 GB |
| 32K | RestoreKV | 80 | 0 | 97.5 | 22.5 GB |
| 32K | KVzip | 80 | 0 | 94.4 | 22.5 GB |
| 32K | RDKV | 80 | 0 | 61.9 | 24.4 GB |
| 32K | SnapKV | 80 | 0 | 15.6 | 20.4 GB |
| 32K | TriAttention | 80 | 0 | 5.3 | 20.4 GB |
| 64K | No compression | 80 | 0 | 99.4 | 28.7 GB |
| 64K | RestoreKV | 80 | 0 | 91.2 | 28.7 GB |
| 64K | KVzip | 80 | 0 | 87.5 | 28.7 GB |
| 64K | SnapKV | 80 | 0 | 15.9 | 24.7 GB |
| 64K | TriAttention | 80 | 0 | 14.7 | 24.7 GB |
| 64K | RDKV | 0 | - | crashed | - |

**64K RDKV crashed** on its first document with `RuntimeError: CUDA driver error: device not ready`. It crashed the same way when run again on its own. Most likely the GPU ran out of memory (RDKV already used 4 GB more than SnapKV at 32K), but the error is not labelled as out of memory, so this is not proven.

**What it means for TriAttention:** it scores very low here. It chooses which words to keep before the question is asked, so the hidden fact is usually deleted.

## Files

| Path | What it is |
|:---|:---|
| `smoke/results/` | Smoke test results (6 `.jsonl` and 6 `.summary.json`) |
| `long/results/` | Real run results (11 `.jsonl` and 11 `.summary.json`) |
| `long/tables.md` | Output of `python harness/sprint/make_tables.py long` |
| `logs/long_smoke.log` | Smoke test log |
| `logs/long.log` | Real run log |
| `logs/long_rdkv_rerun.log` | Log of the second 64K RDKV attempt |
