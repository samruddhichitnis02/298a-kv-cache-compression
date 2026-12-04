# Hybrid eviction + quantization at matched byte budgets

Draft section for the final report. It answers the question raised in review: at the same actual memory, is it better to drop tokens, to store them at lower precision, or to do both? All numbers come from `results/comparison/HYBRID.md`, which `results/comparison/hybrid_tables.py` regenerates from the result files in `results/hybrid/longbench` and `results/hybrid/longbench_tri_recal`. The runs were done by Manjot on an RTX 5090: 16 on Nov 26 and 15 more on Dec 4.

## Setup

- **Budgets.** Every method gets 10% of the full document cache, in bytes that are actually stored. KVzip and RestoreKV were also run at 5% and 20% (Finding 4). The kept keys and values are written to packed buffers and the originals are freed, so the size is counted from the stored tensors. It is not calculated from a formula.
- **Three ways to spend it.** At 10%, eviction only drops 90% of the cached pairs and keeps the rest at 16 bits. Eviction plus 4-bit drops 68% and stores the rest at 4 bits. Eviction plus 2-bit drops 47% and stores the rest at 2 bits. The drop rate is solved per document so that the packed size lands on the budget, including the scales and zero points that quantization needs.
- **Quantization.** Keys are quantized per channel and values per token, in groups of 32, as in KIVI. The question and the answer stay at full precision.
- **Methods.** KVzip, RestoreKV, SnapKV and TriAttention choose which pairs to drop. RDKV gives each pair its own bit-width, so its hybrid is its normal mode, and its eviction-only version allows bit-widths 0 and 16 only. TriAttention uses the train-split calibration, the team's main setup for it; its first calibration is shown as a second row.
- **Data.** 400 LongBench validation records, 25 per task, the same records in every run. The uncompressed model scores 48.66 on these records. Its score on all 800 is 47.72, so numbers here should be compared with 48.66.
- **What was measured.** The measured cache is within 0.01 points of the budget in every budgeted run (4.99% to 5.00%, 9.99% to 10.00%, 19.99% to 20.00%), with two exceptions: 10.32% for RDKV with mixed bit-widths, and 18.76% for 2-bit at the 20% budget, where the whole cache fits. No run had an out-of-memory record.

## Finding 1: at the same bytes, the hybrid beats eviction only for every method

| Method | Eviction only | Evict + 4-bit | Evict + 2-bit | Best hybrid minus eviction only |
|---|---|---|---|---|
| KVzip | 43.53 | 50.00 | 45.85 | +6.47 (+3.51 to +9.36) |
| RestoreKV | 44.57 | 48.74 | 47.25 | +4.18 (+1.51 to +6.86) |
| SnapKV | 34.69 | 41.90 | 43.81 | +9.13 (+5.95 to +12.29) |
| TriAttention | 31.68 | 39.91 | 41.61 | +9.93 (+6.69 to +12.98) |
| TriAttention, first calibration | 34.98 | 42.30 | 41.87 | +7.31 (+4.69 to +10.03) |
| RDKV | 35.90 | 43.00 (mixed bit-widths) | | +7.11 (+4.75 to +9.81) |

Intervals are 95%, paired over the 400 records.

- **The gain is 4 to 10 points and the interval excludes zero for all five methods.** Keeping more pairs at lower precision is a better use of the same bytes than keeping few pairs at full precision.
- **The weaker the method's choice of what to drop, the more it gains.** SnapKV, TriAttention and RDKV gain 7 to 10 points; KVzip and RestoreKV, which choose better, gain 4 to 6.
- **4 bits or 2 bits is too close to call at 10%.** 4-bit is ahead for KVzip and RestoreKV and 2-bit for SnapKV and TriAttention, but for SnapKV and TriAttention the two hybrids are within 2 points of each other.
- **TriAttention's train-split calibration scores lower than its first one here.** Eviction only drops by 3.30 (-6.02 to -0.50). With 4-bit the drop is 2.38 and with 2-bit 0.26, and both intervals include zero. The hybrid's gain over eviction holds under either calibration.

## Finding 2: two hybrids match the uncompressed model at 10% of its memory

| Setting | Cache size | Score | Minus uncompressed |
|---|---|---|---|
| RestoreKV, evict + 4-bit | 10.0% (measured) | 48.74 | +0.09 (-1.96 to +2.05) |
| KVzip, evict + 4-bit | 10.0% (measured) | 50.00 | +1.35 (-0.98 to +3.62) |
| TurboQuant, MSE 2.5-bit | 18.5% (calculated) | 48.68 | +0.03 (-2.06 to +2.10) |
| 2-bit, nothing dropped | 18.8% (measured) | 46.93 | -1.73 (-3.92 to +0.29) |
| TurboQuant, MSE 3-bit | 20.8% (calculated) | 49.29 | +0.64 (-0.67 to +1.94) |
| ResidualKV, ratio 0.9 | 29.6% (calculated) | 48.74 | +0.08 (-1.36 to +1.51) |
| 4-bit, nothing dropped | 31.3% (measured) | 48.61 | -0.04 (-1.31 to +1.19) |
| Uncompressed | 100% | 48.66 | |

The TurboQuant and ResidualKV rows are earlier runs restricted to the same 400 records. They are not at the 10% budget; they show where methods that quantize without dropping sit.

- **KVzip and RestoreKV with 4-bit are level with the uncompressed model at a tenth of its memory.** Neither difference is distinguishable from zero. KVzip's 50.00 is not a gain over the full cache: the interval runs from -0.98 to +3.62.
- **Quantization alone needs two to three times the memory for the same score.** 4-bit with nothing dropped loses nothing, but costs 31.3%. TurboQuant reaches the same score at 18.5%. The hybrids reach it at 10%.
- **Quantization alone cannot go below about 19%** with this scheme, because 2 bits is the floor and it already costs 1.7 points. Dropping pairs is the only way further down, which is why the two are worth combining.
- **SnapKV, TriAttention and RDKV stay 5 to 7 points below the uncompressed model** even as hybrids. Quantization gives back part of what their eviction loses, not all of it.

## Finding 3: the hybrid repairs the task types that eviction breaks

Score by task type at 10% measured memory: eviction only, then the best hybrid.

| Method | Single-doc QA | Multi-doc QA | Summarization | Few-shot | Synthetic | Code |
|---|---|---|---|---|---|---|
| Uncompressed | 45.7 | 46.1 | 28.3 | 70.0 | 50.5 | 53.5 |
| KVzip | 42.7 → 47.3 | 45.3 → 49.1 | 27.9 → 28.7 | 61.7 → 69.2 | 26.0 → 50.0 | 55.7 → 58.6 |
| RestoreKV | 47.5 → 45.8 | 39.3 → 45.4 | 27.8 → 29.0 | 68.0 → 68.0 | 26.0 → 50.9 | 56.5 → 56.7 |
| SnapKV | 20.4 → 36.2 | 27.9 → 41.5 | 21.1 → 27.3 | 62.5 → 69.3 | 26.1 → 34.2 | 53.6 → 54.7 |
| TriAttention | 19.2 → 38.2 | 29.4 → 39.7 | 23.1 → 27.2 | 61.0 → 60.5 | 2.7 → 29.5 | 51.7 → 55.0 |
| RDKV | 23.0 → 31.8 | 32.7 → 41.0 | 21.8 → 25.6 | 62.7 → 68.6 | 22.0 → 36.7 | 54.7 → 56.7 |

- **The synthetic tasks (passage retrieval and counting) are where eviction fails and the hybrid recovers.** With eviction only, every method scores 29 or less against 50.5 uncompressed, and TriAttention scores 2.7. With the hybrid, KVzip and RestoreKV are back at 50. These tasks need many passages to stay in the cache, and the hybrid keeps three to five times as many pairs.
- **Code and summarization barely move.** They were already close to the uncompressed score with eviction only.
- **This agrees with the task-adaptive section,** which found from separate runs that retrieval collapses under eviction and survives quantization.

## Finding 4: the smaller the budget, the more the hybrid matters

KVzip and RestoreKV at three budgets, same 400 records.

| Budget | Method | Eviction only | Evict + 4-bit | Evict + 2-bit | 4-bit minus eviction only | 4-bit minus uncompressed |
|---|---|---|---|---|---|---|
| 5% | KVzip | 28.28 | 45.59 | 46.09 | +17.32 (+13.72 to +21.03) | -3.06 (-5.78 to -0.28) |
| 5% | RestoreKV | 35.66 | 47.32 | 46.69 | +11.66 (+8.40 to +15.00) | -1.34 (-3.96 to +1.26) |
| 10% | KVzip | 43.53 | 50.00 | 45.85 | +6.47 (+3.51 to +9.36) | +1.35 (-0.98 to +3.62) |
| 10% | RestoreKV | 44.57 | 48.74 | 47.25 | +4.18 (+1.51 to +6.86) | +0.09 (-1.96 to +2.05) |
| 20% | KVzip | 46.86 | 49.61 | 46.93 | +2.75 (+0.49 to +5.06) | +0.96 (-0.72 to +2.75) |
| 20% | RestoreKV | 48.14 | 50.32 | 46.93 | +2.17 (-0.25 to +4.58) | +1.66 (-0.07 to +3.59) |

![Score against measured cache size for KVzip and RestoreKV at 5%, 10% and 20%](figures/hybrid_score_vs_memory.png)

The figure is made by `results/comparison/hybrid_figure.py` from the same result files.

- **The hybrid's gain grows as the budget shrinks:** 2 to 3 points at 20%, 4 to 6 at 10%, 12 to 17 at 5%. At 20% the RestoreKV gain is no longer distinguishable from zero.
- **Eviction only collapses at 5%; the hybrid does not.** Dropping 95% of the pairs costs KVzip 20 points and RestoreKV 13. With 4-bit, the same bytes hold 16% of the pairs, and RestoreKV is 1.34 below the uncompressed model, an interval that includes zero. KVzip is 3.06 below, which is a real loss.
- **At 5%, 2-bit does as well as 4-bit.** It keeps 27% of the pairs against 16%, and the two are within 1 point for both methods.
- **At 20%, 2-bit is the wrong choice.** The whole cache at 2 bits is 18.8%, so nothing is dropped and both runs give the same 400 answers as plain 2-bit quantization (46.93). Spending the budget on 4 bits and dropping 36% of the pairs scores 2.7 to 3.4 points higher.

## Limits

- 400 records, 25 per task. Intervals on the macro-average are about ±2 to ±3 points, so differences smaller than that are not established. That covers 4-bit against 2-bit, and KVzip against RestoreKV.
- Three budgets for KVzip and RestoreKV only. SnapKV, TriAttention and RDKV were run at 10% alone.
- RDKV's hybrid is at 10.32%, not 10.00%. Its budget counts the stored values but not the per-token and per-channel scales and minimums, which add about 0.3 points. Its measured size otherwise agrees with its own bit-budget formula (10.27%). Manjot reviewed the packing code against RDKV's design.
- "Measured" means the bytes of the stored cache. While the model decodes, the packed cache is unpacked for attention, so peak GPU memory during decoding is higher than the stored size. The serving section reports peak memory and the unpacking cost.
- The TurboQuant and ResidualKV sizes are calculated, not measured from packed buffers, and come from earlier runs.
