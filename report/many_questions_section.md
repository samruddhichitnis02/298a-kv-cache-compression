# Many questions from one compressed cache

Draft section for the final report. It answers the second half of the fourth review point: when a document is compressed once, can the cache answer many different questions, or only the one it was compressed for? All numbers come from `results/comparison/MANY.md`, which `results/comparison/many_tables.py` regenerates from the result files in `results/many_full`, `results/many_budget` and `results/many_real`. The runs were done by Charvee on the lab RTX 5090.

## Setup

- **One cache, many questions.** Each document is prefilled and compressed once, before any question is seen. Every question is then answered from that cache, and the answer is removed from the cache before the next question.
- **Needle documents.** 50 documents at 16,384 tokens and 50 at 32,768. Each holds 16 planted facts ("the special magic number for X is N") inside LongBench prose, and has one question per fact, asked in a random order. A question scores 1 if the answer contains the number.
- **Real documents.** 53 LongBench documents that come with several questions: 20 NarrativeQA stories and 33 QMSum meetings, 378 questions, 4 to 15 per document. Answers are scored with the tasks' LongBench metrics.
- **Methods.** RestoreKV, KVzip, SnapKV, RDKV and TriAttention at ratio 0.9, RestoreKV and KVzip as hybrids (eviction plus 4-bit storage at 10% of the bytes, as in the hybrid section), TurboQuant at 3 bits, and ResidualKV at ratio 0.9. TriAttention uses the train-split calibration; its original calibration is shown for comparison.
- **A question-aware cache.** SnapKV is also run with the first question appended to the document before compressing. This is how a method that uses the question would be deployed, and it shows what such a cache is worth for the other questions.
- **Memory.** "Memory held" is measured from the tensors kept for the document. RestoreKV, KVzip and RDKV at ratio 0.9, and TurboQuant, apply their compression to a cache that stays at full size, so they hold 100%. The hybrids, SnapKV, TriAttention and ResidualKV really free memory.

## Finding 1: a cache compressed without the question answers 16 questions as well as one

Score over all 16 questions, and the difference from the full cache with its 95% interval.

| Configuration | Memory held | 16K | 32K |
|---|---|---|---|
| Full cache | 100% | 99.0 | 98.5 |
| RestoreKV, evict + 4-bit | 10.0% | 99.4, +0.4 (-0.1 to +1.0) | 98.2, -0.2 (-0.8 to +0.2) |
| KVzip, evict + 4-bit | 10.0% | 98.1, -0.9 (-1.8 to -0.1) | 97.8, -0.8 (-1.4 to -0.1) |
| TurboQuant, MSE 3-bit | 100% | 97.8, -1.2 (-2.1 to -0.5) | 97.5, -1.0 (-1.9 to -0.1) |
| RestoreKV, ratio 0.9 | 100% | 97.0, -2.0 (-3.2 to -0.9) | 97.1, -1.4 (-2.5 to -0.2) |
| KVzip, ratio 0.9 | 100% | 93.0, -6.0 (-7.6 to -4.4) | 93.2, -5.2 (-7.1 to -3.5) |
| ResidualKV, ratio 0.9 | 27 to 28% | 91.6, -7.4 (-9.5 to -5.4) | 89.5, -9.0 (-11.0 to -7.0) |
| RDKV, ratio 0.9 | 100% | 39.2 | 46.0 |
| TriAttention, original calibration | 10.0% | 30.9 | 27.3 |
| SnapKV, ratio 0.9 | 10.0% | 5.1 | 9.1 |
| TriAttention, train-split calibration | 10.0% | 0.4 | 1.1 |

- **RestoreKV with 4-bit storage answers all 16 questions as well as the full cache, at a tenth of the memory.** The difference is not distinguishable from zero at either length.
- **KVzip with 4-bit storage is within one point.** The interval excludes zero, so the loss is real but small.
- **The score does not fall as more questions are asked.** For every method in the first seven rows, questions 9 to 16 score within 4.3 points of questions 1 to 8, and higher in 8 of the 14 cases. The cache is not worn down by use.
- **The hybrid beats eviction only here as well,** as in the hybrid section: by 2.4 and 1.1 points for RestoreKV, and 5.1 and 4.5 for KVzip. The 1.1 at 32K is at the edge of its interval (0.0 to +2.4); the other three are clear.
- **SnapKV, TriAttention and RDKV lose most of the planted facts.** They choose what to keep from signals that do not single out a fact nobody has asked about yet. KVzip and RestoreKV keep what the model needs to reproduce the document, so an unusual fact survives.
- **TriAttention with the train-split calibration finds almost none of the facts** (0.4 and 1.1). Its answers are wrong numbers or "not explicitly stated". This matches the collapse on passage retrieval in the 800-record rerun.

## Finding 2: a cache compressed for one question is poor for the others

| Length | Compressed with question 1: score on question 1 | Score on questions 2 to 16 | Compressed without a question: all 16 |
|---|---|---|---|
| 16,384 | 92 | 49.1 | 5.1 |
| 32,768 | 98 | 76.7 | 9.1 |

- **Seeing the question rescues SnapKV for that question:** 92 and 98, against 5 and 9 without it.
- **The other 15 questions get much less:** 49 and 77. They do better than without any question only because the questions look alike, so what is kept for one helps the others in part.
- **So a question-aware method has to compress again for each new question, or accept this loss.** The question-agnostic methods in Finding 1 pay the compression cost once.

## Finding 3: the same holds on real documents and real questions

| Configuration | Memory held | NarrativeQA | QMSum | Average | Minus full cache |
|---|---|---|---|---|---|
| KVzip, evict + 4-bit | 10.0% | 31.42 | 25.74 | 28.58 | +1.7 (+0.2 to +3.2) |
| RestoreKV, evict + 4-bit | 10.0% | 30.88 | 25.66 | 28.27 | +1.4 (+0.2 to +2.7) |
| RestoreKV, ratio 0.9 | 100% | 30.07 | 25.02 | 27.54 | +0.6 (-2.3 to +4.3) |
| ResidualKV, ratio 0.9 | 28.7% | 30.40 | 24.50 | 27.45 | +0.5 (-1.2 to +2.6) |
| TurboQuant, MSE 3-bit | 100% | 28.83 | 25.23 | 27.03 | +0.1 (-0.9 to +1.2) |
| Full cache | 100% | 28.46 | 25.36 | 26.91 | |
| KVzip, ratio 0.9 | 100% | 28.07 | 24.51 | 26.29 | -0.6 (-3.6 to +2.7) |
| RDKV, ratio 0.9 | 100% | 28.27 | 22.99 | 25.63 | -1.3 (-3.0 to +0.4) |
| SnapKV, compressed with the first question | 10.0% | 25.03 | 21.32 | 23.17 | -3.7 (-6.5 to -1.0) |
| TriAttention, train-split calibration | 10.0% | 22.10 | 22.20 | 22.15 | -4.8 (-7.8 to -2.1) |
| SnapKV, ratio 0.9 | 10.0% | 20.44 | 19.69 | 20.06 | -6.9 (-9.6 to -4.3) |

- **Seven of the ten compressed configurations serve every question of a document as well as the full cache.** The two hybrids do it at 10% measured memory.
- **The hybrids are at least as good as the full cache.** Their intervals sit just above zero, but with 53 documents and ten comparisons we do not claim a gain.
- **The methods separate far less than on the needle documents.** RDKV is 1.3 points below the full cache here and 53 to 60 points below it on the needles. Stories and meetings repeat what matters; a planted number appears once. The needle documents are the harder test of what a cache keeps.
- **The question-aware cache shows the same pattern in a milder form.** Compressed with the first question, SnapKV scores 28.6 on that question, above the full cache's 25.2, and 22.2 on the later ones, against 27.2 for the full cache.
- **A reused cache gives the same answers as a fresh one.** 99 of these questions are also in the 800-record runs, where every question had its own prefill and compression. For every method except ResidualKV, 93 to 97 of the 99 answers are identical word for word, and all scores agree within 1.3 points. ResidualKV's runner feeds the question one token at a time, so its wording differs (19 of 99 identical) while its score is close: 31.25 against 30.10.

## Finding 4: how far the budget can go before reuse breaks

Points against the full cache on the same 50 needle documents, at 16K / 32K.

| Setting | RestoreKV | KVzip |
|---|---|---|
| 4-bit, 10% of the bytes | +0.4 / -0.2 | -0.9 / -0.8 |
| 4-bit, 5% | -0.5 / -1.0 | -1.6 / -2.6 |
| 4-bit, 2.5% | -3.9 / -3.0 | -10.6 / -9.2 |
| 2-bit, 5% | -6.6 / -7.4 | -10.8 / -8.2 |
| Eviction only, 5% | -8.8 / -9.8 | -29.6 / -23.4 |

- **RestoreKV with 4-bit storage holds down to 5% of the memory.** Its loss there (0.5 and 1.0 points) is not distinguishable from zero. At 2.5% it loses 3 to 4 points.
- **KVzip breaks earlier:** 2 to 3 points at 5% and about 10 at 2.5%. RestoreKV is ahead of KVzip by 6 to 7 points at 2.5%, with intervals that exclude zero.
- **At the same 5% of bytes, 4-bit storage beats eviction only** by 8.2 and 8.8 points for RestoreKV and by 28.0 and 20.8 for KVzip. It also beats 2-bit storage. This extends the result of the hybrid section to a smaller budget and to many questions.

## The cost per question

Seconds per question when prefill and compression are shared over the questions asked (needle documents, 32K):

| Configuration | 1 question | 16 questions |
|---|---|---|
| Full cache | 4.01 | 0.49 |
| SnapKV, ratio 0.9 | 4.05 | 0.42 |
| TurboQuant, MSE 3-bit | 5.65 | 0.59 |
| RestoreKV, evict + 4-bit | 20.11 | 1.85 |
| KVzip, evict + 4-bit | 19.99 | 1.84 |
| ResidualKV, ratio 0.9 | 5.74 | 1.72 |

- **Compression is paid once.** RestoreKV and KVzip take about 20 seconds to compress a 32K document, five times the plain prefill. Over 16 questions that is 1.8 seconds per question.
- **They stay slower than the full cache at 16 questions.** Part of that is the compression cost and part is that this run unpacks the 4-bit cache at every decoding step. The serving section measures decoding with the cache unpacked once per answer.
- **A question-aware method would pay its compression cost for every question,** so its cost does not fall with the number of questions.

## Limits

- 50 needle documents per length and 53 real documents. Intervals are about ±1 to ±3 points, so smaller differences are not established.
- The needle questions all have the same form. They test whether a fact survives, not reasoning over several facts.
- Lengths are 16K and 32K. The long-document section covers 64K.
- The real documents come from two tasks, and the 4 to 15 questions per document were written for the benchmark, not asked in one conversation.
- The questions are independent: each answer is removed from the cache before the next question. A conversation that keeps earlier turns was not tested.
- RestoreKV, KVzip and RDKV at ratio 0.9, and TurboQuant, hold the full cache in these runs. Their scores are valid; their memory savings are shown only by the hybrid rows.
- The question-aware contrast uses SnapKV only.
