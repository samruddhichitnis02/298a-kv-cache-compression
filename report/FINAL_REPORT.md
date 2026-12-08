---
title: "KV-Cache Optimization for Long-Context LLM Inference"
subtitle: "Final Project Report · Team 6 · DATA 298A Section 11, MSADI Project I · Fall 2026"
date: "December 7, 2026"
---

**Team members**

| **Team member** | **Method owned** | **Main contributions to this report** |
|----|----|----|
| Anees Saheba Guddi | RestoreKV | Shared harness, packed cache store, adaptive rule and its runs, comparison and statistics, cloud warehouse and Airflow pipeline; Sections 1, 2, 4.5 to 4.9 and editing |
| Samruddhi Chitnis | TriAttention | Data pipeline, EDA and data quality; TriAttention runs and recalibration; long-document runs at 32K, 48K and 64K; Sections 3.1 to 3.6 |
| Vedant Vilas Vartak | TurboQuant | TurboQuant implementation and bit allocator; serving driver, timing, capacity and ResidualKV timing runs (Section 4.8.3) |
| Manjot Kaur | RDKV | RDKV re-implementation and packed storage review; all hybrid runs at matched bytes (Section 4.8.1) |
| Charvee Pragnesh Saraiya | ResidualKV | ResidualKV runs with the authors' pipeline; many-questions runner and runs (Section 4.8.4) |

Each section names who ran the experiments and who wrote it.

**GitHub repository:** <https://github.com/aneessaheba/298a-kv-cache-compression>

**Linear project:** <https://linear.app/samruddhi-chitnis/project/kv-cache-optimization-team-6-b53104cbb094>

# Abstract

When a large language model reads a long document, it stores a key and a value vector for every token in every layer. This key-value (KV) cache is what limits how many long documents one GPU can serve: for Llama-3.1-8B-Instruct it is about 4.2 GB for a 32,000-token document, next to 16 GB of model weights. This project compares five recent ways of compressing that cache on one model, one dataset, one set of prompts and one scorer, at equal memory: RestoreKV, TurboQuant, TriAttention, ResidualKV and RDKV, with SnapKV and KVzip as shared baselines.

On the 800-record LongBench validation set the uncompressed model scores 47.72, within 2 points of two published numbers. RestoreKV combined with 4-bit storage scores 46.63 at 6.4% of the cache memory, a loss of 1.09 points with a 95% interval of −2.92 to +0.74, so no loss is detected but one of up to about 3 points is not ruled out, and 10.5 points more than RestoreKV eviction alone at the same memory.

The second half of the project answers four questions raised in the review of our progress report. (1) At the same measured bytes, dropping tokens and storing the rest at 4 bits beats dropping tokens alone for all five methods, by 4 to 10 points, and two hybrids show no detected difference from the uncompressed model at 10% of its memory. (2) Task types need different strategies, and giving each content type its own budget recovers 1 to 3 points at about 11% memory, without needing the task label; at about 21% memory nothing is left to recover. (3) In real serving, a packed cache holds 96 to 100 sessions on one GPU where the full cache holds 12, and unpacking it once per question brings decoding back to full-cache speed for 4-bit storage. (4) A cache compressed once, before any question is seen, answers 16 different questions with no detected difference from the full cache at 10% of the memory, while a cache compressed for one question loses heavily on the others; on documents of 64,000 tokens, eviction alone loses 8 to 12 points at a 10% budget, and eviction with 4-bit storage shows no detected loss at the same 10% of the bytes.

Throughout the report, "no detected difference" means that the 95% interval of the paired difference includes zero. It is not a proof of equivalence; the interval gives the largest loss the data allow.

The data pipeline runs as an Airflow DAG and loads a Snowflake warehouse; the data read back from the warehouse is identical to what the experiments used. The test split of 800 records has not been touched and is reserved for DATA 298B.

***Index Terms*—KV cache compression, large language models, long-context inference, token eviction, quantization, model serving, data pipeline.**

# 1 Introduction

## 1.1 Project Background and Executive Summary

*Written by: Anees Saheba Guddi*

**Background.** A decoder-only language model such as Llama 3 \[3\] generates one token at a time. To avoid recomputing the whole prompt for each new token, it keeps a key vector and a value vector for every past token in every attention layer \[14\]. This key-value (KV) cache grows linearly with the length of the prompt. For Llama-3.1-8B-Instruct in 16-bit precision it costs about 0.13 MB per token: about 2 GB for a 16,000-token document and about 4.2 GB for a 32,000-token one, next to 16 GB of model weights. On a 32 GB GPU that leaves room for very few long documents at once, and the surveys of this area identify the cache, not the weights, as the bottleneck for long-context serving \[38,39\].

**Need.** Many methods have been proposed to shrink the cache: some drop tokens judged unimportant \[23,25,26\], some store every token at fewer bits \[7,32\], and some combine ideas. They are hard to compare from their papers, because each uses its own model, datasets, prompt format and way of counting memory. A method that reports "10% of the cache" may count kept tokens, nominal bits, or bytes in memory, and these differ. A team that has to choose a method for a product cannot tell from the literature which one is best at a given memory.

**Target problem.** We compare recent KV-cache compression methods under one protocol: the same model, the same records, the same prompts, the same scorer, and memory counted the same way. The question is how much answer quality each method keeps at a given cache size, and what it costs in time.

**Motivation and goals.** The goals for DATA 298A were to (1) build a reproducible data pipeline and a full-cache baseline that matches published numbers, (2) implement five methods published in 2025 and 2026, one per team member, behind one shared harness, (3) compare them at equal memory with confidence intervals, and (4) after the review of our progress report, answer four further questions: whether eviction and quantization should be combined at matched bytes, whether task types need different strategies, what the methods cost in real serving, and whether a compressed cache can be reused across many questions and longer documents.

**Approach.** We use Llama-3.1-8B-Instruct \[3\] and LongBench v1 \[1\], 16 English and code tasks in six categories, with RULER \[2\] and planted-fact documents as stress tests. Four methods run through one harness built on NVIDIA's kvpress library \[6\]; the fifth runs through its authors' pipeline with a matching runner. For the review questions we built a packed cache store that reports bytes actually stored, a serving driver that times real decoding, and a runner that answers many questions from one cache.

**Expected and delivered outcomes.** The project delivers a versioned data pipeline with a cloud warehouse, a shared evaluation harness, five method implementations, 79 stored result files with 48,800 scored records, and the analysis in Section 4.

**Stakeholders and end users.**

| **Stakeholder** | **Role** | **How the project affects them** |
|----|----|----|
| Platform engineers who serve language models on their own GPUs | Choose and operate the compression method | Learn which method keeps answer quality at a given memory, and how many sessions then fit on one GPU |
| Application developers (document question answering, assistants over long files) | Build on the served model | Learn which methods keep answers unchanged, and which allow follow-up questions without compressing again |
| End users of those applications | Ask questions about long documents | Wait time to the first answer and answer quality; more users served at the same cost |
| Researchers on KV-cache compression | Use and extend the comparison | A reproducible protocol, stored result files and a packed store that counts real bytes |
| Course instructor, teaching assistant and project advisor | Review and grade the work | Evidence for every claim: result files, scripts and tracked issues |
| The project team | Builds and reports | Each member owns one method and one review question |

**Constraints, assumptions and risks.**

- *Constraints.* One shared 32 GB lab GPU, with runs started in person and nothing installed outside the Docker container. No budget for training, so only methods with released checkpoints or no training are used. Prompts are capped at 32,000 tokens in the main comparison. The final report is due on December 7.
- *Assumptions.* LongBench scores with its official metrics represent answer quality. The released RestoreKV adapter and ResidualKV compressor behave as their papers describe. The 16-bit model is the reference for "no loss". Memory means the cache held for the document, not the model weights.

| **Risk** | **Likelihood** | **Impact** | **Response** |
|----|----|----|----|
| A method has no usable public code | Medium | One method missing from the comparison | Happened for RDKV; re-implemented from the paper with unit tests and a fallback method named in advance |
| A method's own pipeline needs different library versions | Medium | Results not comparable | Happened for ResidualKV; run in the authors' pipeline with a runner that uses our records, prompts and scorer |
| A calibration or setup mistake inflates a result | Medium | Wrong conclusion | Happened for TriAttention; redone on the train split, and the lower scores are reported as the main result |
| Long documents exceed GPU memory | High | Missing results | Chunked prefill and a 90% allocator limit; RDKV and TurboQuant at 64,000 tokens still failed with a driver error and are reported as missing |
| Limited lab time | High | Runs not finished | Every run prepared as one command with a smoke test; a rented GPU of the same type for the hybrid runs |
| Choosing configurations on the validation split makes results optimistic | Certain | Overstated scores | Test split of 800 records untouched and reserved for DATA 298B |

**Why the timeline was realistic.** No method needed training, because RestoreKV and ResidualKV come with released weights and the others need none. A full 800-record run takes about two hours on the lab GPU, so one lab session covers several configurations. All methods plug into one harness, so the pipeline, prompts and scorer were built once. The plan had two gates, the baseline within 2 points of published numbers and a results freeze on November 13, and left three and a half weeks before the report. That reserve is what absorbed the four review questions of November 19. The course milestones were met on their dates; three internal dates slipped and are listed in Section 2.5.

**Summary of results.**

- The full-cache baseline scores 47.72 on 800 validation records, within 2 points of two published numbers (Section 4.6).
- RestoreKV \[4\] with 4-bit storage keeps 46.63 at 6.4% of the cache memory. The loss of 1.09 points has a 95% interval of −2.92 to +0.74, so no loss is detected (Section 4.5).
- At equal measured bytes, dropping tokens and storing the rest at 4 bits beats dropping tokens alone for every method tested, by 4 to 10 points at a 10% budget, and by more at 5% (Section 4.8.1).
- Task types differ in what they tolerate, and a per-content-type budget recovers 1 to 3 points at about 11% memory (Section 4.8.2).
- A packed cache fits about eight times as many sessions on one GPU as the full cache, measured by filling the GPU (Section 4.8.3).
- A cache compressed without seeing the question answers 16 questions with no detected difference from the full cache at 10% of the memory (Section 4.8.4). On 64,000-token documents, eviction alone loses 8 to 12 points at a 10% budget, and eviction with 4-bit storage shows no detected difference from the full cache at the same 10% of the bytes (Section 4.8.5).

## 1.2 Project Requirements

*Written by: Anees Saheba Guddi*

**Functional requirements**

| **ID** | **Requirement** | **Status** |
|----|----|----|
| F1 | One command runs any method at any compression ratio or byte budget on the shared records and writes one result row per record | Met: harness/run_longbench.py |
| F2 | Every method receives identical prompts, record IDs and generation settings | Met for four methods in the shared harness; ResidualKV uses the authors' pipeline with the same records, prompts and scorer |
| F3 | Scoring uses the official LongBench metric for each task | Met, with one disclosed change to whitespace handling (Section 4.4) |
| F4 | Cache size is reported for every record | Met: computed size for all runs, and bytes measured from stored tensors for packed runs |
| F5 | A cache can be compressed once and reused for several questions | Met: many-questions runner (Section 4.8.4) |
| F6 | Time to first token and decoding speed can be measured for any configuration | Met: serving driver (Section 4.8.3) |
| F7 | The data pipeline validates its inputs and stops on a failed check | Met: 94 checks and a validation gate in the Airflow DAG (Section 3.1) |

**Nonfunctional requirements**

| **ID** | **Requirement** | **Measure** | **Status** |
|----|----|----|----|
| N1 | Reproducibility | Every table and figure of results is regenerated by a script from stored result files | Met: the generators were re-run on December 7 and no number changed |
| N2 | Memory | Every run fits on one 32 GB GPU with no out-of-memory record | Met up to 32,000 tokens for all methods; at 64,000 tokens RDKV and TurboQuant failed with a CUDA driver error (memory pressure suspected) |
| N3 | Run time | A full 800-record run of one configuration finishes within one lab session | Met: a little over two hours for RestoreKV |
| N4 | Traceability | Each result file records its method, setting and hardware, and each run has a log | Met |
| N5 | Security | No access token or warehouse credential in the repository, logs or report | Met: tokens are entered at a hidden prompt; Snowflake uses a key pair held only in the Airflow connection |
| N6 | Portability | Runs in the lab Docker image with pinned library versions | Met: PyTorch 2.7.1, Transformers 5.2.0, kvpress 0.5.5 |

**Business requirements**

| **ID** | **Stakeholder** | **Requirement, in their words** |
|----|----|----|
| B1 | Platform engineer | "I need to serve more long-document sessions on the GPUs I already have." |
| B2 | Application developer | "Answers from the compressed cache must not be measurably worse than from the full cache." |
| B3 | End user | "After my document is loaded, each answer should start as fast as before, and follow-up questions should work." |
| B4 | Platform engineer | "The memory a method reports must be the memory it really uses." |
| B5 | Researcher, instructor | "I must be able to re-run any number in the report." |

**Success criteria and KPIs**

| **KPI** | **Serves** | **What success means** | **Result** |
|----|----|----|----|
| Sessions per GPU | B1 | Several times more sessions than the full cache at the same document length | 96 to 100 against 12 at 8,000 tokens, about eight times (Section 4.8.3) |
| Score loss at 10% of the cache or less | B2 | No loss detected at 95% confidence, with the interval reported | RestoreKV with 4-bit: −1.09 (−2.92 to +0.74) at 6.4%; a loss of up to 2.92 points is not ruled out (Section 4.5) |
| Decoding speed with a packed cache | B3 | Close to the full cache's tokens per second | 41.39 against 41.43 for 4-bit packing; 28 to 29 for KVzip and RestoreKV (Section 4.8.3) |
| Questions answered from one cache | B3 | No detected loss over 16 questions without compressing again | Met at 10% of the memory for RestoreKV with 4-bit storage (Section 4.8.4) |
| Measured against reported cache size | B4 | Stored bytes within 0.1 points of the budget | 9.99% to 10.00% in the 10% runs, with one exception at 10.32% for RDKV (Section 4.8.1) |
| Baseline reproduction | B5 | Within 2 points of a published score | 47.72 against 49.20 and 47.48 (Section 4.6) |
| Pipeline checks passed | B5 | 100% | 94 of 94 local and 13 of 13 in Snowflake (Section 3.1) |

**AI-powered requirements**

| **ID** | **Requirement** | **Status** |
|----|----|----|
| A1 | The uncompressed baseline reproduces a published LongBench average within the agreed tolerance of 2 points | Met: 47.72 against 49.20 and 47.48 |
| A2 | At least four compression methods are implemented and evaluated; one is fully validated as the first model | Met: five methods; RestoreKV is the first model |
| A3 | Every comparison reports a 95% confidence interval from a paired bootstrap | Met |
| A4 | No method is trained or tuned on test records, and every use of validation records for calibration or selection is disclosed | Met for the test split, which is untouched. Two disclosed uses of validation records: TurboQuant's per-layer allocator was calibrated on a pool of 32 validation records and is scored on the other 768 (Sections 3.5 and 4.7); and the number of content types in the task-adaptive rule (24) was chosen on validation results, with a separate check fitted on training records only (Section 4.8.2). All other calibration uses the train split or released weights |

**Data requirements**

| **ID** | **Requirement** | **Status** |
|----|----|----|
| D1 | Public, licensed long-context data with reference answers | Met: LongBench v1, 16 tasks, 3,750 raw records |
| D2 | Prompts capped at 32,000 tokens with the model's own tokenizer | Met: 88 of 3,731 prompts truncated, none above the cap |
| D3 | Fixed, task-balanced splits with recorded seeds, and no record in two splits | Met: 2,131 train, 800 validation, 800 test |
| D4 | Every stage stored and queryable, with monitoring | Met: SQLite warehouse and Snowflake warehouse |

## 1.3 Project Deliverables

*Written by: Samruddhi Chitnis; updated by Anees Saheba Guddi*

The project produces reports, a baseline, a development application for running and comparing KV-cache methods, and a results dataset with analysis. A production application is out of scope, because the goal is a controlled research comparison and not a deployed service.

| **Deliverable** | **Type** | **Description** | **Delivered** |
|----|----|----|----|
| Workbook 1 | Report | Sections 1 and 2 of the project report | October 7, 2026 |
| Abstract presentation and pipeline demo | Presentation, prototype | Project abstract; notebook that extracts, cleans and explores LongBench | October 8, 2026 |
| Baseline and evaluation harness | Development application | Full-cache inference with per-record logging, validated against published numbers; one entry point for any method | Harness October 22, 2026; baseline gate passed November 7, 2026 |
| Workbook 2 | Report | Sections 3 and 4.1 to 4.4 | November 11, 2026 |
| Method implementations | Development application | RestoreKV, TurboQuant, TriAttention, ResidualKV and RDKV, with SnapKV and KVzip as baselines | November 13, 2026 (results frozen) |
| Review extensions | Development application, data | Packed cache store, serving driver, many-questions runner, adaptive rule; runs for the four review questions | December 4, 2026 |
| Cloud data pipeline | Data system | Airflow DAG and Snowflake warehouse | December 5, 2026 |
| Results dataset and analysis | Data and report | 79 result files with 48,800 scored records; comparison tables and figures regenerated by scripts | December 5, 2026 |
| Code repository | Software | Code, configurations, result files and report sources | Continuous |
| Final report and presentation | Report | This document | December 7, 2026 |

## 1.4 Technology and Solution Survey

*Written by: Samruddhi Chitnis; updated by Anees Saheba Guddi*

Current solutions for reducing KV-cache cost fall into five directions, following the surveys the team reviewed \[38,39\]. Cache eviction keeps only the tokens judged most important and discards the rest. Cache compression keeps every token but stores it more cheaply, with fewer bits (quantization) or in a lower-dimensional space. Memory management moves or pages the cache between GPU memory, CPU memory and disk. New attention mechanisms change the architecture, for example by sharing cache entries across layers. Combination methods apply more than one of these ideas.

Several products and libraries already implement some of these ideas. Serving engines focus on memory management and low-precision caches, because these are safe to apply to any model; research libraries expose more aggressive eviction and compression for experiments.

| **Technology** | **Type** | **KV-cache features** | **Training needed** | **Main application** |
|----|----|----|----|----|
| vLLM \[22\] | Serving engine | PagedAttention block allocation, prefix caching, 8-bit KV cache | No | High-throughput serving |
| SGLang \[82\] | Serving engine | Prefix reuse across requests | No | Multi-turn and agent serving |
| TensorRT-LLM \[83\] | Serving engine | Paged KV cache, KV reuse, 8-bit KV cache | No | Optimized NVIDIA deployment |
| Hugging Face Transformers \[69\] | Library | Dynamic, quantized and offloaded cache classes | No | Research and prototyping |
| NVIDIA kvpress \[6\] | Library | Plug-in "presses" for eviction and compression, with benchmark loaders | No | KV-compression research |

**Comparison of solution approaches**

| **Approach** | **Representative algorithms** | **How memory is saved** | **Training** | **Typical trade-off** |
|----|----|----|----|----|
| Eviction | H2O \[23\], SnapKV \[25\], PyramidKV \[26\], KVzip \[5\], TriAttention \[10\] | Keep a budget of important tokens | No | Large savings; evicted facts are lost |
| Eviction with repair | RestoreKV \[4\] | Evict, then add a few learned tokens that restore full-cache behaviour | Released adapter, no team training | Recovers part of the loss; adapter is model-specific |
| Quantization | KIVI \[7\], KVQuant \[32\], TurboQuant \[8\] | Store keys and values in 2 to 4 bits | No | Predictable savings; accuracy falls at very low bits |
| Low-rank and residual | Palu \[37\], ResidualKV \[12\] | Project or encode tokens against similar kept tokens | Palu: no; ResidualKV: released compressor | Good savings; extra compute |
| Cross-layer sharing | MiniCache \[36\] | Reuse cache entries across layers | No | Architecture-specific |
| Memory management | PagedAttention \[22\] | Remove fragmentation; offload | No | No quality loss; offloading adds latency |
| Joint allocation | RDKV \[13\] | Give each token and channel its own bit-width, including zero | No | Eviction and quantization in one rule; needs a distortion model |

We chose kvpress as the base of the shared harness, because it already separates the compressible document from the protected question and runs each method as a plug-in. The final lineup takes one method from each of the main directions: eviction (TriAttention), eviction with repair (RestoreKV), quantization (TurboQuant), residual coding (ResidualKV) and joint allocation (RDKV).

## 1.5 Literature Survey

*Written by: Anees Saheba Guddi, from the method sections each owner wrote for Workbook 2*

**Eviction.** H2O \[23\] keeps the tokens with the largest accumulated attention. Scissorhands \[27\] and FastGen \[28\] rest on the same observation that a few tokens carry most of the attention mass, and StreamingLLM \[24\] keeps the first tokens and a recent window. SnapKV \[25\] scores tokens by the attention they receive from the end of the prompt, which works well when the question is in the prompt and poorly when it is not. PyramidKV \[26\] varies the budget across layers and Ada-KV \[11\] across heads. KVzip \[5\] removes the dependence on the question: it scores each token by how much the model needs it to reconstruct the document itself, so one compressed cache serves any later question. TriAttention \[10\] scores tokens from calibrated statistics of the queries before the rotary embedding is applied.

**Repair after eviction.** RestoreKV \[4\] starts from KVzip's eviction and appends eight learned tokens, produced with a LoRA adapter \[19\], that are trained to bring the evicted cache's behaviour back to that of the full cache. It reports that the gain grows as more is evicted.

**Quantization.** KIVI \[7\] quantizes keys per channel and values per token to 2 or 4 bits without tuning. KVQuant \[32\], ZipCache \[34\] and GEAR \[35\] add non-uniform codes, saliency or a low-rank error term. PolarQuant \[33\] and QJL \[9\] quantize after a transformation, and TurboQuant \[8\] rotates the vectors randomly and applies near-optimal scalar codes \[64,65\], with distortion close to the information-theoretic bound \[67\].

**Other compression.** Palu \[37\] projects keys and values to a lower rank, MiniCache \[36\] merges entries across layers, and ResidualKV \[12\] stores most tokens as compressed residuals against similar tokens that are kept in full. RDKV \[13\] treats eviction as the zero-bit case of quantization and assigns bits per token and channel by a rate-distortion rule.

**Benchmarks.** LongBench \[1\] covers six task categories with official prompts and metrics and is the benchmark most of these papers report. RULER \[2\] and needle-in-a-haystack tests \[46\] plant facts at controlled positions and lengths, and expose the position effects described in \[45\]. L-Eval \[42\], ZeroSCROLLS \[44\], ∞Bench \[41\] and LongBench v2 \[40\] are alternatives we considered and did not use, to stay comparable with the method papers.

**What the literature leaves open.** Three gaps motivate this project. First, methods are compared at nominal ratios, not at bytes actually stored, and eviction and quantization are rarely compared at the same bytes. Second, results are reported as one average, although task types respond differently. Third, most papers evaluate one question per document and do not measure serving cost. Sections 4.7 and 4.8 address these.

| **Method** | **Year** | **Idea** | **Needs the question** | **Training** | **In this project** |
|----|----|----|----|----|----|
| SnapKV \[25\] | 2024 | Attention from the end of the prompt | Yes | No | Baseline |
| KIVI \[7\] | 2024 | Per-channel and per-token low-bit codes | No | No | Used as the quantizer in the hybrids |
| KVzip \[5\] | 2025 | Reconstruction-based scores | No | No | Baseline |
| TurboQuant \[8\] | 2025 | Random rotation and scalar codes | No | No | Vedant |
| RestoreKV \[4\] | 2026 | KVzip plus learned restore tokens | No | Released adapter | Anees (first model) |
| TriAttention \[10\] | 2026 | Calibrated trigonometric score | No | Calibration only | Samruddhi |
| ResidualKV \[12\] | 2026 | Residuals against kept tokens | No | Released compressor | Charvee |
| RDKV \[13\] | 2026 | Rate-distortion bit allocation | No | No | Manjot |

# 2 Data and Project Management Plan

## 2.1 Data Management Plan

*Written by: Samruddhi Chitnis; updated by Anees Saheba Guddi*

The data management plan ensures that all experiments use the same inputs, that every transformation is reproducible, and that raw data stays recoverable. The project collects no personal information and no new data from human participants.

### 2.1.1 Data collection approaches

LongBench \[1\] is the primary evaluation source. We use its 16 English and code tasks: narrativeqa, qasper, multifieldqa_en, hotpotqa, 2wikimqa, musique, gov_report, qmsum, multi_news, trec, triviaqa, samsum, passage_count, passage_retrieval_en, lcc and repobench-p. They cover single-document QA, multi-document QA, summarization, few-shot learning, synthetic retrieval and counting, and code completion.

| **Data source** | **Role in the project** | **Collection and format** | **Control applied** |
|----|----|----|----|
| LongBench v1 | Primary long-context evaluation | Public Hugging Face archive; JSONL | Checksummed raw copy, task registry, manifest |
| RULER \[2\] | Length stress test at 4K, 8K and 16K | Generated by the kvpress loader | Versioned configuration |
| Planted-fact documents | Many-questions and long-document tests | Generated by a seeded script from LongBench prose | Fixed seeds; document checksums recorded with each run |
| Project results | Scores, cache sizes, timings | One JSONL row per record, with a summary file per run | Method, setting, hardware and code commit recorded |

Workbook 1 also planned a GSM8K reasoning check. We dropped it when the lineup was fixed on October 22, because none of the five method papers reports it and the GPU time was needed for the review extensions.

### 2.1.2 Data management and quality controls

Raw files are never edited in place. A preprocessing pipeline creates a separate cleaned dataset and logs every transformation (Section 3.3). The rules are: normalize text fields and answer lists while keeping the original record ID; remove records with missing fields; flag duplicate document-question pairs and remove them; build one shared prompt per record from the official LongBench templates; tokenize with the tokenizer of the evaluated model; apply the 32,000-token cap by keeping the beginning and the end of the prompt; and create fixed, task-balanced splits with a recorded seed. A data quality index is computed before and after cleaning (Section 3.3).

### 2.1.3 Storage methods and retention

- Raw downloads are kept as immutable inputs outside the repository, with their checksum in the manifest.
- Cleaned records and processed prompts are too large for Git and are shared as a checksummed archive. The manifest, cleaning log, quality report and split ID lists are in the repository.
- Every stage is also loaded into a warehouse: SQLite locally and Snowflake in the cloud (Section 3.1).
- Model weights are downloaded from Hugging Face under the Llama Community License and are never stored in the repository. Access tokens are never stored in the repository either.
- Result files are committed with the code commit, configuration and hardware that produced them, so that every figure can be traced to its source run.
- Code and results are in GitHub. Large archives and backups of results are in the team Google Drive.

### 2.1.4 Data usage mechanisms

Every method reads the same processed records through one loader. Method-specific code may change only how the cache is represented. Validation runs use the 800 validation records; calibration uses the train split, with the two disclosed exceptions listed under requirement A4 in Section 1.2; the test split has not been used. Outputs are joined to reference answers by record ID, never by row position. The comparison scripts read the stored result files and regenerate every table, so no number in Section 4 is typed by hand.

## 2.2 Project Development Methodology

*Written by: Samruddhi Chitnis; updated by Anees Saheba Guddi*

The project follows an iterative life cycle adapted from CRISP-DM. Phases 1 to 3 cover understanding and preparation, phases 4 and 5 modeling and verification, phase 6 evaluation, and phase 7 reporting in place of deployment, because a production application is out of scope.

| **Life-cycle phase** | **Project activities** | **Exit evidence** |
|----|----|----|
| 1. Problem definition | Define KV-cache memory as the bottleneck; fix the model, the prompts and the equal-memory rule | Approved plan (Workbook 1) |
| 2. Data acquisition | Collect LongBench; keep the raw archive; record provenance and licenses | Manifest and checksummed raw archive |
| 3. Data preparation | Clean, build prompts, tokenize, truncate, split | Cleaning log, processed files, split ID lists, quality index |
| 4. Method development | Build the shared harness; integrate the five methods and two baselines | Runnable presses and smoke tests |
| 5. Verification | Gate on baseline accuracy, truncation correctness and memory accounting | Baseline within 2 points of published numbers; 94 pipeline checks |
| 6. Controlled evaluation | Run all methods at equal memory; then the four review extensions | Stored result files and regenerated tables |
| 7. Analysis and reporting | Compare, analyze failures, document limits | This report |

**How the plan changed.** Workbook 1 listed eleven candidate methods spread over the team. On October 22 the team narrowed this to one method published in 2025 or 2026 per member, with SnapKV and KVzip as shared baselines, so that each method could be validated properly. After the progress report of November 19, the review asked four further questions, and the last two and a half weeks were re-planned as a sprint in which each question had one owner for the runs: hybrid at matched bytes (Manjot), task-adaptive allocation (Anees), serving measurements (Vedant), many questions (Charvee) and long documents (Samruddhi).

**Communication and review.** The team met weekly, with extra working sessions before milestones. Tasks are tracked in Linear, with a dated update on the project's tracking issue each working day. Every change goes through a pull request. Result files returned from the lab GPU are checked against the raw rows before they are merged: record counts, record IDs, rescoring with the shared scorer, and measured cache size.

**Risk handling.** If a method failed a gate, we recorded the failure and its cause instead of changing the benchmark. Two examples are in this report: TriAttention's first calibration broke the authors' guidance and was redone on the train split, and its lower scores are reported as the main result; the RDKV and TurboQuant runs at 64,000 tokens stopped with a driver error and are reported as missing.

## 2.3 Project Organization Plan

*Written by: Samruddhi Chitnis; updated by Anees Saheba Guddi*

| **WBS** | **Work package** | **Key activities** | **Owner** | **Completion evidence** |
|----|----|----|----|----|
| 1.0 | Initiation and governance | Scope, model, hardware, equal-memory rule | All | Workbook 1 |
| 2.0 | Data pipeline | Extract, clean, build prompts, tokenize, split | Samruddhi | Pipeline notebooks, manifest, split lists |
| 2.1 | EDA and quality | Task counts, lengths, truncation, duplicates, quality index | Samruddhi, Manjot | EDA outputs (Section 3.6) |
| 2.2 | Warehouse and orchestration | SQLite warehouse and checks; Airflow DAG; Snowflake | Anees | Monitoring report; DAG run of December 5 |
| 3.0 | Shared harness and baseline | Loader, scorer, result schema, full-cache baseline | Anees | Baseline at 47.72 (Section 4.6) |
| 4.1 | RestoreKV | Reproduction; quantization at equal memory; follow-up questions; RULER | Anees | Section 4.5 |
| 4.2 | TurboQuant | Implementation, tests, per-layer bit allocator | Vedant | Section 4.7 |
| 4.3 | TriAttention | Runs, recalibration on the train split | Samruddhi | Section 4.7 |
| 4.4 | ResidualKV | Runs with the authors' pipeline and a matching runner | Charvee | Section 4.7 |
| 4.5 | RDKV | Re-implementation and packed storage | Manjot | Section 4.7 |
| 5.1 | Hybrid at matched bytes | 31 runs at 5%, 10% and 20% budgets | Manjot | Section 4.8.1 |
| 5.2 | Task-adaptive allocation | Analysis, rule, fitting and validation runs | Anees | Section 4.8.2 |
| 5.3 | Serving measurements | Timing, unpack-once, capacity, ResidualKV timing | Vedant | Section 4.8.3 |
| 5.4 | Many questions | Runner; needle and real-document runs | Charvee | Section 4.8.4 |
| 5.5 | Long documents | 32K, 48K and 64K runs | Samruddhi | Section 4.8.5 |
| 6.0 | Reporting | Workbooks, comparison scripts, final report | All; Anees edits | This report |

**Dependencies and sequence.**

| **Work package** | **Depends on** | **Why** |
|----|----|----|
| 2.0 Data pipeline | 1.0 | The model, the token cap and the task list decide how prompts are built |
| 3.0 Harness and baseline | 2.0 | The loader reads the processed records and the split lists |
| 4.1 to 4.5 Methods | 3.0 | Each method plugs into the harness and is compared with the baseline on the same records |
| 2.2 Warehouse and orchestration | 2.0, 4.x | The warehouse loads every pipeline stage and the result rows |
| 5.1, 5.3, 5.4, 5.5 Review runs | 4.x and the shared review tools | They need working methods, the packed store, the serving driver and the many-questions runner |
| 5.2 Task-adaptive allocation | 4.x | It is fitted on the stored per-record results of the methods |
| 5.5 Long documents, hybrid part | 5.1 | The hybrids are run at long lengths with the settings found in 5.1 |
| 6.0 Reporting | All | Each section is written from verified result files |

The order follows from these dependencies. Data comes first because nothing can run without fixed prompts and splits. The harness and the baseline gate come before any method, so that a wrong scorer or prompt is found once and not five times. The five methods then run in parallel, one owner each, which is where the team's size is used. The comparison waits for the results freeze so that every method is compared on the same day's code. The review tools were built by one person in two days before the review runs, so that the four owners could again work in parallel. The warehouse comes late because it loads the final result rows.

**Acceptance criteria.** A method is accepted for comparison only when it reports its cache size, its configuration and one result row per record under the common prompts and split. A result is accepted only when its raw rows reproduce its summary. A table or figure is accepted only when a script in the repository regenerates it from stored result files.

## 2.4 Project Resource Requirements and Plan

*Written by: Samruddhi Chitnis; updated by Anees Saheba Guddi*

The main resource is GPU memory. Llama-3.1-8B in 16-bit precision needs 16 GB for weights, and its full cache needs about 2 GB at 16,000 tokens, 4.3 GB at 32,000 and 8.6 GB at 64,000 for one document. One 64,000-token document peaks at 28.7 GB on the 32 GB lab GPU, so 128,000 tokens does not fit.

| **Resource** | **Specification** | **Cost** | **Use and justification** |
|----|----|----|----|
| GPU (primary) | NVIDIA RTX 5090, 32 GB, university lab, Docker | $0 (university provided) | All timed runs and most accuracy runs. 32 GB is the smallest memory that holds the 16 GB model and a full 64,000-token cache |
| GPU (rented) | NVIDIA RTX 5090, 32 GB, rented on demand | Billed per hour of use | Hybrid runs at matched bytes. The same GPU model as the lab, so results are comparable when lab sessions are full |
| Workstations | Team laptops | $0 | Coding, analysis, writing. No GPU work is done on them |
| Storage | GitHub, Google Drive, lab disk (about 1 GB of data, 16 GB of weights) | $0 | Code, results, archives. Free tiers are enough for about 1 GB of data |
| Cloud warehouse | Snowflake trial account | $0 (trial credits) | Warehouse (Section 3.1). Chosen because it loads directly from Airflow and is queried in SQL |
| Software | Python, PyTorch 2.7.1 with CUDA 12.8, Transformers 5.2.0, kvpress 0.5.5, PEFT, Apache Airflow 2.10, Docker | $0 (open source) | Implementation and evaluation. Versions are pinned to those of the lab image |
| Model and data licenses | Llama 3.1 Community License; LongBench public release | $0 | Research use of the model weights and the benchmark |

Lab time was the binding constraint: the lab GPU is shared, runs must be started in person, and nothing may be installed outside the Docker container. We therefore prepared every run as one command with a smoke test, and a full 800-record run of RestoreKV takes a little over two hours.

## 2.5 Project Schedule

*Written by: Anees Saheba Guddi*

![](figures/schedule_gantt.png)

*Figure 2.5a. Gantt chart of the project: tasks, dates, responsible members and status. All tasks of DATA 298A are done; the test-split evaluation is planned for spring 2027.*

![](figures/schedule_pert.png)

*Figure 2.5b. PERT chart: tasks with their duration in calendar days and their dependencies. The critical path is drawn with thick lines.*

**Critical path.** The longest chain of dependent tasks is scope (A), data pipeline (B), shared harness (C), the five methods (E), the equal-memory comparison (F), the review tools (G), the hybrid runs (H1), the long-document runs (H4) and the final report (J). A delay in any of these moves the report date. The dates in the chart are the actual ones. Where a task starts before its predecessor ends, it needed only part of that predecessor: the methods (E) started as soon as the harness interface was merged; the baseline gate (D) ran alongside them; the adaptive analysis (H2) needs only the stored results behind F; and the long-document work (H4) had two runs, the first needing only the review tools (G) and the second needing the hybrid settings found in H1. The baseline gate, the workbooks, the other three review runs and the cloud warehouse were not on it: each finished before the task that needed it and could slip by a few days without moving the report.

**What a delay would do, and what happened.**

- *Harness or baseline late:* all five methods start late, because none can be compared without them. The baseline gate was planned for November 2 and passed on November 7; the methods were developed against the harness in the meantime, so the freeze of November 13 held.
- *One method late:* the comparison is published without it and the method is added afterwards. This happened for RDKV, whose results arrived on November 20 and were added to the comparison on November 24.
- *A review run late:* its section of the report is written from what exists and the rest is listed as a limit. This happened for the long documents: the first run arrived on December 1 and the second on December 7, the last day, which used all the slack on the critical path.
- *Lab GPU unavailable:* the runs move to a rented GPU of the same type, as was done for the hybrid runs.

**Why the schedule was achievable.** The tasks on the critical path are short because no model is trained: the longest, the five methods, took 23 days with five people working in parallel. Each lab session was prepared as one command with a smoke test, so a session was not lost to setup. The three and a half weeks between the results freeze and the report were kept free in the plan and were enough for the review questions. The course milestones below (both workbooks, the progress report and this report) were met on their dates. Three internal dates slipped, as described above: the baseline gate by five days, the RDKV results by one week, and the second long-document run to the last day.

| **Period** | **Milestone** | **Outcome** |
|----|----|----|
| September | Topic, literature review, environment | Project approved; lab access |
| October 7 to 8 | Workbook 1; abstract presentation; pipeline demo | Submitted |
| October 22 | Final lineup of five methods; shared harness | Harness merged |
| November 7 | Full-cache baseline | Baseline gate passed |
| November 11 | Workbook 2 | Submitted |
| November 13 | Results freeze for the five methods | 34 runs of 800 records in the comparison |
| November 19 | Progress report and presentation | Four review questions received |
| November 24 to December 4 | Sprint on the four review questions | Packed store, serving driver, many-questions runner, adaptive rule; all runs returned and verified |
| December 5 | Cloud warehouse and Airflow DAG | Run end to end |
| December 7 | Final report | This document |
| Spring 2027 (DATA 298B) | Evaluation on the test split; remaining items in Section 4.9 | Planned |

# 3 Data Engineering

## 3.1 Data Process

*Written by: Samruddhi Chitnis, Anees Saheba Guddi*

Our project measures how much a large language model loses when its key–value (KV) cache is compressed, so the data must be long documents with questions and reference answers. We use LongBench v1 \[1\], the standard long-context benchmark, and RULER \[2\] as a synthetic stress test. The process has six stages (Figure 1): (1) collect the raw LongBench archive and keep its checksum; (2) validate and clean it with explicit rules, logging how many rows each rule removes; (3) transform each record into the exact prompt the model sees, using the benchmark's official templates, the Llama-3.1 tokenizer and a 32,000-token cap; (4) split the cleaned pool into a fixed train / calibration set and task-balanced validation and test sets with a recorded seed; (5) run every method through one shared harness that separates the compressible document from the protected question; and (6) store each run as one JSONL row per record with its prediction, score and memory measurements.

All five methods compress the cache of the same pretrained model, so no method trains the backbone. The data is therefore split three ways (Section 3.5): a **train / calibration** split of 2,131 records, reserved for calibrating method statistics and never evaluated on (TriAttention's main calibration and the fitting runs of the adaptive rule now use it; see Section 3.5); a **validation** split of 800 records, used for every 298A comparison; and a **test** split of 800 records, held out for the 298B final evaluation. Collection and cleaning are implemented in Data_pipeline/Scripts/01_LongBench_EDA.ipynb and 02_LongBench_Data_Preprocessing.ipynb, the splits in 03_make_test_split.py, and the data warehouse in 04_build_warehouse.py \[81\]. The prepared JSONL files are too large for Git and are shared as a checksummed archive; the repository stores the manifest, cleaning log, quality report and split ID lists.

![](figures/workbook2/fig1_pipeline.png)

*Figure 1. Data lineage from the raw LongBench archive to stored results. Every arrow is a script or notebook in the repository.*

### Data warehouse, monitoring and management

04_build_warehouse.py loads every stage into one SQLite warehouse (data/warehouse/team6.db) with five tables: raw_records (3,750 rows, with a SHA-256 of each document), clean_records (3,731), splits (2,131 train, 800 validation, 800 test; a primary key makes it impossible for a record to sit in two splits), runs (every stored result row from every method) and pipeline_log. It then runs monitoring checks across ingestion, cleaning, transformation, preparation and results (for example: raw count 3,750; exactly 19 rows removed by cleaning; no prompt above 32,000 tokens; 50 records per task in validation and in test; no record in two splits; every result row belongs to the split it should) and writes a monitoring report with stage counts, per-run record and out-of-memory counts, and every check with its expected and observed value. On the repository as of December 5 all 94 checks pass, with 48,800 result rows from 79 result files (Data_pipeline/processed_longbench/monitoring_report.md). To show that the checks catch real problems, a demo mode (--demo-bad-input) injects three invalid inputs: a record that is not in the raw archive, a 40,000-token prompt and a record placed in both validation and test. The monitor flags all three and the database rejects the duplicate split assignment (monitoring_report_bad_input_demo.md). Rebuilding is idempotent, so the warehouse is refreshed after every new run.

### Cloud warehouse and orchestration

*Written by: Anees Saheba Guddi*

After the review of Workbook 2 asked why the pipeline lived only on a laptop, we moved it to a cloud warehouse and put it under an orchestrator. The pipeline now runs as an Apache Airflow \[78\] DAG of eight tasks (Figure 1a) and loads a Snowflake \[79\] warehouse (database TEAM6, schema LONGBENCH). The code, the Docker setup and the run steps are in Data_pipeline/airflow/.

| **Task** | **Stage** | **What it does** |
|----|----|----|
| fetch_raw | Ingestion | Downloads the raw LongBench archive from Hugging Face |
| check_processed_file | Cleaning | Confirms the cleaned records from notebook 02 are in place |
| build_local_warehouse | Validation | Runs 04_build_warehouse.py: loads every stage into SQLite and runs the checks |
| validation_gate | Validation | Stops the run if any check failed, so invalid data is never loaded |
| load_tables_to_snowflake | Load | Copies raw_records, clean_records, splits, runs and pipeline_log to Snowflake |
| load_text_to_snowflake | Load | Loads all 3,731 cleaned records with question, document, answers and prompt |
| verify_snowflake | Monitoring | Re-checks row counts and integrity with SQL inside Snowflake |
| export_validation_split | Serving | Reads the validation split back from Snowflake and compares it with the file the harness used |

*Table 1a. The eight tasks of the Airflow DAG team6_longbench_warehouse.*

![](../Data_pipeline/airflow/screenshots/airflow_dag_graph.png)

*Figure 1a. The DAG run of December 5, 2026 in Airflow. All eight tasks succeeded.*

The run of December 5 loaded 3,750 raw records, 3,731 cleaned records (130 MB of text as stored), the three splits (2,131, 800 and 800) and 48,800 result rows. All 94 local checks and all 13 checks inside Snowflake passed. The last task read the 800 validation records back out of Snowflake and compared them with processed_longbench_dev.jsonl: 0 missing, 0 extra and 0 with different content. The data the experiments use can therefore be served from the warehouse. The GPU runs themselves read a local copy of the same file on purpose, so that a long run on a lab machine does not depend on a network connection. No login is stored in the repository; it is held in an Airflow connection on the machine that runs the DAG.

![](../Data_pipeline/airflow/screenshots/snowflake_stage_counts.png)

*Figure 1b. Rows at each pipeline stage, queried in Snowflake.*

We did not add a streaming system such as Kafka. The dataset is a fixed benchmark that is downloaded once, not a stream of events, so batch orchestration fits it and a stream would have nothing to consume.

## 3.2 Data Collection

*Written by: Samruddhi Chitnis*

**Source and parameters.** The raw data is the LongBench v1 archive published on Hugging Face (zai-org/LongBench, data.zip). We keep the 16 English and code-completion tasks, which span six categories: single-document QA (NarrativeQA, Qasper, MultiFieldQA-en), multi-document QA (HotpotQA, 2WikiMQA, MuSiQue), summarization (GovReport, QMSum, MultiNews), few-shot learning (TREC, TriviaQA, SAMSum), synthetic tasks (PassageCount, PassageRetrieval-en) and code completion (LCC, RepoBench-P). These tasks are drawn from NarrativeQA \[47\], Qasper \[48\], HotpotQA \[49\], 2WikiMultihopQA \[50\], MuSiQue \[51\], GovReport \[52\], QMSum \[53\], Multi-News \[54\], TREC \[55\], TriviaQA \[56\], SAMSum \[57\], LCC \[58\] and RepoBench \[59\], with MultiFieldQA and the synthetic tasks built by the LongBench authors \[1\]. Alternatives include LongBench v2 \[40\], ∞Bench \[41\], L-Eval \[42\], SCROLLS \[43\], ZeroSCROLLS \[44\] and needle-in-a-haystack tests \[46\]. LongBench v1 was chosen because it is widely used to report full-cache and compressed scores in the KV-cache literature, including TurboQuant \[8\], Ada-KV \[11\] and SnapKV \[25\], which makes our baseline checkable against published numbers. The Chinese tasks and the length-balanced "\_e" variants are excluded. Each raw record has eight fields: \_id, dataset, language, input, context, answers, all_classes and length.

**Quantity.** The selected raw data contains **3,750 records**: 200 per task, except MultiFieldQA-en (150) and the two code tasks (500 each). Contexts range from a few hundred words to full novels of more than 150,000 characters, which is what makes the benchmark suitable for stressing a KV cache. LongBench's software is MIT-licensed; the source corpora keep their own terms, and we store no full documents in Git. RULER inputs are generated synthetically by NVIDIA's RULER scripts at chosen lengths (4K, 8K and 16K tokens) and are scored separately from LongBench.

**Samples from the raw dataset** (abbreviated; matched to the archive by \_id):

| **Field** | **Qasper (single-doc QA)** | **TREC (few-shot)** | **LCC (code)** |
|----|----|----|----|
| \_id | 91dd7b7a…c6674b0acf31bd5a5f0 | e55a65ad…7774efbd1408eed | 28ce5cf5…a60d402770d464 |
| language / length | en / 4,212 words | en / 2,621 words | csharp / 5,243 words |
| context | Introduction Since humans amass more and more generally available data in the form of unstructured text… | Question: What botanical marvel did Nebuchadnezzar build ? Type: Other location Question: … | using System; using System.Collections; using System.Collections.Generic; using Server.Commands; … |
| input | How does their ensemble method work? | Question: What is the effect of volcanoes on the climate ? Type: | (empty: the code prefix is the input) |
| answers | simply averaging the predictions from the constituent single models | Description of something | Participant p = (Participant)m_Participants\[i\]; |

*Table 1. Raw records from three task families, showing the eight-field schema.*

## 3.3 Data Pre-processing

*Written by: Samruddhi Chitnis, Manjot Kaur*

Pre-processing is implemented in Python with pandas and NumPy in 02_LongBench_Data_Preprocessing.ipynb; validation uses explicit rule checks with row counts logged to cleaning_log.csv, SHA-256 hashing (hashlib) for duplicate and integrity checks, and a data-quality index computed over completeness, validity, uniqueness, consistency and fitness. It applies seven validation and cleaning rules in order. Text fields are normalized without changing their content: NUL characters are removed, CRLF/CR line endings become LF, outer whitespace is trimmed, empty values become nulls, language labels are standardized and answers become a non-empty list of strings. Interior text is never paraphrased or augmented. Normalization changed the stored context of 1,676 records and the input of 730 records, almost all through whitespace and line endings.

| **Rule** | **Rows before** | **Removed** | **Rows after** | **Reason** |
|----|----|----|----|----|
| Record ID present | 3,750 | 0 | 3,750 | Stable pairing across methods |
| Context present | 3,750 | 0 | 3,750 | Nothing to compress without it |
| At least one answer | 3,750 | 0 | 3,750 | Needed for scoring |
| English or selected code task | 3,750 | 0 | 3,750 | Project scope |
| Task in project registry | 3,750 | 0 | 3,750 | Known metric per task |
| Duplicate record ID | 3,750 | 0 | 3,750 | Keep first occurrence |
| Duplicate task + context + question | 3,750 | 19 | 3,731 | 18 NarrativeQA, 1 MultiFieldQA-en |

*Table 2. Cleaning rules and the rows each removed (Data_pipeline/processed_longbench/cleaning_log.csv).*

**Samples from the pre-processed data, before and after cleaning:**

| **Record (task)** | **Raw value** | **After pre-processing** | **Rule applied** |
|----|----|----|----|
| 7efd1cc4…c01577 (NarrativeQA) | Same document and question as record 67933dc1…6b6f: “Why do the bosses of Wilma's gang believe that Anthony Rogers will be useful…?” | Removed; 67933dc1…6b6f kept | Duplicate task + context + question |
| f9cfda8a…29726 (NarrativeQA) | Context begins with six tab characters, then "Ghostbusters II"; 153,449 characters | The six tabs are removed and the context begins "Ghostbusters II"; 153,443 characters | Trim outer whitespace |
| bee3efb9…c6f5a (Qasper) | Input ends "…empirically evaluated? " (trailing space) | Input ends "…empirically evaluated?" | Trim outer whitespace |
| All 3,731 kept records | Answers stored as given in the archive | Answers are a non-empty list of strings; nulls and NUL characters removed | Answer and null normalization |

*Table 3. Pre-processed samples. Normalization changed the context of 1,676 records and the input of 730 records, almost all through whitespace and line endings. The data-quality index rises from 99.43 to 99.89 out of 100, driven by uniqueness (0.9949 to 1.0); completeness and consistency stay at 1.0.*

## 3.4 Data Transformation

*Written by: Samruddhi Chitnis, Anees Saheba Guddi*

Transformation turns each cleaned record into the exact model input and the metadata needed to score it. It uses the official LongBench prompt templates (dataset2prompt.json), the Llama-3.1 tokenizer from Hugging Face Transformers (AutoTokenizer) for exact token counts and truncation, and pandas for the JSONL export; all of it is scripted in the preprocessing notebook and recorded in manifest.json with the pipeline version. Each step and its reason:

| **Transformation** | **Reason** | **Stored as** |
|----|----|----|
| \_id renamed to record_id | One stable key to pair every method's prediction with the baseline | record_id |
| Task mapped to category and metric | Each task is scored with its own official metric | category, metric |
| Official LongBench prompt template applied | Identical model input for every method, matching the benchmark | prompt |
| Llama-3.1 tokenization, 32,000-token cap, middle truncation | Fits the evaluation budget while keeping the beginning and end of each document | prompt_tokens_before/after, truncated |
| Word counts added | Validation and length statistics | context_words, input_words, prompt_words |
| Export to JSONL with a pipeline version | Streaming loader; reproducible artifact | 21 fields, pipeline_version |

*Table 4. Transformations and why each is applied. No data augmentation is used.*

Truncation affects 88 of 3,731 prompts (79 NarrativeQA, 6 RepoBench-P, 3 GovReport). At run time, the shared harness splits each prompt into the document, which a method may compress, and the question with its instruction, which is never compressed, so every method faces the same task. Five tasks (TREC, TriviaQA, SAMSum, LCC, RepoBench-P) use LongBench's no-chat-template convention.

**Samples from the transformed data:**

| **Record (task)** | **Category / metric** | **Tokens before → after** | **Truncated** | **Transformed prompt (start)** |
|----|----|----|----|----|
| 91dd7b7a…5bd5a5f0 (Qasper) | Single-Doc QA / F1 | 5,321 → 5,321 | No | You are given a scientific article and a question. Answer the question as concisely as you can… |
| 31a2673d…bfdd1298 (NarrativeQA) | Single-Doc QA / F1 | 46,707 → 32,000 | Yes: middle removed, head and tail kept | You are given a story, which can be either a novel or a movie script, and a question… |
| 28ce5cf5…02770d464 (LCC) | Code / edit similarity | 11,436 → 11,436 | No | Please complete the code given below. using System; using System.Collections; … |

*Table 5. Transformed samples with the fields added by transformation.*

## 3.5 Data Preparation

*Written by: Anees Saheba Guddi, Samruddhi Chitnis; calibration pool by Vedant Vilas Vartak*

We prepare three fixed splits from the 3,731 transformed records, all stored as ID lists under version control in Data_pipeline/processed_longbench/ (train_ids.json, dev_ids.json, test_ids.json) \[81\]. Validation and test are stratified by task (50 records per task) with seed 42; the train / calibration split is the remaining 2,131 records in their natural task proportions. The prepared validation file is also pinned by its SHA-256 (fc9d8649…32bb1b7a47c), so any change to it is detectable.

| **Split** | **Rows** | **% of total** | **Stratified on** | **Leakage check and result** |
|----|----|----|----|----|
| Train / calibration | 2,131 | 57.1% | Not stratified (natural task mix) | 0 IDs shared with validation or test (enforced by the warehouse primary key). Reserved for calibration; never evaluated on; the backbone is not trained |
| Validation | 800 | 21.4% | Task (50 each), seed 42 | 800 unique IDs; frozen by SHA-256; used for all 298A comparisons |
| Test | 800 | 21.4% | Task (50 each), seed 42 | 0 record IDs shared with validation. 51 records share a document with validation (all 50 NarrativeQA, 1 QMSum) and are listed in test_ids.json |

*Table 6. Fixed splits. Percentages are of the 3,731 transformed records and sum to 100%.*

**How leakage was checked.** 03_make_test_split.py checks two kinds of leakage between test and validation. Record leakage: no test record ID appears in validation (result: zero). Document leakage: LongBench often asks several questions about the same document, so we hash each whitespace-normalized context and prefer test records whose document is not in validation. This succeeded for 14 of 16 tasks. It is impossible for NarrativeQA, where every book in the pool already appears in validation, and QMSum has only 49 independent meetings left. Those 51 records are listed so that 298B test results can be reported with and without them. The train / calibration split is, by construction, every cleaned record outside validation and test, so it shares no record ID with either; the warehouse enforces this with a primary key on the splits table. The first calibrations did not use the train split: TurboQuant's per-layer bit allocator drew a 32-record calibration pool (2 per task, seed 20260) from validation, and all 32 are excluded when that experiment is scored, leaving 768 held-out records; TriAttention was calibrated on a separate 4,096-token text sample. Two uses of the train split were added after Workbook 2. TriAttention was recalibrated on train-split documents, and this calibration is its main setup in every result of Section 4. The fitting runs of the adaptive rule (Section 4.8.2) use 300 train records. No validation or test record is used for either of these two. Validation records were used in two places, both disclosed: the TurboQuant pool above, and the choice of 24 content types for the adaptive rule, which was made on validation results (Section 4.8.2).

**Samples from each prepared split:**

| **Split** | **Record (task)** | **Tokens** | **Question** | **Reference answer** |
|----|----|----|----|----|
| Train / calibration | 3ac3eef6…dd1e12 (Qasper) | 3,999 | How is the ground truth for fake news established? | Ground truth is not established in the paper |
| Validation | a30caa5d…16e10d (HotpotQA) | 8,740 | For which band, was the female member of Fitz and The Tantrums, the front woman for ten years? | The Rebirth |
| Test | d542fcd4…050aa160 (HotpotQA) | 16,294 | The actor that plays Phileas Fogg in ‘Around the World in 80 Days’, co-starred with Gary Cooper in a 1939 Goldwyn Productions film based on a novel by what author? | Charles L. Clifford |

*Table 7. One prepared record from each split.*

## 3.6 Data Statistics

*Written by: Manjot Kaur, Samruddhi Chitnis*

| **Stage** | **Rows** | **Columns** | **Notes** |
|----|----|----|----|
| Raw | 3,750 | 8 | 16 English and code tasks; 200 per task except MultiFieldQA-en (150) and LCC/RepoBench-P (500) |
| Pre-processed | 3,731 | 8 (normalized) | 19 duplicate document–question pairs removed; no other rule removed rows |
| Transformed | 3,731 | 21 | Official templates; 32,000-token cap; 88 truncated |
| Prepared | 3,731 | 21 | Train 2,131 + validation 800 + test 800; validation and test 50 per task; 21 and 26 truncated |

*Table 8. Rows and columns at each stage.*

| **Prompt tokens** | **Records** | **Mean** | **Median** | **Min** | **Max** | **Truncated** |
|----|----|----|----|----|----|----|
| All cleaned records | 3,731 | 9,888 | 8,784 | 163 | 32,000 | 88 |
| Validation | 800 | 10,356 | 9,475 | 180 | 32,000 | 21 |
| Test | 800 | 10,787 | 10,270 | 163 | 32,000 | 26 |

*Table 9. Summary statistics of prompt length (Llama-3.1 tokens) for the cleaned pool and the two evaluation splits. Category balance in each evaluation split: 150 records each for single-document QA, multi-document QA, summarization and few-shot; 100 each for synthetic and code.*

![](figures/workbook2/fig2_counts.png)

*Figure 2. Class imbalance: the raw data over-represents code completion (500 records each) and under-represents MultiFieldQA-en (150). Balanced 50-per-task splits stop the large tasks from dominating the average.*

![](figures/workbook2/fig3_lengths.png)

*Figure 3. Prompt lengths. Validation: mean 10,356 tokens, median 9,475; test: mean 10,787, median 10,270; both range up to the 32,000-token cap.*

![](figures/workbook2/fig4_corr.png)

*Figure 4. Context word count against prompt tokens on the validation split (Pearson r = 0.949). Word count is a good proxy for length, but the cap and the templates mean we always use exact token counts.*

**Coverage gaps and who they would disadvantage.** The data is English plus code only, so results say nothing about the Chinese tasks or other languages; a deployed compression method tuned on this data could disadvantage non-English users. Prompts are capped at 32,000 tokens, while Llama-3.1 accepts 128,000, so users with very long legal, medical or technical documents are under-represented, and those are exactly the users whose evidence is most likely to be evicted, especially when it sits in the middle of a long context \[45\]. The balanced split is not the mix of a real service, and code covers only three languages (Python, Java, C#). We disclose these limits rather than generalize beyond them, following the practice of datasheets for datasets \[73\], and will summarize them in a model card \[74\] for the final system.

# 4 Model Development

## 4.1 Model Proposals

*Written by: each method's subsection by its owner; introduction and table by Anees Saheba Guddi*

All methods compress the KV cache of the same pretrained model, Llama-3.1-8B-Instruct \[3\], a decoder-only Transformer \[14\] with rotary position embeddings \[15\] and grouped-query attention \[16,17\] that follows Llama 2 \[18\], in BF16. During generation, the model stores a key and a value vector for every past token in every layer; for a 32,000-token document this cache is about 4.2 GB and grows linearly with length. The methods reduce it in four different ways: dropping tokens (eviction), storing tokens at lower precision (quantization), storing tokens as small differences from similar tokens (residual coding), and choosing drop-or-quantize per token (joint allocation). Each team member owns one method. The reproduced baseline, the uncompressed full cache, is the reference point and is not one of the methods. Our choices sit within a broad literature (surveys \[38,39\]): eviction methods such as H2O \[23\], StreamingLLM \[24\], Scissorhands \[27\], FastGen \[28\], TOVA \[29\], SnapKV \[25\], PyramidKV \[26\], Ada-KV \[11\], Quest \[30\] and DuoAttention \[31\]; quantization methods such as KIVI \[7\], KVQuant \[32\], QJL \[9\], PolarQuant \[33\], ZipCache \[34\] and GEAR \[35\]; and cross-layer merging and low-rank projection such as MiniCache \[36\] and Palu \[37\]. We picked one representative per family, plus a joint method.

| **\#** | **Model** | **Concept / architecture** | **Implemented and evaluated in** | **Owner** |
|----|----|----|----|----|
| 1 | RestoreKV | KVzip query-agnostic eviction plus 8 learned restore tokens from a LoRA adapter | 298A | Anees Saheba Guddi |
| 2 | TurboQuant | Random rotation and Lloyd–Max scalar codes; optional 1-bit QJL key residual; 2–4 and mixed 2.5/3.5 bits | 298A | Vedant Vilas Vartak |
| 3 | TriAttention | Eviction by a trigonometric importance score from calibrated pre-RoPE query statistics | 298A | Samruddhi Chitnis |
| 4 | ResidualKV | Tokens stored as compressed residuals against similar kept tokens, via a learned compressor | 298A | Charvee Pragnesh Saraiya |
| 5 | RDKV | Rate-distortion allocation of 0/2/4/8/16 bits per value token and key channel | 298A | Manjot Kaur |
| — | Reproduced baseline: full cache | Llama-3.1-8B-Instruct without compression on LongBench (16 English tasks). Ada-KV \[11\], Table 5, reports a 49.20 average | 298A | Anees Saheba Guddi |

*Table 10. The team's five models and the baseline. We propose five, one per member, which exceeds the required four. All five are implemented and evaluated on the validation split in this report; 298B covers their evaluation on the test split.*

### RestoreKV (Anees Saheba Guddi)

RestoreKV \[4\] builds on KVzip \[5\], which scores each cached token by how well the model can reconstruct the original context from it and evicts the lowest-scoring tokens without knowing the future question (query-agnostic). Eviction loses information, so RestoreKV adds a LoRA-adapted \[19\] pass that writes eight learned “restore” tokens summarizing what was dropped; they occupy slots inside the same budget. Features: the KV vectors of each layer and head. We use the authors' released Llama-3.1-8B adapter through kvpress \[6\]. As a project extension, we combine RestoreKV with KIVI-style \[7\] 4-bit and 2-bit grouped quantization of the kept tokens at equal memory, asking whether more tokens at lower precision beat fewer tokens at full precision.

### TurboQuant (Vedant Vilas Vartak)

TurboQuant \[8\] quantizes every token instead of dropping any. Each key and value vector is multiplied by a random orthogonal rotation, which makes its coordinates nearly independent with a known distribution, so a precomputed Lloyd–Max scalar codebook \[64,65\] is near-optimal for every coordinate. Keys can add a 1-bit QJL residual \[9\], a quantized Johnson–Lindenstrauss projection \[66\], that makes attention scores unbiased. Mixed 2.5- and 3.5-bit settings split channels into a higher- and a lower-precision group by per-head energy. Our implementation is a from-scratch reference package with physical bit packing, the paper's distortion checks and a per-layer bit allocator as an extension.

### TriAttention (Samruddhi Chitnis)

TriAttention \[10\] predicts which keys future queries will attend to without seeing those queries. It removes the rotary position encoding (RoPE) \[15\] from each key, writes it as frequency pairs, and combines it with per-head query statistics calibrated once on text into a trigonometric series that scores each key's expected attention over a range of future distances. The highest-scoring keys are kept with the first sink tokens and a recent window. Our implementation reproduces the authors' scoring code as a kvpress press, with mathematically identical chunked scoring so 32,000-token prompts fit in GPU memory.

### ResidualKV (Charvee Pragnesh Saraiya)

ResidualKV \[12\] (formerly DeltaKV) exploits the similarity between tokens. A small set of reference tokens is kept, and each other token is stored as a compressed residual, its difference from similar kept tokens, produced by a learned compressor, so information is reconstructed rather than discarded. Five layers (0, 1, 2, 8 and 18) stay whole at 4 bits, along with 8 sink and 128 recent tokens. We run the authors' code with their released Llama-3.1-8B compressor through a runner that uses our shared data, prompts and scorer and records the bytes actually held in the cache. Unlike the other methods, ResidualKV compresses the whole prompt, including the question; we report this with its results.

### RDKV (Manjot Kaur)

RDKV \[13\] treats eviction and quantization as one rate-distortion problem \[67,68\]. Every value token and every key channel receives a bit-width from {0, 2, 4, 8, 16}, where 0 means evicted, chosen to minimize attention-weighted reconstruction error under the memory budget, solved by Lagrangian relaxation with bisection. Value tokens are weighted by the attention they receive from the last 32 queries; key channels by query and key norms. No official code exists, so this is our own re-implementation as a kvpress press with unit tests; it computes quantization error exactly online instead of using the paper's calibrated table.

### Project extensions: what is new or improved

Three of our models extend the published methods. (1) **RestoreKV with quantization at equal memory** (Anees): a project extension that combines learned restoration with KIVI-style grouped 4/2-bit quantization, which neither the RestoreKV nor the KIVI paper evaluates; our press sizes the eviction so that the quantized cache, including its scales and zero points, fits exactly the same byte budget as plain RestoreKV, which turns the question “fewer full-precision tokens or more low-precision tokens?” into a controlled experiment. (2) **TurboQuant with a per-layer bit allocator and an explicit mixed-rate design** (Vedant): we add a calibrated allocator that assigns bits per layer by normalized reconstruction error, and replace the paper's inconsistent 2.5/3.5-bit channel example with an explicit equal-split outlier design. (3) **RDKV without its calibration table** (Manjot): our re-implementation computes each unit's quantization error exactly online instead of the paper's offline table, removing the need for calibration data. In addition, TriAttention (Samruddhi) gains a memory-bounded chunked scorer that produces identical scores while allowing 32,000-token prompts on a 32 GB GPU.

## 4.2 Model Supports

*Written by: Anees Saheba Guddi; each method row by its owner*

The kvpress methods (RestoreKV, TurboQuant, TriAttention and RDKV) run through one shared harness, harness/run_longbench.py \[80\], which loads the prepared split, separates document from question, applies the selected compression method, generates the answer greedily, scores it with the shared LongBench metrics and writes one result row per record (Figure 5). It resumes after interruptions by skipping saved records and records out-of-memory failures instead of crashing. ResidualKV runs through the authors' Hugging Face pipeline with a runner that reads the same records, applies the same prompt templates and scorer, and writes results in the same format.

![](figures/workbook2/fig5_arch.png)

*Figure 5. Platform architecture and data flow. ResidualKV uses the authors' pipeline in place of the kvpress step, with the same inputs, scorer and output format.*

| **Model** | **Entry point and key dependencies** | **Execution environment** |
|----|----|----|
| RestoreKV | harness/run_longbench.py --press restorekv; kvpress RestoreKVPress; released LoRA adapter (PEFT) | Lab RTX 5090 (32 GB), Docker, BF16 |
| TurboQuant | members/vedant/turboquant_press.py; own quantizer package and tests | Lab RTX 5090, Docker, BF16 |
| TriAttention | members/samruddhi/triattention_press.py; calibrated statistics file | RTX 5090 in WSL2 with FlashAttention, BF16 |
| ResidualKV | members/charvee/run_residualkv.py; authors' DeltaKV code (commit 11a837b); released compressor | Lab RTX 5090, Docker, BF16, PyTorch SDPA attention |
| RDKV | harness/run_longbench.py --press rdkv; members/manjot/rdkv_press.py and tests | Colab A100, BF16 (Kaggle T4 FP16 only as a side check) |

*Table 11. Entry point and environment per model.*

![](figures/workbook2/fig6_flow.png)

*Figure 6. Machine-learning data flow for one record. For the four kvpress methods only step 4 changes; ResidualKV also compresses the question (step 5).*

The software stack is Python 3.11, PyTorch 2.7 \[70\] with CUDA 12.8, Hugging Face Transformers 5.2.0 \[69\], kvpress 0.5.5 \[6\] and PEFT \[71\], pinned so every method sees the same model code. Attention runs through PyTorch's fused SDPA kernels or FlashAttention \[20,21\]; the warehouse uses SQLite \[72\]. At the time of Workbook 2 all methods simulated compression. Since then we built a packed cache store that holds the kept keys and values in bit-packed buffers and frees the originals, so sizes are measured from stored bytes, and a serving driver that times it (Section 4.8.3). Paged allocation across requests, as in vLLM's PagedAttention \[22\], remains 298B work. GitHub holds code and pull requests, with one folder per member and a shared harness; Linear tracks tasks; Google Drive holds data archives and backups of results. Hugging Face tokens and model weights are never stored in Git. Scores are comparable across the three GPUs because model, precision, records, prompts and scorer are the same; peak memory and time are compared only within one hardware setup. One protocol difference remains: the kvpress methods compress only the document, while ResidualKV, run through the authors' pipeline, also compresses the question, so its results carry that caveat.

## 4.3 Model Comparison and Justification

*Written by: Anees Saheba Guddi, Vedant Vilas Vartak, with each method owner*

All five models address the same problem: keeping answer quality on long documents while holding a much smaller KV cache. They are deep-learning inference methods that differ in how they decide what to keep. Two are learned (RestoreKV's adapter, ResidualKV's compressor), two are statistical (TurboQuant's rotation and codebook, TriAttention's calibrated statistics) and one is an optimization method (RDKV).

| **Model** | **Approach** | **Features used** | **Strength** | **Limitation** |
|----|----|----|----|----|
| RestoreKV | Eviction + learned restoration (deep learning) | KV vectors; context-reconstruction scores; LoRA adapter | Recovers dropped information; query-agnostic, so one cache serves many questions | Depends on a released adapter for this backbone; extra construction pass |
| TurboQuant | Quantization (statistics) | Rotated KV coordinates; fixed codebooks | Keeps every token; no training; provable distortion bound | Very low bit-widths can corrupt keys; simulated packing gives no physical memory saving here |
| TriAttention | Eviction by predicted attention (statistics) | Pre-RoPE keys; calibrated query statistics | Predicts future attention without the question; cheap scoring | Designed for decode-time reasoning; evicted evidence is lost |
| ResidualKV | Residual coding (deep learning) | Token similarity; learned compressor | Reconstructs instead of discarding | Uncompressed layers set a memory floor; also compresses the question |
| RDKV | Joint eviction + quantization (optimization) | Attention mass per token; norms per channel | Chooses drop or precision per unit at an exact bit budget | Metadata overhead; online error estimation; no fused kernels |

*Table 12. Comparison of the five models.*

**Justification.** Together the five cover every main family of KV-cache compression, so the comparison can show which family works best at which memory budget, not just which single method wins. RestoreKV is our first model because it addresses the main weakness of eviction, lost information, with a learned component, and its implementation was ready first. TurboQuant is the strongest pure-quantization baseline with a theoretical guarantee; TriAttention represents attention-prediction eviction; ResidualKV represents learned reconstruction; RDKV tests whether choosing between dropping and quantizing per unit beats doing only one. All are compared at the memory each actually achieves, measured in bytes, rather than at nominal ratios.

**When our preferred model would lose.** Our preferred model is RestoreKV. It should lose to TurboQuant or RDKV at moderate budgets (about 20–25% of the full cache), where quantization can keep every token at reduced precision while eviction must drop three quarters of them; this matters most when evidence is spread across the whole document, as in counting and summarization. It can lose to TriAttention when its query-agnostic scores rank a decisive passage low, and to every method if the released adapter does not transfer to a different backbone or budget. Conversely, quantization loses when low precision distorts the few keys that decide attention, and all eviction methods lose when a follow-up question needs a token dropped for the first question.

## 4.4 Model Evaluation Methods

*Written by: Anees Saheba Guddi, Charvee Pragnesh Saraiya, Vedant Vilas Vartak*

The quality metrics below were committed in Workbook 1 and implemented in the shared scorer, harness/longbench.py, in commit 0063a42 on October 22, 2026, and the computed cache size in commit eef2ded the same day \[80\], before any method results existed. The out-of-memory counter was added on November 5 (commit 24b01d3), when the first long-prompt failures appeared; it measures feasibility, not answer quality, and is reported separately. Each task uses its official LongBench metric, and every method is scored by the same code. Records are scored from 0 to 1; per-task means and the macro average are reported on a 0–100 scale.

| **Metric** | **Why this metric** | **Benchmark or split it is measured on** | **Committed on** |
|----|----|----|----|
| Token F1 \[61\] | Partial credit for short free-form answers | LongBench QA tasks and TriviaQA; validation, test | Oct 22, 2026 |
| ROUGE-L \[60\] | Overlap of long generated summaries | GovReport, QMSum, MultiNews, SAMSum | Oct 22, 2026 |
| Classification / retrieval / count accuracy | Exact correctness where one answer is right | TREC, PassageRetrieval-en, PassageCount | Oct 22, 2026 |
| Edit similarity \[75,76\] | Code completion is judged on the first line | LCC, RepoBench-P | Oct 22, 2026 |
| Task-macro average | Each task counts equally despite raw imbalance | All 16 tasks | Oct 22, 2026 |
| Computed KV-cache size (GB) | Compares methods at the memory each actually achieves | Every record | Oct 22, 2026 |
| Peak GPU memory, time per record | Cost of each method | Every record, within one hardware setup | Oct 22, 2026 |
| Out-of-memory count | Feasibility; reported separately from quality | Every record | Nov 5, 2026 |
| RULER string match | Controlled retrieval and aggregation at set lengths | RULER 4K/8K/16K | Oct 22, 2026 |

*Table 13. Committed metrics.*

**Metrics for each model.** Every model is scored with all metrics in Table 13; in addition, each model reports the measurements that matter for its own mechanism:

| **Model** | **Shared metrics** | **Model-specific evaluation** |
|----|----|----|
| RestoreKV | Task metrics and macro average; cache GB; peak GPU; time; OOM | Gain over KVzip at the same budget; quantized variant compared with plain RestoreKV at equal bytes; second-question accuracy on one compressed cache; RULER at 4K/8K/16K |
| TurboQuant | Same | Per-vector reconstruction error against the paper's distortion bound; QJL on/off ablation; adaptive allocator scored on the 768 records outside its calibration pool |
| TriAttention | Same | Score at four eviction budgets; per-task wins and losses against other eviction methods; equivalence test of chunked versus original scoring |
| ResidualKV | Same, with cache GB measured from the bytes actually held | Achieved memory against the nominal ratio (protected layers set a floor) |
| RDKV | Same | Achieved bits including metadata against the target budget; share of tokens kept versus evicted; bit-width histogram |

*Table 14. Evaluation methods for each model.*

**Protocol.** All comparisons pair each method with the full-cache baseline on the same record IDs. Uncertainty is reported as 95% paired bootstrap intervals \[62,63\] that resample records within each task and then macro-average, so each interval matches the score it describes. Decoding is greedy with the official per-task output lengths. A method's memory is the cache it actually holds in bytes, including quantizer metadata, protected layers and the uncompressed question, and methods are compared at matched achieved memory. Out-of-memory records are kept in the result files and reported as a separate rate, not hidden. The 298B final evaluation uses the test split and is reported with and without the 51 records that share a document with validation.

**Disclosed scoring decision.** For TREC, TriviaQA and SAMSum the official script scores the first line of the output. Llama often begins these answers with a space and a newline, which makes the first line blank, so on November 6 we changed the scorer to strip leading whitespace first (commit a72f7c0). The change is dated, applied to every method's saved predictions alike, and is not a model improvement.

## 4.5 First Model Implementation

*Experiments and text by: Anees Saheba Guddi*

The first model is RestoreKV \[4\] on Llama-3.1-8B-Instruct. We used the authors' released adapter for this model through kvpress and trained nothing. The reproduction covers the four compression ratios the comparison uses. On top of it we ran three extensions: quantization at equal memory, follow-up questions on the same document, and a context-length sweep on RULER.

### Setup

| | |
|---|---|
| Model | meta-llama/Llama-3.1-8B-Instruct, bf16 |
| Hardware | NVIDIA RTX 5090 (32 GB), SJSU lab, Docker |
| Software | torch 2.7.1+cu128, transformers 5.2.0, kvpress 0.5.5, peft 0.21.2 |
| Data | LongBench validation set: 800 records, 16 tasks × 50. RULER: 13 tasks at 4K (50 per task), 8K and 16K (25 per task). Follow-up: 125 LongBench documents with two or more questions. |
| Harness | Shared team harness `harness/run_longbench.py` and `harness/run_ruler.py`. These give every method the same prompts and the same scorer. |
| Budgets | Compression ratios 0.75, 0.8, 0.9 and 0.95. A ratio is the share of the document's KV pairs removed. |

**Memory** is the computed size of the KV cache: the kept document cache plus the uncompressed question, plus packed codes and metadata for quantized runs. It is reported as a share of the full cache. The full cache averages 1.357 GB on these records. kvpress masks evicted pairs instead of freeing them, so peak GPU memory stays at about 24 GB for every method. These results show accuracy at a given memory size. They do not show real VRAM savings.

**Statistics.** Scores are task-macro averages (×100). Each Δ is the difference from the full cache on the same records, with a 95% paired bootstrap interval: records are resampled within each task, 2,000 draws. An interval that contains 0 means no significant difference.


### RestoreKV against eviction baselines (LongBench)

| Memory | Full cache | RestoreKV | Δ vs full [95% CI] | KVzip | SnapKV |
|---|---|---|---|---|---|
| 26.1% (0.75) | 47.72 | 47.31 | −0.41 [−1.81, +0.98] | 47.43 | 39.40 |
| 21.2% (0.8) | 47.72 | 47.63 | −0.09 [−1.80, +1.56] | 46.00 | 38.42 |
| 11.4% (0.9) | 47.72 | 43.29 | −4.42 [−6.43, −2.38] | 41.61 | 32.64 |
| 6.4% (0.95) | 47.72 | 36.13 | −11.58 [−13.90, −9.14] | 28.32 | 27.24 |

- RestoreKV shows no detected loss down to about 21% memory.
- It beats KVzip, the same eviction without restore tokens, by:
  - +1.63 [+0.28, +3.03] at 0.8
  - +1.68 [+0.11, +3.30] at 0.9
  - +7.81 [+5.87, +9.74] at 0.95
- At 0.75 the two tie (−0.12 [−1.36, +1.13]). So the restore tokens help more as more is evicted, which matches the paper's claim.
- SnapKV trails RestoreKV by 8–11 points at every budget.
- The biggest losses at 6.4% are on exact lookup: passage_retrieval_en falls from 100 to 14, and code completion (lcc) from 54.5 to 37.5. Summarization holds up and is where the restore tokens help most: at 6.4%, RestoreKV keeps multi_news at 24.98 (full 27.01) and qmsum at 25.32 (full 25.06), while KVzip falls to 11.17 and 20.25.

![RestoreKV against eviction baselines](figures/restorekv_score_vs_memory.png)

*Figure 7. LongBench score against memory used. RestoreKV (bf16, 4-bit, 2-bit), KVzip and SnapKV.*

### Quantization at equal memory

| Memory | RestoreKV bf16 | 4-bit | 2-bit | Full cache |
|---|---|---|---|---|
| 6.4% (0.95) | 36.13 | **46.63** | 45.01 | 47.72 |
| 11.4% (0.9) | 43.29 | **47.34** | 44.70 | 47.72 |

Change from bf16 RestoreKV at the same memory:

| | 6.4% | 11.4% |
|---|---|---|
| 4-bit | +10.50 [+8.13, +12.83] | +4.05 [+2.08, +5.94] |
| 2-bit | +8.88 [+6.48, +11.12] | +1.40 [−0.72, +3.41] (not significant) |

- Keeping more tokens at lower precision is clearly better than keeping few tokens in bf16.
- 4-bit at 11.4% memory shows no detected difference from the full cache (−0.38 [−1.78, +0.96]). 4-bit at 6.4% loses only −1.09 [−2.92, +0.74], also not significant.
- **4-bit is the better setting.** 2-bit is never better than 4-bit at the same memory (−1.62 [−3.44, +0.20] at 6.4%).
- A likely reason 2-bit gains little at 11.4%: it keeps 53% of the tokens there, far outside the 2.5–25% keep range the released adapter was trained on. It also rounds every value to one of 4 levels.

In the full comparison of all team methods (Section 4.7), RestoreKV 4-bit is the best method below 15% memory by a wide margin. The next best at 6.4% is bf16 RestoreKV at 36.13.

![Quantization at equal memory](figures/restorekv_quantization.png)

*Figure 8. Change from the full cache at the same memory, with 95% paired bootstrap intervals. Numbers under the bars are the scores.*

### Follow-up questions

Setup: 125 documents (qasper 43, qmsum 34, multifieldqa_en 28, narrativeqa 20) at ratio 0.9. In the "question 1 in the cache" setting, question 1 is appended before compression, as a chat user would ask it. Question 2 then has to use what was kept for question 1.

| Method | Question 1, Δ vs full | Question 2, Δ vs full |
|---|---|---|
| SnapKV | −1.72 [−4.17, +0.93] | **−17.56 [−22.41, −12.74]** |
| KVzip | −2.07 [−6.58, +2.21] | −1.16 [−7.67, +5.78] |
| RestoreKV | −2.49 [−6.53, +1.17] | +1.34 [−3.39, +6.21] |

- SnapKV answers the question it compressed for, but loses 17.6 points on the next one.
- RestoreKV and KVzip choose tokens without the question, so they show no significant loss on either question.
- When only the document is compressed, SnapKV loses about 18–20 points on both questions. RestoreKV again shows no significant loss.
- In a multi-turn chat, where the cache is reused across questions, this is the main practical argument for RestoreKV.

### Context length

| Length | Full cache | RestoreKV | KVzip |
|---|---|---|---|
| 4K | 96.43 | 78.89 | 62.18 |
| 8K | 93.04 | 79.91 | 60.81 |
| 16K | 92.63 | 77.45 | 56.59 |

- RestoreKV stays 17–21 points above KVzip at every length.
- Its score stays roughly flat (77–80), while KVzip's falls by 5.6 points from 4K to 16K.
- Both methods fail on common-word extraction (cwe: 2–9), which needs counts over the whole context and cannot survive keeping 5% of the tokens.
- RestoreKV holds up best on the multi-key and multi-value needle tasks. For example, on niah_multikey_3 at 16K it scores 84, against KVzip's 4.

![Length sweep](figures/restorekv_length_sweep.png)

*Figure 9. RULER average at 4K, 8K and 16K for the full cache, RestoreKV and KVzip at ratio 0.95.*

### Cost

| | Median seconds per record | Hours for 800 records |
|---|---|---|
| Full cache | 1.78 | 0.73 |
| SnapKV | 1.8–1.9 | 0.6–0.7 |
| KVzip | 6.5–7.5 | 1.8–2.2 |
| RestoreKV (bf16, 4-bit, 2-bit) | 7.2–7.6 | 2.1–2.25 |

KVzip's scoring step runs an extra reconstruction pass over the context, which makes it about 4× slower than the full cache. RestoreKV and quantization add almost nothing on top of KVzip. All 26 runs finished with no out-of-memory errors.

## 4.6 Baseline Reproduction

*Experiments and text by: Anees Saheba Guddi*

The baseline is Llama-3.1-8B-Instruct with its full cache, run on all 800 validation records on the RTX 5090 through the shared harness.

| **Task group** | **Tasks** | **Score** |
|----|----|----|
| Single-document QA | narrativeqa, qasper, multifieldqa_en | 43.98 |
| Multi-document QA | hotpotqa, 2wikimqa, musique | 41.58 |
| Summarization | gov_report, qmsum, multi_news | 28.65 |
| Few-shot | trec, triviaqa, samsum | 70.84 |
| Synthetic | passage_count, passage_retrieval_en | 52.25 |
| Code | lcc, repobench-p | 51.90 |
| **Average over 16 tasks** | | **47.72** |

The median time per record is 1.78 seconds, the peak GPU memory 24.09 GB and the mean computed cache 1.357 GB.

**Comparison with published numbers.** Two papers report full-cache LongBench scores for Llama-3.1-8B-Instruct on all 16 English tasks.

| **Source** | **Average** | **Difference from ours** |
|----|----|----|
| Ours (800 validation records, 32,000-token cap) | 47.72 (95% interval 45.76 to 49.85) | |
| Ada-KV \[11\], Table 5 | 49.20 | -1.48 |
| LKV \[77\], Table 8 | 47.48 | +0.24 |

Our average is within 2 points of both, and both published averages fall inside our confidence interval, so the baseline passes the gate we set in Workbook 1. Per task, most differences are within our sampling error: with 50 records per task, the 95% interval is about ±10 points on the QA tasks and ±2 on summarization. Three tasks stand out.

- **samsum is higher for us:** 49.31, against 43.57 and 36.99. The likely causes are the whitespace fix below and running samsum without the chat template, as LongBench does.
- **lcc and repobench-p are lower than Ada-KV** (by 8.4 and 7.1) but close to LKV. The two papers differ from each other by 12 points on lcc, so code scores depend heavily on the setup.
- **passage_count is 4.50,** against 9.41 and 7.45. It is near zero for every source, and our interval is ±5.5.

Our validation set has 50 records per task, not the full test set, and prompts are capped at 32,000 tokens. The published numbers use the full set, so differences of a few points on single tasks are expected.

**Scoring note.** trec, triviaqa and samsum are scored on the first line of the output. LongBench's script strips only leading newlines before taking that line. Llama often starts these answers with a space and then a newline, which leaves the first line blank, so we strip all leading whitespace (Section 4.4). On the full cache this changes only triviaqa, from 8.00 to 93.20, and moves the average from 42.39 to 47.72. The same scorer is used for every method.

## 4.7 Method Comparison at Equal Memory

*Experiments by: each method's owner (RestoreKV, KVzip and SnapKV: Anees Saheba Guddi; TurboQuant: Vedant Vilas Vartak; TriAttention: Samruddhi Chitnis; ResidualKV: Charvee Pragnesh Saraiya; RDKV: Manjot Kaur). Comparison and text by: Anees Saheba Guddi*

This section puts every completed 800-record run in one table, grouped by how much cache memory it uses. The tables are regenerated by `results/comparison/compare_methods.py` from the stored result files.

**How to read it.** Memory is the mean computed cache size as a share of the full cache, counting the document and the uncompressed question. Δ is the difference from the full cache on the same 800 records, with a 95% paired bootstrap interval \[62,63\]. An interval that contains 0 means that no loss was detected; it does not prove that there is none, and the lower end of the interval is the largest loss the data allow. Sizes here are computed from what each method keeps; Section 4.8.1 repeats the central comparison with bytes measured from a packed store.

**What it shows.**

- **Below 15% memory, RestoreKV with 4-bit storage is the best method by a wide margin.** At 6.4% it scores 46.63; the next method that only evicts scores 36.13.
- **Around 20% memory, several methods show no detected difference from the full cache:** RestoreKV, TurboQuant and RDKV all have intervals that contain zero.
- **From about 25% memory, ResidualKV and TurboQuant at 3.5 or 4 bits show no detected difference from the full cache** and have the narrowest intervals in the table. They quantize or encode every token and drop none, which is safe but cannot go much below 20%.
- **Methods that choose tokens without a reconstruction signal lose the most.** SnapKV and TriAttention are 8 to 20 points below the full cache at every memory level, mainly on retrieval and question answering.
- **TurboQuant's adaptive allocator shows no improvement over a uniform setting.** The allocator was calibrated on 32 validation records and chose 3 bits with QJL for all 32 layers, which is the uniform QJL 3-bit configuration. On the 768 records outside its calibration pool it scores 44.50 against 44.41 for uniform QJL 3-bit, a difference of +0.09 with a 95% interval of −0.46 to +0.66. The "adaptive" row in the tables below is on all 800 records, which include its 32 calibration records; it is shown for completeness and should be read as a second run of the uniform configuration.
- **TriAttention's train-split calibration is its main result.** Its first calibration repeated five sentences to fill 4,096 tokens, which the authors' guide warns against. The rows marked "original calibration" are kept for transparency.

Memory = mean computed KV-cache size as a share of the full cache (document + uncompressed question). Δ = difference from full cache on the same 800 records; 95% paired bootstrap interval in brackets. An interval that contains 0 means no significant loss.

### About 6% of the full cache

| Method | Setting | Memory | Score | Δ vs full [95% CI] | OOM |
|---|---|---|---|---|---|
| RestoreKV | 4-bit, ratio 0.95 | 6.4% | 46.63 | -1.09 [-2.92, +0.74] | 0 |
| RestoreKV | 2-bit, ratio 0.95 | 6.4% | 45.01 | -2.71 [-4.44, -1.06] | 0 |
| RDKV | ratio 0.95 | 6.6% | 38.03 | -9.69 [-11.76, -7.66] | 0 |
| RestoreKV | ratio 0.95 | 6.4% | 36.13 | -11.58 [-13.90, -9.14] | 0 |
| TriAttention | ratio 0.95, original calibration | 6.4% | 31.41 | -16.31 [-18.62, -14.05] | 0 |
| KVzip | ratio 0.95 | 6.4% | 28.32 | -19.40 [-21.70, -17.10] | 0 |
| TriAttention | ratio 0.95 | 6.4% | 27.40 | -20.32 [-22.55, -18.19] | 0 |
| SnapKV | ratio 0.95 | 6.4% | 27.24 | -20.48 [-22.69, -18.21] | 0 |

### About 11%

| Method | Setting | Memory | Score | Δ vs full [95% CI] | OOM |
|---|---|---|---|---|---|
| RestoreKV | 4-bit, ratio 0.9 | 11.4% | 47.34 | -0.38 [-1.78, +0.96] | 0 |
| RestoreKV | ratio adaptive0.9 | 11.2% | 44.93 | -2.79 [-4.76, -0.87] | 0 |
| RestoreKV | 2-bit, ratio 0.9 | 11.4% | 44.70 | -3.02 [-4.72, -1.37] | 0 |
| RestoreKV | ratio 0.9 | 11.4% | 43.29 | -4.42 [-6.43, -2.38] | 0 |
| RDKV | ratio 0.9 | 11.6% | 42.58 | -5.14 [-6.83, -3.42] | 0 |
| KVzip | ratio 0.9 | 11.4% | 41.61 | -6.11 [-8.19, -4.01] | 0 |
| TriAttention | ratio 0.9, original calibration | 11.4% | 33.10 | -14.62 [-17.01, -12.31] | 0 |
| SnapKV | ratio 0.9 | 11.4% | 32.64 | -15.08 [-17.34, -12.80] | 0 |
| TriAttention | ratio 0.9 | 11.4% | 29.97 | -17.75 [-19.79, -15.88] | 0 |

### About 15%

| Method | Setting | Memory | Score | Δ vs full [95% CI] | OOM |
|---|---|---|---|---|---|
| TurboQuant | QJL 2-bit | 15.0% | 14.94 | -32.78 [-35.10, -30.59] | 0 |

### About 18-22%

| Method | Setting | Memory | Score | Δ vs full [95% CI] | OOM |
|---|---|---|---|---|---|
| TurboQuant | MSE 3-bit | 20.8% | 47.90 | +0.18 [-0.85, +1.25] | 0 |
| RestoreKV | ratio 0.8 | 21.2% | 47.63 | -0.09 [-1.80, +1.56] | 0 |
| RDKV | ratio 0.8 | 21.7% | 46.92 | -0.80 [-2.10, +0.48] | 0 |
| TurboQuant | MSE 2.5-bit | 18.5% | 46.44 | -1.28 [-2.71, +0.12] | 0 |
| KVzip | ratio 0.8 | 21.2% | 46.00 | -1.72 [-3.53, -0.07] | 0 |
| TurboQuant | adaptive | 21.2% | 44.57 | -3.14 [-4.88, -1.44] | 0 |
| TurboQuant | QJL 3-bit | 21.2% | 44.48 | -3.24 [-4.90, -1.61] | 0 |
| TurboQuant | QJL 2.5-bit | 19.3% | 39.89 | -7.83 [-9.91, -5.79] | 0 |
| SnapKV | ratio 0.8 | 21.2% | 38.42 | -9.29 [-11.29, -7.22] | 0 |
| TriAttention | ratio 0.8, original calibration | 21.2% | 37.79 | -9.92 [-11.96, -7.93] | 0 |
| TriAttention | ratio 0.8 | 21.2% | 34.53 | -13.19 [-15.33, -11.18] | 0 |

### About 24-30%

| Method | Setting | Memory | Score | Δ vs full [95% CI] | OOM |
|---|---|---|---|---|---|
| ResidualKV | ratio 0.8 | 29.6% | 47.85 | +0.13 [-0.81, +1.14] | 0 |
| TurboQuant | MSE 3.5-bit | 24.7% | 47.84 | +0.13 [-0.71, +0.97] | 0 |
| ResidualKV | ratio 0.75 | 29.6% | 47.83 | +0.12 [-0.80, +1.09] | 0 |
| TurboQuant | QJL 4-bit | 27.4% | 47.67 | -0.05 [-1.25, +1.19] | 0 |
| ResidualKV | ratio 0.9 | 29.6% | 47.59 | -0.13 [-1.06, +0.84] | 0 |
| TurboQuant | MSE 4-bit | 27.0% | 47.57 | -0.15 [-1.01, +0.70] | 0 |
| KVzip | ratio 0.75 | 26.1% | 47.43 | -0.28 [-1.83, +1.20] | 0 |
| ResidualKV | ratio 0.95 | 29.6% | 47.38 | -0.33 [-1.31, +0.66] | 0 |
| RestoreKV | ratio 0.75 | 26.1% | 47.31 | -0.41 [-1.81, +0.98] | 0 |
| TurboQuant | QJL 3.5-bit | 25.5% | 47.25 | -0.47 [-1.75, +0.72] | 0 |
| RDKV | ratio 0.75 | 26.7% | 47.16 | -0.55 [-1.57, +0.47] | 0 |
| SnapKV | ratio 0.75 | 26.1% | 39.40 | -8.31 [-10.27, -6.24] | 0 |
| TriAttention | ratio 0.75, original calibration | 26.1% | 38.74 | -8.97 [-10.96, -7.10] | 0 |
| TriAttention | ratio 0.75 | 26.1% | 35.69 | -12.03 [-14.12, -9.99] | 0 |

### Scores by task category

| Method | Setting | Memory | Single-doc QA | Multi-doc QA | Summarization | Few-shot | Synthetic | Code |
|---|---|---|---|---|---|---|---|---|
| Full cache | — | 100% | 44.0 | 41.6 | 28.7 | 70.8 | 52.2 | 51.9 |
| RestoreKV | 4-bit, ratio 0.95 | 6.4% | 47.5 | 40.0 | 29.2 | 67.3 | 44.5 | 52.7 |
| RestoreKV | 2-bit, ratio 0.95 | 6.4% | 39.9 | 34.5 | 28.5 | 67.1 | 50.2 | 54.9 |
| RestoreKV | ratio 0.95 | 6.4% | 37.2 | 31.7 | 25.9 | 60.2 | 9.0 | 47.4 |
| TriAttention | ratio 0.95, original calibration | 6.4% | 18.1 | 25.0 | 21.4 | 57.5 | 20.7 | 47.6 |
| KVzip | ratio 0.95 | 6.4% | 28.9 | 24.9 | 16.1 | 47.9 | 7.0 | 42.8 |
| TriAttention | ratio 0.95 | 6.4% | 17.1 | 19.4 | 20.9 | 54.8 | 1.2 | 49.8 |
| SnapKV | ratio 0.95 | 6.4% | 17.4 | 17.0 | 18.3 | 56.5 | 6.0 | 48.2 |
| RDKV | ratio 0.95 | 6.6% | 27.5 | 29.4 | 23.4 | 67.6 | 32.7 | 49.6 |
| RestoreKV | ratio adaptive0.9 | 11.2% | 42.4 | 34.9 | 27.6 | 68.4 | 46.0 | 53.5 |
| RestoreKV | 4-bit, ratio 0.9 | 11.4% | 43.3 | 40.6 | 29.0 | 69.9 | 50.1 | 54.4 |
| RestoreKV | 2-bit, ratio 0.9 | 11.4% | 39.1 | 35.5 | 27.9 | 67.9 | 48.6 | 53.2 |
| RestoreKV | ratio 0.9 | 11.4% | 44.3 | 36.8 | 28.3 | 66.8 | 30.0 | 52.0 |
| KVzip | ratio 0.9 | 11.4% | 39.9 | 39.4 | 27.2 | 61.9 | 28.5 | 51.8 |
| TriAttention | ratio 0.9, original calibration | 11.4% | 19.6 | 24.7 | 22.7 | 59.5 | 29.1 | 45.9 |
| SnapKV | ratio 0.9 | 11.4% | 21.6 | 23.0 | 21.1 | 62.5 | 19.1 | 49.7 |
| TriAttention | ratio 0.9 | 11.4% | 21.6 | 24.1 | 23.0 | 59.0 | 1.4 | 46.8 |
| RDKV | ratio 0.9 | 11.6% | 33.7 | 35.9 | 25.4 | 70.0 | 40.5 | 52.7 |
| TurboQuant | QJL 2-bit | 15.0% | 12.1 | 5.5 | 16.7 | 21.1 | 6.5 | 30.1 |
| TurboQuant | MSE 2.5-bit | 18.5% | 41.3 | 40.6 | 27.7 | 70.2 | 51.3 | 50.5 |
| TurboQuant | QJL 2.5-bit | 19.3% | 32.6 | 32.1 | 27.3 | 67.1 | 37.7 | 42.8 |
| TurboQuant | MSE 3-bit | 20.8% | 43.0 | 43.5 | 28.8 | 70.3 | 52.0 | 52.9 |
| TurboQuant | adaptive | 21.2% | 38.1 | 39.7 | 28.7 | 68.4 | 47.7 | 46.5 |
| TurboQuant | QJL 3-bit | 21.2% | 38.6 | 39.5 | 28.5 | 68.0 | 47.8 | 45.9 |
| RestoreKV | ratio 0.8 | 21.2% | 46.6 | 40.6 | 29.1 | 68.3 | 49.0 | 55.1 |
| KVzip | ratio 0.8 | 21.2% | 43.6 | 39.9 | 28.7 | 66.5 | 45.8 | 54.2 |
| SnapKV | ratio 0.8 | 21.2% | 28.3 | 32.0 | 23.4 | 65.5 | 31.1 | 52.2 |
| TriAttention | ratio 0.8, original calibration | 21.2% | 25.5 | 27.1 | 24.7 | 61.1 | 44.8 | 50.0 |
| TriAttention | ratio 0.8 | 21.2% | 28.3 | 28.8 | 25.2 | 60.1 | 13.2 | 49.3 |
| RDKV | ratio 0.8 | 21.7% | 39.1 | 43.4 | 27.7 | 69.9 | 50.6 | 54.5 |
| TurboQuant | MSE 3.5-bit | 24.7% | 45.0 | 42.0 | 28.7 | 70.0 | 51.2 | 52.8 |
| TurboQuant | QJL 3.5-bit | 25.5% | 42.4 | 42.7 | 28.0 | 69.0 | 51.4 | 53.4 |
| KVzip | ratio 0.75 | 26.1% | 44.8 | 40.6 | 28.7 | 67.7 | 52.0 | 55.0 |
| RestoreKV | ratio 0.75 | 26.1% | 44.4 | 39.9 | 28.9 | 67.8 | 51.3 | 55.7 |
| SnapKV | ratio 0.75 | 26.1% | 28.5 | 32.1 | 24.4 | 66.2 | 35.3 | 53.2 |
| TriAttention | ratio 0.75, original calibration | 26.1% | 27.3 | 27.8 | 25.6 | 61.8 | 45.2 | 51.1 |
| TriAttention | ratio 0.75 | 26.1% | 28.7 | 29.8 | 25.6 | 60.7 | 17.2 | 51.2 |
| RDKV | ratio 0.75 | 26.7% | 40.7 | 41.8 | 27.9 | 70.6 | 52.4 | 53.5 |
| TurboQuant | MSE 4-bit | 27.0% | 45.1 | 41.6 | 28.9 | 69.8 | 51.2 | 51.1 |
| TurboQuant | QJL 4-bit | 27.4% | 42.3 | 45.8 | 28.4 | 70.5 | 49.2 | 51.5 |
| ResidualKV | ratio 0.9 | 29.6% | 44.6 | 42.1 | 26.8 | 70.1 | 52.0 | 53.4 |
| ResidualKV | ratio 0.95 | 29.6% | 44.6 | 42.1 | 27.0 | 70.3 | 51.0 | 52.2 |
| ResidualKV | ratio 0.8 | 29.6% | 44.8 | 42.3 | 27.6 | 70.1 | 52.0 | 53.6 |
| ResidualKV | ratio 0.75 | 29.6% | 45.0 | 42.0 | 27.3 | 69.9 | 52.0 | 54.4 |

### Notes

Runs are added automatically when their 800-record files are committed. RDKV is a re-implementation (no official code); its memory includes quantizer metadata (`rdkv_kv_cache_gb`). ResidualKV compresses the question with the document. Its 29.6% is measured with the full layers and references simulated at low precision but stored in bf16; packed as in its paper it is about 14% (see members/charvee/docs/CHARVEE_REPORT_CHAPTER.md). TriAttention rows without "recalibrated" use the Nov 10 calibration (five sentences repeated to 4,096 tokens), which the authors advise against; they likely understate the method (see members/samruddhi/docs/SAMRUDDHI_REPORT_CHAPTER.md).

## 4.8 Extensions Requested in Review

The review of our progress report on November 19 raised four points. This section answers each with new experiments. Point four has two parts, so there are five subsections.

| **Review point** | **Question** | **Section** | **Runs by** |
|----|----|----|----|
| 1 | At the same actual bytes, is it better to drop tokens, to store them at lower precision, or both? | 4.8.1 | Manjot Kaur |
| 2 | Do summarization, retrieval, QA and code need different cache strategies? | 4.8.2 | Anees Saheba Guddi |
| 3 | What do the methods cost and save in real serving: memory, time to first token, throughput? | 4.8.3 | Vedant Vilas Vartak |
| 4a | Can one compressed cache answer many questions? | 4.8.4 | Charvee Pragnesh Saraiya |
| 4b | Do the methods hold on longer documents? | 4.8.5 | Samruddhi Chitnis |

Three shared tools were built for these experiments. The **packed cache store** writes the kept keys and values into bit-packed buffers and frees the originals, so the cache size is counted from stored bytes, and it sizes the eviction so that the packed cache lands on a byte budget. The **serving driver** times prefill, time to first token and decoding, and a capacity test adds sessions to the GPU until the next one does not fit. The **many-questions runner** compresses a document once and answers a list of questions from that cache. The analysis and text of the five subsections are by Anees Saheba Guddi, and every number in them was recomputed from the raw result files of the owner's runs.

### 4.8.1 Hybrid eviction + quantization at matched byte budgets

*Experiments by: Manjot Kaur. Analysis and text by: Anees Saheba Guddi*

It answers the question raised in review: at the same actual memory, is it better to drop tokens, to store them at lower precision, or to do both? All numbers come from `results/comparison/HYBRID.md`, which `results/comparison/hybrid_tables.py` regenerates from the result files in `results/hybrid/longbench` and `results/hybrid/longbench_tri_recal`. The runs were done by Manjot on an RTX 5090: 16 on Nov 26 and 15 more on Dec 4.

#### Setup

- **Budgets.** Every method gets 10% of the full document cache, in bytes that are actually stored. KVzip and RestoreKV were also run at 5% and 20% (Finding 4). The kept keys and values are written to packed buffers and the originals are freed, so the size is counted from the stored tensors. It is not calculated from a formula.
- **Three ways to spend it.** At 10%, eviction only drops 90% of the cached pairs and keeps the rest at 16 bits. Eviction plus 4-bit drops 68% and stores the rest at 4 bits. Eviction plus 2-bit drops 47% and stores the rest at 2 bits. The drop rate is solved per document so that the packed size lands on the budget, including the scales and zero points that quantization needs.
- **Quantization.** Keys are quantized per channel and values per token, in groups of 32, as in KIVI. The question and the answer stay at full precision.
- **Methods.** KVzip, RestoreKV, SnapKV and TriAttention choose which pairs to drop. RDKV gives each pair its own bit-width, so its hybrid is its normal mode, and its eviction-only version allows bit-widths 0 and 16 only. TriAttention uses the train-split calibration, the team's main setup for it; its first calibration is shown as a second row.
- **Data.** 400 LongBench validation records, 25 per task, the same records in every run. The uncompressed model scores 48.66 on these records. Its score on all 800 is 47.72, so numbers here should be compared with 48.66.
- **What was measured.** The measured cache is within 0.01 points of the budget in every budgeted run (4.99% to 5.00%, 9.99% to 10.00%, 19.99% to 20.00%), with two exceptions: 10.32% for RDKV with mixed bit-widths, and 18.76% for 2-bit at the 20% budget, where the whole cache fits. No run had an out-of-memory record.

#### Finding 1: at the same bytes, the hybrid beats eviction only for every method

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

#### Finding 2: two hybrids show no detected difference from the uncompressed model at 10% of its memory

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

- **KVzip and RestoreKV with 4-bit show no detected difference from the uncompressed model at a tenth of its memory.** Neither difference is distinguishable from zero. KVzip's 50.00 is not a gain over the full cache: the interval runs from -0.98 to +3.62.
- **Quantization alone needs two to three times the memory for the same score.** 4-bit with nothing dropped shows no detected loss, but costs 31.3%. TurboQuant reaches the same score at 18.5%. The hybrids reach it at 10%.
- **Quantization alone cannot go below about 19%** with this scheme, because 2 bits is the floor and it already costs 1.7 points. Dropping pairs is the only way further down, which is why the two are worth combining.
- **SnapKV, TriAttention and RDKV stay 5 to 7 points below the uncompressed model** even as hybrids. Quantization gives back part of what their eviction loses, not all of it.

#### Finding 3: the hybrid repairs the task types that eviction breaks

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

#### Finding 4: the smaller the budget, the more the hybrid matters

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

#### Limits

- 400 records, 25 per task. Intervals on the macro-average are about ±2 to ±3 points, so differences smaller than that are not established. That covers 4-bit against 2-bit, and KVzip against RestoreKV.
- Three budgets for KVzip and RestoreKV only. SnapKV, TriAttention and RDKV were run at 10% alone.
- RDKV's hybrid is at 10.32%, not 10.00%. Its budget counts the stored values but not the per-token and per-channel scales and minimums, which add about 0.3 points. Its measured size otherwise agrees with its own bit-budget formula (10.27%). Manjot reviewed the packing code against RDKV's design.
- "Measured" means the bytes of the stored cache. While the model decodes, the packed cache is unpacked for attention, so peak GPU memory during decoding is higher than the stored size. Section 4.8.3 reports peak memory and the unpacking cost.
- The TurboQuant and ResidualKV sizes are calculated, not measured from packed buffers, and come from earlier runs.

### 4.8.2 Task- and budget-adaptive allocation

*Experiments by: Anees Saheba Guddi. Analysis and text by: Anees Saheba Guddi*

It answers the question raised in review: do summarization, retrieval, QA and code need different cache strategies? All numbers come from `results/comparison/TASK_ADAPTIVE.md`, which `results/comparison/task_adaptive.py` regenerates from committed result files. No new runs were needed.

#### Setup

- **Data.** The 800-record LongBench validation set: 16 tasks in six categories, 50 records per task.
- **Methods.** RestoreKV (eviction only, and with 4-bit or 2-bit quantization), KVzip, RDKV, SnapKV and TriAttention, each at compression ratios 0.75, 0.8, 0.9 and 0.95. The quantized RestoreKV variants were run at 0.9 and 0.95 only.
- **Memory.** Computed cache size as a share of the full cache: about 26%, 21%, 11% and 6% at the four ratios.
- **Two questions.** Which method is best for each task type at a given memory? And how much is gained if each task gets its own budget?

#### Finding 1: the best strategy depends on the task type

Points lost against the full cache at about 11% memory (negative is worse):

| Method | Single-doc QA | Multi-doc QA | Summarization | Few-shot | Synthetic | Code |
|---|---|---|---|---|---|---|
| RestoreKV 4-bit | -0.6 | -1.0 | +0.3 | -0.9 | -2.2 | +2.5 |
| RestoreKV (eviction only) | +0.3 | -4.8 | -0.4 | -4.0 | -22.2 | +0.1 |
| RDKV | -10.2 | -5.7 | -3.3 | -0.9 | -11.7 | +0.8 |
| KVzip | -4.1 | -2.2 | -1.4 | -8.9 | -23.8 | -0.1 |
| SnapKV | -22.4 | -18.6 | -7.5 | -8.3 | -33.2 | -2.2 |

- **Summarization and code tolerate heavy compression.** Every method except SnapKV and TriAttention loses at most 3.3 points on either at 11% memory, and RestoreKV with quantization loses less than 1 point on either even at 6%.
- **Synthetic retrieval breaks under eviction.** Eviction-only RestoreKV loses 22 points at 11% memory and 43 points at 6%. Keeping more tokens at fewer bits repairs it: the 4-bit variant loses 2.2 points at 11%, and at 6% the 2-bit variant is the best method (-2.0).
- **Few-shot tasks favour RDKV.** It is best or tied for best in this category at all four ratios, losing 0.9 points at 11% and 3.2 at 6%.
- **Question answering needs the hybrid.** At 6% memory the 4-bit variant is the only method within 2 points of the full cache on multi-document QA.

Each category holds two or three tasks (100 to 150 records), so differences of one or two points are within noise. The large gaps above are not.

#### Finding 2: per-task budgets help most at small memory

Each task was allowed its own ratio of the same method, with total memory held at or below that of one fixed ratio. "Held out" chooses the ratios on half of each task's records and scores on the other half. "Upper bound" chooses and scores on the same records.

| Method | Memory | Fixed ratio | Per-task, held out | Per-task, upper bound |
|---|---|---|---|---|
| RestoreKV | 11.4% | 43.29 | 45.78 (+2.49) | 46.89 (+3.59) |
| KVzip | 11.4% | 41.61 | 45.03 (+3.42) | 45.88 (+4.27) |
| RDKV | 11.6% | 42.58 | 43.82 (+1.24) | 45.66 (+3.08) |
| SnapKV | 11.4% | 32.64 | 34.74 (+2.10) | 36.47 (+3.83) |
| TriAttention | 11.4% | 29.97 | 31.43 (+1.46) | 32.89 (+2.92) |

- **At about 11% memory every method gains**, by 1.2 to 3.4 points on held-out records.
- **At about 21% memory the gain disappears.** Held-out changes range from -0.5 to +1.0 points, because every method is already close to the full cache there.
- **The allocation is consistent across methods.** Passage retrieval gets the most or second-most memory under every method. NarrativeQA, QMSum and TriviaQA get the least under every method.

#### Finding 3: the task label is not needed

A deployed system does not know the task. The rule in `harness/adaptive.py` uses only the prompt: its length and a few text statistics (how compressible the text is, the share of digits, symbols and line breaks, and so on). It groups prompts into 24 content types and gives each type one setting, with the average memory equal to a fixed setting's. It is scored on records it was not fitted on, averaged over 20 random splits.

| Method | Memory | Fixed | Adaptive, no task label | Per task, held out |
|---|---|---|---|---|
| RestoreKV | 11.4% | 43.29 | 45.32 (+2.02 ± 0.58) | 45.32 |
| KVzip | 11.4% | 41.61 | 44.32 (+2.71 ± 0.66) | 44.50 |
| RDKV | 11.6% | 42.58 | 44.07 (+1.49 ± 0.47) | 44.25 |
| SnapKV | 11.4% | 32.64 | 34.86 (+2.23 ± 0.45) | 34.90 |
| TriAttention | 11.4% | 29.97 | 31.06 (+1.09 ± 0.27) | 31.14 |

- **At about 11% memory the rule gains 1.1 to 2.7 points for all five methods,** at the same average memory.
- **It does as well as knowing the task.** The last two columns differ by at most 0.4 points. The prompt text carries enough to tell the content types apart.
- **The gain is at least three times its spread across splits,** so it is not an accident of one split.

#### Finding 4: adapting helps only where a fixed setting loses

| Method | The rule chooses | Memory | Fixed | Adaptive, no task label | Full cache |
|---|---|---|---|---|---|
| RestoreKV with quantization | keep ratio and bit-width | 6.4% | 46.63 | 47.03 (+0.40 ± 0.50) | 47.72 |
| RestoreKV with quantization | keep ratio and bit-width | 11.4% | 47.34 | 46.82 (-0.52 ± 0.48) | 47.72 |
| TurboQuant (MSE) | bit setting | 20.8% | 47.90 | 47.06 (-0.84 ± 0.39) | 47.72 |
| ResidualKV | rebuild ratio | 29.6% | 47.59 | 47.75 (+0.16 ± 0.12) | 47.72 |
| RestoreKV, KVzip, RDKV, SnapKV, TriAttention | keep ratio | about 21% | 34.53 to 47.63 | -0.43 to +0.39 | 47.72 |

- **When a fixed setting is already within about a point of the full cache, adapting gains nothing,** and can lose up to a point because the rule is fitted on a few hundred records. That covers 4-bit RestoreKV, TurboQuant and ResidualKV at every memory level we ran.
- **At about 21% memory no method gains reliably.** RestoreKV, KVzip and RDKV are already close to the full cache there. SnapKV and TriAttention are not, but adapting does not help them there either; we have not found out why.
- **So the two ideas substitute for each other.** Adaptive budgets recover 2 to 3 points for eviction at 11% memory. Adding 4-bit quantization recovers 4 points at the same memory with one fixed setting, and leaves nothing for adaptivity to add.

#### Finding 5: the gain holds when the rule is fitted on separate records

Findings 3 and 4 fit and score the rule on halves of the validation records. For a cleaner test we ran RestoreKV on 300 training records at keep ratios 0.9, 0.75, 0.95 and 0.8, fitted the rule on those alone, and then ran all 800 validation records with the fitted rule choosing each prompt's ratio. This is a real run on the RTX 5090, not a lookup in existing results.

| RestoreKV, 800 validation records | Score | Mean cache | Share of full cache |
|---|---|---|---|
| Fixed ratio 0.9 | 43.29 | 0.1542 GB | 11.4% |
| Adaptive, fitted on training records | 44.93 | 0.1520 GB | 11.2% |
| Gain | +1.64 | 99% of fixed | |

- **The rule gains 1.64 points at slightly less memory,** with no validation record used to fit it. That is inside the range Finding 3 estimated (+2.02 ± 0.58).
- **The fitted rule uses three of the four ratios:** of the 24 content types, 4 get ratio 0.8, 10 get 0.9 and 10 get 0.95. None gets 0.75.
- **Within the training records the held-out gain is smaller:** +0.79 (fixed 44.76, adaptive 45.56, at 101% of fixed memory, 20 splits of 300 records). We report both. One validation run is a single measurement, so the true gain is likely between the two.
- **Knowing the task would still do better on the training records:** 46.76 held out, against 45.56 for the rule. With only 300 records to fit on, the rule is weaker than in Finding 3.

#### Limits

- The per-task results in Finding 2 use the task label. Finding 3 does not, but the number of content types (24) was chosen on the validation results, where gains level off between 16 and 32 types. Finding 5 fits on training records only, but it covers one method (RestoreKV) at one memory level and keeps the same 24 types.
- Finding 2 uses one split and Findings 3 and 4 use 20, so their held-out per-task numbers differ slightly.
- The rule uses text statistics only. A signal from the method itself, such as how concentrated its importance scores are, has not been tried.
- Memory is computed, not measured on the GPU.
- TriAttention uses the calibration on LongBench train-split text, the team's main TriAttention setup. Its first runs, calibrated on five repeated sentences, scored 3 to 4 points higher, almost all on passage retrieval; with those the rule gained +3.18 ± 0.37 at 11% memory.

### 4.8.3 Serving measurements: speed, memory while answering, and sessions per GPU

*Experiments by: Vedant Vilas Vartak. Analysis and text by: Anees Saheba Guddi*

It answers the question raised in review: the earlier results counted bytes, so what do these methods cost and save when the model is actually serving? All numbers come from Vedant's runs on the lab RTX 5090 between Nov 30 and Dec 3, stored with their raw files under `members/vedant/results/` (`serving_2026-11-30`, `serving_hybrids_2026-11-30`, `serving_followup_2026-12-01_02`, `serving_capacity_2026-12-03`). Every prediction was rescored and every table value was recomputed from the raw rows.

#### Setup

- **Model and hardware.** Llama-3.1-8B-Instruct in BF16 on one RTX 5090 (34.19 GB). Torch 2.7.1, kvpress 0.5.5.
- **Timing records.** 100 fixed LongBench validation records, the same in every timing run. Each record is timed three times and the median is kept; the tables average those medians.
- **What is timed.** Time to first token (TTFT) is compute time from the start of prefill to the first generated token. It excludes loading and tokenization. Decode speed is generated tokens per second after the first token.
- **Memory.** The document cache is counted from the tensors that are stored. Peak memory is the highest amount PyTorch allocated in the process.
- **Scores in this section** are means over the 100 timing records. They are not the task-macro scores on 800 records used in the rest of the report, and should not be compared with them. The full cache scores 48.28 on these 100 records.
- **Sessions.** The timing runs were done in three lab sessions and the capacity runs in a fourth. Each timing session has its own 100-record full-cache run, at 41.7, 42.7 and 41.4 tokens per second. Where a table compares numbers from different sessions, it says so.

#### Finding 1: only some methods free memory, and a packed store is what makes the saving real

First session, each method as its library runs it, removal ratio 0.9.

| Method | Score | TTFT (s) | Decode (tokens/s) | Stored document cache (GB) | Peak allocated (GB) |
|---|---|---|---|---|---|
| Full cache | 48.28 | 1.19 | 41.72 | 1.50 | 24.09 |
| SnapKV | 32.43 | 1.20 | 44.43 | 0.15 | 20.31 |
| KVzip | 40.72 | 5.40 | 19.33 | 1.66 | 24.09 |
| RestoreKV | 42.21 | 5.46 | 19.16 | 1.50 | 24.13 |
| RDKV | 47.01 | 2.34 | 28.10 | 1.50 | 24.22 |
| TurboQuant, MSE 3-bit | 52.55 | 1.73 | 43.46 | 1.50 | 24.09 |
| RestoreKV, evict + 4-bit, packed | 50.39 | 5.54 | 14.22 | 0.15 | 24.13 |

- **KVzip and RestoreKV remove 90% of the pairs but free no memory.** They mask the removed pairs and keep the tensors, so the stored cache stays at 1.50 to 1.66 GB. SnapKV physically drops the pairs and stores 0.15 GB.
- **RDKV and TurboQuant, as run here, also keep a full-size cache at decode time.** Their compressed form is rebuilt into BF16 tensors for attention. Their compression is a property of the stored format, not of the memory in use while answering.
- **The packed store is what turns a 10% budget into 10% of the bytes.** RestoreKV with 4-bit packing stores 0.15 GB, the same as SnapKV, at a score of 50.39 against SnapKV's 32.43.
- **Peak memory barely moves.** Building the cache needs the full cache first, so the peak stays at 24 GB for every method except SnapKV. The saving is in what is held between requests, not in the peak of one request.
- **KVzip and RestoreKV take about 5.4 seconds to the first token, against 1.2 for the full cache.** That is the cost of their scoring pass over the document, and it is paid once per document.

#### Finding 2: unpacking once per question removes most of the speed cost of packing

The packed store was first unpacked at every decoding step. The follow-up run unpacks it once per question and holds the unpacked copy while that question is answered.

| Configuration | Decode, unpack every step (tokens/s) | Decode, unpack once (tokens/s) | TTFT, unpack once (s) | Stored between requests (GB) | Held while answering (GB) |
|---|---|---|---|---|---|
| Full cache | | 41.43 | 1.19 | 1.50 | 1.50 |
| 4-bit, nothing dropped | 15.42 | 41.39 | 1.33 | 0.47 | 1.97 |
| SnapKV, evict + 2-bit, 10% | 17.63 | 43.14 | 1.34 | 0.15 | 0.95 |
| KVzip, evict + 4-bit, 10% | 14.52 | 29.02 | 5.53 | 0.15 | 1.65 |
| RestoreKV, evict + 4-bit, 10% | 14.22 | 28.02 | 5.60 | 0.15 | 1.65 |

The two decode columns come from different lab sessions. The answers are identical between them for all 500 records, so the change is in speed only.

![Unpack-once latency, decode speed and document memory while answering](../members/vedant/results/serving_followup_2026-12-01_02/unpack_once_tradeoff.png)

- **Unpacking at every step cuts decode speed to about a third**, from 42 tokens per second to 14 to 18.
- **Unpacking once brings 4-bit packing back to full-cache speed**: 41.39 against 41.43 tokens per second, with a stored cache of 0.47 GB in place of 1.50 GB.
- **KVzip and RestoreKV recover to 28 to 29 tokens per second, about 70% of full speed.** The rest of the gap is not from packing: without packing they decode at 19 tokens per second (Finding 1).
- **The cost is memory while the question is being answered.** The unpacked copy is held next to the packed one, so a KVzip or RestoreKV session takes 1.65 GB while it is answering and 0.15 GB while it waits. The 10% budget describes the waiting state.
- **This fits serving with many idle sessions.** A session that is waiting for its next question costs a tenth of the memory, and only the sessions being answered at that moment cost the full amount.

#### Finding 3: about eight times more sessions fit on one GPU

Each session is a separately built cache of the same document, prefilled, compressed and kept on the GPU, so every session has the same size. Sessions were added until the next one could not be built. PyTorch was limited to 90% of the GPU (30.77 of 34.19 GB), because running into the physical limit crashed the driver on the lab machine instead of raising an error that could be caught.

| Configuration | Sessions, 8K document | Sessions, 16K document | GB per session, 8K | GB per session, 16K |
|---|---|---|---|---|
| Full cache | 12 | 5 | 1.08 | 2.15 |
| KVzip, removal 0.9, not packed | 8 | 4 | 1.35 | 2.43 |
| KVzip, evict + 4-bit, 10% | 100 | 41 | 0.117 | 0.228 |
| RestoreKV, evict + 4-bit, 10% | 96 | 42 | 0.117 | 0.229 |
| SnapKV, removal 0.9 | 121 | 55 | 0.110 | 0.217 |

The documents were 8,222 and 16,414 tokens. After the last session was built, one question was answered from the first cache while all the others were held. This check ran in eight of the ten runs and produced an answer in all eight. It is skipped by design in the two KVzip runs without packing, because their masks belong to one session at a time. The check shows that an answer can be generated at full occupancy; the answer is not scored. All ten runs stopped at an out-of-memory error while building the next session, and the GPU recovered after each.

- **The packed hybrids hold 8 times as many sessions as the full cache**: 96 to 100 against 12 at 8K, and 41 to 42 against 5 at 16K.
- **These are counts, not calculations.** Each number includes the working memory needed to build a new session while the others are held, which a division of free memory by cache size has to assume.
- **KVzip without packing holds fewer sessions than the full cache**, 8 against 12. It keeps the masked tensors and needs extra working memory to score them. Removal ratio alone says nothing about how many users fit.
- **SnapKV holds the most sessions, 121, but at a much lower score** (32.43 against 50.39 for RestoreKV with 4-bit in Finding 1). The hybrids give up a fifth to a quarter of SnapKV's count to keep the full-cache score.

#### Finding 4: ResidualKV is slow to the first token because the question is fed one token at a time

| Records | Score | Prefill (s) | TTFT (s) | Decode (tokens/s) | Mean cache share | Peak allocated (GB) |
|---|---|---|---|---|---|---|
| 100 | 52.39 | 1.29 | 7.85 | 26.53 | 32.06% | 21.96 |

- **Of the 7.85 seconds to the first token, 6.44 are spent feeding the question**, which the authors' runner does one token at a time (165 question tokens on average). Prefill takes 1.29 seconds, close to the full cache's 1.19 seconds to the first token.
- **Decode speed is 26.53 tokens per second, about 64% of the full cache.**
- **The cache share is 32.06% on average, and it is not a guarantee.** It ranges from 26.5% to 104.7%; one short document takes more than the full cache.
- **The score here, 52.39, is not an improvement over the earlier one-pass score of 50.66 on the same records.** The two runs format the prompt differently and only 35 of 100 answers are identical. The quality number for ResidualKV in this report remains the one-pass result.

#### Finding 5: where the time goes

Overhead per document, from the 100 timing records. Each row is compared with the full-cache run of its own session.

| Configuration | Prefill and compression (s) | Extra over full cache (s) | Packing (s) |
|---|---|---|---|
| Full cache | 1.12 | | |
| SnapKV | 1.16 | +0.04 | |
| TurboQuant, MSE 3-bit | 1.65 | +0.54 | |
| RDKV | 2.25 | +1.13 | |
| TriAttention, first calibration | 4.82 | +3.70 | |
| KVzip | 5.28 | +4.17 | |
| RestoreKV | 5.35 | +4.23 | |
| KVzip, evict + 4-bit, packed | 5.26 | +4.15 | 0.09 |
| RestoreKV, evict + 4-bit, packed | 5.33 | +4.21 | 0.09 |

Unpacking was profiled separately, on two records (5,267 and 2,125 document tokens) with three repeats. The profiler adds synchronization points, so these numbers are diagnostic and are not comparable with the timings above.

| Step | Cost in the two-record profile |
|---|---|
| Packing a document | 0.05 to 0.13 s, once per document |
| Unpacking at every decoding step | about 1 ms per layer call, 30 to 33 ms per generated token, 49% to 59% of decode time |
| Unpacking once per question | 0.02 to 0.05 s per question (32 calls, one per layer) |
| KVzip or RestoreKV scoring call | about 1.1 s on the longer record and 0.4 to 0.5 s on the shorter one |

- **Compression is the main overhead, and it is paid once per document:** about 4.2 seconds for KVzip and RestoreKV on these records, 3.7 for TriAttention, 1.1 for RDKV and 0.5 for TurboQuant.
- **Packing is cheap:** under 0.1 seconds per document.
- **Unpacking is expensive only when repeated at every step.** Done once per question it costs a few hundredths of a second, which is why Finding 2 recovers the decode speed.

#### Limits

- One GPU, one model, and 100 timing records. Timings are medians of three repeats, with no confidence intervals.
- Session counts were measured under a 90% allocator limit, with copies of one document as idle sessions and one question answered at the end. They do not measure many users being answered at once, or a latency target under load.
- The session counts were measured with the store that unpacks at every step. With unpack-once, each session being answered at that moment needs its unpacked copy as well (Finding 2), so fewer sessions can be answered at the same time than can be held.
- Decode speed depends on the answers generated, which differ between methods. The speeds describe these runs and are not a fixed-length benchmark.
- TriAttention was timed only with its first calibration (score 37.88, TTFT 4.86 s, 48.87 tokens/s, 0.15 GB stored) and was not re-timed with the train-split calibration that the rest of the report uses.
- ResidualKV was timed with its authors' runner and the other methods with the shared serving driver, so its timings are not paired with theirs.

### 4.8.4 Many questions from one compressed cache

*Experiments by: Charvee Pragnesh Saraiya. Analysis and text by: Anees Saheba Guddi*

It answers the second half of the fourth review point: when a document is compressed once, can the cache answer many different questions, or only the one it was compressed for? All numbers come from `results/comparison/MANY.md`, which `results/comparison/many_tables.py` regenerates from the result files in `results/many_full`, `results/many_budget` and `results/many_real`. The runs were done by Charvee on the lab RTX 5090.

#### Setup

- **One cache, many questions.** Each document is prefilled and compressed once, before any question is seen. Every question is then answered from that cache, and the answer is removed from the cache before the next question.
- **Needle documents.** 50 documents at 16,384 tokens and 50 at 32,768. Each holds 16 planted facts ("the special magic number for X is N") inside LongBench prose, and has one question per fact, asked in a random order. A question scores 1 if the answer contains the number.
- **Real documents.** 53 LongBench documents that come with several questions: 20 NarrativeQA stories and 33 QMSum meetings, 378 questions, 4 to 15 per document. Answers are scored with the tasks' LongBench metrics.
- **Methods.** RestoreKV, KVzip, SnapKV, RDKV and TriAttention at ratio 0.9, RestoreKV and KVzip as hybrids (eviction plus 4-bit storage at 10% of the bytes, as in Section 4.8.1), TurboQuant at 3 bits, and ResidualKV at ratio 0.9. TriAttention uses the train-split calibration; its original calibration is shown for comparison.
- **A question-aware cache.** SnapKV is also run with the first question appended to the document before compressing. This is how a method that uses the question would be deployed, and it shows what such a cache is worth for the other questions.
- **Memory.** "Memory held" is measured from the tensors kept for the document. RestoreKV, KVzip and RDKV at ratio 0.9, and TurboQuant, apply their compression to a cache that stays at full size, so they hold 100%. The hybrids, SnapKV, TriAttention and ResidualKV really free memory.

#### Finding 1: a cache compressed without the question answers 16 questions as well as one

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

- **RestoreKV with 4-bit storage answers all 16 questions with no detected difference from the full cache, at a tenth of the memory.** The difference is not distinguishable from zero at either length.
- **KVzip with 4-bit storage is within one point.** The interval excludes zero, so the loss is real but small.
- **The score does not fall as more questions are asked.** For every method in the first seven rows, questions 9 to 16 score within 4.3 points of questions 1 to 8, and higher in 8 of the 14 cases. The cache is not worn down by use.
- **The hybrid beats eviction only here as well,** as in Section 4.8.1: by 2.4 and 1.1 points for RestoreKV, and 5.1 and 4.5 for KVzip. The 1.1 at 32K is at the edge of its interval (0.0 to +2.4); the other three are clear.
- **SnapKV, TriAttention and RDKV lose most of the planted facts.** They choose what to keep from signals that do not single out a fact nobody has asked about yet. KVzip and RestoreKV keep what the model needs to reproduce the document, so an unusual fact survives.
- **TriAttention with the train-split calibration finds almost none of the facts** (0.4 and 1.1). Its answers are wrong numbers or "not explicitly stated". This matches the collapse on passage retrieval in the 800-record rerun.

#### Finding 2: a cache compressed for one question is poor for the others

| Length | Compressed with question 1: score on question 1 | Score on questions 2 to 16 | Compressed without a question: all 16 |
|---|---|---|---|
| 16,384 | 92 | 49.1 | 5.1 |
| 32,768 | 98 | 76.7 | 9.1 |

- **Seeing the question rescues SnapKV for that question:** 92 and 98, against 5 and 9 without it.
- **The other 15 questions get much less:** 49 and 77. They do better than without any question only because the questions look alike, so what is kept for one helps the others in part.
- **So a question-aware method has to compress again for each new question, or accept this loss.** The question-agnostic methods in Finding 1 pay the compression cost once.

#### Finding 3: the same holds on real documents and real questions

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

- **Seven of the ten compressed configurations serve every question of a document with no detected difference from the full cache.** The two hybrids do it at 10% measured memory.
- **The hybrids are not detectably different from the full cache.** Their intervals sit just above zero, but with 53 documents and ten comparisons we do not claim a gain.
- **The methods separate far less than on the needle documents.** RDKV is 1.3 points below the full cache here and 53 to 60 points below it on the needles. Stories and meetings repeat what matters; a planted number appears once. The needle documents are the harder test of what a cache keeps.
- **The question-aware cache shows the same pattern in a milder form.** Compressed with the first question, SnapKV scores 28.6 on that question, above the full cache's 25.2, and 22.2 on the later ones, against 27.2 for the full cache.
- **A reused cache gives the same answers as a fresh one.** 99 of these questions are also in the 800-record runs, where every question had its own prefill and compression. For every method except ResidualKV, 93 to 97 of the 99 answers are identical word for word, and all scores agree within 1.3 points. ResidualKV's runner feeds the question one token at a time, so its wording differs (19 of 99 identical) while its score is close: 31.25 against 30.10.

#### Finding 4: how far the budget can go before reuse breaks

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
- **At the same 5% of bytes, 4-bit storage beats eviction only** by 8.2 and 8.8 points for RestoreKV and by 28.0 and 20.8 for KVzip. It also beats 2-bit storage. This extends the result of Section 4.8.1 to a smaller budget and to many questions.

#### The cost per question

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
- **They stay slower than the full cache at 16 questions.** Part of that is the compression cost and part is that this run unpacks the 4-bit cache at every decoding step. Section 4.8.3 measures decoding with the cache unpacked once per answer.
- **A question-aware method would pay its compression cost for every question,** so its cost does not fall with the number of questions.

#### Limits

- 50 needle documents per length and 53 real documents. Intervals are about ±1 to ±3 points, so smaller differences are not established.
- The needle questions all have the same form. They test whether a fact survives, not reasoning over several facts.
- Lengths are 16K and 32K. The long-document section covers 64K.
- The real documents come from two tasks, and the 4 to 15 questions per document were written for the benchmark, not asked in one conversation.
- The questions are independent: each answer is removed from the cache before the next question. A conversation that keeps earlier turns was not tested.
- RestoreKV, KVzip and RDKV at ratio 0.9, and TurboQuant, hold the full cache in these runs. Their scores are valid; their memory savings are shown only by the hybrid rows.
- The question-aware contrast uses SnapKV only.

### 4.8.5 Long documents: 32K and 64K tokens

*Experiments by: Samruddhi Chitnis. Analysis and text by: Anees Saheba Guddi*

It answers the first half of the fourth review point: the main comparison (Section 4.7) stop at 32,000 tokens, so do the methods still work on longer documents? All numbers come from the result files in `members/samruddhi/experiments/04_lab_docker_long_documents/long/results` (first run, Dec 1) and `results/long_full` (second run, Dec 4 to 7, log in `members/samruddhi/experiments/05_lab_docker_long_full/logs`). Both runs were done by Samruddhi on the lab RTX 5090 on the same documents, and the scores and intervals were recomputed from the raw rows.

#### Setup

- **Documents.** A fact is planted in a long document and the model is asked for it. There are four kinds of document: one planted fact (single), several facts with one asked for (multi-key), one key with several values that must all be returned (multi-value), and several facts all asked for (multi-query). 20 documents of each kind, 80 per length.
- **Lengths.** 32,719 and 65,486 tokens. The second is twice the longest prompt in the main comparison (Section 4.7). RDKV was also run at 49,103 tokens.
- **First run: eviction at 10%.** RestoreKV, KVzip, SnapKV, TriAttention and RDKV at compression ratio 0.9, which keeps 10% of the document cache. TriAttention uses the train-split calibration.
- **Second run: the other configurations.** RestoreKV and KVzip with 4-bit storage at a measured budget of 10% of the bytes; RestoreKV keeping 25%; TurboQuant MSE 3-bit; ResidualKV with its authors' pipeline; RDKV at 48K; and TriAttention with two other calibrations.
- **Scoring.** The share of the planted values found in the answer, averaged over the 80 documents. Intervals are 95%, paired over documents.
- **Timing.** Time to the first answer token includes prefilling the document and compressing it.

#### Finding 1: with eviction alone, RestoreKV and KVzip hold at 32K and lose 8 to 12 points at 64K

| Length | Method | Score | Minus full cache | Time to first token (s) | Peak GPU (GB) |
|---|---|---|---|---|---|
| 32K | Full cache | 98.8 | | 7.1 | 22.5 |
| 32K | RestoreKV | 97.5 | -1.2 (-5.0 to +2.5) | 22.5 | 22.5 |
| 32K | KVzip | 94.4 | -4.4 (-9.4 to +0.3) | 22.5 | 22.5 |
| 32K | RDKV | 61.9 | -36.9 (-47.2 to -26.9) | 5.4 | 24.4 |
| 32K | SnapKV | 15.6 | -83.1 (-90.0 to -75.3) | 3.9 | 20.4 |
| 32K | TriAttention | 5.3 | -93.4 (-98.4 to -87.5) | 13.3 | 20.4 |
| 64K | Full cache | 99.4 | | 22.2 | 28.7 |
| 64K | RestoreKV | 91.2 | -8.1 (-12.5 to -4.4) | 69.5 | 28.7 |
| 64K | KVzip | 87.5 | -11.9 (-16.9 to -7.5) | 69.3 | 28.7 |
| 64K | SnapKV | 15.9 | -83.4 (-90.0 to -76.6) | 10.3 | 24.7 |
| 64K | TriAttention | 14.7 | -84.7 (-90.0 to -78.4) | 27.6 | 24.7 |

No run had an out-of-memory record. RDKV at 64K is missing: it stopped on its first document with a CUDA driver error, and did so again when run on its own (see Finding 5).

- **At 32K, RestoreKV and KVzip show no detected difference from the full cache at 10% of the document cache.** Both intervals include zero.
- **At 64K both lose, and the loss is real:** 8.1 points for RestoreKV and 11.9 for KVzip, with intervals that exclude zero. The full cache does not lose anything at 64K, so the loss comes from compression and not from the model.
- **RestoreKV scores 3 to 4 points above KVzip at both lengths.** The direction matches the main comparison (Section 4.7), where the restore tokens recover part of what eviction removes; with 80 documents the gap is within the intervals.
- **SnapKV and TriAttention find almost none of the facts at either length.** They choose what to keep before the question is known, from signals that do not single out a fact nobody has asked about. This is the same failure as on passage retrieval in the main comparison (Section 4.7) and on the planted facts in Section 4.8.4.
- **RDKV finds 62% at 32K.** It keeps every token at some bit-width, so it loses fewer facts than SnapKV, but its lowest bit-widths still destroy many of them.

#### Finding 2: the loss at 64K is in the documents with several facts

Score by kind of document.

| Length | Method | Single | Multi-key | Multi-value | Multi-query |
|---|---|---|---|---|---|
| 32K | Full cache | 100.0 | 100.0 | 95.0 | 100.0 |
| 32K | RestoreKV | 100.0 | 95.0 | 98.8 | 96.2 |
| 32K | KVzip | 100.0 | 90.0 | 96.2 | 91.2 |
| 64K | Full cache | 100.0 | 100.0 | 98.8 | 98.8 |
| 64K | RestoreKV | 100.0 | 90.0 | 88.8 | 86.2 |
| 64K | KVzip | 100.0 | 85.0 | 81.2 | 83.8 |

- **A single planted fact is always found,** at both lengths and by both methods.
- **The loss is in documents that hold several facts.** At 64K RestoreKV loses 10 to 13 points on them and KVzip 15 to 18. With 10% of the cache kept and several facts competing for it, some are dropped.
- **This points to the budget, not the length, as the limit.** A longer document has more that must survive in the same 10%. Finding 3 tests this directly.

#### Finding 3: with 4-bit storage the loss at 64K disappears, at the same 10% of the bytes

The hybrid keeps 32% of the tokens and stores them at 4 bits. Its stored cache was measured at 10.0% of the full cache for every document: 0.43 GB at 32K and 0.86 GB at 64K.

| Length | Method | Eviction only, 10% of tokens | Evict + 4-bit, 10% of bytes | Hybrid minus full cache | Hybrid minus eviction only |
|---|---|---|---|---|---|
| 32K | RestoreKV | 97.5 | 100.0 | +1.2 (0.0 to +3.8) | +2.5 (+0.3 to +5.6) |
| 32K | KVzip | 94.4 | 97.5 | -1.2 (-3.8 to 0.0) | +3.1 (-0.9 to +7.5) |
| 64K | RestoreKV | 91.2 | 99.4 | 0.0 (-1.2 to +1.2) | +8.1 (+4.4 to +12.8) |
| 64K | KVzip | 87.5 | 99.7 | +0.3 (-0.6 to +1.6) | +12.2 (+7.8 to +17.2) |

Score by kind of document at 64K:

| Method | Single | Multi-key | Multi-value | Multi-query |
|---|---|---|---|---|
| Full cache | 100.0 | 100.0 | 98.8 | 98.8 |
| RestoreKV, evict + 4-bit | 100.0 | 100.0 | 98.8 | 98.8 |
| KVzip, evict + 4-bit | 100.0 | 100.0 | 98.8 | 100.0 |
| RestoreKV, keep 25% at 16 bits | 100.0 | 100.0 | 98.8 | 100.0 |

- **Both hybrids show no detected difference from the full cache at 64K.** RestoreKV scores 99.4 and KVzip 99.7 against 99.4, in a tenth of the memory.
- **The gain over eviction alone is 8 to 12 points at 64K,** with intervals that exclude zero. At 32K it is 2.5 to 3 points, because eviction alone loses little there.
- **The documents with several facts are fully recovered.** These are where eviction alone lost 10 to 18 points (Finding 2).
- **This confirms that the budget was the limit.** RestoreKV keeping 25% of the tokens at 16 bits also shows no detected difference from the full cache at both lengths (98.8 at 32K, 99.7 at 64K). Keeping more tokens is what matters, and 4-bit storage keeps three times as many in the same bytes. It is the result of Section 4.8.1, now at twice the document length.
- **The hybrid adds almost no time.** Packing takes 0.1 to 0.15 seconds per document, and time to the first token is 22.9 seconds at 32K and 70.0 at 64K, the same as eviction alone.

#### Finding 4: the other methods on long documents

| Length | Method | Score | Minus full cache | Cache share |
|---|---|---|---|---|
| 32K | TurboQuant, MSE 3-bit | 99.4 | +0.6 (-1.2 to +3.8) | about 21% (calculated) |
| 32K | ResidualKV | 93.8 | -5.0 (-9.7 to -0.6) | 26.6% |
| 64K | ResidualKV | 88.1 | -11.2 (-15.9 to -7.2) | 25.1% |
| 48K | RDKV | 70.9 | -28.4 (-37.8 to -19.7) | about 12% (calculated) |
| 32K | TriAttention, train-split calibration | 5.3 | -93.4 (-98.4 to -87.5) | 10% |
| 32K | TriAttention, second train-split calibration | 1.2 | -97.5 (-100.0 to -93.8) | 10% |
| 32K | TriAttention, original calibration | 33.4 | -65.3 (-74.7 to -55.3) | 10% |
| 64K | TriAttention, train-split calibration | 14.7 | -84.7 (-90.3 to -78.4) | 10% |
| 64K | TriAttention, original calibration | 36.6 | -62.8 (-71.2 to -54.4) | 10% |

The full cache scores 98.8 at 32K, 99.4 at 48K and 99.4 at 64K.

- **TurboQuant 3-bit shows no detected loss at 32K.** It keeps every token, so no fact is dropped. Its run at 64K failed (Finding 5).
- **ResidualKV loses 5 points at 32K and 11 at 64K, at about a quarter of the cache.** The loss is in the multi-value documents: 87.5 at 32K and 72.5 at 64K. The hybrids do better with 10%.
- **RDKV at 48K finds 71% of the facts,** against 62% at 32K. It stays far below the full cache at both lengths where it runs.
- **TriAttention's failure does not depend on which train documents it was calibrated on.** A second calibration on six other train-split documents scores 1.2 at 32K, and 29.01 on the 800 LongBench validation records against 29.97 for the first. The train-split result in the main comparison is therefore not an unlucky draw.
- **TriAttention's original calibration finds a third of the facts,** more than the train-split ones, and still 63 to 65 points below the full cache. That calibration is the one the authors' guide warns against, and it is reported for transparency as in the main comparison.

#### Finding 5: what long documents cost on a 32 GB GPU

- **The full cache at 64K takes 8.59 GB, and the run peaks at 28.7 GB of 32.** At 128K the cache alone would be about 17 GB on top of a 16 GB model, which does not fit. That is why 64K is the longest length measured.
- **KVzip and RestoreKV take three times as long to the first token:** 22.5 seconds against 7.1 at 32K, and 69 seconds against 22 at 64K. Their scoring pass reads the document again in chunks. It is paid once per document.
- **Without packing, KVzip, RestoreKV and RDKV free no memory.** They mask what they remove and keep the tensors, so the stored cache stays at the full-cache level. SnapKV and TriAttention drop the tokens and store 10%. With 4-bit packing, KVzip and RestoreKV store a measured 0.86 GB at 64K against 8.58 GB. The peak while building the cache stays at 28.7 GB, because the full cache has to exist first.
- **Two methods failed at 64K.** RDKV and TurboQuant 3-bit both stopped on the first 64K document with a CUDA driver error, each on two attempts, TurboQuant once after a container restart. Both need working memory above the full cache: RDKV peaks at 24.4 GB at 32K and 28.6 GB at 48K, and TurboQuant at 24.3 GB at 32K, against 22.5 GB for the full cache. On the lab machine, running into the physical limit crashes the driver instead of raising an out-of-memory error (Section 4.8.3 saw the same), so memory pressure is the suspected cause. It is not proven: the error does not name memory, and we could not test the runs on a larger GPU.

#### Limits

- The documents are synthetic. A planted number appears once, with nothing else in the text pointing to it; real documents repeat what matters, and Section 4.8.4 finds much smaller gaps between methods on real stories and meetings.
- 80 documents per length. The full cache scores 99 on them, so they can show a loss but cannot separate methods that all score near 99. The hybrids were run at one budget (10%), with 4-bit storage only.
- RDKV and TurboQuant have no result at 64K, and the hybrids of SnapKV, TriAttention and RDKV were not run at these lengths.
- ResidualKV ran in its authors' pipeline and the other methods in the shared harness, so its timing is not compared here.
- 128K was not run, because the full cache does not fit on the 32 GB GPU.

## 4.9 Conclusions, Limitations and Plan for DATA 298B

*Written by: Anees Saheba Guddi*

**Conclusions.**

1. **Combine eviction with low-bit storage.** At the same stored bytes, keeping three times as many tokens at 4 bits beats keeping few tokens at 16 bits for every method tested, and the advantage grows as the budget shrinks: 2 to 3 points at 20%, 4 to 6 at 10% and 12 to 17 at 5% for KVzip and RestoreKV. RestoreKV with 4-bit storage is the strongest configuration in this project. It shows no detected difference from the uncompressed model at 10% of the bytes and loses about one point at 5 to 6%. The same holds on 64,000-token documents, where eviction alone loses 8 to 12 points and the 4-bit hybrid shows no detected loss at 10% of the bytes.
2. **Choose tokens without the question.** Methods that score tokens by how much the model needs them to reproduce the document (KVzip, RestoreKV) produce one cache that serves any later question. Methods that rely on the question or on calibrated statistics lose planted facts almost completely, and a cache compressed for one question loses heavily on the next.
3. **Adapting the budget to the content helps only where a fixed setting loses.** A per-content-type budget recovers 1 to 3 points at about 11% memory and nothing at about 21%. Adding 4-bit storage recovers more at the same memory with one fixed setting.
4. **Removal ratio is not memory.** KVzip, RestoreKV and RDKV, as their libraries run them, mask what they remove and free nothing; without packing, KVzip holds fewer sessions on a GPU than the full cache. With the packed store, the same budget holds about eight times as many sessions.
5. **The cost is time to the first token.** The reconstruction-based methods take about three to five times as long to compress a document as to prefill it. The cost is paid once per document, which suits documents that are asked many questions.

**Limitations.**

- One model and one GPU. Everything is measured on Llama-3.1-8B-Instruct on an RTX 5090.
- The validation split was used for every comparison and for choosing which configurations to report, so its numbers are optimistic for the selected configurations. The test split of 800 records has not been used.
- The review extensions use subsets: 400 records for the hybrid runs, 100 for timing, 50 to 80 documents for the planted-fact tests. Their intervals are wider than those of the 800-record comparison, and differences under 2 to 3 points are not established.
- Sizes are measured from packed buffers for KVzip, RestoreKV, SnapKV, TriAttention and RDKV. For TurboQuant and ResidualKV they are calculated.
- Serving was measured with one question answered at a time. Many users answered at once, and latency under load, were not measured.
- RDKV is our re-implementation, because no official code was available, and TriAttention's timing was measured only with its first calibration.
- The longest documents are 64,000 tokens. RDKV and TurboQuant failed with a CUDA driver error at that length, with memory pressure the suspected cause, and the long documents are synthetic, with planted facts.

**Plan for DATA 298B.**

- Evaluate the selected configurations once on the test split, with and without the 51 records that share a document with validation.
- Run 128,000-token documents, and RDKV and TurboQuant at 64,000, on a GPU with more memory; test the hybrids on long real documents and at budgets below 10%.
- Run the adaptive rule live with RDKV and with the hybrids; so far only RestoreKV has a live adaptive run.
- Measure serving with several sessions answered at the same time, and add paged allocation so that the packed store and the unpacked copies share one memory pool.
- Repeat the central comparison on a second model to see which conclusions carry over.

# References

\[1\] Y. Bai et al., “LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding,” arXiv:2308.14508, 2023.

\[2\] C.-P. Hsieh et al., “RULER: What's the Real Context Size of Your Long-Context Language Models?,” arXiv:2404.06654, 2024.

\[3\] A. Grattafiori et al., “The Llama 3 Herd of Models,” arXiv:2407.21783, 2024.

\[4\] C. Baek, S. Shin and K. Kong, “RestoreKV: Recovering Full Cache Behavior Under Aggressive Query-Agnostic KV Cache Eviction,” arXiv:2608.01247, 2026.

\[5\] J.-H. Kim et al., “KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction,” arXiv:2505.23416, 2025.

\[6\] NVIDIA, “kvpress: LLM KV cache compression made easy,” GitHub repository, version 0.5.5. [Online]. Available: https://github.com/NVIDIA/kvpress. Accessed: Dec. 7, 2026.

\[7\] Z. Liu et al., “KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache,” arXiv:2402.02750, 2024.

\[8\] A. Zandieh, M. Daliri, M. Hadian and V. Mirrokni, “TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate,” arXiv:2504.19874, 2025.

\[9\] A. Zandieh, M. Daliri and I. Han, “QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead,” arXiv:2406.03482, 2024.

\[10\] W. Mao et al., “TriAttention: Efficient Long Reasoning with Trigonometric KV Compression,” arXiv:2604.04921, 2026.

\[11\] Y. Feng et al., “Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget Allocation for Efficient LLM Inference,” arXiv:2407.11550, 2024.

\[12\] J. Hao et al., “ResidualKV: Residual-Based KV Cache Compression for Efficient Long-Context Inference,” arXiv:2602.08005v2, 2026 (formerly DeltaKV).

\[13\] J. Zhang, H. Guo, L. Benini and Y. Li, “RDKV: Rate-Distortion Bit Allocation for Joint Eviction and Quantization of the KV Cache,” arXiv:2605.08317, 2026.

\[14\] A. Vaswani et al., “Attention Is All You Need,” arXiv:1706.03762, 2017.

\[15\] J. Su et al., “RoFormer: Enhanced Transformer with Rotary Position Embedding,” arXiv:2104.09864, 2021.

\[16\] N. Shazeer, “Fast Transformer Decoding: One Write-Head is All You Need,” arXiv:1911.02150, 2019.

\[17\] J. Ainslie et al., “GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints,” arXiv:2305.13245, 2023.

\[18\] H. Touvron et al., “Llama 2: Open Foundation and Fine-Tuned Chat Models,” arXiv:2307.09288, 2023.

\[19\] E. J. Hu et al., “LoRA: Low-Rank Adaptation of Large Language Models,” arXiv:2106.09685, 2021.

\[20\] T. Dao et al., “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness,” arXiv:2205.14135, 2022.

\[21\] T. Dao, “FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning,” arXiv:2307.08691, 2023.

\[22\] W. Kwon et al., “Efficient Memory Management for Large Language Model Serving with PagedAttention,” arXiv:2309.06180, 2023.

\[23\] Z. Zhang et al., “H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models,” arXiv:2306.14048, 2023.

\[24\] G. Xiao et al., “Efficient Streaming Language Models with Attention Sinks,” arXiv:2309.17453, 2023.

\[25\] Y. Li et al., “SnapKV: LLM Knows What You Are Looking for Before Generation,” arXiv:2404.14469, 2024.

\[26\] Z. Cai et al., “PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling,” arXiv:2406.02069, 2024.

\[27\] Z. Liu et al., “Scissorhands: Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time,” arXiv:2305.17118, 2023.

\[28\] S. Ge et al., “Model Tells You What to Discard: Adaptive KV Cache Compression for LLMs,” arXiv:2310.01801, 2023.

\[29\] M. Oren et al., “Transformers are Multi-State RNNs,” arXiv:2401.06104, 2024.

\[30\] J. Tang et al., “Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference,” arXiv:2406.10774, 2024.

\[31\] G. Xiao et al., “DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads,” arXiv:2410.10819, 2024.

\[32\] C. Hooper et al., “KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization,” arXiv:2401.18079, 2024.

\[33\] I. Han et al., “PolarQuant: Quantizing KV Caches with Polar Transformation,” arXiv:2502.02617, 2025.

\[34\] Y. He et al., “ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token Identification,” arXiv:2405.14256, 2024.

\[35\] H. Kang et al., “GEAR: An Efficient KV Cache Compression Recipe for Near-Lossless Generative Inference of LLM,” arXiv:2403.05527, 2024.

\[36\] A. Liu et al., “MiniCache: KV Cache Compression in Depth Dimension for Large Language Models,” arXiv:2405.14366, 2024.

\[37\] C.-C. Chang et al., “Palu: Compressing KV-Cache with Low-Rank Projection,” arXiv:2407.21118, 2024.

\[38\] L. Shi et al., “Keep the Cost Down: A Review on Methods to Optimize LLM's KV-Cache Consumption,” arXiv:2407.18003, 2024.

\[39\] H. Li et al., “A Survey on Large Language Model Acceleration based on KV Cache Management,” arXiv:2412.19442, 2024.

\[40\] Y. Bai et al., “LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-Context Multitasks,” arXiv:2412.15204, 2024.

\[41\] X. Zhang et al., “∞Bench: Extending Long Context Evaluation Beyond 100K Tokens,” arXiv:2402.13718, 2024.

\[42\] C. An et al., “L-Eval: Instituting Standardized Evaluation for Long Context Language Models,” arXiv:2307.11088, 2023.

\[43\] U. Shaham et al., “SCROLLS: Standardized CompaRison Over Long Language Sequences,” arXiv:2201.03533, 2022.

\[44\] U. Shaham et al., “ZeroSCROLLS: A Zero-Shot Benchmark for Long Text Understanding,” arXiv:2305.14196, 2023.

\[45\] N. F. Liu et al., “Lost in the Middle: How Language Models Use Long Contexts,” arXiv:2307.03172, 2023.

\[46\] G. Kamradt, “Needle In A Haystack: Pressure Testing LLMs,” GitHub repository, 2023.

\[47\] T. Kočiský et al., “The NarrativeQA Reading Comprehension Challenge,” arXiv:1712.07040, 2017.

\[48\] P. Dasigi et al., “A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers,” arXiv:2105.03011, 2021.

\[49\] Z. Yang et al., “HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering,” arXiv:1809.09600, 2018.

\[50\] X. Ho et al., “Constructing A Multi-hop QA Dataset for Comprehensive Evaluation of Reasoning Steps,” arXiv:2011.01060, 2020.

\[51\] H. Trivedi et al., “MuSiQue: Multihop Questions via Single-hop Question Composition,” arXiv:2108.00573, 2021.

\[52\] L. Huang et al., “Efficient Attentions for Long Document Summarization,” arXiv:2104.02112, 2021.

\[53\] M. Zhong et al., “QMSum: A New Benchmark for Query-based Multi-domain Meeting Summarization,” arXiv:2104.05938, 2021.

\[54\] A. R. Fabbri et al., “Multi-News: A Large-Scale Multi-Document Summarization Dataset and Abstractive Hierarchical Model,” arXiv:1906.01749, 2019.

\[55\] X. Li and D. Roth, “Learning Question Classifiers,” in Proc. COLING, 2002.

\[56\] M. Joshi et al., “TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension,” arXiv:1705.03551, 2017.

\[57\] B. Gliwa et al., “SAMSum Corpus: A Human-annotated Dialogue Dataset for Abstractive Summarization,” arXiv:1911.12237, 2019.

\[58\] D. Guo et al., “LongCoder: A Long-Range Pre-trained Language Model for Code Completion,” arXiv:2306.14893, 2023.

\[59\] T. Liu, C. Xu and J. McAuley, “RepoBench: Benchmarking Repository-Level Code Auto-Completion Systems,” arXiv:2306.03091, 2023.

\[60\] C.-Y. Lin, “ROUGE: A Package for Automatic Evaluation of Summaries,” in Text Summarization Branches Out, ACL Workshop, 2004.

\[61\] P. Rajpurkar et al., “SQuAD: 100,000+ Questions for Machine Comprehension of Text,” arXiv:1606.05250, 2016.

\[62\] B. Efron, “Bootstrap Methods: Another Look at the Jackknife,” The Annals of Statistics, vol. 7, no. 1, 1979.

\[63\] B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. Chapman & Hall, 1993.

\[64\] S. P. Lloyd, “Least Squares Quantization in PCM,” IEEE Transactions on Information Theory, vol. 28, no. 2, 1982.

\[65\] J. Max, “Quantizing for Minimum Distortion,” IRE Transactions on Information Theory, vol. 6, no. 1, 1960.

\[66\] W. B. Johnson and J. Lindenstrauss, “Extensions of Lipschitz Mappings into a Hilbert Space,” Contemporary Mathematics, vol. 26, 1984.

\[67\] C. E. Shannon, “Coding Theorems for a Discrete Source with a Fidelity Criterion,” IRE National Convention Record, 1959.

\[68\] T. M. Cover and J. A. Thomas, Elements of Information Theory, 2nd ed. Wiley, 2006.

\[69\] T. Wolf et al., “HuggingFace's Transformers: State-of-the-art Natural Language Processing,” arXiv:1910.03771, 2019.

\[70\] A. Paszke et al., “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” arXiv:1912.01703, 2019.

\[71\] S. Mangrulkar et al., “PEFT: State-of-the-art Parameter-Efficient Fine-Tuning methods,” GitHub repository, 2022.

\[72\] D. R. Hipp et al., “SQLite,” software. [Online]. Available: https://sqlite.org. Accessed: Dec. 7, 2026.

\[73\] T. Gebru et al., “Datasheets for Datasets,” arXiv:1803.09010, 2018.

\[74\] M. Mitchell et al., “Model Cards for Model Reporting,” arXiv:1810.03993, 2018.

\[75\] V. I. Levenshtein, “Binary Codes Capable of Correcting Deletions, Insertions, and Reversals,” Soviet Physics Doklady, vol. 10, no. 8, 1966.

\[76\] M. Bachmann, “RapidFuzz: Rapid fuzzy string matching,” GitHub repository. [Online]. Available: https://github.com/rapidfuzz/RapidFuzz. Accessed: Dec. 7, 2026.

\[77\] E. Zhou, Y. Hao, C. Wang, R. Zhang, D. Huang, J. Guo, X. Hu, Z. Du, Q. Guo, and Y. Chen, “LKV: End-to-end learning of head-wise budgets and token selection for LLM KV cache eviction,” arXiv:2605.06676, 2026 (full-cache LongBench scores for Llama-3.1-8B-Instruct, Table 8).

\[78\] Apache Software Foundation, “Apache Airflow,” software, version 2.10, 2024. [Online]. Available: https://airflow.apache.org. Accessed: Dec. 7, 2026.

\[79\] Snowflake Inc., “Snowflake,” cloud data platform. [Online]. Available: https://www.snowflake.com. Accessed: Dec. 7, 2026.

\[82\] L. Zheng et al., “SGLang: Efficient Execution of Structured Language Model Programs,” arXiv:2312.07104, 2023.

\[83\] NVIDIA, “TensorRT-LLM,” GitHub repository. [Online]. Available: https://github.com/NVIDIA/TensorRT-LLM. Accessed: Dec. 7, 2026.

\[80\] Team 6, “298a-kv-cache-compression,” GitHub repository, main branch, Dec. 7, 2026 (shared harness, scorer, all five methods, result files and report sources). [Online]. Available: https://github.com/aneessaheba/298a-kv-cache-compression

\[81\] Team 6, “Data pipeline notebooks and scripts,” in \[80\], folder Data_pipeline, 2026: processed_longbench/manifest.json, cleaning_log.csv, dqi_before_after.csv, dev_ids.json, train_ids.json, test_ids.json; 03_make_test_split.py, 04_build_warehouse.py and the airflow folder.

# Appendix A: Code and Data

The code, the result files and the sources of this report are larger than 3 MB, so they are provided as a repository.

| **Item** | **Location** |
|----|----|
| Code, result files and report sources | <https://github.com/aneessaheba/298a-kv-cache-compression>, branch main as of December 7, 2026. Report sources are in report/final, assembled by report/build_final_report.py |
| Task tracking | <https://linear.app/samruddhi-chitnis/project/kv-cache-optimization-team-6-b53104cbb094> |
| Raw data | LongBench v1, public release on Hugging Face (zai-org/LongBench); downloaded by the scripts in Data_pipeline |
| Processed data and splits | Rebuilt from the raw archive by the steps below; split ID lists, the manifest and checksums are in Data_pipeline/processed_longbench |
| Cloud warehouse | Snowflake database TEAM6, schema LONGBENCH; loaded by the Airflow DAG in Data_pipeline/airflow |
| Model weights | meta-llama/Llama-3.1-8B-Instruct on Hugging Face, under the Llama 3.1 Community License |

**Where things are in the repository.**

| **Folder** | **Content** |
|----|----|
| Data_pipeline | Extraction, cleaning, transformation, splits, warehouse, Airflow DAG |
| harness | Shared loader, scorer, runners, packed cache store, serving driver, adaptive rule |
| members | Each member's method code, run scripts and logs |
| results | One result file per run, and the scripts that regenerate the comparison tables |
| report | The sections and figures of this report and the script that assembles it |

**To rebuild the processed data.** (1) Run Data_pipeline/Scripts/02_LongBench_Data_Preprocessing.ipynb, which downloads LongBench, cleans it, builds the prompts and writes the processed file. (2) Run `python Data_pipeline/Scripts/03_make_test_split.py` to write the split ID lists. (3) Run `python Data_pipeline/Scripts/04_build_warehouse.py` to build the local warehouse and run the 94 checks. The checksum of the validation file is compared with the value pinned in the manifest. The Airflow DAG in Data_pipeline/airflow runs the same steps and loads Snowflake.

**To reproduce a table.** Clone the repository and run `python results/comparison/compare_methods.py`; it reads the stored result files and rewrites the comparison tables of Section 4.7. Running a method again needs a GPU with 32 GB and access to the model weights; `harness/TOOLS.md` gives one command per experiment.

# Appendix B: Standard Result Tables

These four tables restate results of Section 4 in the standard shapes of the course template. All numbers are from the stored result files.

## B.1 Benchmark table

LongBench v1, 16 English and code tasks, 800 validation records, Llama-3.1-8B-Instruct in BF16 on one NVIDIA RTX 5090 (RDKV on a rented RTX 5090).

| **Model** | **Type** | **LongBench score (± SD)** | **Cache memory** | **Seeds** | **Compute** |
|----|----|----|----|----|----|
| Full cache, Ada-KV paper \[11\] | Published baseline | 49.20 | 100% | Not reported | Not reported |
| Full cache, LKV paper \[77\] | Published baseline | 47.48 | 100% | Not reported | Not reported |
| Full cache, this project | Reproduced baseline | 47.72 ± 1.02 | 100% | 1 | 0.73 GPU-h |
| SnapKV, ratio 0.9 | Baseline, eviction | 32.64 ± 1.05 | 11.4% | 1 | 0.69 GPU-h |
| KVzip, ratio 0.9 | Baseline, eviction | 41.61 ± 1.13 | 11.4% | 1 | 2.15 GPU-h |
| RestoreKV, ratio 0.9 | Model 1 | 43.29 ± 1.11 | 11.4% | 1 | 2.14 GPU-h |
| RestoreKV with 4-bit storage, ratio 0.9 | Model 1 with our extension | 47.34 ± 1.07 | 11.4% | 1 | 2.08 GPU-h |
| RestoreKV with 4-bit storage, ratio 0.95 | Model 1 with our extension | 46.63 ± 1.14 | 6.4% | 1 | 2.25 GPU-h |
| TurboQuant, MSE 3-bit | Model 2 | 47.90 ± 1.03 | 20.8% | 1 | 0.93 GPU-h |
| TriAttention, ratio 0.9, train-split calibration | Model 3 | 29.97 ± 0.94 | 11.4% | 1 | 1.50 GPU-h |
| ResidualKV, ratio 0.9 | Model 4 | 47.59 ± 1.03 | 29.6% | 1 | 0.78 GPU-h |
| RDKV, ratio 0.9 | Model 5 | 42.58 ± 1.07 | 11.6% | 1 | 0.63 GPU-h |
| RDKV, ratio 0.75 | Model 5 | 47.16 ± 1.03 | 26.7% | 1 | 0.62 GPU-h |

- **Seeds and spread.** Every run uses greedy decoding with no sampling, so each configuration was run once and there is no spread over seeds. The ± value is the standard deviation of the score under a bootstrap over the 800 records, resampled within each task. It measures uncertainty from the choice of records, not from repeated runs.
- **One repeated run exists.** The TurboQuant QJL 3-bit configuration was run twice (Section 4.7). The two runs score 44.57 and 44.48, a difference of 0.09 points, and 567 of 800 predictions are identical.
- **Compute** is the run time summed over the 800 records. It excludes model loading.
- Differences from the reproduced baseline, with 95% paired intervals, are in Section 4.7.

## B.2 Ablation table

The full system is RestoreKV eviction with 4-bit storage at 10% of the cache bytes. Scores are on the 400 records of Section 4.8.1, where the full cache scores 48.66.

| **Configuration** | **What was removed** | **Headline metric** | **Delta** | **Interpretation** |
|----|----|----|----|----|
| Full system: RestoreKV, evict + 4-bit, 10% of bytes | Nothing | 48.74 | | |
| RestoreKV, eviction only, 10% of bytes | 4-bit storage (tokens kept at 16 bits, so fewer are kept) | 44.57 | −4.18 | Storage at 4 bits is the component that matters; the interval of the difference excludes zero |
| KVzip, evict + 4-bit, 10% of bytes | The learned restore tokens | 50.00 | +1.26 | No detected difference. With 4-bit storage the restore tokens are not needed at this budget |
| 4-bit storage, nothing dropped | Eviction | 48.61 | −0.13 | Same score, but at 31.3% of the bytes, three times the memory |
| RestoreKV, evict + 2-bit, 10% of bytes | Two of the four bits (more tokens kept) | 47.25 | −1.49 | Too close to call at this budget |
| Full system, unpacked at every decoding step | Holding the unpacked copy during a question | 14.22 tokens/s against 28.02 | −13.80 tokens/s | Unpack-once is needed for speed; the answers are identical |

- **Did the ablation change the conclusion?** Yes. We expected the restore tokens to be the main contribution, since RestoreKV is our first model. With eviction alone they help (43.29 against 41.61 for KVzip on 800 records), but once 4-bit storage is added the difference between RestoreKV and KVzip is no longer detectable. The conclusion became "combine eviction with low-bit storage", not "use RestoreKV".
- At a smaller budget the effect of removing quantization is larger: on 800 records at 6.4% memory, RestoreKV scores 46.63 with 4-bit storage and 36.13 without (−10.50).

## B.3 Failure taxonomy

Configuration studied: RestoreKV with 4-bit storage at 6.4% of the cache, 800 validation records. A failure is a record whose score is at least 0.25 lower (on the 0 to 1 scale) than the full cache's score on the same record. There are 55 such records, and all 55 are classified. The classes are assigned by rules on the task family and the output text, not by hand.

| **Category** | **Count** | **% of failures** | **Example case** | **Proposed fix** |
|----|----|----|----|----|
| Wrong or incomplete fact in question answering | 22 | 40.0% | d2282853 (NarrativeQA): "Journalist." against "A news reporter." | Give multi-document questions a larger budget with the adaptive rule; 19 of the 22 are multi-hop tasks |
| Wrong passage or wrong count | 12 | 21.8% | 20ed2275 (passage count): answers 6, full cache answers 4 | Keep more tokens at 2 bits for retrieval-like content; this is the best setting on these tasks at 6% |
| Code line differs from the reference | 11 | 20.0% | 52b05f3e (LCC): a different next line | Keep the last part of the file at full precision |
| Wrong label or answer in a few-shot task | 9 | 16.4% | e55a65ad (TREC): wrong question class | Protect the few-shot examples closest to the question from eviction |
| States that the answer is not in the document | 1 | 1.8% | 18576b9e (Qasper): "unanswerable" against "22,880 users." | Fall back to the full cache when the model declines to answer |
| **Total** | **55** | **100%** | | |

- **Top three causes:** a fact needed for a multi-hop question was dropped (40%); a passage or item needed for exact retrieval or counting was dropped (22%); and code completion changed (20%).
- **The failures are balanced by gains.** 52 other records score at least 0.25 higher than the full cache, which is why the mean difference of −1.09 is not detected as a loss. Compression changes individual answers in both directions.
- **By task, the largest mean loss is on passage retrieval** (−18.0 points), then TriviaQA (−4.7) and TREC (−4.0).
- **When the system should not be used:** for exact retrieval or counting over a whole document at budgets under 10%; when the first answer must start within about a second, since compression adds about 4 seconds per document; for a document that is asked only one question, where that cost is not shared; and for documents above 64,000 tokens on a 32 GB GPU.

## B.4 Reproducibility checklist

| **Item** | **Where it lives** | **Done** |
|----|----|----|
| Pinned environment or lockfile | requirements.txt (torch 2.7.1, transformers 5.2.0, kvpress 0.5.5); Data_pipeline/airflow/Dockerfile for the pipeline | Partly: three packages are pinned, two are not, and there is no lockfile |
| Seeds recorded for every reported run | Split seed 42 in Data_pipeline/processed_longbench/manifest.json; seeds of the planted-fact documents and of the bootstrap in the scripts; generation is greedy and uses no seed | Yes |
| Experiment tracking: configuration, metrics, artifacts per run | One .jsonl file of per-record rows and one .summary.json with arguments, GPU and scores per run, under results/ and members/*/results/; lab logs under members/*/experiments | Yes, as files; no tracking server is used |
| Dataset versioning | manifest.json with the pipeline version, SHA-256 of the validation file, split ID lists; Snowflake tables loaded by the DAG | Yes |
| Documented hardware and run time | GPU name in every summary file; seconds and peak memory per record; Section 2.4 | Yes |
| README runnable by someone outside the team | README.md, harness/TOOLS.md, Data_pipeline/airflow/README.md | Written; not yet run by anyone outside the team |
| External team run report | None | No: no external team has run the code. Within the team, each member ran the shared tools from the instructions without the author present |

# Appendix C: Individual Contributions

The counts are from Linear (issues marked Done in the project between October 8 and December 6, 2026) and from GitHub (pull requests merged into main; each link opens the merge commit of that pull request). Two notes on reading them. Most result files came back from the lab GPU as archives and were added to the repository in pull requests opened by Anees, so the pull-request count understates the other members; the runs are credited to the member who ran them. Some Linear issues were created and closed on the same day to record work already done.

| **Member** | **Issues closed (semester)** | **Main labels** | **Key artifacts (merge commits, by pull request number)** |
|----|----|----|----|
| Anees Saheba Guddi | 16 | Analysis, Method, Report | [#47](https://github.com/aneessaheba/298a-kv-cache-compression/commit/d5abdd55a4), [#54](https://github.com/aneessaheba/298a-kv-cache-compression/commit/a0050cde5d), [#115](https://github.com/aneessaheba/298a-kv-cache-compression/commit/bdca3e083e), [#151](https://github.com/aneessaheba/298a-kv-cache-compression/commit/eaa534be53) |
| Samruddhi Chitnis | 10 | Data, Infra | [#155](https://github.com/aneessaheba/298a-kv-cache-compression/commit/7a4e2839fb), [#100](https://github.com/aneessaheba/298a-kv-cache-compression/commit/9072cfb796), [#134](https://github.com/aneessaheba/298a-kv-cache-compression/commit/a32c042cea) |
| Vedant Vilas Vartak | 5 | Method, Quantization | [#127](https://github.com/aneessaheba/298a-kv-cache-compression/commit/679255c5b2), [#84](https://github.com/aneessaheba/298a-kv-cache-compression/commit/fd7acf7acc), [#80](https://github.com/aneessaheba/298a-kv-cache-compression/commit/07075f4107) |
| Manjot Kaur | 31 | Report, Combination, Method (22 unlabelled RDKV and hybrid tasks) | [#63](https://github.com/aneessaheba/298a-kv-cache-compression/commit/6cbcbd7a2d), [#102](https://github.com/aneessaheba/298a-kv-cache-compression/commit/e373910e25), [#125](https://github.com/aneessaheba/298a-kv-cache-compression/commit/a782dff8b4), [#149](https://github.com/aneessaheba/298a-kv-cache-compression/commit/f40a93bc88) |
| Charvee Pragnesh Saraiya | 12 | Baseline, Analysis | [#94](https://github.com/aneessaheba/298a-kv-cache-compression/commit/e76272d13c), [#126](https://github.com/aneessaheba/298a-kv-cache-compression/commit/46967a6a5a), [#129](https://github.com/aneessaheba/298a-kv-cache-compression/commit/6c318590e3), [#143](https://github.com/aneessaheba/298a-kv-cache-compression/commit/d40618b911) |

## Member 1: Anees Saheba Guddi

**What I built.** I built the shared evaluation harness ([#47](https://github.com/aneessaheba/298a-kv-cache-compression/commit/d5abdd55a4)): the loader, the LongBench scorer and the runner that every kvpress method plugs into. I reproduced RestoreKV and added 4-bit and 2-bit storage to it ([#54](https://github.com/aneessaheba/298a-kv-cache-compression/commit/a0050cde5d)), which became the hybrid. For the review questions I built the packed cache store, the serving driver, the many-questions runner and the adaptive rule ([#107](https://github.com/aneessaheba/298a-kv-cache-compression/commit/3675bedd68), [#115](https://github.com/aneessaheba/298a-kv-cache-compression/commit/bdca3e083e)), ran the adaptive experiments, and wrote the comparison scripts with paired bootstrap intervals ([#86](https://github.com/aneessaheba/298a-kv-cache-compression/commit/3f6962f031)). I moved the data pipeline into an Airflow DAG that loads Snowflake ([#151](https://github.com/aneessaheba/298a-kv-cache-compression/commit/eaa534be53)). I checked every result file against its raw rows before merging and assembled this report.

**What I learned that I could not do in September.** [To be written by Anees.]

**What I would do differently.** [To be written by Anees.]

## Member 2: Samruddhi Chitnis

**What I built.** I built the data pipeline: the LongBench download, the cleaning rules and their log, the data-quality index, prompt building, tokenization and the 800-record validation split, with the exploratory analysis in Section 3. I implemented the TriAttention press with its calibration and self-test scripts under members/samruddhi, ran it in five rounds from a Windows setup without FlashAttention to the lab Docker image, and recalibrated it on train-split documents when the first calibration turned out to break the authors' guidance ([#134](https://github.com/aneessaheba/298a-kv-cache-compression/commit/a32c042cea)). I ran all long-document experiments at 32K, 48K and 64K on the lab RTX 5090, including the hybrids, TurboQuant, ResidualKV and a second TriAttention calibration ([#155](https://github.com/aneessaheba/298a-kv-cache-compression/commit/7a4e2839fb)).

**What I learned that I could not do in September.** [To be written by Samruddhi.]

**What I would do differently.** [To be written by Samruddhi.]

## Member 3: Vedant Vilas Vartak

**What I built.** I implemented TurboQuant from the paper as a tested Python package under members/vedant/src/turboquant: the rotation, the Lloyd–Max codebooks, the QJL key residual, mixed bit-widths and the kvpress adapter. I ran nine fixed settings and one adaptive experiment on the RTX 5090 ([#84](https://github.com/aneessaheba/298a-kv-cache-compression/commit/fd7acf7acc)). I built a per-layer bit allocator and found that it chose 3-bit QJL for all 32 layers, so it gave no gain over the uniform setting. For the serving question I ran the timing, unpack-once, hybrid and capacity measurements with a validated driver under members/vedant/serving, and the ResidualKV timing ([#127](https://github.com/aneessaheba/298a-kv-cache-compression/commit/679255c5b2)). I also reviewed the final report against the rubric.

**What I learned that I could not do in September.** [To be written by Vedant.]

**What I would do differently.** [To be written by Vedant.]

## Member 4: Manjot Kaur

**What I built.** I re-implemented RDKV as a kvpress press from the paper, because no official code is public, with CPU unit tests and harness flags for smaller and multiple GPUs ([#63](https://github.com/aneessaheba/298a-kv-cache-compression/commit/6cbcbd7a2d), [#87](https://github.com/aneessaheba/298a-kv-cache-compression/commit/d86a16e3a2)). I ran RDKV on all 800 validation records at four ratios on a rented RTX 5090 ([#102](https://github.com/aneessaheba/298a-kv-cache-compression/commit/e373910e25)). I reviewed the packed storage for RDKV's mixed bit-widths and ran all hybrid experiments at matched bytes, 31 runs at 5%, 10% and 20% budgets, which are the basis of Section 4.8.1 ([#125](https://github.com/aneessaheba/298a-kv-cache-compression/commit/a782dff8b4), [#149](https://github.com/aneessaheba/298a-kv-cache-compression/commit/f40a93bc88)). I also worked on the exploratory data analysis, Workbook 1 and the progress presentations, and set up the team's Linear plan.

**What I learned that I could not do in September.** [To be written by Manjot.]

**What I would do differently.** [To be written by Manjot.]

## Member 5: Charvee Pragnesh Saraiya

**What I built.** I ran ResidualKV on the 800 validation records at four ratios with the authors' pipeline, using my configurations and a runner that feeds it the team's records, prompts and scorer ([#94](https://github.com/aneessaheba/298a-kv-cache-compression/commit/e76272d13c)). I built and fixed the ResidualKV runner for planted-fact documents, which appends each question token by token as the authors' code requires ([#117](https://github.com/aneessaheba/298a-kv-cache-compression/commit/9202197683), [#126](https://github.com/aneessaheba/298a-kv-cache-compression/commit/46967a6a5a)). For the review question on reuse I ran the many-questions experiments: 16 questions per document at 16K and 32K, real LongBench documents with several questions, and smaller budgets down to 2.5% ([#129](https://github.com/aneessaheba/298a-kv-cache-compression/commit/6c318590e3), [#141](https://github.com/aneessaheba/298a-kv-cache-compression/commit/459171e6a5), [#143](https://github.com/aneessaheba/298a-kv-cache-compression/commit/d40618b911)), which are the basis of Section 4.8.4.

**What I learned that I could not do in September.** [To be written by Charvee.]

**What I would do differently.** [To be written by Charvee.]
