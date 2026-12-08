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
