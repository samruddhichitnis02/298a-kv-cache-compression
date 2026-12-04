## Latest follow-up for the point 3 report

The unpack-once experiment completed all five configurations on the same 100 frozen records with three measured repeats each and a fresh full-cache anchor. All 500 answers match the corresponding prior packed/full runs. Whole-document 4-bit hold decoded at 41.39 tokens/s versus 41.43 for the fresh anchor; KVzip and RestoreKV hold reached 29.02 and 28.02 tokens/s. Active memory includes the unpacked BF16 copy: roughly 10% steady packed document storage grows to about 1.65 GB during answering, versus 1.50 GB for full cache. ResidualKV was acquired separately on the same GPU: 100 records, three repeats, zero OOMs, mean TTFT 7.85 s and decode rate 26.53 tokens/s. Its token-by-token question processing and separate session limit direct timing comparisons. The capacity retry completed all ten configurations under a common 90% PyTorch allocator limit (30.77 decimal GB including model and workspace). At actual context lengths 8,222/16,414 tokens, held cache counts were full 12/5, SnapKV 121/55, native KVzip 8/4, packed KVzip 100/41 and packed RestoreKV 96/42. Eight configurations produced a nonempty answer with all caches held; native mask-only KVzip intentionally skipped its two answer checks. All ten passed post-job GPU recovery. These are measured cache-occupancy counts for repeated copies of one document with one active answer, not an unrestricted-card maximum or simultaneous-user throughput claim.

[Verified A/C timing evidence](../results/serving_followup_2026-12-01_02/README.md) and [verified B capacity evidence](../results/serving_capacity_2026-12-03/README.md). These are record-weighted timing-subset results, not a replacement for the 800-record quality benchmark.

---

Historical original-study report text follows.

# Serving study — completed acquisition report section

We evaluated eight serving configurations on the frozen 100-record LongBench timing subset using Llama-3.1-8B-Instruct, BF16 and one reserved RTX 5090 session. Each configuration performed one excluded warm-up and three measured repeats per document. All 800 method/document records completed without OOM, and all 800 prediction scores independently matched the canonical scorer. We report means of per-document median phase timings; these measurements exclude loading, tokenization and network latency.

Full cache averaged 1.192 seconds compute TTFT and 41.72 decode tokens/s. TurboQuant-MSE 3-bit averaged 1.727 seconds and 43.46 tokens/s. Different answer lengths and the descriptive aggregation prevent interpreting this as an established decoding speedup. TurboQuant scored 52.55 versus full cache 48.28 on this timing subset; the result is not the full-development macro benchmark or a statistically established quality improvement. Its paired prefill overhead was 0.536 seconds (95% record-bootstrap interval 0.468–0.605).

Actual resident document memory remained 1.501 GB for TurboQuant and full cache: the current TurboQuant press reconstructs and retains BF16 keys and values. Its approximately 0.293 GB codec representation must therefore be reported separately from physical serving memory. SnapKV, provisional TriAttention and physically packed RestoreKV retained approximately 10% of the full document cache. Packed RestoreKV still peaked at approximately 24.13 GB allocated during the request. These findings distinguish logical compression from an implementation's retained and transient memory requirements.

The proposed 2 GB workspace allowance was insufficient: observed peak-excess reserves were approximately 3.49–3.83 GB for most configurations and 7.47 GB for packed RestoreKV. Capacity tables use these larger reserves and are analytical estimates, not concurrent-serving or latency-SLO measurements. Compression and unpacking probes run separately because synchronization perturbs performance and nested component timings are not additive.

The only automatic analysis review item is TriAttention's provisional calibration. The owner must approve the exact measured statistics or provide a replacement for a new labelled run. This work completes the serving-measurement contribution and does not validate the separate task/budget-adaptive allocation objective. See the linked result README for raw data, evidence, exact source/model/runtime hashes, all eight methods and full limitations.

[Results and evidence](../results/serving_2026-11-30/README.md)

## Requested hybrid extension (separate fresh-anchor session)

A second session measured a fresh full-cache anchor, KVzip packed at 4 bits with a 0.1 byte budget, full-document packing at 4 bits without a budget, SnapKV packed at 2 bits with a 0.1 budget, and native packed RDKV. All 15 smoke/acquisition/profile jobs passed; 500 main rows with three repeats completed without OOM. Independent canonical rescoring and regenerated analysis match every saved result. TriAttention was excluded.

Within this session, full cache averaged 1.188 s compute TTFT, 42.66 decode tokens/s, 1.501 GB resident document cache and a 48.28 subset score. KVzip packed averaged 5.470 s, 14.52 tokens/s, 0.150 GB (about 10% resident share) and a 52.41 subset score. This is a memory/quality/latency tradeoff in the reference implementation, not a demonstrated serving speedup or established general quality improvement. Whole-document 4-bit packing retained all document tokens and used about 31.26% of full-cache bytes including metadata. SnapKV 2-bit packing reached about 9.99%. Native packed RDKV completed but reconstructs and retains BF16 cache tensors. Peak allocation and analytical capacity remain distinct from steady cache savings, and workspace needs exceed 2 GB. Absolute timings from the earlier and hybrid sessions must remain separately labelled.

[Hybrid results, full table and evidence](../results/serving_hybrids_2026-11-30/README.md)
