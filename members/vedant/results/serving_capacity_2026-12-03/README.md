# B: verified measured cache occupancy, December 3

All ten requested capacity configurations completed on the lab RTX 5090. Each stopped at a genuine PyTorch allocator OOM while building the next cache. Eight produced a nonempty answer while all completed caches remained held; native mask-only KVzip intentionally skips that answer check at both lengths under the original protocol. Fresh-process BF16 GPU recovery passed after every configuration.

**Scope:** measured occupancy under a common **90% PyTorch allocator limit**, not the unrestricted physical GPU maximum. The visible device had 34,190,458,880 bytes; the process allocator budget was 30,771,412,992 bytes (30.77 decimal GB). This budget includes the model, document caches and allocator-managed workspace. It does not enforce a whole-process NVML memory limit. The native allocator was used with expandable segments disabled; no Torch/driver replacement was made.

## Measured results

| Configuration | Nominal 8K: held caches | Nominal 16K: held caches | Answer with all caches held |
|---|---:|---:|---|
| Full cache | 12 | 5 | Passed at both lengths |
| SnapKV, removal ratio 0.9 | 121 | 55 | Passed at both lengths |
| Native KVzip, removal ratio 0.9 | 8 | 4 | Skipped by original mask-only protocol |
| KVzip, 4-bit packing, memory budget 0.1 | 100 | 41 | Passed at both lengths |
| RestoreKV, 4-bit packing, memory budget 0.1 | 96 | 42 | Passed at both lengths |

Actual document-context lengths were **8,222 and 16,414 tokens**. One cache is a separately built copy of the same document, compressed/packed under the requested method. The test holds those caches and answers **one** question from one cache; it does not schedule simultaneous active users or measure a throughput/latency SLO. No repeated statistical trial or confidence interval was requested for these ten capacity counts.

These are live allocation counts, not estimates obtained by dividing free memory by a nominal bit width. Native KVzip masks pairs while retaining their backing storage and needs additional compression workspace. Logical removal ratio is therefore not a resident-memory saving; the packed KVzip setting physically stores selected cache tensors. The counts include the method's actual build-time workspace and retained process state. The raw `gb_per_session` field amortizes allocated process storage beyond the recorded model allocation; it is not an isolated tensor-only per-user size.

The shared requested capacity tool packs/unpacks per decode step. These counts are **not** measurements of A's `hold_unpacked=True` active-copy mode, and no TurboQuant capacity result is inferred from them. Use A's measured held-copy bytes when discussing that separate latency/memory tradeoff. Earlier analytical capacity CSVs remain labelled as forecasts and must not be relabelled as measured counts.

## Independent verification

- All ten raw JSONs match the requested presses, lengths, bit settings and memory budgets. Counts equal the number and sequence of successfully built cache steps; no case stopped at `max-sessions` or a driver error.
- Allocated and peak memory fields are finite, ordered and within the explicit allocator budget. Visible-memory and budget bytes agree in every provenance record. Per-session arithmetic matches within the source's stored decimal rounding precision.
- All eight required occupancy answers are nonempty and successful. The two native KVzip skips are explicitly preserved. All ten post-job GPU tests identify the same physical GPU.
- The original four cases and their source/provenance bytes match the original nested return archive and reuse receipt exactly. Their earlier source identities were not rewritten. The remaining six have their new source identities.
- All **215 protected source hashes per version** match their respective committed sources; shared `capacity.py`/`serve.py` code is unchanged between the two versions. The later wrapper fixes loader binding and RestoreKV device preparation. No model compression algorithm was altered.
- GPU UUID, dataset hash, runtime, pinned assets and allocator policy agree between the two source identities. The captured runtime is Torch 2.7.1+cu128, CUDA runtime 12.8, Transformers 5.2.0, kvpress 0.5.5 and BF16. Exact versions and model/adapter revisions are retained in `evidence/session.json` and each provenance record.
- Original four source commit: `c8fa44218347c6751331564f1b9d87a586508b00`; remaining six: `aa09030be2c0136e4a8638ce4b3f520c415cb224`. The executed code passed 181 local CPU tests, including an isolated-process check of the real capacity entry binding. This result-only update does not alter the measurement implementation.

There were 484 successful document-cache builds across the ten settings; the ten final failed next-cache attempts are the expected allocator-limit stops, not failed result rows. The raw evidence records each successful allocation step.

## Acquisition history and remaining scope

The unrestricted original probe failed with `CUDA driver error: device not ready`. A common allocator cap allowed controlled OOM/recovery. Subsequent offline tokenizer/config binding and CPU-resident RestoreKV adapter issues were corrected. The four unaffected completed cases were carried forward without remeasurement or relabelling; RestoreKV was initialized and moved to CUDA before recording its model allocation. Earlier failed evidence remains historical. The previous raw A/C return and its `B: blocked` audit are preserved unchanged and describe the state of that earlier archive, not the final status of this separate retry.

The final continuation ran December 3, 18:33–18:52 Pacific (December 4, 02:33–02:52 UTC). The reused four cases were acquired earlier in the same lab stretch, about 17:47–17:56 Pacific. The controller's locks, identity checks and per-case source records remain available for review; this is a documented mixed-source continuation, not a claim that the wrapper bytes were identical across all ten cases.

**The requested A/B/C GPU acquisitions and returned-evidence audits are complete**, with B explicitly scoped to the 90% allocator policy. This does not establish an unrestricted-card capacity maximum, production concurrent-user throughput, or completion of the other members' task-adaptive, many-question or long-context objectives. The same PR remains unmerged for team review.

## Evidence and reproduction

- [Capacity table CSV](capacity_table.csv), [independent audit](archive_verification.json), [evidence checksums](EVIDENCE_SHA256.json).
- [All ten job results](evidence/jobs.json), [final queue status](evidence/queue_status.json), [queue log](capacity_bound.log), [reuse receipt](evidence/reuse_receipt.json).
- `evidence/<case>/` contains the original raw capacity JSON. Each case has its matching `.provenance.json` and log alongside that directory. `evidence/prior_attempt_RETURN.tgz` preserves the original four results, source and earlier failed attempt; it is not executed by the audit.
- `acquisition_source/` and `shared_source/` contain the exact final returned driver sources. No credentials or model weights are included.
- [A/C evidence](../serving_followup_2026-12-01_02/README.md) and [current report paragraph](../../serving/REPORT_TEXT.md).

From this PR's full Git checkout on macOS/Linux (or a Linux container), verify using Python's standard library and Git (no GPU or model download). Both recorded source commits must be available:

```bash
python members/vedant/results/serving_capacity_2026-12-03/verify_capacity.py
```
