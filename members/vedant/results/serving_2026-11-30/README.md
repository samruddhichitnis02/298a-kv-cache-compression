# RTX 5090 serving measurements — November 30, 2026

Vedant’s professor-point-3 contribution: serving measurements across all eight requested configurations. Acquisition is complete. TriAttention remains provisional pending owner approval of the calibration used; this is not a claim that task/budget-adaptive allocation or the whole team project is complete.

## Verified scope

- 24 successful jobs: eight two-document smoke tests, eight 100-document measurements, eight separate two-document overhead profiles.
- Main measurements: 800 unique method/document rows, three repeats each (2,400 measured trials); zero OOMs. Every method used the same 100 IDs, physical RTX 5090, session, model revision and BF16 dtype.
- Recomputed all 800 prediction scores using the canonical shared scorer; no mismatches. Regenerated numerical analysis matches the returned report exactly.
- All 120 tests passed on the lab Python 3.11 / Torch 2.7.1+cu128 / Transformers 5.2.0 / kvpress 0.5.5 runtime before acquisition. The included JUnit file is from the earlier local CPU validation; the lab pass is recorded in this handoff and the user-supplied setup transcript, not misrepresented as that local XML.
- Queue duration approximately 4 h 29 min, from 10:25 to 14:54 Pacific on November 30. Raw logs retain UTC timestamps.

## Results

Each timing cell is the mean of 100 per-document medians of three repeats. Quality is the record-weighted score on this timing subset (0–100), not the official 800-record task-macro benchmark. Different methods can generate different answer lengths; aggregate decode rates are descriptive and are not a controlled fixed-output-length speedup claim.

| Configuration | Subset score | Compute TTFT (s) | Decode (tok/s) | Resident document cache (GB) | Peak allocated (GB) |
|---|---:|---:|---:|---:|---:|
| full | 48.28 | 1.19 | 41.72 | 1.50 | 24.09 |
| snapkv | 32.43 | 1.20 | 44.43 | 0.15 | 20.31 |
| kvzip | 40.72 | 5.40 | 19.33 | 1.66 | 24.09 |
| restorekv | 42.21 | 5.46 | 19.16 | 1.50 | 24.13 |
| rdkv | 47.01 | 2.34 | 28.10 | 1.50 | 24.22 |
| triattention (provisional) | 37.88 | 4.86 | 48.87 | 0.15 | 20.31 |
| restorekv_pack4 | 50.39 | 5.54 | 14.22 | 0.15 | 24.13 |
| turboquant_mse_3bit | 52.55 | 1.73 | 43.46 | 1.50 | 24.09 |

![Measured serving comparisons](evidence/analysis/serving_measurements.png)

## Findings and limits

1. TurboQuant-MSE 3-bit scored 52.55 versus full cache 48.28 on this 100-record subset (+4.27 points). This does not establish a significant improvement or replace the full 800-record quality results. Its compute TTFT was 1.727 s versus 1.192 s; the paired mean prefill overhead was 0.536 s (95% record-bootstrap interval 0.468–0.605 s).
2. TurboQuant retained the reconstructed BF16 document cache: mean 1.501 GB, the same as full cache. Its 0.293 GB mean codec representation is a forecast of packed storage, not allocated/resident serving memory. This implementation does not demonstrate actual TurboQuant cache-memory savings or a fused serving speedup.
3. SnapKV and the provisional TriAttention run retained about 10% of the document cache. Packed RestoreKV also reached about 10% resident document-cache share, but its peak allocation remained about 24.13 GB because prefill and temporary work still need memory. Default KVzip/RestoreKV/RDKV retain hidden tokens or reconstruction storage; their nominal removal ratios must not be presented as physical savings.
4. The fixed 2 GB workspace assumption was insufficient for every configuration. Observed peak-excess reserves were approximately 3.49–3.83 GB for most configurations and 7.47 GB for packed RestoreKV. The capacity CSV already uses the larger observed reserve. These are conservative analytical cache-capacity estimates with shared workspace, not measured simultaneous sessions, admission guarantees or latency-SLO tests.
5. Compute TTFT includes document prefill/compression, physical packing where used, and uncompressed question-to-first-token time. It excludes loading, tokenization, inventory and cleanup; it is not API/network latency. Allocator peaks are process-local PyTorch allocations, not whole-machine NVML peaks. Diagnostics use intrusive synchronized hooks and must not be added to or substituted for headline timings; nested reconstruction and compression totals are not additive.
6. The analysis status is intentionally `incomplete_or_requires_review` because the only automatic review item is provisional TriAttention calibration. A successful job is not calibration approval. All other seven configurations have complete acquisition evidence; no additional run is indicated by this audit. The team owner must decide whether the exact measured calibration is acceptable or whether a replacement requires a new labelled TriAttention run.

## Evidence and reproduction

- [Numerical table](evidence/analysis/serving_table.csv), [full analysis](evidence/analysis/serving_analysis.json), [capacity estimates](evidence/analysis/capacity_estimates.csv), [overhead diagnostics](evidence/analysis/overhead_diagnostics.csv).
- [Queue status](evidence/queue_status.json), [queue log](serving_queue.log), [archive verification](archive_verification.json), and [evidence checksums](EVIDENCE_SHA256.json).
- `evidence/timing/` preserves all eight JSONL outputs, summaries, strict resume manifests, logs and GPU snapshots. `evidence/smoke/` and `evidence/profiles/` remain separate.
- `evidence/session.json` records the session identity, frozen development-file hash, source hashes, pinned model and RestoreKV adapter revisions, runtime and TriAttention statistics hash. `acquisition_source/` is the exact runner returned by the lab. Acquisition checkout commit: `977b43cc8a166606f2f69fc318f8c98a70213098`; shared code base: `30d3fe743aea7fc107f0dd6bd048890e5d089756`.
- Source is intentionally preserved as measured. Current team main may contain newer method/harness changes; the evidence does not claim to have benchmarked those changes. The return-archive SHA256 is recorded in `archive_verification.json`; the original archive is backed up locally, while extracted evidence is versioned here to avoid a duplicate opaque binary.
- No model weights, Hugging Face credentials, raw source documents or full processed dataset are included in this contribution. Record IDs and model predictions are retained as experiment evidence.

## Runtime setup clarification

The supplied lab image initially lacked Transformers and kvpress. After the user confirmed permission to modify their container, the project dependencies were installed inside that container with the existing Torch/CUDA/NVIDIA packages constrained. Torch remained 2.7.1+cu128, BF16 GPU computation passed, and the 120-test suite passed before benchmarking. Model/adapter downloads happened before acquisition; worker measurements ran offline. This authorized setup supersedes the original no-install assumption in the preparation runbook for this recorded session.
