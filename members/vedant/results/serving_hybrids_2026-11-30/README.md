# Hybrid serving extension — November 30 RTX 5090 session

Completed the additional timing configurations requested in PR #127. The run started November 30 at 17:58 Pacific and ended at 20:53 Pacific (December 1 01:58–04:53 UTC). Results were returned December 1. This session has its own newly measured full-cache anchor. The earlier eight-configuration session and its evidence are unchanged.

## Verification

- All 15 jobs succeeded: five two-record smokes, five 100-record acquisitions, and five separate two-record profile jobs. Optional packed RDKV completed without timeout, invalid output or retry.
- 500 main method/document rows, three measured repeats each (1,500 measured trials); zero OOMs. All methods share the same frozen 100 IDs, BF16, physical GPU, model revision and new session identity.
- Independently rescored all 500 predictions with the canonical scorer: no mismatches. Regenerated analysis matches the returned numerical report exactly and its status is `ready_for_review` with no issues.
- The acquisition source hashes match commit `681d7335b7165f6ffb46115a1504506afb7353cd`. All 133 tests passed on the lab runtime before this queue (as confirmed in the supplied terminal transcript); included JUnit validation is the separately labelled local CPU run.
- The new full-cache anchor predictions match the previous session on all 100 documents. This consistency check does not justify pooling absolute timings between sessions.
- TriAttention was not run or required. Its earlier provisional-calibration status is unchanged and remains the owner’s responsibility.

## Same-session results

All timings average per-document medians of three repeats. Subset quality is record-weighted on the timing 100, not the official 800-record task-macro benchmark. Decode rates depend on the generated answers and are descriptive rather than a fixed-output-length speedup experiment. Cache GB uses decimal units; resident share averages per-record shares.

| Configuration | Subset score | Compute TTFT (s) | Decode tok/s | Resident document cache (GB) | Resident share | Peak allocated GPU (GB) |
|---|---:|---:|---:|---:|---:|---:|
| full | 48.28 | 1.188 | 42.66 | 1.501 | 100.00% | 24.09 |
| kvzip_pack4 | 52.41 | 5.470 | 14.52 | 0.150 | 9.99% | 24.09 |
| none_pack4 | 50.75 | 1.330 | 15.42 | 0.469 | 31.26% | 24.09 |
| snapkv_pack2 | 45.09 | 1.334 | 17.63 | 0.150 | 9.99% | 22.13 |
| rdkv_packed | 47.69 | 3.591 | 30.31 | 1.501 | 100.00% | 24.22 |

![Hybrid serving measurements](evidence/analysis/serving_measurements.png)

## Interpretation and limits

- KVzip packed at 4 bits / 0.1 budget scored 52.41 versus anchor 48.28 and retained approximately 10% of the document cache. It averaged 5.470 s compute TTFT and 14.52 decode tokens/s versus 1.188 s and 42.66 for full cache. The reference implementation therefore shows a memory/quality/latency tradeoff, not a serving speedup. The subset score increase is descriptive, not an established general quality improvement.
- Packing the whole document at 4 bits without a budget retained all document tokens and used about 31.26% of full-cache resident bytes. The cost exceeds the nominal 25% bit ratio because the representation includes metadata. SnapKV at 2 bits / 0.1 budget used about 9.99%; actual byte measurements, not just nominal bits, are reported.
- Native packed RDKV worked. Its codec buffers are packed and reconstructed during prefill; BF16 reconstructed tensors remain resident at decode time. The codec-buffer count must not be presented as resident GPU savings. This is the team’s existing `measure_packed=True` path at removal ratio 0.9, not a newly designed persistent compressed-cache implementation.
- KVzip packed and full-document packing still peaked at about 24.09 GB allocated; SnapKV packed peaked at 22.13 GB. Steady document cache, transient peak memory and nominal codec size are different measurements.
- The fixed 2 GB workspace assumption remains insufficient. The observed peak-excess reserve is about 7.47 GB for KVzip packed, 6.71 GB for full-document packing, 5.65 GB for SnapKV packed, and 3.83 GB for the anchor and packed RDKV. Capacity CSVs use those larger reserves; session counts remain analytical estimates with shared workspace, not measured simultaneous requests or SLO guarantees.
- Compute TTFT excludes loading, tokenization, network and diagnostic inventory. Separate synchronized component probes perturb timing, may be nested and must not be summed into headline timings. Questions/generated answers remain uncompressed.
- Use the fresh anchor in this directory for paired comparisons. Do not splice earlier RestoreKV/TurboQuant timings into this session’s paired analysis. Earlier results can be shown as a separately labelled session.

## Evidence

- [Measured table CSV](evidence/analysis/serving_table.csv), [analysis JSON](evidence/analysis/serving_analysis.json), [capacity CSV](evidence/analysis/capacity_estimates.csv), [overhead diagnostics](evidence/analysis/overhead_diagnostics.csv).
- [All-job status](evidence/queue_status.json), [queue log](serving_hybrids.log), [independent verification](archive_verification.json), [checksums](EVIDENCE_SHA256.json).
- `evidence/timing/` contains the five raw JSONLs, summaries, exact resume manifests, logs and GPU snapshots. Smokes and profiles remain separate. Session/runtime/model/data/source identity is in `evidence/session.json`; the exact returned runner is preserved under `acquisition_source/`.
- `EVIDENCE_SHA256.json` covers the original raw evidence and source bytes. Git attributes preserve raw line endings/terminal whitespace, rather than modifying evidence to satisfy formatting checks. The original `.tgz` SHA256 is in the verification file; the original archive and log are also backed up locally.
- No model weights, authentication tokens or original dataset documents are included. Predictions and record IDs are retained for verification.

This completes the requested hybrid timing extension. It does not claim completion of the separate task/budget-adaptive, many-query or long-context team objectives. Submitted to the same PR for team review; no merge is authorized.
