# Serving follow-up: A verified, C verified, B blocked

**Later resolution:** B subsequently completed under the explicit 90% allocator protocol; see [verified December 3 capacity results](../serving_capacity_2026-12-03/README.md). The blocked B status below and in this archive’s original audit describes the earlier A/C return, whose raw evidence remains unchanged.

A ran December 1, 20:14–22:35 Pacific (December 2, 04:14–06:35 UTC). C ran separately on December 2 Pacific; its log starts December 3, 00:47 UTC. Both used the same physical RTX 5090 and frozen 100 timing IDs. They are separate acquisitions: do not pool their absolute timings into a paired comparison. No TriAttention rerun was required or performed.

## Verification

- A: all 15 jobs passed (five two-record smokes, five 100-record timings, five two-record profiles). The 500 main rows retain all 1,500 measured repeat timings; medians, memory maxima, fingerprints, BF16, IDs and held-copy byte counts were independently checked. Zero OOMs, empty answers or repeat prediction disagreements.
- All 500 A predictions are identical to their corresponding earlier packed/full runs, including RestoreKV's earlier session. All ten smoke predictions also match. These comparisons establish answer preservation, not a controlled speedup across different sessions.
- Regenerated A analysis and component-profile JSON match the returned reports exactly. Analysis status is `ready_for_review`, with no issues.
- C: 100 unique timing IDs, three repeats reported for every row, no OOMs or empty predictions, deterministic repeat predictions on all 100 rows. All summary means match the raw per-record rows. The authored runner retains per-record medians, not individual repeat timings; those individual C trials cannot be independently re-aggregated.
- Independently rescored 620 predictions (A main/smoke/profile plus C main) against the canonical scorer and frozen 800-record development file; no mismatches. The separate two-record C retry also passes its recorded smoke gate.
- All 214 protected source hashes match acquisition commit `9b6651e4fd43ada27002cd20c89bf11eb02ffaab`. The three requested PR #132 files remain byte-for-byte unchanged from the approved import. C's `code_commit: null` reflects the lab's ZIP checkout; the external provenance records exact source hashes and pinned model/compressor revisions instead.
- The existing 155-test CPU validation and lab terminal test pass cover the executed source. This result-only update does not alter the inference implementation. Raw evidence, including failed checks, is preserved without rewriting historical statuses.

## A: unpack once per question

The four packed configurations set `hold_unpacked=True`. Timing cells average per-record medians of three repeats. Cache GB is decimal; bytes during answering sum the steady packed document and the observed unpacked document copy, excluding additional question/generated-token storage. Peak allocation is the maximum process-local PyTorch measurement, not a whole-machine NVML peak.

| Configuration | Subset score | TTFT (s) | Decode tok/s | Steady document GB | Held BF16 copy GB | Document GB while answering | Peak allocated GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| full, fresh anchor | 48.28 | 1.188 | 41.43 | 1.501 | 0 | 1.501 | 24.09 |
| KVzip, 4 bits, 0.1 budget, hold | 52.41 | 5.531 | 29.02 | 0.150 | 1.498 | 1.648 | 24.09 |
| none, 4 bits, no budget, hold | 50.75 | 1.333 | 41.39 | 0.469 | 1.501 | 1.970 | 24.09 |
| SnapKV, 2 bits, 0.1 budget, hold | 45.09 | 1.340 | 43.14 | 0.150 | 0.800 | 0.950 | 22.13 |
| RestoreKV, 4 bits, 0.1 budget, hold | 50.39 | 5.601 | 28.02 | 0.150 | 1.499 | 1.649 | 24.13 |

Whole-document 4-bit packing with hold reaches roughly the fresh full-cache decode rate, while KVzip and RestoreKV remain slower. SnapKV's observed rate is slightly higher than full cache, with different generated answers and reduced context; this is not a fixed-output-length production speedup claim. Holding the BF16 copy consumes substantial active memory: KVzip/RestoreKV's roughly 10% steady cache becomes slightly larger than full-cache document storage while answering. Report both quantities, not just packed bytes. The 0.1 budget controls the steady packed document representation, not total active GPU memory.

The table's scores are record-weighted on these 100 timing examples. They are not the task-macro scores of the official 800-record benchmark. Comparisons against older packing-at-every-step sessions are descriptive and remain separately labelled; only the fresh full anchor supports within-A paired comparisons.

![Unpack-once latency, decode rate and active document memory](unpack_once_tradeoff.png)

Regenerate this figure with `python members/vedant/results/serving_followup_2026-12-01_02/make_figure.py` (Matplotlib required).

The included capacity CSV remains an analytical forecast. B did not validate measured users per GPU. Profile hooks perturb timing and may measure nested operations, so do not sum component times into headline timing totals.

## C: ResidualKV, separate acquisition

| Records | Repeats per record | OOM | Subset score | Prefill (s) | TTFT (s) | Decode tok/s | Mean document-cache share | Peak allocated GB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 3 | 0 | 52.39 | 1.293 | 7.850 | 26.53 | 32.06% | 21.96 |

These are the authors' runner and its existing semantics, not A's native decode loop. Questions are fed token by token, so question-to-first-token cost differs operationally from the shared batched-question path. The prior one-pass quality evaluation processed document and question together; only 35/100 predictions are identical here. The authored runner also retains the shared prompt's trailing space for passage tasks, unlike its earlier one-pass formatting. The new subset score must not replace the official quality benchmark or be presented as a measured quality improvement over the old run.

Cache share is a measured mean, not a per-record guarantee: the range is 26.50%–104.69%. One short multi-news document exceeds full-cache storage. Preserve that outlier rather than clipping it or claiming a fixed 25–30% share. The stored record identifies it in `archive_verification.json`.

Canonical copies of the C JSONL and summary are also in `results/timing/longbench/`, as requested. The raw return bytes are preserved here under `residualkv/`.

## B: not completed

The initial full-cache 8K capacity probe repeatedly failed with `RuntimeError: CUDA driver error: device not ready`. Earlier wrapper import/cache/keyword errors had been corrected before these attempts. No valid capacity JSON was produced; the other nine settings were not run. A subsequent small BF16 computation and A/C acquisitions succeeded, which does not establish that memory-exhaustion/recovery works. The cause of the capacity failure is not established.

`evidence/B_check.log` and its provenance preserve the failure. The old `checks.json`, `jobs.json` and outer `queue_status.json` correctly retain C's earlier skipped status; C was later run independently. Its successful completion is evidenced by `evidence/C_full.provenance.json`, `evidence/C_completion_validation.json`, the raw C rows and the independent audit. Do not edit those historical failures into passes or label the entire A/B/C plan complete. A capacity-tool investigation or explicit team scope decision remains necessary.

## Evidence and reproduction

- [Independent audit](archive_verification.json), [reproduction script](verify_return.py), [evidence SHA256 manifest](EVIDENCE_SHA256.json).
- [A table](evidence/A_unpack_once/analysis/serving_table.md), [A analysis](evidence/A_unpack_once/analysis/serving_analysis.json), [all 15 A job statuses](evidence/A_unpack_once/queue_status.json).
- [C raw rows](residualkv/Llama-3.1-8B-Instruct_residualkv_0.9_timing.jsonl), [C summary](residualkv/Llama-3.1-8B-Instruct_residualkv_0.9_timing.summary.json), [C provenance](evidence/C_full.provenance.json).
- `acquisition_source/` contains the exact returned owned runner; `approved_pr132_source/` contains the three imported shared files. Raw terminal logs and timestamps are retained. Credentials, model weights and original dataset documents are excluded.

From the repository root, use the existing scoring dependencies and the original frozen dev file:

```bash
python members/vedant/results/serving_followup_2026-12-01_02/verify_return.py --data /path/to/processed_longbench_dev.jsonl
```

The PR is for team review and remains unmerged. These measurements do not complete the separate task/budget-adaptive, many-query or long-context team objectives.
