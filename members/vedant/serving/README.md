# Vedant — serving measurements (professor point 3)

**A/B/C GPU work and returned-evidence audits are complete.** [B measured-capacity results](../results/serving_capacity_2026-12-03/README.md) verify all ten settings under the documented 90% allocator limit, with eight occupancy answers and two explicit native-KVzip answer skips. [A/C results](../results/serving_followup_2026-12-01_02/README.md) preserve the earlier timing evidence. The PR remains unmerged for team review.

The [B retry protocol](CAPACITY_RETRY.md) is retained for reproduction; completed settings do not need another GPU run. Measured cache occupancy is distinct from unrestricted-card maximum or simultaneous-user throughput.

**Requested extension completed:** [verified fresh-anchor hybrid results](../results/serving_hybrids_2026-11-30/README.md). All five acquisitions and all 15 jobs passed; TriAttention was not rerun. [Reproduction commands](HYBRIDS.md).

The November 30 RTX 5090 acquisition is complete: see [verified results and review findings](../results/serving_2026-11-30/README.md). This folder preserves the runner and original preparation protocol for all eight requested configurations. The supplied image initially lacked dependencies; user-authorized container-only installation kept Torch/CUDA pinned, and all 120 tests passed on the lab runtime. The installation permission and exact experiment are documented with the results. Use this folder's audited runner for this acquisition; the shared harness and method implementations are unchanged.

## What is ready

- Frozen 100-record timing subset from the team's verified 800-record development file; two-record smoke selection matches the shared sprint tool.
- All eight configurations in `common.py`: full cache, SnapKV, KVzip, RestoreKV, RDKV, TriAttention, RestoreKV physically packed at four bits / 10% target byte budget, and TurboQuant-MSE at three bits. Eviction methods request 90% removal; RDKV uses the team's default implementation, not an extra packed variant.
- One unrecorded warm-up per process, three timed repeats per record, per-record medians, raw repeats, scores, OOM accounting and strict resume checks. Smoke uses one repeat.
- Separate compression/unpacking diagnostics, automatic tables, plots, paired prefill-overhead intervals, capacity estimates and return archive.
- No package installation, new virtual environment, or Torch replacement on the lab machine.

## Run in the lab

1. Reserve the RTX 5090 with no other GPU jobs, ideally for one continuous session. Use the lab's supplied Docker image and named Desktop folder as required by the lab guide. Download this package through the browser; no USB. Extract it so `/app/298a-kv-cache-compression/members/vedant/serving/lab.py` exists. The included development data should be at `/app/298a-kv-cache-compression/data/processed_longbench/processed_longbench_dev.jsonl`.
2. Open a **Linux terminal inside that Docker container**, then run:

```bash
cd /app/298a-kv-cache-compression
hf auth login
```

Use your own approved read token at the hidden prompt. Do not paste a token into scripts, logs or chat. Model access approval must already exist. Do not run old `lab_setup.sh`, pip, conda or installer scripts. If preflight finds a package mismatch, use the team's approved image or report the mismatch; this package will stop.

3. Confirm the TriAttention calibration choice with Samruddhi. The repo currently contains `llama31_8b_stats.pt`; the planned corrected train-split file is not yet present. **The runner requires an explicit path and label.** If the corrected file arrives, put it in the calibration folder and use its path and `--stats-label approved_train_split`. To acquire provisional timing using the currently supplied stats:

```bash
bash members/vedant/serving/lab_run.sh \
  --triattention-stats members/samruddhi/calibration/llama31_8b_stats.pt \
  --stats-label provisional_old_stats \
  --prepare-only
```

This caches the pinned base model and RestoreKV adapter **before** measurement. Allow at least 25 GB free disk space for model/cache/output. No models are included in the portable ZIP. Downloads require internet and your Hugging Face access.

4. Launch exactly one queue, using the **same statistics path and label** as above:

```bash
nohup bash members/vedant/serving/lab_run.sh \
  --triattention-stats members/samruddhi/calibration/llama31_8b_stats.pt \
  --stats-label provisional_old_stats \
  > serving_queue.log 2>&1 < /dev/null &
```

For final approved calibration, replace both arguments in steps 3 and 4. Do not change statistics, source or settings halfway through a session. Changed inputs require a new output directory and a new comparable acquisition. Old and corrected TriAttention runs are not interchangeable.

The queue performs all eight two-document smokes, the successful configurations' 100-document acquisitions (three repeats), then separate two-document diagnostic profiles (three repeats). Baseline failure stops the queue. Another method's failure is recorded while the others continue; it never becomes a passing result. Read each method log if a job fails. GPU idle checks cannot detect every competing job on WSL, so reserving the machine remains necessary.

```bash
tail -f serving_queue.log
```

Ctrl+C here stops `tail`, not the background queue. Method progress is logged separately, for example:

```bash
tail -f results/vedant_serving_lab/timing/turboquant_mse_3bit.log
```

To run smoke alone before the acquisition, use `--smoke-only` instead of `--prepare-only`. A later full launch into that same reserved session requires `--resume-session`. After interruption, use that flag only if the same reserved hardware session is still valid; otherwise use `--output-dir results/vedant_serving_new_session`. A lock prevents duplicate queues in this checkout. Do not delete the lock file while a queue runs.

5. Check `results/vedant_serving_lab/queue_status.json`. `finished` alone does not mean all jobs passed: check `all_jobs_successful`, the analysis status and every listed issue. Provisional TriAttention calibration is deliberately flagged for review. The queue creates:

- `timing/`: eight JSONL files, eight summaries and provenance manifests, logs and GPU snapshots when all jobs complete.
- `profiles/`: intrusive component diagnostics, separate from headline measurements.
- `analysis/serving_table.csv`, `serving_table.md`, `serving_analysis.json`, `capacity_estimates.csv`, and `overhead_diagnostics.csv`.
- Charts if Matplotlib is already installed. If unavailable, the numerical outputs remain complete; regenerate charts on your own laptop later. Do not install Matplotlib on the lab machine.
- `results/vedant_serving_lab_RETURN.tgz`: results, logs, runtime/source hashes and serving code. It excludes cached weights and authentication files. Copy/upload this archive and `serving_queue.log` before cleanup; validate it with `tar -tzf ...`.

The team's rough estimate is about three hours for acquisition, plus downloads, smoke and diagnostic work. This is not a measured guarantee; KVzip, packing and long documents may take longer. Targets from the Nov 25 plan: smoke Nov 27, timing results Nov 30, final numbers by Dec 3 / cutoff Dec 4.

6. Log out with `hf auth logout`, preserve your own results in the required Drive destination, then follow the lab's folder-cleanup and reservation rules. Never upload the Hugging Face cache or a whole container as a results artifact.

## Measurement definitions and deliberate corrections

`prefill_s` includes the document pass and the press's native compression. `pack_s` times physical post-prefill packing only (zero when absent). `first_token_s` measures the uncompressed question through selection of its first generated token. `ttft_s` is their sum, matching the team's compute-phase convention; it is not HTTP/API latency and excludes tokenization, loading, inventory and cleanup. Decode throughput counts tokens after the first; an immediate EOS produces no decode-throughput observation, rather than a fabricated zero. Synchronization surrounds phases. Baseline and methods use the same loop, BF16, SDPA, pinned model, team templates, protected question and canonical scorer.

The original shared decoder did not stop at a first-token EOS. This runner does and crops the question/answer cache in a `finally` block. This may correct some generations; compare quality on this same subset and loop. The full 800-record 47.72 baseline is background context, **not** the expected score of this 100-record timing subset. This study does not replace the canonical 800-record quality evaluation.

Resident document memory counts unique underlying tensor storage, including view backing allocations and packed metadata. Mask storage is reported separately. Peak allocated and reserved bytes come from CUDA allocator measurements, not estimates from nominal bit widths. Allocation peaks are process-local PyTorch measurements; they exclude driver/display allocations and are not an NVML high-water measurement of the whole machine. Per-method `nvidia-smi` snapshots provide machine context, not sub-millisecond peaks.

**TurboQuant currently reconstructs and retains a BF16 cache.** Packed buffers are temporary. `codec_size_forecast_bytes` describes codec representation size, and must not be used as actual retained GPU bytes or as evidence of production memory savings. KVzip/RestoreKV/default RDKV may also retain hidden tokens. The report distinguishes these from physically removed/packed storage. Packed RestoreKV decompresses its retained document during native decoding; throughput includes that cost.

Component hooks add synchronizations and perturb timing. They run only in `profiles/`. Compression can contain reconstruction, so nested component totals must not be added. Paired prefill differences versus full cache provide an inclusive method-overhead comparison; that difference also includes different attention/cache work and is not a pure kernel timer. Neither these probes nor the native Python loop establish a fused production serving speedup.

Capacity at 8K/16K/32K uses actual retained bytes per token (upper observed rate), model allocation, a 32-billion-byte planning budget and a reserve equal to the larger of 2 GB or the observed peak excess. The CSV tests the 2 GB assumption explicitly. This remains an analytical estimate with shared workspace, not measured concurrent sessions or a latency-SLO guarantee; allocator fragmentation and workload variation can reduce usable capacity. Subset measurements do not validate 64K/128K behavior.

Resume manifests cover code, packages, GPU UUID, session, dataset, selected IDs, model/adapter revisions, statistics hash, repeats and mode. Output from different settings is rejected. Out-of-memory records remain visible, quality is zero for those records, and timings are conditional on successful records; such a table is flagged. Unexpected exceptions fail their job instead of silently becoming OOM or valid results.

## Rebuild the analysis on your laptop

From the extracted source, with the results copied locally:

```bash
python members/vedant/serving/analyze.py \
  --results results/vedant_serving_lab/timing \
  --ids harness/subsets/timing_100.json \
  --profiles results/vedant_serving_lab/profiles \
  --output-dir results/vedant_serving_lab/analysis
```

## Original acquisition checklist (now completed)

The recorded RTX 5090 acquisition and independent result audit are complete; see the results link above. Future reruns must still perform preflight/smoke checks on the intended runtime. The measured TriAttention calibration still needs the owner's approval or replacement. No CPU test alone validates GPU fit, CUDA kernels or a serving speedup.

## Current status

The original eight-configuration and five-configuration hybrid sessions are verified. The follow-up A unpack-once suite, separate C ResidualKV acquisition and B measured-capacity retry are all verified. B uses the explicit 90% allocator budget; the earlier failed unrestricted attempts remain historical evidence. TriAttention's older provisional calibration remains labelled; the team explicitly requested no timing rerun. This serving work does not establish the separate task/budget-adaptive objective. Historical runbooks and queue failures are preserved as evidence.
