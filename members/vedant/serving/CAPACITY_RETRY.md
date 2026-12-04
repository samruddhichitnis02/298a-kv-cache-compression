# B-only retry: explicit GPU allocator budget

**Completed and independently verified:** [all ten measured results and limitations](../results/serving_capacity_2026-12-03/README.md). This runbook and intermediate fixes are retained as historical reproduction guidance. No successful acquisition needs rerunning.

A and C are already verified and must not be rerun for this retry. The failed B log built 14 full 8K caches and reached 31.16 GB allocated before `CUDA driver error: device not ready` during the next prefill. This supports a memory-pressure hypothesis; it does not establish the driver root cause or a valid physical capacity result.

The new controller uses the exact original `harness/capacity.py` algorithm through the pinned-asset wrapper. It changes only the acquisition environment: native caching allocator, expandable segments disabled, and `torch.cuda.set_per_process_memory_fraction(0.9)` before model loading. The common 90% budget applies to model, caches and PyTorch workspace for all ten cases. The remaining visible memory is headroom for the driver/display and allocations outside this allocator. The budget is not an NVML-enforced total-process limit. No driver or package is changed.

### First GPU result and nested tokenizer correction

The first budgeted GPU attempt reported full-cache 8K capacity of 12 and SnapKV 8K capacity of 121, both with successful occupancy answers and post-job BF16 recovery. These are terminal-reported results pending raw-return review. Native KVzip then stopped before producing a capacity count: its internal `AutoTokenizer.from_pretrained(model.config.name_or_path)` used an unpinned cache reference. The wrapper now binds that nested base-model tokenizer load to the same prepared model revision with offline loading, as the A timing runner already did. No algorithm, weights or tokenization format changes. A regression enters the real KVzip context and verifies the actual nested load receives the pinned options.

Preserve `results/vedant_capacity_retry_90pct` and its failed evidence. After installing this correction, use a fresh `results/vedant_capacity_retry_tokenizerfix` output directory for the first check and subsequent run. Source fingerprints differ, so the two short successful capacity cases are reacquired rather than copying their manifests into a new source identity. A/C are not rerun. The new final return archive is `results/vedant_capacity_retry_tokenizerfix_RETURN.tgz`.

### RestoreKV device preparation and preservation of four completed cases

The tokenizer-corrected run then reported four successful 8K cases: full=12, SnapKV=121, native KVzip=8 (authored answer skip), packed KVzip=100. RestoreKV failed during its learned-token pass because newly loaded PEFT parameters remained on CPU. The wrapper now performs the same explicit RestoreKV initialization and `model.to(original_device)` as the A timing runner, before the original capacity script captures `model_bytes`. This includes adapter allocation in the model measurement and places all adapter parameters on the intended device. Other presses do not receive that extra preparation.

The latest upstream main and PR #132 were inspected first; see [upstream findings](CAPACITY_UPSTREAM_REVIEW.md). No upstream RestoreKV device fix was present. The original shared capacity algorithm and the 90% allocator/OOM policy are unchanged.

This specific continuation can preserve the four non-RestoreKV cases instead of reacquiring them. Into a new output directory only, `--reuse-completed-from` verifies the exact prior `c8fa442` source-map fingerprint, permits only the two owned wrapper/controller source changes, compares GPU/runtime/assets/data/allocator identities, checks each original raw result and completed job provenance, and copies the bytes unchanged. Original per-case source identities are retained; they are never rewritten to the new source. RestoreKV or failed/censored cases cannot be imported. A receipt and original session/jobs are retained, along with the prior return archive when present. This is a documented mixed-source continuation for an unrelated method's preparation correction, not a claim that all ten methods used identical wrapper bytes.

```bash
python members/vedant/serving/capacity_retry.py --check-only \
  --output-dir results/vedant_capacity_restorefix \
  --reuse-completed-from results/vedant_capacity_retry_tokenizerfix
```

The importer must print that four cases were preserved. It checks the existing full-cache result; current preflight also performs fresh-process BF16 GPU computation. Then run `--run --output-dir results/vedant_capacity_restorefix` to execute only the six missing settings: packed RestoreKV at 8K, followed by the five 16K cases. No A/C or completed capacity setting is rerun. Return `results/vedant_capacity_restorefix_RETURN.tgz` and the new queue log; verify all new GPU results before reporting B complete.

### Explicit capacity entry binding

The next lab traceback failed before adapter preparation, at the original pipeline's unpinned base-config lookup. The module-level pipeline patch had been bypassed in that interpreter. A simple local fresh import still reached the pinned loader, so the precise import-order/platform cause is not established. The correction removes this dependency: execute the original capacity definitions under a non-main module name, bind `pipeline` and `make_press` in the actual `main.__globals__`, and call that unchanged `main` while the bindings are active. No shared source file is edited. Snapshot/tokenizer pinning and RestoreKV device preparation remain in effect.

A new test starts an isolated interpreter, deliberately installs an unpinned Transformers root import, executes the actual shared capacity source and verifies that its main reaches the real Transformers config constructor with the prepared revision and offline flag. No model weights or GPU are needed for that test. This validates entry binding; the new RestoreKV GPU acquisition is still required.

Use a fresh `results/vedant_capacity_bound` directory, carrying forward the same four original non-RestoreKV cases from `results/vedant_capacity_retry_tokenizerfix`. Their original source map is still verified against `c8fa442`; the failed `restorefix` directory is not relabelled or overwritten. Run the first-check import with `--reuse-completed-from`, then the six pending cases with `--run` using the same new directory. The final archive is `results/vedant_capacity_bound_RETURN.tgz`.

PyTorch documents that allocations exceeding this process budget raise allocator OOM. This is a proposed workaround for the lab environment, not a GPU-tested fix yet: driver errors still propagate and stop the queue. A driver failure is never reclassified as OOM. Sources: https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.set_per_process_memory_fraction.html and https://docs.pytorch.org/docs/stable/notes/cuda.html .

## Meaning of the result

Report **measured document-cache occupancy under a 90% PyTorch allocator limit**, with the exact visible bytes and budget from each `.provenance.json`. Do not label it an unrestricted 32 GB maximum or silently replace the earlier analytical forecasts. The same frozen document, token lengths, presses, packing and byte-budget settings are retained. Repeated same-size document caches are not a simultaneous-user latency/SLO load test.

The authored tool stops at actual allocator OOM while building the next cache, then answers from one existing cache while all completed caches remain held. The controller verifies the answer and checks fresh-process BF16 GPU recovery. Mask-only native KVzip retains the authored skipped-answer policy; this remains explicitly labelled, not a passed full-occupancy answer. Hitting `max-sessions` is rejected as a censored count.

## Lab steps

Use the current `vedant-serving` container and project root. Install the pinned source update, then run the offline tests. No new models, tokens or dependencies are required.

```bash
python members/vedant/serving/capacity_retry.py --check-only
```

This runs only full cache at approximately 8K. It needs a fresh `results/vedant_capacity_retry_90pct` directory. A successful result prints `B FIRST CHECK PASSED` after the OOM stop, nonempty full-occupancy answer and fresh-process GPU computation checks. If it fails, send the output; do not launch the remaining nine or alter failed evidence. The source, runtime, hardware identity, assets and fraction are fixed in `session.json`.

Only after that first check passes:

```bash
nohup python -u members/vedant/serving/capacity_retry.py --run > capacity_retry.log 2>&1 < /dev/null &
tail -f capacity_retry.log
```

The remaining nine run serially on the reserved GPU; no A/C/TriAttention run is included. Two file locks prevent overlap with the existing serving runners. A short idle wait between processes handles transient utilization reporting, but persistent GPU use or any failing probe stops the queue. Completed cases are verified on resume; a failed case is not automatically overwritten or retried. Changing the allocator fraction requires a fresh output directory and first check. All methods must keep the same policy for a comparison.

## Collect

On success the controller prints `B QUEUE FINISHED` and writes `results/vedant_capacity_retry_90pct_RETURN.tgz`. Return that archive and `capacity_retry.log`. The archive contains raw outputs, per-case policy/provenance, logs, settings and exact driver sources; no credentials or weights. The previous A/C archives remain unchanged. Even a successful B queue must be independently reviewed before the task or report is marked complete.
