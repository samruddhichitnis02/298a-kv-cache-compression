# A/B/C GPU work — acquisitions and returned-evidence audits complete

**Current status (December 3):** A and the separate C acquisition passed independent evidence verification. B subsequently completed all ten measured-capacity settings under a common 90% allocator limit, including eight successful occupancy answers and the two explicit native-KVzip skips. See [verified capacity evidence and scope](../results/serving_capacity_2026-12-03/README.md) and [A/C evidence](../results/serving_followup_2026-12-01_02/README.md). No additional GPU acquisition is pending for this requested A/B/C work; team review and merge remain separate. Earlier failed and skipped queue statuses are preserved unchanged as historical evidence.

The remainder is the historical acquisition runbook.

This extension implements the team's request for the Dec 4 point-3 report. It imports **only** these three files, byte-for-byte, from PR #132 commit `ee1dd534897c34cf2e2236513b56ba856b1a5d2c`:

- `harness/serve.py`
- `harness/capacity.py`
- `members/charvee/run_residualkv_timing.py`

`PR132_IMPORTS.json` records their hashes. Other PR #132 changes are not silently included. The updater explicitly permits these three shared-file changes while continuing to verify the remaining shared code. It preserves earlier experiment files and model/package caches, backs up replaced source, and refuses to update a running queue.

## Setup in the existing lab container

Apply the pinned update supplied in chat from `/app/298a-kv-cache-compression`. The existing Torch 2.7.1+cu128, CUDA libraries, Transformers 5.2.0 and kvpress 0.5.5 stay fixed. With the already granted container-install permission, add the dependency named in Charvee's lab guide:

```bash
python -m pip install -c lab_torch_constraints.txt loguru==0.7.3
```

The authors' code uses the lab's already-installed Triton. Do not install a different Torch/Triton or flash-attn to force it to work. Their loader cannot be fully exercised on the local Mac, which has no Triton/CUDA; the actual GPU smoke is authoritative. The vendored DeltaKV source already exists under `members/charvee/DeltaKV`, so no clone, editable install or unrelated requirements file is needed.

Run the offline tests (this includes the new final-sprint tests):

```bash
PYTHONPATH=harness:members/vedant/src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 python -m pytest -q harness/test_serve.py harness/test_tools.py members/vedant/serving/tests members/vedant/tests
```

Prepare once, before measurement:

```bash
python members/vedant/serving/final_sprint.py --prepare-only
```

This validates the GPU/data/runtime, reuses the previous base-model/RestoreKV asset revisions, imports the authors' loader, and downloads the ResidualKV compressor before timing. Its exact revision is saved in `results/vedant_final_sprint/assets.json`. If compressor/model access requires login, use your own Hugging Face token at the hidden prompt; never put it into chat or scripts. A ResidualKV setup failure is saved in `C_setup_error.txt` and reported explicitly; it does not prevent A or B.

## Checks before leaving

Run this in the foreground and send its output:

```bash
python members/vedant/serving/final_sprint.py --check-only
```

These checks run **one at a time**:

1. **A:** all five two-record smokes, including a full-cache anchor. Each new hold-unpacked prediction must match its earlier packed prediction exactly on the same IDs/model/dtype. References come from the existing hybrid smoke outputs and, for packed RestoreKV, the first session. Missing references or changed answers stop A; they are not waived. Expected and observed unpacked-copy byte counts must agree. All five must pass before A acquisition is allowed.
2. **B:** the original `harness/capacity.py --press none --length 8192` command runs alone. It must reach the allocation limit with roughly 10 sessions (acceptance range 5–20), stop with the specified OOM reason and successfully generate a nonempty answer while holding all caches. If this gate fails, the remaining nine capacity commands are skipped and the error/last 30 lines are printed. Do not reset or reinstall CUDA to conceal a recovery failure.
3. **C:** the exact ResidualKV runner with `--limit 2`, into a separate smoke directory, using three repeats. It must produce finite scores/positive TTFT, nonempty predictions, no OOM, and plausible cache shares near the expected 25–30% (gate allows 20–40% variation and records the observed shares). A failed C check prints its last 30 lines and skips C acquisition; A/B remain independent.

Checks end with `PRE-DEPARTURE CHECKS: {'A': ..., 'B': ..., 'C': ...}`. Review failures before leaving. The controller records failure policy in `checks.json`; it never turns a failed part into a pass. All three checks can be run in one serial foreground session. No benchmark jobs run concurrently.

## One unattended queue, A then B then C

After the checks are reviewed:

```bash
nohup python members/vedant/serving/final_sprint.py --run > serving_final_sprint.log 2>&1 < /dev/null &
tail -f serving_final_sprint.log
```

A new checkout/source/runtime/GPU or compressor revision invalidates the saved check identity; use a new output directory and repeat checks. Keep the same GPU reservation and do not change code or packages after the checks.

### A: hold-unpacked timing

The hold suite uses the same frozen 100 records, three repeats and excluded warm-up. It acquires a **new full-cache anchor**, then KVzip/4-bit/0.1 budget, whole-document 4-bit packing without a budget, SnapKV/2-bit/0.1 budget and RestoreKV/4-bit/0.1 budget, all four packed configs with `hold_unpacked=True`. It does not reuse earlier absolute timing values as the anchor. No TriAttention run or calibration is required.

The runner passes `hold_unpacked=True` into `serve.pack_cache`. Rows record `packed['unpacked_bytes']` and the actual held `_awake` storage inspected after the clock stops but **before** crop releases it. The copy is held while answering and dropped afterward. Tables distinguish steady packed document bytes, the unpacked active copy and their sum; question/generated-token storage is additional. This trades active memory for reduced repeated decoding work and must not be described as free speed or identical active-memory demand.

Timing, raw repeats, profiles and the prediction-equivalence gate are under `results/vedant_final_sprint/A_unpack_once`. Smokes already checked in the foreground are verified/skipped on same-session resume; a full 100-record anchor is still acquired first in the actual timing phase.

### B: measured cache occupancy

After A, the queue runs the other nine requested capacity settings: the remaining four 8K cases, then all five 16K cases. All ten share the same requested settings from the team message. The checked 8K full-cache result is preserved rather than rerun. Each capacity invocation gets its own process and GPU lock, raw output directory and pinned-asset/source provenance. Results are in `results/vedant_final_sprint/B_capacity`.

This is measured **document-cache occupancy with one active answer**, not simultaneous multi-user throughput or a latency-SLO load test. The document is repeated and actual token count includes the shared prompt formatting. The provided tool intentionally skips the answer-at-full-occupancy check for un-packed mask-only KVzip; report that as skipped rather than a successful serving check. For all other configurations, inspect `answer_at_full_occupancy` in the returned JSON. Reaching `--max-sessions` would be a censored count, not an OOM-validated maximum. No synthetic or analytically estimated session count substitutes for these outputs.

### C: missing ResidualKV timing

Finally, if its smoke passed, the queue invokes the exact authored runner on all 100 timing IDs, three repeats, with its default output location `results/timing/longbench/`. Smoke rows live separately and are not silently counted as the first two full results. The controller refuses to append to pre-existing full ResidualKV timing rows without review.

The wrapper pins the base model and compressor snapshots, runs measurements offline and records source/runtime provenance; it does not alter the authors' generation code. Their question is fed token by token, so question-to-first-token time is not operationally identical to the shared batched-question path. Their earlier one-pass quality predictions may differ; prompt trailing-space differences for passage tasks are also retained/documented in the provided runner. Preserve these limitations next to any table row.

## Collect at the end

Return **both**:

- `results/vedant_final_sprint_RETURN.tgz`
- `serving_final_sprint.log`

The return archive includes A, the B JSON outputs, checks/status/errors, C's default-location results, exact imported PR #132 sources and the owned serving code. It excludes cached model weights and authentication files. `all_commands_successful` describes command exits; final record/score review is still required, particularly C OOM/empty rows and B full-occupancy answer status. Independent failures are explicit and their logs remain available to send to the method owner. The existing PR stays unmerged; new numbers will only be added after the returned evidence is checked. No new GPU numbers have been produced locally.

## B/C cache-wrapper correction

The first GPU pre-departure check passed A, but B/C failed before model loading. Transformers' lazy `from transformers import pipeline` bypassed a root-module-only patch, and `snapshot_download(local_files_only=True)` requested the entire repository despite preparation intentionally downloading selected model files. The correction patches both public pipeline entry points after kvpress registration and passes the exact prepared file patterns for the base model/compressor. It does not change model weights, methods, prompts or timing equations. Both failures are covered by regression tests; 154 local tests pass. B/C still require successful GPU checks.

Preserve the failed check directory. After applying the correction, create `results/vedant_final_sprint_cachefix` and copy the already prepared `assets.json` from `results/vedant_final_sprint`. Run `--check-only --output-dir results/vedant_final_sprint_cachefix`; this repeats the short A smoke check under the new source fingerprint and retries B/C. No completed 100-record run is repeated. Use that exact same output directory for the subsequent `--run`; its return archive is `results/vedant_final_sprint_cachefix_RETURN.tgz`. Do not edit or relabel the old session manifests.

## Duplicate Hub keyword correction

The second GPU check passed A and C. B exposed a further Transformers 5.2 keyword collision: `local_files_only` was supplied both at pipeline level and through `model_kwargs`. The wrapper now supplies it only at pipeline level. All 155 local tests pass, including a regression through the real pipeline constructor. An additional offline tiny-Llama/kvpress construction check passed. This does not establish GPU capacity results; B must pass its first occupancy check on the lab GPU.

Preserve both earlier check directories. Copy the prepared `assets.json` from `results/vedant_final_sprint_cachefix` to a fresh `results/vedant_final_sprint_v3`, then repeat `--check-only --output-dir results/vedant_final_sprint_v3`. Use the same v3 directory for `--run` only after the checks pass. No model downloads or completed 100-record measurements need repeating.
