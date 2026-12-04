# Requested hybrid timing extension — acquisition complete

**Completed:** [verified results and evidence](../results/serving_hybrids_2026-11-30/README.md). All 15 jobs passed, including packed RDKV; the archive independently verifies. The commands below document reproduction, not a request to rerun.

Same frozen 100 IDs, BF16 model and scorer, one excluded warm-up and three repeats per document. This is a **new session** with its own full-cache anchor; earlier timing results remain unchanged. Never pool the two sessions' absolute latency into one paired table.

The `hybrid` suite runs, in this order:

| Name | Press | Physical post-prefill packing | Budget |
|---|---|---|---|
| full | none | none | none — fresh session anchor |
| kvzip_pack4 | KVzip | 4-bit | 0.1 of full document bytes |
| none_pack4 | none | 4-bit | none; all document tokens retained |
| snapkv_pack2 | SnapKV | 2-bit | 0.1 of full document bytes |
| rdkv_packed | RDKV, ratio 0.9, `measure_packed=True` | team's native codec path | optional |

All questions/answers remain uncompressed. The existing shared budget helper determines eviction for budgeted methods; effective ratios and measured storage are saved. Nominal budget and observed resident memory are separate fields, including metadata. No TriAttention job or calibration argument is used.

The native RDKV packed mode packs and reconstructs during prefill and retains BF16 tensors for serving. We measure that actual implementation, preserve the codec-buffer count separately, and do not describe it as a persistently packed decode cache. Its smoke/profiles time limit is 180 seconds, and full acquisition time limit is 3,600 seconds. It gets no automatic retry. On failure/timeout, partial rows/logs are retained and optional status is explicit; the required four configurations continue. A failed full-cache anchor stops acquisition. `required_jobs_successful` distinguishes completion of the requested required work from `all_jobs_successful`, which also requires optional RDKV success. Analysis still flags missing or partial optional rows rather than manufacturing completion.

## Existing lab container

Install the pinned serving-only update supplied in chat. The updater verifies unchanged shared harness/method source hashes, takes the queue lock, downloads/checks all update files before replacement, and backs up old runner files. No library install or model/data download is needed.

Run from `/app/298a-kv-cache-compression`:

```bash
PYTHONPATH=harness:members/vedant/src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 python -m pytest -q harness/test_serve.py harness/test_tools.py members/vedant/serving/tests/test_serving_audit.py members/vedant/tests
```

After tests pass, launch exactly once:

```bash
nohup bash members/vedant/serving/lab_run.sh \
  --suite hybrid \
  --reuse-assets-from results/vedant_serving_lab/assets.json \
  > serving_hybrids.log 2>&1 < /dev/null &
tail -f serving_hybrids.log
```

The default output is `results/vedant_serving_hybrids`, not the earlier output. It runs short smokes, the successful configurations' full 100-record measurements, separate diagnostic profiles, analysis, and return archiving. The first full 100-record acquisition is `full`. Do not change code/settings after starting this session. A genuinely interrupted same-session resume needs the explicit `--resume-session` flag; changed hardware/time reservation/settings require a fresh output directory and fresh anchor.

Watch per-method progress in `results/vedant_serving_hybrids/timing/<method>.log`. A quiet queue log between START/END lines is normal. After completion, return **both** `results/vedant_serving_hybrids_RETURN.tgz` and `serving_hybrids.log`. Optional RDKV skip/failure must be reported to the team, not silently relabelled as a pass. The returned results have now been independently verified: 500 main rows, 1,500 measured trials, zero OOMs, and identical regenerated analysis. They are being added to the same PR #127 for review; no merge is performed.

To regenerate just this suite's analysis locally:

```bash
python members/vedant/serving/analyze.py --suite hybrid \
  --results results/vedant_serving_hybrids/timing \
  --profiles results/vedant_serving_hybrids/profiles \
  --ids harness/subsets/timing_100.json \
  --output-dir results/vedant_serving_hybrids/analysis
```
