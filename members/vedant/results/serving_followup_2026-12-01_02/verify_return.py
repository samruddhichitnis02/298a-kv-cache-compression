"""Recheck returned evidence. Needs the original frozen dev JSONL, never a GPU.

Run from the repository root with the serving/scoring dependencies installed:
  python members/vedant/results/serving_followup_2026-12-01_02/verify_return.py --data PATH
"""
import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / 'members/vedant/serving'), str(ROOT / 'harness')]
from common import DEV_SHA, HOLD_METHODS, REVISION, fingerprint, read_rows, sha
from analyze import summarize, emit_profiles
from checks import equivalent_smoke, residual_smoke
import longbench

COMMIT = '9b6651e4fd43ada27002cd20c89bf11eb02ffaab'


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10), (a, b)


def same_sources(sources):
    for name, expected in sources.items():
        actual = subprocess.check_output(['git', 'show', f'{COMMIT}:{name}'], cwd=ROOT)
        assert hashlib.sha256(actual).hexdigest() == expected, name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    for name, expected in json.loads((HERE / 'EVIDENCE_SHA256.json').read_text()).items():
        assert sha(HERE / name) == expected, name
    assert sha(args.data) == DEV_SHA
    data = {r['record_id']: r for r in read_rows(args.data)}
    ids_file = ROOT / 'harness/subsets/timing_100.json'
    ids = json.loads(ids_file.read_text())
    assert len(ids) == len(set(ids)) == 100
    a = HERE / 'evidence/A_unpack_once'
    status = json.loads((a / 'queue_status.json').read_text())
    assert len(status['jobs']) == 15 and status['all_jobs_successful']
    assert all(v['exit_code'] == 0 and v['all_successful'] for v in status['jobs'].values())
    protected_sources = json.loads((a / 'session.json').read_text())['identity']['sources']
    same_sources(protected_sources)
    for name, expected in protected_sources.items():
        source = HERE / 'acquisition_source' / Path(name).relative_to('members/vedant/serving') if name.startswith('members/vedant/serving/') else HERE / 'approved_pr132_source' / name
        if source.is_file():
            assert sha(source) == expected, name
    identity = set()
    rescored = 0
    for stage in ('smoke', 'timing', 'profiles'):
        for method in HOLD_METHODS:
            path = a / stage / (method + '_timing.jsonl')
            manifest = json.loads(path.with_suffix('.run.json').read_text())
            summary = json.loads(path.with_suffix('.summary.json').read_text())
            spec = manifest['specification']
            rows = read_rows(path)
            assert manifest['fingerprint'] == fingerprint(spec)
            assert spec['sources'] == protected_sources
            assert spec['configuration'] == HOLD_METHODS[method]
            assert spec['data_sha256'] == DEV_SHA and spec['subset_sha256'] == sha(ids_file)
            assert spec['revision'] == REVISION and spec['method'] == method
            assert len(rows) == len({r['record_id'] for r in rows}) == (100 if stage == 'timing' else 2)
            assert set(spec['record_ids']) == {r['record_id'] for r in rows}
            assert stage != 'timing' or set(spec['record_ids']) == set(ids)
            assert summary['status'] == 'complete' and summary['records'] == len(rows) and summary['oom'] == 0
            assert summary['specification'] == spec and summary['run_fingerprint'] == manifest['fingerprint']
            repeats = 1 if stage == 'smoke' else 3
            for r in rows:
                assert r['run_fingerprint'] == manifest['fingerprint']
                assert r['status'] == 'ok' and not r['oom'] and r['prediction'].strip()
                assert r['dtype'] == 'bfloat16' and r['model_revision'] == REVISION
                assert r['diagnostic_only'] == (stage == 'profiles')
                assert r['repeat_predictions_equal']
                assert r['timing']['repeats'] == len(r['repeat_timings']) == len(r['repeat_memory']) == repeats
                identity.add((r['session_id'], r['gpu_uuid'], r['model_revision'], r['dtype']))
                for k in r['repeat_timings'][0]:
                    values = [t[k] for t in r['repeat_timings'] if t[k] is not None]
                    if values:
                        close(r['timing'][k], statistics.median(values))
                    else:
                        assert r['timing'][k] is None
                for t in r['repeat_timings']:
                    close(t['ttft_s'], t['prefill_s'] + t['pack_s'] + t['first_token_s'])
                for k in ('document_resident_bytes', 'method_mask_bytes', 'unpacked_bytes', 'unpacked_bytes_observed', 'peak_gpu_bytes'):
                    assert r[k] == max(t[k] for t in r['repeat_memory'])
                assert r['unpacked_bytes'] == r['unpacked_bytes_observed']
                assert (r['unpacked_bytes'] > 0) == (method != 'full')
                original = data[r['record_id']]
                close(r['score'], longbench.score(original['task'], r['prediction'], original['answers'], original['all_classes']))
                rescored += 1
    assert len(identity) == 1
    computed = summarize(a / 'timing', ids, methods=HOLD_METHODS)
    assert computed == json.loads((a / 'analysis/serving_analysis.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        emit_profiles(a / 'profiles', tmp, methods=HOLD_METHODS)
        assert json.loads((Path(tmp) / 'overhead_diagnostics.json').read_text()) == json.loads((a / 'analysis/overhead_diagnostics.json').read_text())
    comparisons = {}
    for method in HOLD_METHODS:
        previous = 'serving_2026-11-30' if method == 'restorekv_pack4_hold' else 'serving_hybrids_2026-11-30'
        old_method = method.removesuffix('_hold')
        previous_root = ROOT / 'members/vedant/results' / previous / 'evidence'
        equivalent_smoke(a / 'smoke' / (method + '_timing.jsonl'), previous_root / 'smoke' / (old_method + '_timing.jsonl'))
        old = {r['record_id']: r for r in read_rows(previous_root / 'timing' / (old_method + '_timing.jsonl'))}
        new = read_rows(a / 'timing' / (method + '_timing.jsonl'))
        comparisons[method] = sum(r['prediction'] == old[r['record_id']]['prediction'] for r in new)
        assert comparisons[method] == 100
    cfile = next((HERE / 'residualkv').glob('*.jsonl'))
    for p in (HERE / 'residualkv').iterdir():
        assert sha(p) == sha(ROOT / 'results/timing/longbench' / p.name)
    c = read_rows(cfile)
    cs = json.loads(cfile.with_suffix('.summary.json').read_text())
    cp = json.loads((HERE / 'evidence/C_full.provenance.json').read_text())
    same_sources(cp['sources'])
    assert cp['sources'] == protected_sources and cp['status'] == 'complete'
    assert cp['assets']['model_revision'] == REVISION
    assert cp['source_sha256'] == protected_sources['members/charvee/run_residualkv_timing.py']
    assert cp['command'][1:] == ['--repeats', '3']
    assert cp['gpu']['gpu_uuid'] == next(iter(identity))[1]
    assert len(c) == len({r['record_id'] for r in c}) == cs['n_records'] == 100
    assert {r['record_id'] for r in c} == set(ids)
    for r in c:
        assert not r['oom'] and r['prediction'].strip() and r['timing']['repeats'] == 3
        assert r['question_fed_token_by_token'] is True
        assert all(math.isfinite(r['timing'][k]) and r['timing'][k] >= 0 for k in ('prefill_s','first_token_s','ttft_s','decode_s'))
        original = data[r['record_id']]
        close(r['score'], longbench.score(original['task'], r['prediction'], original['answers'], original['all_classes']))
    assert cs['oom'] == 0
    close(cs['score_record_mean'], round(100 * statistics.mean(r['score'] for r in c), 2))
    for k in ('prefill_s','ttft_s','tokens_per_s'):
        close(cs[k], round(statistics.mean(r['timing'][k] for r in c if r['timing'][k] is not None), 4))
    close(cs['document_cache_share_measured'], round(statistics.mean(r['document_cache_share_measured'] for r in c), 4))
    close(cs['peak_gpu_gb'], max(r['peak_gpu_gb'] for r in c))
    old_c = {r['record_id']: r for r in read_rows(ROOT / 'results/residualkv/longbench' / cfile.name.replace('_timing',''))}
    assert sum(r['prediction'] == old_c[r['record_id']]['prediction'] for r in c) == cs['against_one_pass_run']['identical_predictions']
    smoke_c = next((HERE / 'evidence/C_smoke_retry').glob('*.jsonl'))
    residual_smoke(read_rows(smoke_c))
    failures = (HERE / 'evidence/B_check.log').read_text(errors='replace')
    assert 'CUDA driver error: device not ready' in failures
    assert not list((HERE / 'evidence/B_capacity').rglob('*.json'))
    # Scan exact evidence/source bytes for credential literals, not token labels.
    for p in HERE.rglob('*'):
        if p.is_file() and p.suffix not in ('.png','.tgz'):
            assert not re.search(rb'\bhf_[A-Za-z0-9]{20,}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b', p.read_bytes()), p
    report = {
        'A': {'status':'verified', 'jobs':15, 'timing_records':500, 'measured_repeats':1500,
              'smoke_records':10, 'profile_records':10, 'oom':0,
              'all_predictions_identical_to_prior_packed_runs':comparisons,
              'raw_repeat_medians_and_memory_maxima_verified':True,
              'held_unpacked_bytes_equal_observed_storage':True,
              'recomputed_analysis_and_profiles_match':True},
        'C': {'status':'verified', 'records':100, 'repeats_reported_per_record':3, 'oom':0,
              'summary_recomputed_from_rows':True,
              'same_physical_gpu_as_A':True, 'same_session_as_A':False,
              'raw_individual_repeat_timings_retained':False,
              'identical_to_earlier_one_pass_predictions':cs['against_one_pass_run']['identical_predictions'],
              'cache_share_over_100_percent_records':[r['record_id'] for r in c if r['document_cache_share_measured']>1]},
        'B': {'status':'blocked', 'measured_capacity_results':0,
              'reason':'Repeated CUDA driver error: device not ready; earlier import/cache errors were fixed. No session capacity is claimed.'},
        'independently_rescored_predictions':rescored+len(c),
        'protected_source_files_verified':len(protected_sources), 'source_commit':COMMIT,
        'credential_literal_scan_passed':True,
        'scope':'Timing subset only. No pooled-session speedups, new 800-record quality result, or measured user capacity.'}
    print(json.dumps(report, indent=2))
    (HERE / 'archive_verification.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
