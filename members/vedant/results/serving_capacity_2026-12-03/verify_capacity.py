"""Audit B's returned capacity evidence with the standard library; no GPU required."""
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / 'members/vedant/serving'))
from common import DEV_SHA, REVISION, fingerprint, sha
from capacity_retry import capacity_configs, validate, REUSABLE_SOURCES, REUSABLE_CASES

OLD = 'c8fa44218347c6751331564f1b9d87a586508b00'
NEW = 'aa09030be2c0136e4a8638ce4b3f520c415cb224'
FORBIDDEN = re.compile(rb'\bhf_[A-Za-z0-9]{20,}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b')


def known_sources(sources, commit):
    for name, expected in sources.items():
        contents = subprocess.check_output(['git', 'show', f'{commit}:{name}'], cwd=ROOT)
        assert hashlib.sha256(contents).hexdigest() == expected, (commit, name)


def main():
    for name, expected in json.loads((HERE / 'EVIDENCE_SHA256.json').read_text()).items():
        assert sha(HERE / name) == expected, name
    evidence = HERE / 'evidence'
    identity = json.loads((evidence / 'session.json').read_text())
    old = json.loads((evidence / 'prior_session.json').read_text())
    q = json.loads((evidence / 'queue_status.json').read_text())
    jobs = json.loads((evidence / 'jobs.json').read_text())
    receipt = json.loads((evidence / 'reuse_receipt.json').read_text())
    checked = json.loads((evidence / 'check.json').read_text())
    assert q['state'] == 'finished' and q['all_jobs_successful']
    assert q['jobs'] == jobs and q['settings'] == identity
    assert checked['passed'] and checked['identity'] == identity
    assert identity['memory_fraction'] == .9
    assert identity['allocator'] == 'backend:native,expandable_segments:False'
    assert identity['preflight']['data_sha256'] == DEV_SHA
    assert identity['assets']['model_revision'] == REVISION
    assert identity['preflight']['runtime']['torch'] == '2.7.1+cu128'
    assert identity['preflight']['runtime']['transformers'] == '5.2.0'
    assert identity['preflight']['runtime']['kvpress'] == '0.5.5'
    sources, prior = identity['preflight']['sources'], old['preflight']['sources']
    known_sources(sources, NEW)
    known_sources(prior, OLD)
    assert fingerprint(prior) == REUSABLE_SOURCES == receipt['source_fingerprint']
    assert sources.keys() == prior.keys()
    allowed = {'members/vedant/serving/tools_worker.py', 'members/vedant/serving/capacity_retry.py'}
    assert all(prior[n] == sources[n] for n in prior if n not in allowed)
    def comparable(v):
        return {**v, 'preflight':{k:v for k,v in v['preflight'].items() if k != 'sources'}}
    assert comparable(identity) == comparable(old)
    assert receipt['original_provenance_preserved']
    assert set(receipt['cases']) == set(REUSABLE_CASES)
    for folder, prefix in [('acquisition_source','members/vedant/serving/'), ('shared_source','')]:
        for p in (HERE / folder).rglob('*.py'):
            name = prefix + str(p.relative_to(HERE / folder))
            assert sha(p) == sources[name]
    table, policies, imported = [], set(), set()
    with tarfile.open(evidence / 'prior_attempt_RETURN.tgz') as archive:
        prefix = 'vedant_capacity_retry_tokenizerfix/'
        for name, arguments in capacity_configs():
            assert name in jobs and jobs[name]['passed']
            details = validate(evidence / name, name)
            rawfile = evidence / name / details['raw_result']
            cpfile = evidence / (name + '.provenance.json')
            r, cp = json.loads(rawfile.read_text()), json.loads(cpfile.read_text())
            reused = name in REUSABLE_CASES
            assert jobs[name].get('reused_without_remeasurement', False) == reused
            assert cp['status'] == 'complete'
            assert cp['tool'] == 'capacity'
            assert cp['sources'] == (prior if reused else sources)
            assert cp['source_sha256'] == sources['harness/capacity.py']
            assert cp['assets'] == identity['assets']
            assert cp['gpu']['gpu_uuid'] == jobs[name]['post_job_gpu_test']['gpu_uuid'] == identity['preflight']['gpu_uuid']
            assert cp['command'][1:-2] == arguments and cp['command'][-2] == '--output-dir'
            policy = cp['memory_policy']
            assert policy['allocator_fraction'] == .9
            assert policy['allocator_budget_bytes'] == int(policy['visible_device_bytes'] * .9)
            policies.add((policy['allocator_fraction'],policy['visible_device_bytes'],policy['allocator_budget_bytes']))
            assert math.isclose(r['gpu_total_gb'], policy['visible_device_bytes']/1e9, abs_tol=.00006)
            n = r['sessions_that_fit']
            assert isinstance(n, int) and not isinstance(n, bool) and n == jobs[name]['sessions'] == details['sessions']
            assert len(r['steps']) == n
            assert [s['sessions'] for s in r['steps']] == list(range(1,n+1))
            assert r['model'] == identity['assets']['model']
            press = arguments[arguments.index('--press')+1]
            bits = int(arguments[arguments.index('--pack-bits')+1]) if '--pack-bits' in arguments else None
            budget = float(arguments[arguments.index('--memory-budget')+1]) if '--memory-budget' in arguments else None
            assert r['press'] == press and r['pack_bits'] == bits and r['memory_budget'] == budget
            assert 0 <= r['compression_ratio'] < 1
            if '--compression-ratio' in arguments:
                assert math.isclose(r['compression_ratio'], .9)
            for step in r['steps']:
                assert math.isfinite(step['allocated_gb']) and step['allocated_gb'] > r['model_gb']
                assert step['allocated_gb'] <= step['peak_while_building_gb'] <= policy['allocator_budget_bytes']/1e9 + .0001
            assert all(b['allocated_gb'] >= a['allocated_gb']-.0001 for a,b in zip(r['steps'],r['steps'][1:]))
            assert math.isclose(r['gb_per_session'], (r['steps'][-1]['allocated_gb']-r['model_gb'])/n, abs_tol=.00011)
            if press == 'kvzip' and bits is None:
                assert r['answer_at_full_occupancy'] is None and 'skipped' in jobs[name]['answer_check']
            else:
                assert jobs[name]['answer_check'] == 'passed'
                assert r['answer_at_full_occupancy']['ok'] and r['answer_at_full_occupancy']['answer'].strip()
            if reused:
                imported.add(name)
                hashes = receipt['cases'][name]
                assert sha(rawfile) == hashes['result_sha256'] and sha(cpfile) == hashes['provenance_sha256']
                for p, member in [(rawfile,prefix+name+'/'+rawfile.name), (cpfile,prefix+cpfile.name)]:
                    assert archive.extractfile(member).read() == p.read_bytes()
            table.append({'case':name, 'nominal_tokens':int(name.rsplit('_',1)[1]),
                          'actual_document_tokens':r['document_tokens'], 'press':press, 'pack_bits':bits,
                          'memory_budget':budget, 'sessions':n, 'allocator_fraction':.9,
                          'answer_check':jobs[name]['answer_check'], 'post_job_gpu_check':'passed',
                          'model_gb':r['model_gb'], 'last_allocated_gb':r['steps'][-1]['allocated_gb'],
                          'source_commit':OLD if reused else NEW, 'reused_unchanged':reused})
        # No credentials/models in nested prior evidence; never execute its source.
        for m in archive.getmembers():
            if m.isfile():
                assert not FORBIDDEN.search(archive.extractfile(m).read()), m.name
    assert len(jobs) == len(table) == 10 and imported == set(REUSABLE_CASES) and len(policies) == 1
    with (HERE / 'capacity_table.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out,fieldnames=list(table[0]),lineterminator='\n');writer.writeheader();writer.writerows(table)
    for p in HERE.rglob('*'):
        if p.is_file() and p.suffix != '.tgz':
            assert p.suffix not in ('.safetensors','.pt','.pth','.bin')
            assert not FORBIDDEN.search(p.read_bytes()), p
    summary = {'status':'verified', 'cases':10, 'oom_limited_counts':10, 'occupancy_answers_passed':8,
               'occupancy_answers_explicitly_skipped':2, 'all_post_job_gpu_tests_passed':True,
               'four_reused_cases_match_original_nested_archive_bytes':True,
               'source_commits':{'original_four':OLD,'remaining_six':NEW}, 'protected_source_files_per_version':len(sources),
               'allocator_fraction':.9, 'visible_device_bytes':next(iter(policies))[1],
               'allocator_budget_bytes':next(iter(policies))[2], 'total_completed_cache_builds':sum(r['sessions'] for r in table),
               'actual_lengths':sorted({r['actual_document_tokens'] for r in table}), 'table':table,
               'credential_literal_scan_passed':True,
               'scope':'Measured occupancy under a common allocator cap for repeated copies of one document, with one active answer. Not unrestricted physical maximum, simultaneous-user throughput or an SLO test.'}
    (HERE / 'archive_verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k != 'table'},indent=2))


if __name__ == '__main__':
    main()
