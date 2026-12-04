"""Capacity-only retry with an explicit common allocator cap; never reruns A or C."""
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from common import ROOT, fingerprint, sha, write_json
from final_sprint import capacity_configs
from checks import capacity_first
import lab

HERE = Path(__file__).resolve().parent
REUSABLE_SOURCES = '09888f970d40b124287c724988e6753e2053fe48db58591a4d91459be7d39cbb'
REUSABLE_CASES = ('full_8192', 'snapkv_8192', 'kvzip_8192', 'kvzip_pack4_8192')


def environment():
    env = dict(os.environ)
    env.pop('PYTORCH_ALLOC_CONF', None)
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
               PYTORCH_CUDA_ALLOC_CONF='backend:native,expandable_segments:False')
    return env


def validate(folder, name):
    paths = list(Path(folder).glob('*.json'))
    if len(paths) != 1:
        raise ValueError('Expected exactly one measured capacity result')
    result = json.loads(paths[0].read_text())
    if result.get('stopped_by') != 'out of memory while building the next session':
        raise ValueError('Not an OOM-limited count; a max-sessions cap is censored')
    if result.get('sessions_that_fit', 0) < 1:
        raise ValueError('No session fitted')
    length = int(name.rsplit('_', 1)[1])
    if not .9 * length <= result.get('document_tokens', 0) <= 1.1 * length:
        raise ValueError('Unexpected actual document length')
    skip = name.startswith('kvzip_') and 'pack4' not in name
    answer = result.get('answer_at_full_occupancy')
    if not skip and (not answer or answer.get('ok') is not True or not answer.get('answer', '').strip()):
        raise ValueError('Failed to answer while all completed caches remained held')
    if name == 'full_8192':
        capacity_first(result)
    return {'sessions':result['sessions_that_fit'], 'stopped_by':result['stopped_by'],
            'answer_check':'skipped by original mask-only KVzip protocol' if skip else 'passed',
            'raw_result':paths[0].name}


def reuse_completed(previous, out, identity):
    """Carry four unaffected cases across this specific RestoreKV-only correction.

    Original result/provenance bytes and fingerprints are never relabelled.
    Unknown sources, policies, hardware or method cases are rejected.
    """
    previous = Path(previous).resolve()
    old = json.loads((previous / 'session.json').read_text())
    old_sources = old['preflight']['sources']
    new_sources = identity['preflight']['sources']
    if fingerprint(old_sources) != REUSABLE_SOURCES:
        raise ValueError('Only the recorded c8fa442 acquisition may be carried forward')
    allowed = {'members/vedant/serving/tools_worker.py', 'members/vedant/serving/capacity_retry.py'}
    if old_sources.keys() != new_sources.keys() or any(old_sources[n] != new_sources[n] for n in old_sources if n not in allowed):
        raise ValueError('Unexpected inference/source change; refusing reuse')
    def comparable(value):
        return {**value, 'preflight':{k:v for k,v in value['preflight'].items() if k != 'sources'}}
    if comparable(old) != comparable(identity):
        raise ValueError('GPU/runtime/assets/dataset/allocator policy changed; refusing reuse')
    old_jobs = json.loads((previous / 'jobs.json').read_text())
    commands = dict(capacity_configs())
    pending = []
    for name in REUSABLE_CASES:
        job = old_jobs[name]
        if job.get('passed') is not True:
            raise ValueError('An imported case did not pass')
        details = validate(previous / name, name)
        cp = previous / (name + '.provenance.json')
        provenance = json.loads(cp.read_text())
        command = provenance['command']
        if provenance['status'] != 'complete' or provenance['sources'] != old_sources or provenance['assets'] != old['assets']:
            raise ValueError('Prior provenance differs from its source/session identity')
        if provenance['gpu']['gpu_uuid'] != old['preflight']['gpu_uuid'] or job['post_job_gpu_test']['gpu_uuid'] != old['preflight']['gpu_uuid']:
            raise ValueError('Prior GPU identity differs')
        if provenance['memory_policy']['allocator_fraction'] != identity['memory_fraction']:
            raise ValueError('Prior allocator budget differs')
        if command[1:-2] != commands[name] or command[-2] != '--output-dir':
            raise ValueError('Prior method command differs')
        if job['sessions'] != details['sessions']:
            raise ValueError('Prior job count differs from raw JSON')
        pending.append((name, job, details, cp))
    # Validate every input before copying anything. The previous directory stays intact.
    jobs, hashes = {}, {}
    for name, job, details, cp in pending:
        shutil.copytree(previous / name, out / name)
        shutil.copy2(cp, out / cp.name)
        log = previous / (name + '.log')
        if log.exists():
            shutil.copy2(log, out / log.name)
        raw = out / name / details['raw_result']
        hashes[name] = {'result_sha256':sha(raw), 'provenance_sha256':sha(out / cp.name)}
        jobs[name] = {**job, 'reused_without_remeasurement':True,
                      'acquisition_source_commit':'c8fa44218347c6751331564f1b9d87a586508b00'}
    shutil.copy2(previous / 'session.json', out / 'prior_session.json')
    shutil.copy2(previous / 'jobs.json', out / 'prior_jobs.json')
    archive = previous.parent / (previous.name + '_RETURN.tgz')
    if archive.is_file():
        shutil.copy2(archive, out / 'prior_attempt_RETURN.tgz')
    write_json(out / 'reuse_receipt.json', {'prior_directory':str(previous), 'source_fingerprint':REUSABLE_SOURCES,
               'cases':hashes, 'original_provenance_preserved':True,
               'scope':'Only four non-RestoreKV cases reused; RestoreKV device initialization is the sole inference change.'})
    return jobs


def collect(out):
    archive = out.parent / (out.name + '_RETURN.tgz')
    with tarfile.open(archive, 'w:gz') as tar:
        tar.add(out, arcname=out.name)
        for p in HERE.glob('*.py'):
            tar.add(p, arcname='serving_source/' + p.name)
        for name in ('harness/capacity.py', 'harness/serve.py'):
            tar.add(ROOT / name, arcname='shared_source/' + name)
    print('RETURN ARCHIVE:', archive, flush=True)


def wait_idle():
    for attempt in range(11):
        try:
            lab.assert_idle()
            return
        except RuntimeError:
            if attempt == 10:
                raise
            print('Waiting for an idle GPU before the next capacity process...', flush=True)
            time.sleep(3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--run', action='store_true')
    p.add_argument('--memory-fraction', type=float, default=.9)
    p.add_argument('--output-dir', type=Path, default=ROOT / 'results/vedant_capacity_retry_90pct')
    p.add_argument('--assets', type=Path, default=ROOT / 'results/vedant_final_sprint_v3/assets.json')
    p.add_argument('--reuse-completed-from', type=Path)
    args = p.parse_args()
    if not 0 < args.memory_fraction < 1:
        p.error('Use a fraction strictly between 0 and 1')
    locks = [(ROOT / name).open('a') for name in ('.vedant_final_sprint.lock', '.vedant_serving.lock')]
    for lock in locks:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    assets = json.loads(args.assets.read_text())
    identity = {'preflight':lab.preflight(ROOT / 'data/processed_longbench/processed_longbench_dev.jsonl', None),
                'assets':assets, 'memory_fraction':args.memory_fraction,
                'allocator':environment()['PYTORCH_CUDA_ALLOC_CONF'],
                'scope':'measured cache occupancy under explicit process budget, not unrestricted physical maximum'}
    path = out / 'session.json'
    if path.exists() and json.loads(path.read_text()) != identity:
        raise ValueError('Settings/source/runtime changed; use a fresh output directory')
    write_json(path, identity)
    jobs_path = out / 'jobs.json'
    jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else {}
    if args.reuse_completed_from:
        if not args.check_only or jobs or (out / 'reuse_receipt.json').exists():
            raise ValueError('Reuse only into a fresh directory during --check-only')
        jobs = reuse_completed(args.reuse_completed_from, out, identity)
        write_json(jobs_path, jobs)
        print('Preserved four verified non-RestoreKV cases with original provenance.', flush=True)
    cases = capacity_configs()[:1] if args.check_only else capacity_configs()[1:]
    if args.run:
        checked = json.loads((out / 'check.json').read_text())
        if checked['identity'] != identity or not checked['passed']:
            raise ValueError('Run the first check successfully before launching the remaining nine')
    try:
        for name, arguments in cases:
            if name in jobs:
                if jobs[name].get('passed'):
                    validate(out / name, name)
                    print('Already verified:', name, flush=True)
                    continue
                raise ValueError('Previous failure preserved; inspect it before another attempt')
            folder = out / name
            folder.mkdir(exist_ok=False)
            wait_idle()
            command = [sys.executable, '-u', str(HERE / 'tools_worker.py'), '--tool', 'capacity',
                       '--assets', str(args.assets.resolve()), '--provenance', str(out / (name + '.provenance.json')),
                       '--capacity-memory-fraction', str(args.memory_fraction), '--', *arguments,
                       '--output-dir', str(folder)]
            print(lab.utc(), 'START', name, flush=True)
            try:
                with (out / (name + '.log')).open('w') as log:
                    result = subprocess.run(command, cwd=ROOT, env=environment(), stdout=log, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(f'Capacity process exited {result.returncode}; driver errors are not counted as OOM')
                details = validate(folder, name)
                # The supplied tool answered after OOM in its own process; also
                # check that a fresh process can still perform BF16 GPU work.
                recovered = lab.gpu_info()
                jobs[name] = {'passed':True, **details, 'post_job_gpu_test':recovered, 'finished_utc':lab.utc()}
            except Exception as error:
                jobs[name] = {'passed':False, 'error':repr(error), 'finished_utc':lab.utc()}
                write_json(jobs_path, jobs)
                print((out / (name + '.log')).read_text(errors='replace')[-6000:], flush=True)
                raise
            write_json(jobs_path, jobs)
            print(lab.utc(), 'END', name, jobs[name], flush=True)
        if args.check_only:
            write_json(out / 'check.json', {'passed':True, 'identity':identity, 'first_result':jobs['full_8192']})
            print('B FIRST CHECK PASSED. Run --run with these same settings for the remaining nine.', flush=True)
        else:
            assert len(jobs) == 10 and all(v['passed'] for v in jobs.values())
            write_json(out / 'queue_status.json', {'state':'finished', 'all_jobs_successful':True,
                       'settings':identity, 'jobs':jobs, 'finished_utc':lab.utc()})
            print('B QUEUE FINISHED: all ten cases passed under the explicit allocator limit.', flush=True)
    finally:
        collect(out)


if __name__ == '__main__':
    main()
