"""Allocator policy and genuine OOM-vs-driver-failure behavior, without a GPU."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capacity_retry as retry
from tools_worker import capacity_memory_policy


def test_retry_uses_native_allocator_and_preserves_offline_policy(monkeypatch):
    monkeypatch.setenv('PYTORCH_ALLOC_CONF', 'backend:cudaMallocAsync')
    monkeypatch.setenv('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    env = retry.environment()
    assert env['PYTORCH_CUDA_ALLOC_CONF'] == 'backend:native,expandable_segments:False'
    assert 'PYTORCH_ALLOC_CONF' not in env
    assert env['HF_HUB_OFFLINE'] == env['TRANSFORMERS_OFFLINE'] == '1'


@pytest.mark.parametrize('fraction', [0, -1, 1, float('nan'), float('inf')])
def test_invalid_allocator_fraction_rejected(fraction):
    with pytest.raises(ValueError):
        capacity_memory_policy(fraction)


def test_allocator_limit_applied_and_explicitly_labelled(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', lambda *a, **kw: calls.append((a, kw)))
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda i: SimpleNamespace(total_memory=10000))
    policy = capacity_memory_policy(.9)
    assert calls == [((.9,), {'device':0})]
    assert policy['allocator_budget_bytes'] == 9000
    assert 'not unrestricted' in policy['scope']


@pytest.mark.parametrize('failure', ['oom', 'driver'])
def test_original_capacity_catches_only_real_oom(monkeypatch, tmp_path, failure):
    import capacity
    count = [0]
    monkeypatch.setattr(capacity, 'pick_device', lambda: 'cuda')
    monkeypatch.setattr(capacity, 'pipeline', lambda *a, **kw: SimpleNamespace(model=object(), tokenizer=object()))
    monkeypatch.setattr(capacity, 'make_press', lambda *a, **kw: None)
    monkeypatch.setattr(capacity, 'document', lambda *a: 'document')
    monkeypatch.setattr(capacity.serve, 'tokenize', lambda *a: {'context_ids':torch.zeros((1,8192),dtype=torch.long), 'questions_ids':[torch.tensor([[1]])]})
    def prefill(*a):
        count[0] += 1
        if count[0] == 6:
            if failure == 'oom':
                raise torch.OutOfMemoryError('allocator budget reached')
            raise RuntimeError('CUDA driver error: device not ready')
        return object(), 8192
    monkeypatch.setattr(capacity.serve, 'prefill', prefill)
    monkeypatch.setattr(capacity.serve, 'attention_layers', lambda m: [])
    monkeypatch.setattr(capacity.serve, 'clear_masks', lambda m: None)
    monkeypatch.setattr(capacity.serve, 'answer', lambda *a: ('A document about science.', {'tokens_per_s':42.}))
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda: 1000 + count[0]*100)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 2000)
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda: None)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda i: 'fixture')
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda i: SimpleNamespace(total_memory=10000))
    monkeypatch.setattr(sys, 'argv', ['capacity.py', '--output-dir', str(tmp_path)])
    if failure == 'driver':
        with pytest.raises(RuntimeError, match='device not ready'):
            capacity.main()
        assert not list(tmp_path.glob('*.json'))
    else:
        capacity.main()
        assert retry.validate(tmp_path, 'full_8192')['sessions'] == 5


@pytest.mark.parametrize('change', [
    {'stopped_by':'max-sessions'}, {'answer_at_full_occupancy':{'ok':False}},
    {'document_tokens':16000}, {'sessions_that_fit':0},
])
def test_gate_rejects_censored_or_unservable_capacity(tmp_path, change):
    result = {'press':'none', 'pack_bits':None, 'sessions_that_fit':10, 'document_tokens':8192,
              'stopped_by':'out of memory while building the next session',
              'answer_at_full_occupancy':{'ok':True, 'answer':'A science document.'}}
    (tmp_path / 'result.json').write_text(json.dumps(result | change))
    with pytest.raises(ValueError):
        retry.validate(tmp_path, 'full_8192')


def test_mask_only_kvzip_answer_skip_is_explicit(tmp_path):
    result = {'sessions_that_fit':10, 'document_tokens':8192,
              'stopped_by':'out of memory while building the next session', 'answer_at_full_occupancy':None}
    (tmp_path / 'result.json').write_text(json.dumps(result))
    assert 'skipped' in retry.validate(tmp_path, 'kvzip_8192')['answer_check']


@pytest.mark.parametrize('driver_failure', [False, True])
def test_check_then_remaining_nine_serial_and_stop_on_driver_failure(monkeypatch, tmp_path, driver_failure):
    monkeypatch.setattr(retry, 'ROOT', tmp_path)
    monkeypatch.setattr(retry.lab, 'preflight', lambda *a: {'fixture':True})
    monkeypatch.setattr(retry.lab, 'assert_idle', lambda: None)
    monkeypatch.setattr(retry.lab, 'gpu_info', lambda: {'gpu_uuid':'fixture'})
    collected = []
    monkeypatch.setattr(retry, 'collect', lambda p: collected.append(p))
    assets = tmp_path / 'assets.json'
    assets.write_text('{}')
    out = tmp_path / 'output'
    commands = []
    def run(command, **kw):
        commands.append(command)
        assert command[command.index('--tool')+1] == 'capacity'
        assert command[command.index('--capacity-memory-fraction')+1] == '0.9'
        assert kw['env']['PYTORCH_CUDA_ALLOC_CONF'] == 'backend:native,expandable_segments:False'
        if driver_failure and len(commands) == 2:
            kw['stdout'].write('RuntimeError: CUDA driver error: device not ready\n')
            return SimpleNamespace(returncode=1)
        def arg(name, default=None):
            return command[command.index(name)+1] if name in command else default
        press, packed = arg('--press'), arg('--pack-bits')
        result = {'press':press, 'pack_bits':int(packed) if packed else None, 'sessions_that_fit':10,
                  'document_tokens':int(arg('--length')), 'stopped_by':'out of memory while building the next session',
                  'answer_at_full_occupancy':None if press == 'kvzip' and not packed else {'ok':True,'answer':'A science document.'}}
        (Path(arg('--output-dir')) / 'result.json').write_text(json.dumps(result))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(retry.subprocess, 'run', run)
    base = ['capacity_retry.py', '--output-dir', str(out), '--assets', str(assets)]
    monkeypatch.setattr(sys, 'argv', base + ['--check-only'])
    retry.main()
    assert len(commands) == 1
    monkeypatch.setattr(sys, 'argv', base + ['--run'])
    if driver_failure:
        with pytest.raises(RuntimeError, match='not counted as OOM'):
            retry.main()
        assert len(commands) == 2
        assert not (out / 'queue_status.json').exists()
    else:
        retry.main()
        assert len(commands) == 10
        status = json.loads((out / 'queue_status.json').read_text())
        assert status['all_jobs_successful'] and len(status['jobs']) == 10
    assert len(collected) == 2


def test_restore_adapter_placed_on_original_device_after_loading():
    from tools_worker import prepare_capacity_press
    from kvpress import RestoreKVPress
    events = []
    class Press(RestoreKVPress):
        def post_init_from_model(self, model):
            events.append('load adapter')
            model.adapter_device = 'cpu'
    class Model:
        device = 'cuda:0'
        def to(self, device):
            events.append(('move', device))
            self.adapter_device = device
            return self
    model, press = Model(), Press()
    assert prepare_capacity_press(press, model) is press
    assert model.adapter_device == 'cuda:0'
    assert events == ['load adapter', ('move', 'cuda:0')]
    assert prepare_capacity_press(None, model) is None
    assert len(events) == 2


def prior_cases(tmp_path, monkeypatch):
    previous, out = tmp_path / 'previous', tmp_path / 'continued'
    previous.mkdir();out.mkdir()
    sources = {'members/vedant/serving/tools_worker.py':'old worker',
               'members/vedant/serving/capacity_retry.py':'old controller', 'harness/capacity.py':'unchanged'}
    monkeypatch.setattr(retry, 'REUSABLE_SOURCES', retry.fingerprint(sources))
    old = {'preflight':{'sources':sources,'gpu_uuid':'fixture'},'memory_fraction':.9,
           'assets':{'model_revision':'pinned'},'allocator':'native','scope':'test'}
    new = json.loads(json.dumps(old))
    new['preflight']['sources'].update({'members/vedant/serving/tools_worker.py':'new worker',
                                      'members/vedant/serving/capacity_retry.py':'new controller'})
    (previous / 'session.json').write_text(json.dumps(old))
    jobs = {'restorekv_pack4_8192':{'passed':False,'error':'CPU adapter'}}
    for name, arguments in retry.capacity_configs()[:4]:
        folder = previous / name;folder.mkdir()
        result = {'press':'none' if name.startswith('full') else 'other','pack_bits':None,
                  'sessions_that_fit':12,'document_tokens':8192,
                  'stopped_by':'out of memory while building the next session',
                  'answer_at_full_occupancy':{'ok':True,'answer':'A science document.'}}
        (folder / 'result.json').write_text(json.dumps(result))
        cp = {'status':'complete','sources':sources,'assets':old['assets'],
              'gpu':{'gpu_uuid':'fixture'},'memory_policy':{'allocator_fraction':.9},
              'command':['/app/harness/capacity.py',*arguments,'--output-dir',str(folder)]}
        (previous / (name + '.provenance.json')).write_text(json.dumps(cp))
        jobs[name] = {'passed':True,'sessions':12,'post_job_gpu_test':{'gpu_uuid':'fixture'}}
    (previous / 'jobs.json').write_text(json.dumps(jobs))
    return previous, out, new


def test_reuse_four_cases_preserves_provenance_and_skips_failed_restore(tmp_path, monkeypatch):
    previous, out, identity = prior_cases(tmp_path, monkeypatch)
    jobs = retry.reuse_completed(previous, out, identity)
    assert set(jobs) == set(retry.REUSABLE_CASES)
    for name in jobs:
        assert (previous / name / 'result.json').read_bytes() == (out / name / 'result.json').read_bytes()
        assert (previous / (name + '.provenance.json')).read_bytes() == (out / (name + '.provenance.json')).read_bytes()
        assert jobs[name]['reused_without_remeasurement']
    assert not (out / 'restorekv_pack4_8192').exists()
    assert json.loads((out / 'prior_jobs.json').read_text())['restorekv_pack4_8192']['passed'] is False


@pytest.mark.parametrize('change', ['policy','gpu','method_source','failed_provenance','unknown_sources'])
def test_reuse_rejects_changed_identity_or_failed_evidence_before_copy(tmp_path, monkeypatch, change):
    previous, out, identity = prior_cases(tmp_path, monkeypatch)
    if change == 'policy':identity['memory_fraction'] = .85
    if change == 'gpu':identity['preflight']['gpu_uuid'] = 'different'
    if change == 'method_source':identity['preflight']['sources']['harness/capacity.py'] = 'different'
    if change == 'unknown_sources':monkeypatch.setattr(retry, 'REUSABLE_SOURCES', 'unknown')
    if change == 'failed_provenance':
        p = previous / 'kvzip_pack4_8192.provenance.json'
        cp = json.loads(p.read_text());cp['status'] = 'failed';p.write_text(json.dumps(cp))
    with pytest.raises(ValueError):retry.reuse_completed(previous, out, identity)
    assert not list(out.iterdir())


def test_actual_capacity_entry_uses_pinned_binding_in_fresh_process():
    # Deliberately give the unchanged source an unpinned root import. The actual
    # entry must use the explicit binding, even in a fresh interpreter where
    # Transformers lazy import order is not prewarmed by other tests.
    script = '''
import json,sys
import torch,kvpress,transformers
from transformers import AutoConfig
from transformers.pipelines import pipeline as original_pipeline
from tools_worker import invoke_capacity,pipeline_options,ROOT,REVISION
class Stop(Exception):pass
captured={}
def config(*a,**kw):
    captured.update(kw)
    raise Stop()
def bypass(*a,**kw):
    raise AssertionError('Unpinned imported pipeline was invoked')
AutoConfig.from_pretrained=config
transformers.pipeline=bypass
torch.cuda.is_available=lambda:False
torch.backends.mps.is_available=lambda:False
sys.argv=['capacity.py','--press','none','--length','8192']
try:
    invoke_capacity(ROOT/'harness/capacity.py',lambda *a,**kw:original_pipeline(*a,**pipeline_options(kw)),lambda *a,**kw:None)
except Stop:
    pass
assert captured['revision']==REVISION and captured['local_files_only'] is True,captured
print('PASS: actual shared capacity main reached pinned config loading; no GPU/weights used.')
'''
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               PYTHONPATH=os.pathsep.join(str(retry.ROOT / name) for name in ('harness','members/vedant/src','members/vedant/serving')))
    result = subprocess.run([sys.executable,'-c',script],cwd=retry.ROOT,env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'PASS: actual shared capacity main' in result.stdout
