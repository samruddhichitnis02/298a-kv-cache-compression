"""CPU checks of the requested gates and unpack-once behavior; no GPU results fabricated."""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from test_serving_audit import tiny,Pipe,row
import engine,common,checks


@pytest.mark.parametrize('bits',[2,4,16])
def test_once_predictions_memory_and_calls_match_repeated_unpack(bits):
    pipe=Pipe(tiny().to(torch.bfloat16))
    with engine.OverheadProbe('cpu') as old_probe:
        old=engine.trial(pipe,None,'doc','q','',5,pack_bits=bits,probe=old_probe)
    with engine.OverheadProbe('cpu') as hold_probe:
        held=engine.trial(pipe,None,'doc','q','',5,pack_bits=bits,hold_unpacked=True,probe=hold_probe)
    assert old['prediction']==held['prediction']
    assert old['unpacked_bytes']==old['unpacked_bytes_observed']==0
    assert held['unpacked_bytes']==held['unpacked_bytes_observed']>0
    assert held['document_resident_bytes']==old['document_resident_bytes']
    assert old_probe.summary()['decode.packed_unpack']['calls']==10
    assert hold_probe.summary()['decode.packed_unpack']['calls']==2


def test_awake_copy_released_and_identical_on_second_question():
    pipe=Pipe(tiny());ids=pipe.preprocess('x')
    cache,length=engine.serve.prefill(pipe,None,ids['context_ids'])
    stats=engine.serve.pack_cache(pipe.model,cache,bits=4,hold_unpacked=True)
    first,timing=engine.answer(pipe,cache,ids['questions_ids'][0],length,4)
    assert timing['unpacked_bytes_observed']==stats['unpacked_bytes']
    assert all(layer._awake is None for layer in cache.layers)
    second,_=engine.answer(pipe,cache,ids['questions_ids'][0],length,4)
    assert first==second and all(layer._awake is None for layer in cache.layers)


def test_hold_suite_exactly_five_no_triattention():
    assert list(common.HOLD_METHODS)==['full','kvzip_pack4_hold','none_pack4_hold','snapkv_pack2_hold','restorekv_pack4_hold']
    assert all(c.get('hold_unpacked') for k,c in common.HOLD_METHODS.items() if k!='full')
    assert all(c['press']!='triattention' for c in common.HOLD_METHODS.values())


def test_equivalence_gate_rejects_changed_answer_and_ids(tmp_path):
    old=[row(rid='one'),row(rid='two')]
    new=copy.deepcopy(old)
    a,b=tmp_path/'new.jsonl',tmp_path/'old.jsonl'
    def save():
        a.write_text('\n'.join(map(json.dumps,new))+'\n');b.write_text('\n'.join(map(json.dumps,old))+'\n')
    save();assert checks.equivalent_smoke(a,b)['identical_predictions']==2
    new[0]['prediction']='different';save()
    with pytest.raises(ValueError,match='differs'):checks.equivalent_smoke(a,b)
    new[0]=copy.deepcopy(old[0]);new[0]['record_id']='another';save()
    with pytest.raises(ValueError,match='IDs differ'):checks.equivalent_smoke(a,b)


@pytest.mark.parametrize('change',[{'sessions_that_fit':0},{'stopped_by':'max-sessions'},
                                  {'answer_at_full_occupancy':{'ok':False}}, {'document_tokens':16000}])
def test_capacity_first_gate_rejects_bad_run(change):
    result={'press':'none','pack_bits':None,'sessions_that_fit':10,'document_tokens':8192,
            'stopped_by':'out of memory while building the next session',
            'answer_at_full_occupancy':{'ok':True,'answer':'A document about science.'}}
    assert checks.capacity_first(result)['passed']
    with pytest.raises(ValueError):checks.capacity_first(result|change)


def test_capacity_commands_are_the_requested_ten():
    import final_sprint
    configs=final_sprint.capacity_configs()
    assert len(configs)==10 and len({name for name,_ in configs})==10
    assert configs[0]==('full_8192',['--length','8192','--press','none'])
    assert sum('16384' in args for _,args in configs)==5
    assert all('triattention' not in args for _,args in configs)


@pytest.mark.parametrize('field,value',[('prediction',''),('oom',True),('document_cache_share_measured',.9)])
def test_residual_gate_rejects_failed_smoke(field,value):
    r={'record_id':'a','prediction':'A useful answer.','oom':False,'score':.5,
       'timing':{'ttft_s':1.,'repeats':3},'document_cache_share_measured':.27}
    rows=[r,r|{'record_id':'b'}]
    assert checks.residual_smoke(rows)['passed']
    rows[0]=r|{field:value}
    with pytest.raises(ValueError):checks.residual_smoke(rows)


def test_updater_allows_only_the_three_approved_shared_files(tmp_path):
    import install_hybrid_update as update
    for name in update.SHARED_UPDATES:assert update.safe_target(tmp_path,name)==tmp_path/name
    with pytest.raises(ValueError):update.safe_target(tmp_path,'harness/run_longbench.py')
    f=tmp_path/'harness/serve.py';f.parent.mkdir();f.write_bytes(b'approved')
    m={'base_sources':{'harness/serve.py':update.digest(b'old')},'files':{'harness/serve.py':update.digest(b'approved')}}
    update.validate_base(tmp_path,m)
    f.write_bytes(b'unknown')
    with pytest.raises(ValueError):update.validate_base(tmp_path,m)


@pytest.mark.parametrize('failed',[None,'A','B','C'])
def test_final_queue_checks_then_serial_parts_and_independent_failures(monkeypatch,tmp_path,failed):
    import final_sprint as final
    import lab
    out=tmp_path/'results/final'
    out.mkdir(parents=True)
    assets={'model_revision':common.REVISION,'compressor_repo':final.COMPRESSOR,'compressor_revision':'c'*40}
    (out/'assets.json').write_text(json.dumps(assets))
    monkeypatch.setattr(final,'ROOT',tmp_path)
    monkeypatch.setattr(lab,'preflight',lambda *a:dict(gpu_name='test',gpu_uuid='test'))
    monkeypatch.setattr(lab,'assert_idle',lambda:None)
    monkeypatch.setattr(final,'collect',lambda path:None)
    calls=[]
    def worker(command,**kwargs):
        if str(final.HERE/'lab.py') in command:
            calls.append('A_check' if '--smoke-only' in command else 'A_acquisition')
            return SimpleNamespace(returncode=1 if failed=='A' else 0)
        tool=command[command.index('--tool')+1]
        if tool=='capacity':
            folder=Path(command[command.index('--output-dir')+1]);folder.mkdir(parents=True,exist_ok=True)
            calls.append('B_'+folder.name)
            result={'press':'none','pack_bits':None,'sessions_that_fit':10,'document_tokens':8192,
                    'stopped_by':'out of memory while building the next session',
                    'answer_at_full_occupancy':{'ok':failed!='B','answer':'a valid answer'}}
            (folder/'result.json').write_text(json.dumps(result))
        else:
            smoke='--limit' in command
            calls.append('C_check' if smoke else 'C_acquisition')
            folder=Path(command[command.index('--output-dir')+1]) if smoke else tmp_path/'results/timing/longbench'
            folder.mkdir(parents=True,exist_ok=True)
            r={'record_id':'a','prediction':'answer' if failed!='C' else '', 'oom':False,'score':.5,
               'timing':{'ttft_s':1.,'repeats':3},'document_cache_share_measured':.27}
            (folder/'Llama-3.1-8B-Instruct_residualkv_0.9_timing.jsonl').write_text('\n'.join(map(json.dumps,[r,r|{'record_id':'b'}]))+'\n')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(final.subprocess,'run',worker)
    monkeypatch.setattr(sys,'argv',['final','--check-only','--output-dir',str(out)])
    final.main()
    ready=json.loads((out/'checks.json').read_text())['ready']
    assert ready=={key:key!=failed for key in ('A','B','C')}
    assert calls==['A_check','B_full_8192','C_check']
    calls.clear()
    monkeypatch.setattr(sys,'argv',['final','--run','--output-dir',str(out)])
    final.main()
    if failed!='A':assert calls[0]=='A_acquisition'
    assert 'B_full_8192' not in calls
    assert sum(name.startswith('B_') for name in calls)==(0 if failed=='B' else 9)
    assert ('C_acquisition' in calls)==(failed!='C')
    state=json.loads((out/'queue_status.json').read_text())
    assert state['state']=='finished' and state['all_commands_successful']==(failed is None)


def test_snapshot_selection_matches_the_prepared_cache():
    from tools_worker import snapshot_options,MODEL_PATTERNS,COMPRESSOR_PATTERNS
    assets={'compressor_repo':'owner/compressor','compressor_revision':'c'*40}
    model=snapshot_options(common.MODEL,assets,{})
    assert model=={'revision':common.REVISION,'local_files_only':True,'allow_patterns':MODEL_PATTERNS}
    compressor=snapshot_options('owner/compressor',assets,{})
    assert compressor['revision']=='c'*40 and compressor['allow_patterns']==COMPRESSOR_PATTERNS
    from fnmatch import fnmatch
    assert any(fnmatch('config.json',p) for p in model['allow_patterns'])
    assert any(fnmatch('model-00001-of-00004.safetensors',p) for p in model['allow_patterns'])
    assert not any(fnmatch('LICENSE',p) for p in model['allow_patterns'])
    assert not any(fnmatch('README.md',p) for p in model['allow_patterns'])
    with pytest.raises(ValueError):snapshot_options('unexpected/repo',assets,{})


def test_tools_worker_pins_lazy_pipeline_and_snapshot_imports(monkeypatch,tmp_path):
    import tools_worker as worker
    import transformers
    import transformers.pipelines as pipelines
    import huggingface_hub
    import lab
    model_calls=[];snapshot_calls=[]
    def model(*a,**kw):model_calls.append(kw);return object()
    def snapshot(repo,*a,**kw):snapshot_calls.append((repo,kw));return '/cached/snapshot'
    monkeypatch.setattr(pipelines,'pipeline',model)
    monkeypatch.setattr(huggingface_hub,'snapshot_download',snapshot)
    monkeypatch.setattr(lab,'gpu_info',lambda:dict(gpu_name='fixture',gpu_uuid='fixture'))
    def script(*a,**kw):
        # Use exactly the from-import idiom in the provided scripts, not the
        # patched root attribute, which did not cover the lazy import path.
        from transformers import pipeline
        from huggingface_hub import snapshot_download
        pipeline('kv-press-text-generation',model=common.MODEL,device='cuda')
        snapshot_download(common.MODEL)
        snapshot_download('owner/compressor')
    monkeypatch.setattr(worker.runpy,'run_path',lambda *a,**kw:{'main':script})
    assets=tmp_path/'assets.json'
    assets.write_text(json.dumps({'model_revision':common.REVISION,'compressor_repo':'owner/compressor','compressor_revision':'c'*40}))
    provenance=tmp_path/'provenance.json'
    monkeypatch.setattr(sys,'argv',['worker','--tool','capacity','--assets',str(assets),'--provenance',str(provenance)])
    worker.main()
    assert model_calls[0]['revision']==common.REVISION
    assert model_calls[0]['local_files_only'] is True
    assert 'local_files_only' not in model_calls[0].get('model_kwargs',{})
    assert len(snapshot_calls)==2
    assert all(options['local_files_only'] and options['allow_patterns'] for _,options in snapshot_calls)
    assert json.loads(provenance.read_text())['status']=='complete'


def test_real_transformers_pipeline_reaches_config_without_duplicate_hub_keywords(monkeypatch,tmp_path):
    from tools_worker import pipeline_options
    from transformers.pipelines import pipeline as real_pipeline
    from transformers import AutoConfig
    class ConfigReached(Exception):pass
    captured={}
    def config(path,**kwargs):
        captured.update(kwargs)
        raise ConfigReached()
    # Stop at actual AutoConfig loading, after Transformers has assembled its
    # Hub/model keyword dictionaries. Only filesystem/network access is stubbed.
    monkeypatch.setitem(real_pipeline.__globals__,'cached_file',lambda *a,**kw:None)
    monkeypatch.setattr(AutoConfig,'from_pretrained',config)
    kwargs=pipeline_options({'model':common.MODEL,'config':str(tmp_path),
                             'model_kwargs':{'local_files_only':True}})
    with pytest.raises(ConfigReached):real_pipeline('kv-press-text-generation',**kwargs)
    assert captured['local_files_only'] is True
    assert captured['revision']==common.REVISION


def test_worker_pins_tokenizer_inside_real_kvzip_context(monkeypatch,tmp_path):
    import tools_worker as worker
    import transformers
    import lab
    from kvpress import KVzipPress
    class TokenizerReached(Exception):pass
    calls=[]
    def tokenizer(name,*a,**kw):
        calls.append((name,kw))
        raise TokenizerReached()
    monkeypatch.setattr(transformers.AutoTokenizer,'from_pretrained',tokenizer)
    monkeypatch.setattr(lab,'gpu_info',lambda:{'gpu_name':'fixture','gpu_uuid':'fixture'})
    def script(*a,**kw):
        model=tiny()
        model.config.name_or_path=common.MODEL
        press=KVzipPress(compression_ratio=.9)
        with pytest.raises(TokenizerReached):
            with press(model):
                raise AssertionError('Must reach nested tokenizer load before inference')
    monkeypatch.setattr(worker.runpy,'run_path',lambda *a,**kw:{'main':script})
    assets=tmp_path/'assets.json';assets.write_text(json.dumps({'model_revision':common.REVISION}))
    monkeypatch.setattr(sys,'argv',['worker','--tool','capacity','--assets',str(assets),'--provenance',str(tmp_path/'provenance.json')])
    worker.main()
    assert calls==[(common.MODEL,{'revision':common.REVISION,'local_files_only':True})]


def test_capacity_worker_prepares_restore_adapter_before_returning_press(monkeypatch,tmp_path):
    import tools_worker as worker
    import transformers.pipelines as pipelines
    import run_longbench,lab
    from kvpress import RestoreKVPress
    events=[]
    class Model:
        device='cuda:0'
        adapter_device='cpu'
        def to(self,device):
            events.append(('move',device));self.adapter_device=device;return self
    model=Model()
    def load(self,m):events.append('load adapter');m.adapter_device='cpu'
    monkeypatch.setattr(RestoreKVPress,'post_init_from_model',load)
    monkeypatch.setattr(pipelines,'pipeline',lambda *a,**kw:SimpleNamespace(model=model))
    monkeypatch.setattr(run_longbench,'make_press',lambda *a,**kw:RestoreKVPress())
    monkeypatch.setattr(lab,'gpu_info',lambda:{'gpu_name':'fixture','gpu_uuid':'fixture'})
    def script(*a,**kw):
        from transformers import pipeline
        from run_longbench import make_press
        pipe=pipeline('kv-press-text-generation',model=common.MODEL,device='cuda')
        make_press('restorekv',.9)
        assert pipe.model.adapter_device=='cuda:0'
        assert events==['load adapter',('move','cuda:0')]
    monkeypatch.setattr(worker.runpy,'run_path',lambda *a,**kw:{'main':script})
    assets=tmp_path/'assets.json';assets.write_text(json.dumps({'model_revision':common.REVISION}))
    monkeypatch.setattr(sys,'argv',['worker','--tool','capacity','--assets',str(assets),'--provenance',str(tmp_path/'provenance.json')])
    worker.main()
