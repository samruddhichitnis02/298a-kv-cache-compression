"""Offline correctness and reporting regressions; no downloads, GPU, or real measurements."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent/'src'))
import common
import engine
import analyze


def tiny():
    torch.manual_seed(13)
    cfg=LlamaConfig(vocab_size=64,hidden_size=128,intermediate_size=256,num_hidden_layers=2,
                    num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=256)
    cfg._attn_implementation='sdpa'
    model=LlamaForCausalLM(cfg).eval()
    model.generation_config.eos_token_id=None
    return model


class Pipe:
    def __init__(self, model):
        self.model=model
        self.tokenizer=SimpleNamespace(model_max_length=256,decode=lambda ids,**kwargs:' '.join(map(str,ids.tolist())))

    def preprocess(self,context,**kwargs):
        return {'context_ids':torch.tensor([[3,4,5,6,7,8,9,10]*12]),
                'questions_ids':[torch.tensor([[11,12,13]])]}


@pytest.mark.parametrize('bits',[None,4,16])
def test_native_tiny_end_to_end_and_cleanup(bits):
    pipe=Pipe(tiny())
    result=engine.trial(pipe,None,'document','question','',4,pack_bits=bits)
    assert result['timing']['new_tokens']==4
    assert result['timing']['tokens_per_s']>0
    assert result['document_resident_bytes']>0
    assert result['peak_gpu_bytes'] is None
    assert all(getattr(m,'masked_key_indices',None) is None for m in engine.serve.attention_layers(pipe.model))
    assert result['timing']['pack_s']==0 if bits is None else result['timing']['pack_s']>0


@pytest.mark.parametrize('method',['snapkv','rdkv','turboquant_mse_3bit'])
def test_real_press_tiny_model(method):
    from run_longbench import make_press
    press=make_press(method,.5)
    pipe=Pipe(tiny())
    result=engine.trial(pipe,press,'document','question','',3)
    assert result['timing']['new_tokens']==3
    assert result['document_resident_bytes']>0
    if method.startswith('turboquant'):
        assert result['document_resident_bytes']>=result['full_document_bytes']
        assert result['codec_size_forecast_bytes']<result['document_resident_bytes']


def test_first_eos_stops_immediately_and_crops_question():
    model=tiny();pipe=Pipe(model)
    cache,length=engine.serve.prefill(pipe,None,pipe.preprocess('x')['context_ids'])
    question=torch.tensor([[11,12,13]])
    with torch.no_grad():
        first=model(input_ids=question,past_key_values=cache,
                    position_ids=torch.arange(length,length+3)[None]).logits[0,-1].argmax().item()
    engine.serve.forget_answer(cache,[length]*2)
    model.generation_config.eos_token_id=[first]
    _,timing=engine.answer(pipe,cache,question,length,5)
    assert timing['new_tokens']==1
    assert timing['tokens_per_s'] is None
    assert all(cache.get_seq_length(i)==length for i in range(2))


def test_decode_failure_crops_and_restores_masks():
    model=tiny();pipe=Pipe(model)
    cache,length=engine.serve.prefill(pipe,None,pipe.preprocess('x')['context_ids'])
    original=model.forward
    def failed(*args,**kwargs):
        original(*args,**kwargs)
        raise RuntimeError('test fault')
    with patch.object(model,'forward',failed),pytest.raises(RuntimeError,match='test fault'):
        engine.answer(pipe,cache,torch.tensor([[11,12]]),length,5)
    assert all(cache.get_seq_length(i)==length for i in range(2))
    with patch.object(engine,'answer',side_effect=RuntimeError('fault')),pytest.raises(RuntimeError):
        engine.trial(pipe,None,'d','q','',3)
    assert all(getattr(m,'masked_key_indices',None) is None for m in engine.serve.attention_layers(model))


def test_storage_views_count_full_allocation_once():
    whole=torch.ones(100)
    assert engine.storage_bytes([whole[:2],whole[7:9]])==400


def test_metadata_counted_in_packed_storage():
    keys=torch.randn(1,2,96,32);kept=torch.ones(2,96,dtype=torch.bool)
    layer=engine.serve.PackedLayer(keys,keys.clone(),kept,bits=4)
    assert engine.storage_bytes(vars(layer))>layer.nbytes()


def test_probe_is_separate_and_restores_after_exception():
    original=engine.serve.PackedLayer.unpack
    with pytest.raises(RuntimeError):
        with engine.OverheadProbe('cpu'):
            assert engine.serve.PackedLayer.unpack is not original
            raise RuntimeError()
    assert engine.serve.PackedLayer.unpack is original
    with engine.OverheadProbe('cpu') as probe:
        pipe=Pipe(tiny())
        engine.trial(pipe,None,'d','q','',3,pack_bits=4,probe=probe)
    assert probe.summary()['decode.packed_unpack']['calls']>0


def test_resume_rejects_changed_code_duplicate_and_orphan(tmp_path):
    path=tmp_path/'out.jsonl';spec={'repeats':3,'code':'a'}
    identity,seen=common.prepare_resume(path,spec,{'one'})
    assert not seen
    path.write_text(json.dumps({'record_id':'one','run_fingerprint':identity,'status':'ok'})+'\n')
    assert common.prepare_resume(path,spec,{'one'})[1]=={'one'}
    with pytest.raises(ValueError,match='changed'):
        common.prepare_resume(path,spec|{'repeats':1},{'one'})
    path.write_text(path.read_text()*2)
    with pytest.raises(ValueError,match='duplicated'):
        common.prepare_resume(path,spec,{'one'})
    orphan=tmp_path/'orphan.jsonl';orphan.write_text('{}\n')
    with pytest.raises(ValueError,match='without a run manifest'):
        common.prepare_resume(orphan,spec,{'one'})


def row(method='full',rid='one'):
    return dict(record_id=rid,protocol=common.PROTOCOL,diagnostic_only=False,status='ok',
        session_id='test-fixture',gpu_uuid='synthetic',model_revision=common.REVISION,dtype='bfloat16',
        timing=dict(repeats=3,prefill_s=1.,pack_s=0.,first_token_s=.1,ttft_s=1.1,decode_s=.2,tokens_per_s=10),
        repeat_predictions_equal=True,prediction='answer',document_resident_bytes=1e9,method_mask_bytes=0,
        context_tokens=8192,full_document_bytes=1e9,peak_gpu_bytes=18e9,model_gpu_bytes=16e9,score=.5,
        codec_size_forecast_bytes=1e8 if method.startswith('turboquant') else None)


def write_runs(folder):
    for method in common.METHODS:
        (folder/(method+'_timing.jsonl')).write_text(json.dumps(row(method))+'\n')


def test_capacity_uses_resident_not_codec():
    r=row('turboquant_mse_3bit')
    estimate=analyze.capacity([r],tokens=8192)
    assert estimate['sessions']==14
    assert estimate['resident_bytes_per_token_upper']==1e9/8192
    r['peak_gpu_bytes']=22e9
    assert analyze.capacity([r],tokens=8192)['fixed_2gb_assumption_supported'] is False


def test_report_complete_and_missing_are_distinct(tmp_path):
    write_runs(tmp_path)
    report=analyze.summarize(tmp_path,['one'],samples=20)
    assert report['status']=='ready_for_review'
    analyze.emit(report,tmp_path/'analysis')
    assert (tmp_path/'analysis/serving_table.csv').is_file()
    (tmp_path/'snapkv_timing.jsonl').unlink()
    assert analyze.summarize(tmp_path,['one'],samples=20)['status']!='ready_for_review'


@pytest.mark.parametrize('change',[{'diagnostic_only':True},{'session_id':'different'},{'dtype':'float16'},
                                   {'repeat_predictions_equal':False},{'status':'oom'}])
def test_bad_or_conditional_results_never_pass_silently(tmp_path,change):
    write_runs(tmp_path)
    (tmp_path/'snapkv_timing.jsonl').write_text(json.dumps(row('snapkv')|change)+'\n')
    try:report=analyze.summarize(tmp_path,['one'],samples=20)
    except ValueError:return
    assert report['status']!='ready_for_review'


def test_paired_difference_identical_and_constant():
    baseline={'one':row()}
    assert analyze.paired_difference([row()],baseline,'prefill_s',samples=20)['ci95_s']==[0.,0.]
    changed=row();changed['timing']['prefill_s']=3.
    assert analyze.paired_difference([changed],baseline,'prefill_s',samples=20)['ci95_s']==[2.,2.]


def test_gpu_preflight_isolates_cuda_context(monkeypatch):
    import lab
    def output(args,**kwargs):
        if '-c' in args:return json.dumps({'name':'NVIDIA GeForce RTX 5090'})
        return 'GPU-test, NVIDIA GeForce RTX 5090, 32607\n'
    monkeypatch.setattr(lab.subprocess,'check_output',output)
    info=lab.gpu_info()
    assert info['gpu_uuid']=='GPU-test'
    assert info['driver_memory_mib']==32607


def test_package_mismatch_stops_without_install(monkeypatch,tmp_path):
    import lab
    monkeypatch.setattr(lab.metadata,'version',lambda name:'0.0')
    with pytest.raises(RuntimeError,match='no pip installs'):
        lab.preflight(tmp_path/'data',tmp_path/'stats')


@pytest.mark.parametrize('failed_method',['snapkv','full',None])
def test_queue_failure_accounting_and_archive(monkeypatch,tmp_path,failed_method):
    import lab
    monkeypatch.setattr(lab,'ROOT',tmp_path)
    monkeypatch.setattr(lab,'preflight',lambda *a:dict(gpu_name='test',gpu_uuid='test'))
    monkeypatch.setattr(lab,'prepare_assets',lambda *a:dict(model_revision='test'))
    monkeypatch.setattr(lab,'assert_idle',lambda:None)
    archives=[]
    monkeypatch.setattr(lab,'archive',lambda p:archives.append(p))
    def fake_run(command,**kwargs):
        if str(lab.HERE/'run.py') not in command:return SimpleNamespace(returncode=0)
        method=command[command.index('--method')+1]
        if method==failed_method:return SimpleNamespace(returncode=1)
        folder=Path(command[command.index('--output-dir')+1])
        (folder/(method+'_timing.jsonl')).write_text('\n'.join(json.dumps({'status':'ok'}) for _ in range(2))+'\n')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(lab.subprocess,'run',fake_run)
    monkeypatch.setattr(sys,'argv',['lab.py','--triattention-stats','test.pt','--stats-label','unit_test',
                                 '--output-dir',str(tmp_path),'--smoke-only'])
    if failed_method=='full':
        with pytest.raises(RuntimeError,match='Baseline smoke failed'):lab.main()
    else:lab.main()
    status=json.loads((tmp_path/'queue_status.json').read_text())
    assert archives==[tmp_path]
    if failed_method=='full':assert status['state']=='stopped' and len(status['jobs'])==1
    else:
        assert len(status['jobs'])==8
        assert status['all_jobs_successful']==(failed_method is None)


def test_bfloat16_tiny_and_reconstruction_probe():
    from run_longbench import make_press
    pipe=Pipe(tiny().to(dtype=torch.bfloat16))
    press=make_press('turboquant_mse_3bit',0)
    with engine.OverheadProbe('cpu') as probe:
        probe.attach_press(press)
        result=engine.trial(pipe,press,'document','question','',3,probe=probe)
    assert result['document_resident_bytes']==result['full_document_bytes']
    assert result['timing']['new_tokens']==3
    assert probe.summary()['prefill.turboquant_reconstruction']['calls']>0
    assert probe.summary()['prefill.compression']['calls']==2


def test_hybrid_suite_exact_request_and_no_calibration():
    suite=common.HYBRID_METHODS
    assert list(suite)==['full','kvzip_pack4','none_pack4','snapkv_pack2','rdkv_packed']
    assert suite['full']==common.METHODS['full']
    assert suite['kvzip_pack4']['pack_bits']==4 and suite['kvzip_pack4']['memory_budget']==.1
    assert suite['none_pack4']['pack_bits']==4 and suite['none_pack4'].get('memory_budget') is None
    assert suite['snapkv_pack2']['pack_bits']==2 and suite['snapkv_pack2']['memory_budget']==.1
    assert suite['rdkv_packed']['optional'] and suite['rdkv_packed']['rdkv_packed']
    assert all(c['press']!='triattention' for c in suite.values())


@pytest.mark.parametrize('method',['none_pack4','snapkv_pack2','rdkv_packed'])
def test_new_hybrid_paths_tiny_bfloat16(method):
    from run import build_press
    config=common.HYBRID_METHODS[method]
    press=build_press(config)
    if method=='rdkv_packed':assert press.measure_packed is True
    pipe=Pipe(tiny().to(dtype=torch.bfloat16))
    options={k:config.get(k) for k in ('pack_bits','memory_budget')}
    result=engine.trial(pipe,press,'document','question','',3,**options)
    assert result['timing']['new_tokens']==3 and result['document_resident_bytes']>0
    assert result['requested_memory_budget']==config.get('memory_budget')
    if config.get('pack_bits'):
        assert result['packed_payload_bytes']>0
        assert result['document_resident_bytes']<result['full_document_bytes']
    if press is not None:assert press.compression_ratio==config['ratio']
    if method=='rdkv_packed':
        assert result['codec_size_forecast_bytes']>0
        assert result['document_resident_bytes']>=result['full_document_bytes']


def test_hybrid_analysis_uses_only_new_session_anchor(tmp_path):
    for method in common.HYBRID_METHODS:
        (tmp_path/(method+'_timing.jsonl')).write_text(json.dumps(row(method))+'\n')
    report=analyze.summarize(tmp_path,['one'],methods=common.HYBRID_METHODS,samples=20)
    assert report['status']=='ready_for_review'
    assert [r['method'] for r in report['table']]==list(common.HYBRID_METHODS)
    r=row('kvzip_pack4');r['session_id']='old_anchor_session'
    (tmp_path/'kvzip_pack4_timing.jsonl').write_text(json.dumps(r)+'\n')
    with pytest.raises(ValueError,match='different GPUs/sessions'):
        analyze.summarize(tmp_path,['one'],methods=common.HYBRID_METHODS,samples=20)


@pytest.mark.parametrize('failure',[None,'optional_smoke','optional_timeout','optional_corrupt','baseline'])
def test_hybrid_queue_anchor_optional_skip_no_triattention(monkeypatch,tmp_path,failure):
    import lab
    subset=tmp_path/'harness/subsets/timing_100.json'
    subset.parent.mkdir(parents=True)
    subset.write_text((common.ROOT/'harness/subsets/timing_100.json').read_text())
    monkeypatch.setattr(lab,'ROOT',tmp_path)
    received=[]
    def preflight(data,stats):
        assert stats is None
        return dict(gpu_name='test',gpu_uuid='test')
    monkeypatch.setattr(lab,'preflight',preflight)
    monkeypatch.setattr(lab,'prepare_assets',lambda *a:dict(model_revision='test'))
    monkeypatch.setattr(lab,'assert_idle',lambda:None)
    monkeypatch.setattr(lab,'archive',lambda p:None)
    monkeypatch.setattr(analyze,'summarize',lambda *a,**k:{'fixture':True})
    monkeypatch.setattr(analyze,'emit',lambda *a,**k:None)
    monkeypatch.setattr(analyze,'emit_profiles',lambda *a,**k:None)
    def fake_run(command,**kwargs):
        if str(lab.HERE/'run.py') not in command:return SimpleNamespace(returncode=0)
        assert '--triattention-stats' not in command
        method=command[command.index('--method')+1]
        assert method!='triattention'
        folder=Path(command[command.index('--output-dir')+1]);stage=folder.name
        received.append((stage,method))
        if method=='full' and stage=='smoke' and failure=='baseline':return SimpleNamespace(returncode=1)
        if method=='rdkv_packed':
            assert kwargs['timeout']==(3600 if stage=='timing' else 180)
            if stage=='smoke' and failure=='optional_smoke':return SimpleNamespace(returncode=1)
            if stage=='timing' and failure=='optional_timeout':raise lab.subprocess.TimeoutExpired(command,3600)
            if stage=='timing' and failure=='optional_corrupt':
                (folder/(method+'_timing.jsonl')).write_text('{partial')
                return SimpleNamespace(returncode=1)
        else:assert kwargs['timeout'] is None
        n=100 if stage=='timing' else 2
        (folder/(method+'_timing.jsonl')).write_text('\n'.join(json.dumps({'status':'ok'}) for _ in range(n))+'\n')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(lab.subprocess,'run',fake_run)
    monkeypatch.setattr(sys,'argv',['lab.py','--suite','hybrid','--output-dir',str(tmp_path)])
    if failure=='baseline':
        with pytest.raises(RuntimeError,match='Baseline smoke failed'):lab.main()
    else:lab.main()
    status=json.loads((tmp_path/'queue_status.json').read_text())
    if failure=='baseline':assert status['state']=='stopped'
    else:
        assert status['required_jobs_successful'] is True
        assert status['all_jobs_successful']==(failure is None)
        assert next(m for stage,m in received if stage=='timing')=='full'
        if failure=='optional_timeout':
            assert status['jobs']['timing/rdkv_packed']['timed_out']
            assert ('profiles','rdkv_packed') not in received
        if failure=='optional_smoke':assert ('timing','rdkv_packed') not in received
        if failure=='optional_corrupt':
            assert status['jobs']['timing/rdkv_packed']['invalid_output']
            assert (tmp_path/'timing/rdkv_packed_timing.invalid.jsonl').read_text()=='{partial'


def test_update_rejects_unexpected_paths_and_changed_shared_code(tmp_path):
    import install_hybrid_update as update
    with pytest.raises(ValueError,match='unexpected path'):
        update.safe_target(tmp_path,'members/vedant/serving/../../outside')
    with pytest.raises(ValueError,match='unexpected path'):
        update.safe_target(tmp_path,'harness/longbench.py')
    f=tmp_path/'harness/serve.py';f.parent.mkdir();f.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Shared acquisition code changed'):
        update.validate_base(tmp_path,{'base_sources':{'harness/serve.py':update.digest(b'old')}})


@pytest.mark.parametrize('corrupt',[False,True])
def test_update_verifies_all_downloads_before_replacing_files(monkeypatch,tmp_path,corrupt):
    import io
    import install_hybrid_update as update
    relative='members/vedant/serving/common.py'
    target=tmp_path/relative;target.parent.mkdir(parents=True);target.write_bytes(b'old runner')
    content=b'new runner'
    manifest={'base_sources':{},'files':{relative:update.digest(content)}}
    def download(url,**kwargs):
        if url.endswith('HYBRID_UPDATE_MANIFEST.json'):return io.BytesIO(json.dumps(manifest).encode())
        return io.BytesIO(b'corrupt' if corrupt else content)
    monkeypatch.setattr(update.urllib.request,'urlopen',download)
    monkeypatch.setattr(sys,'argv',['install_hybrid_update.py','--revision','a'*40,'--root',str(tmp_path)])
    if corrupt:
        with pytest.raises(ValueError,match='checksum mismatch'):update.main()
        assert target.read_bytes()==b'old runner'
    else:
        update.main()
        assert target.read_bytes()==content
        backup=list((tmp_path/'results').rglob('common.py'))
        assert len(backup)==1 and backup[0].read_bytes()==b'old runner'
