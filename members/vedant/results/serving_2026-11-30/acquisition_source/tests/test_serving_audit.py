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
