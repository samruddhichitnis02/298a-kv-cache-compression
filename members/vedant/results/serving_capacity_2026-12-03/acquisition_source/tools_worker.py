"""Run the exact imported capacity/ResidualKV scripts with pinned cached assets and provenance."""
import argparse
import json
import runpy
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from common import ROOT, MODEL, REVISION, sha, source_hashes, write_json


MODEL_PATTERNS=['*.json','*.safetensors','*.model','*.tiktoken','tokenizer*','special_tokens*']
COMPRESSOR_PATTERNS=['*.json','*.safetensors']


def snapshot_options(repo,assets,kwargs):
    if repo==MODEL:
        revision=REVISION
        patterns=MODEL_PATTERNS
    elif repo==assets.get('compressor_repo'):
        revision=assets['compressor_revision']
        patterns=COMPRESSOR_PATTERNS
    else:raise ValueError('Unexpected model download requested by acquisition tool: '+str(repo))
    # HF 1.33 checks cache completeness against the requested file selection.
    # Match prepare-only rather than demanding README/license/original-format files.
    return {**kwargs,'revision':revision,'local_files_only':True,'allow_patterns':patterns}


def pipeline_options(kwargs):
    if kwargs.get('model')!=MODEL:raise ValueError('Capacity tool requested a different model')
    result={**kwargs,'revision':REVISION,'local_files_only':True}
    # Transformers 5.2 adds this Hub argument itself. Passing it again via
    # model_kwargs duplicates it at AutoConfig.from_pretrained.
    model_kwargs=dict(result.get('model_kwargs',{}))
    model_kwargs.pop('local_files_only',None)
    if model_kwargs:result['model_kwargs']=model_kwargs
    else:result.pop('model_kwargs',None)
    return result


def capacity_memory_policy(fraction):
    """An explicit allocator budget; never describe its limit as physical GPU capacity."""
    if not 0 < fraction < 1:
        raise ValueError('Capacity retry memory fraction must be strictly between 0 and 1')
    import torch
    torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    return {'allocator_fraction':fraction,
            'visible_device_bytes':torch.cuda.get_device_properties(0).total_memory,
            'allocator_budget_bytes':int(torch.cuda.get_device_properties(0).total_memory*fraction),
            'scope':'measured cache occupancy under an explicit process allocator limit; not unrestricted physical GPU maximum'}


def prepare_capacity_press(press, model):
    from kvpress import RestoreKVPress
    if isinstance(press, RestoreKVPress):
        device = model.device
        press.post_init_from_model(model)
        # Match the audited A runner: PEFT may insert CPU adapter parameters.
        # Do this before capacity.py captures model_bytes, not on each cache.
        model.to(device)
    return press


def invoke_capacity(target, pipeline, make_press):
    # Execute the unchanged definitions, then bind the acquisition dependencies
    # in the actual main() globals. A lazy Transformers from-import must not be
    # able to bypass the pinned pipeline or RestoreKV preparation.
    namespace=runpy.run_path(str(target),run_name='__capacity_acquisition__')
    entry=namespace['main']
    with patch.dict(entry.__globals__,pipeline=pipeline,make_press=make_press):
        return entry()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tool',choices=['capacity','residual'],required=True)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--provenance',type=Path,required=True)
    p.add_argument('--capacity-memory-fraction',type=float)
    p.add_argument('arguments',nargs=argparse.REMAINDER)
    args=p.parse_args();rest=args.arguments
    if args.capacity_memory_fraction is not None and args.tool!='capacity':
        p.error('--capacity-memory-fraction only applies to capacity')
    if rest[:1]==['--']:rest=rest[1:]
    assets=json.loads(args.assets.read_text())
    if assets['model_revision']!=REVISION:raise ValueError('Unexpected base-model revision')
    import torch
    import transformers
    import transformers.pipelines as transformers_pipelines
    import kvpress  # finish lazy imports/registration before patching both pipeline entry points
    import huggingface_hub
    from lab import gpu_info
    info=gpu_info()
    target=ROOT/('harness/capacity.py' if args.tool=='capacity' else 'members/charvee/run_residualkv_timing.py')
    metadata={'tool':args.tool,'command':[str(target),*rest],'gpu':info,'assets':assets,
              'source_sha256':sha(target),'sources':source_hashes(),'status':'running'}
    if args.capacity_memory_fraction is not None:
        metadata['memory_policy']=capacity_memory_policy(args.capacity_memory_fraction)
    write_json(args.provenance,metadata)
    original_snapshot=huggingface_hub.snapshot_download
    original_pipeline=transformers_pipelines.pipeline
    original_tokenizer=transformers.AutoTokenizer.from_pretrained
    sys.path.insert(0,str(ROOT/'harness'))
    import run_longbench
    original_make_press=run_longbench.make_press
    loaded_pipeline={}
    def snapshot(repo,*a,**kw):
        return original_snapshot(repo,*a,**snapshot_options(repo,assets,kw))
    def pipeline(*a,**kw):
        value=original_pipeline(*a,**pipeline_options(kw))
        loaded_pipeline['value']=value
        return value
    def make_press(*a,**kw):
        press=original_make_press(*a,**kw)
        return prepare_capacity_press(press,loaded_pipeline['value'].model)
    def tokenizer(name,*a,**kw):
        # KVzip reloads its tokenizer by model.config.name_or_path inside its
        # context manager. Bind that nested load just as the timing runner does.
        if str(name)==MODEL:
            kw.update(revision=REVISION,local_files_only=True)
        return original_tokenizer(name,*a,**kw)
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(huggingface_hub,'snapshot_download',snapshot))
            stack.enter_context(patch.object(transformers,'pipeline',pipeline))
            # Transformers' lazy `from transformers import pipeline` can resolve
            # through this submodule, bypassing a root-only patch.
            stack.enter_context(patch.object(transformers_pipelines,'pipeline',pipeline))
            stack.enter_context(patch.object(transformers.AutoTokenizer,'from_pretrained',tokenizer))
            if args.tool=='capacity':
                stack.enter_context(patch.object(run_longbench,'make_press',make_press))
            stack.enter_context(patch.object(sys,'argv',[str(target),*rest]))
            sys.path.insert(0,str(ROOT/'harness'));sys.path.insert(0,str(ROOT/'members/charvee'))
            if args.tool=='capacity':
                invoke_capacity(target,pipeline,make_press)
            else:
                runpy.run_path(str(target),run_name='__main__')
        metadata['status']='complete'
    except BaseException as error:
        metadata.update(status='failed',error=repr(error))
        raise
    finally:
        write_json(args.provenance,metadata)


if __name__=='__main__':main()
