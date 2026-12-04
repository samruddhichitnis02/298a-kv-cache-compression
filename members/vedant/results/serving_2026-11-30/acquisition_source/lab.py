"""No-install lab controller. Downloads assets first, then measures offline, one process at a time."""
from __future__ import annotations
import argparse
import fcntl
import importlib.metadata as metadata
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from common import ROOT, MODEL, REVISION, METHODS, select_records, sha, source_hashes, write_json

HERE = Path(__file__).resolve().parent
ADAPTER = 'higokri/RestoreKV-Llama-3.1-8B-Instruct'
REQUIRED = {'transformers':'5.2.0', 'kvpress':'0.5.5', 'tokenizers':'0.22.2'}


def utc():
    return datetime.now(timezone.utc).isoformat()


def gpu_info():
    # Isolate CUDA initialization: the controller must not retain its own GPU context.
    code = "import torch,json; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); x=torch.ones((64,64),device='cuda',dtype=torch.bfloat16); assert torch.isfinite(x@x).all(); print(json.dumps({'name':torch.cuda.get_device_name(0)}))"
    name = json.loads(subprocess.check_output([sys.executable,'-c',code],text=True))['name']
    if '5090' not in name:
        raise RuntimeError(f'Expected the lab RTX 5090, found {name}')
    raw = subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total','--format=csv,noheader,nounits'],text=True)
    entries = [line.split(',') for line in raw.strip().splitlines()]
    if len(entries) != 1:
        raise RuntimeError('Protocol expects exactly one visible GPU')
    # Driver UUID, not CUDA device index, identifies the physical card.
    return {'gpu_name':name,'gpu_uuid':entries[0][0].strip(), 'driver_memory_mib':float(entries[0][2])}


def assert_idle():
    raw = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True)
    processes = [line.strip() for line in raw.splitlines() if line.strip() and 'No running' not in line]
    # On WSL the process list can be incomplete. Also record utilization and ask
    # the operator to reserve the machine; this check cannot prove exclusivity.
    other = [line for line in processes if not line.startswith(str(os.getpid())+',')]
    if other:
        raise RuntimeError('GPU compute processes already present: '+ '; '.join(other))
    utilization = subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    if int(utilization) > 10:
        raise RuntimeError('GPU utilization exceeds 10% before the run; wait for an idle GPU')


def preflight(data, stats):
    for name, expected in REQUIRED.items():
        found = metadata.version(name)
        if found != expected:
            raise RuntimeError(f'{name}: expected {expected}, found {found}. Use the supplied lab image; no pip installs.')
    import torch, transformers, kvpress, peft, safetensors, rapidfuzz, rouge
    import engine
    sys.path.insert(0,str(ROOT/'harness'))
    from run_longbench import make_press
    records = select_records(data,ROOT/'harness/subsets/timing_100.json')
    if not stats.is_file():
        raise FileNotFoundError(f'Need the team-approved TriAttention statistics file: {stats}')
    info = gpu_info()
    info.update(runtime={name:metadata.version(name) for name in ('torch','transformers','kvpress','tokenizers','peft','safetensors','rapidfuzz','rouge')},
                data_sha256=sha(data),stats_sha256=sha(stats),timing_records=len(records),sources=source_hashes(),
                cuda_runtime=torch.version.cuda,python=sys.version)
    return info


def prepare_assets(path):
    """Run network access before timing. Cached assets are reused; never pip install."""
    from huggingface_hub import HfApi, snapshot_download
    if path.exists():
        saved=json.loads(path.read_text())
        if saved['model_revision'] != REVISION or saved['adapter_repo'] != ADAPTER:
            raise ValueError('Asset manifest differs; use a new session')
        return saved
    if shutil.disk_usage(ROOT).free < 25 * 1024**3:
        raise RuntimeError('Need 25 GiB free before caching model assets; no files were removed')
    adapter_revision = HfApi().model_info(ADAPTER).sha
    print('Caching pinned model and RestoreKV adapter. This is not timed.',flush=True)
    snapshot_download(MODEL,revision=REVISION,allow_patterns=['*.json','*.safetensors','*.model','*.tiktoken','tokenizer*','special_tokens*'])
    snapshot_download(ADAPTER,revision=adapter_revision,allow_patterns=['*.json','*.safetensors'])
    # RestoreKV uses the default main ref internally; pin that local ref to the
    # downloaded revision and run all workers offline so it cannot move mid-run.
    from huggingface_hub.constants import HF_HUB_CACHE
    ref=Path(HF_HUB_CACHE)/('models--'+ADAPTER.replace('/','--'))/'refs/main'
    ref.parent.mkdir(parents=True,exist_ok=True)
    ref.write_text(adapter_revision)
    saved={'model':MODEL,'model_revision':REVISION,'adapter_repo':ADAPTER,'adapter_revision':adapter_revision}
    write_json(path,saved)
    return saved


def archive(output):
    target=output.parent/(output.name+'_RETURN.tgz')
    temporary=target.with_suffix('.tmp')
    with tarfile.open(temporary,'w:gz') as bundle:
        bundle.add(output,arcname=output.name)
        bundle.add(HERE,arcname='serving_source',filter=lambda item: None if '__pycache__' in item.name else item)
    temporary.replace(target)
    print(f'RETURN ARCHIVE: {target}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/processed_longbench/processed_longbench_dev.jsonl')
    parser.add_argument('--triattention-stats',type=Path,required=True,help='explicit team-approved calibration file; hashed in every run')
    parser.add_argument('--stats-label',required=True,help='e.g. approved_train_split or provisional_old_stats')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'results/vedant_serving_lab')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--smoke-only',action='store_true')
    parser.add_argument('--resume-session',action='store_true',help='explicitly acknowledge same reserved hardware session after interruption')
    args=parser.parse_args()
    args.output_dir=args.output_dir.resolve();args.output_dir.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'.vedant_serving.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('A serving queue is already running. Do not launch a second copy.')
    info=preflight(args.data,args.triattention_stats)
    write_json(args.output_dir/'preflight_latest.json',info)
    assets=prepare_assets(args.output_dir/'assets.json')
    if args.prepare_only:
        print('Assets cached. Run without --prepare-only on the reserved idle GPU.',flush=True);return
    session_path=args.output_dir/'session.json'
    identity={**info,'assets':assets,'stats_label':args.stats_label}
    if session_path.exists():
        session=json.loads(session_path.read_text())
        if session['identity'] != identity:
            raise ValueError('Code/data/runtime/GPU/calibration changed. Start a new output directory.')
        if not args.resume_session:
            raise ValueError('Existing session. Use --resume-session only if the same reserved session remains valid; otherwise use a new output directory.')
    else:
        session={'session_id':str(uuid.uuid4()),'started_utc':utc(),'gpu_name':info['gpu_name'],
                 'gpu_uuid':info['gpu_uuid'],'identity':identity}
        write_json(session_path,session)
    status={}; write_json(args.output_dir/'queue_status.json',{'state':'running','started_utc':utc()})
    environment=dict(os.environ,PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                     TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',MPLBACKEND='Agg',
                     PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    environment['PYTHONPATH']=str(ROOT/'members/vedant/src')+os.pathsep+environment.get('PYTHONPATH','')
    def execute(method,stage):
        assert_idle()
        folder=args.output_dir/stage;folder.mkdir(exist_ok=True)
        with (folder/(method+'.gpu.txt')).open('a') as capture:
            capture.write(utc()+'\n');capture.flush()
            subprocess.run(['nvidia-smi'],stdout=capture,stderr=subprocess.STDOUT,check=True)
        command=[sys.executable,str(HERE/'run.py'),'--method',method,'--data',str(args.data.resolve()),
                 '--output-dir',str(folder),'--session',str(session_path),'--triattention-stats',str(args.triattention_stats.resolve())]
        if stage=='smoke':command+=['--smoke']
        if stage=='profiles':command+=['--profile']
        print(f'{utc()} START {stage}/{method}',flush=True)
        with (folder/(method+'.log')).open('a') as log:
            result=subprocess.run(command,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
        result_path=folder/(method+'_timing.jsonl')
        from common import read_rows
        rows=read_rows(result_path) if result_path.exists() else []
        expected=2 if stage in ('smoke','profiles') else 100
        passed=result.returncode==0 and len(rows)==expected and all(r['status']=='ok' for r in rows)
        status[f'{stage}/{method}']={'exit_code':result.returncode,'records':len(rows),'all_successful':passed,'updated_utc':utc()}
        write_json(args.output_dir/'queue_status.json',{'state':'running','jobs':status})
        print(f'{utc()} END {stage}/{method}: {status[f"{stage}/{method}"]}',flush=True)
        return passed
    try:
        # All methods face the same two short smoke documents before acquisition.
        good=[]
        for method in METHODS:
            passed=execute(method,'smoke')
            if method=='full' and not passed:raise RuntimeError('Baseline smoke failed. See smoke/full.log; do not acquire invalid comparisons.')
            if passed:good.append(method)
        if not args.smoke_only:
            for method in good:
                passed=execute(method,'timing')
                if method=='full' and not passed:raise RuntimeError('Full baseline did not finish cleanly. Inspect timing/full.log.')
            for method in good:execute(method,'profiles')
            import analyze
            ids=json.loads((ROOT/'harness/subsets/timing_100.json').read_text())
            report=analyze.summarize(args.output_dir/'timing',ids)
            analyze.emit(report,args.output_dir/'analysis')
            analyze.emit_profiles(args.output_dir/'profiles',args.output_dir/'analysis')
        write_json(args.output_dir/'queue_status.json',{'state':'finished','jobs':status,'finished_utc':utc(),
                   'all_jobs_successful':len(status)==(8 if args.smoke_only else 24) and all(x['all_successful'] for x in status.values())})
    except BaseException as error:
        write_json(args.output_dir/'queue_status.json',{'state':'stopped','jobs':status,'error':str(error),'stopped_utc':utc()})
        raise
    finally:
        archive(args.output_dir)


if __name__=='__main__':main()
