"""Serial pre-departure checks and A -> B -> C acquisition; failures stay explicit and isolated."""
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tarfile
import traceback
import uuid
from pathlib import Path

from common import ROOT, MODEL, REVISION, read_rows, sha, write_json
import lab
from checks import capacity_first, residual_smoke

HERE=Path(__file__).resolve().parent
COMPRESSOR='JitaiHao/Llama-3.1-8B-Instruct-Compressor'


def capacity_configs():
    modes=[('full',['--press','none']),('snapkv',['--press','snapkv','--compression-ratio','0.9']),
      ('kvzip',['--press','kvzip','--compression-ratio','0.9']),
      ('kvzip_pack4',['--press','kvzip','--pack-bits','4','--memory-budget','0.1']),
      ('restorekv_pack4',['--press','restorekv','--pack-bits','4','--memory-budget','0.1'])]
    return [(name+'_'+str(length),['--length',str(length),*arguments]) for length in (8192,16384) for name,arguments in modes]


def collect(output):
    target=output.parent/(output.name+'_RETURN.tgz')
    with tarfile.open(target.with_suffix('.tmp'),'w:gz') as tar:
        tar.add(output,arcname=output.name)
        tar.add(HERE,arcname='serving_source',filter=lambda item:None if '__pycache__' in item.name else item)
        for name in ('harness/serve.py','harness/capacity.py','members/charvee/run_residualkv_timing.py'):
            tar.add(ROOT/name,arcname='approved_pr132_source/'+name)
        c=ROOT/'results/timing/longbench'
        if c.exists():
            for file in c.glob('*_residualkv_0.9_timing*'):tar.add(file,arcname='results/timing/longbench/'+file.name)
    target.with_suffix('.tmp').replace(target)
    print('RETURN ARCHIVE:',target,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-only',action='store_true')
    mode.add_argument('--check-only',action='store_true')
    mode.add_argument('--run',action='store_true')
    p.add_argument('--output-dir',type=Path,default=ROOT/'results/vedant_final_sprint')
    args=p.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'.vedant_final_sprint.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Final sprint already running; do not launch a second copy.')
    info=lab.preflight(ROOT/'data/processed_longbench/processed_longbench_dev.jsonl',None)
    assets_path=out/'assets.json'
    if not assets_path.exists():
        if not args.prepare_only:raise SystemExit('Run --prepare-only first; measurements never download models.')
        assets=json.loads((ROOT/'results/vedant_serving_lab/assets.json').read_text())
        try:
            from huggingface_hub import HfApi,snapshot_download
            from importlib.metadata import version
            version('loguru');version('triton')
            from importlib.util import spec_from_file_location,module_from_spec
            sys.path.insert(0,str(ROOT/'members/charvee'))
            from run_residualkv import import_deltakv
            import_deltakv(ROOT/'members/charvee/DeltaKV')
            revision=HfApi().model_info(COMPRESSOR).sha
            snapshot_download(COMPRESSOR,revision=revision,allow_patterns=['*.json','*.safetensors'])
            assets.update(compressor_repo=COMPRESSOR,compressor_revision=revision)
        except Exception:
            (out/'C_setup_error.txt').write_text(traceback.format_exc())
            assets['residual_setup_error']='See C_setup_error.txt; A and B are independent and remain available.'
            print('C SETUP FAILED; saved C_setup_error.txt. A/B will remain available.',flush=True)
        write_json(assets_path,assets)
    assets=json.loads(assets_path.read_text())
    identity={'preflight':info,'assets':assets}
    session_path=out/'session.json'
    if session_path.exists():
        if json.loads(session_path.read_text())['identity']!=identity:
            raise ValueError('Source/runtime/GPU/assets changed; use a new output directory and repeat checks.')
    else:write_json(session_path,{'session_id':str(uuid.uuid4()),'identity':identity})
    if args.prepare_only:
        print('PREPARED. ResidualKV assets ready:',bool(assets.get('compressor_revision')),flush=True)
        return
    environment=dict(os.environ,PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
      OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',MPLBACKEND='Agg',
      PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    environment['PYTHONPATH']=str(ROOT/'members/vedant/src')+os.pathsep+environment.get('PYTHONPATH','')
    jobs={}
    def execute(name,command,external=False):
        print(lab.utc(),'START',name,flush=True)
        try:
            if external:
                guard=(ROOT/'.vedant_serving.lock').open('a')
                fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            lab.assert_idle()
            with (out/(name+'.log')).open('a') as log:
                result=subprocess.run(command,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
            ok=result.returncode==0
            jobs[name]={'exit_code':result.returncode,'passed':ok,'updated_utc':lab.utc()}
        except Exception as error:
            jobs[name]={'passed':False,'error':repr(error),'updated_utc':lab.utc()}
            ok=False
        finally:
            if external and 'guard' in locals():guard.close()
        write_json(out/'jobs.json',jobs)
        if not ok:
            path=out/(name+'.log')
            if path.exists():print('\n'.join(path.read_text(errors='replace').splitlines()[-30:]),flush=True)
        print(lab.utc(),'END',name,jobs[name],flush=True)
        return ok
    def hold(smoke):
        command=[sys.executable,str(HERE/'lab.py'),'--suite','hold','--reuse-assets-from',str(assets_path),
                 '--output-dir',str(out/'A_unpack_once')]
        if (out/'A_unpack_once/session.json').exists():command+=['--resume-session']
        if smoke:command+=['--smoke-only']
        return execute('A_check' if smoke else 'A_acquisition',command)
    def tool(name,kind,arguments):
        return execute(name,[sys.executable,str(HERE/'tools_worker.py'),'--tool',kind,'--assets',str(assets_path),
          '--provenance',str(out/(name+'.provenance.json')),'--',*arguments],external=True)
    try:
        if args.check_only:
            ready={'A':hold(True),'B':False,'C':False}
            folder=out/'B_capacity/full_8192';folder.mkdir(parents=True,exist_ok=True)
            name,command=capacity_configs()[0]
            if tool('B_check','capacity',[*command,'--output-dir',str(folder)]):
                try:
                    outputs=list(folder.glob('*.json'))
                    if len(outputs)!=1:raise ValueError('Expected exactly one capacity result')
                    ready['B']=capacity_first(json.loads(outputs[0].read_text()))['passed']
                except Exception as error:
                    jobs['B_gate']={'passed':False,'error':str(error)}
                    print('B CHECK FAILED:',error,flush=True)
                    print('\n'.join((out/'B_check.log').read_text(errors='replace').splitlines()[-30:]),flush=True)
            if assets.get('compressor_revision'):
                folder=out/'C_smoke';folder.mkdir(exist_ok=True)
                if tool('C_check','residual',['--limit','2','--output-dir',str(folder)]):
                    try:
                        files=list(folder.glob('*.jsonl'))
                        if len(files)!=1:raise ValueError('Expected exactly one ResidualKV smoke result')
                        ready['C']=residual_smoke(read_rows(files[0]))['passed']
                    except Exception as error:
                        jobs['C_gate']={'passed':False,'error':str(error)}
                        print('C CHECK FAILED:',error,flush=True)
                        print('\n'.join((out/'C_check.log').read_text(errors='replace').splitlines()[-30:]),flush=True)
            write_json(out/'checks.json',{'ready':ready,'identity':identity,'jobs':jobs})
            print('PRE-DEPARTURE CHECKS:',ready,flush=True)
            if not all(ready.values()):print('Failed checks are explicit. Review the printed errors; --run only executes independent passing parts.',flush=True)
        else:
            checks=json.loads((out/'checks.json').read_text())
            if checks['identity']!=identity:raise ValueError('Pre-departure checks are stale')
            ready=checks['ready']
            if ready['A']:hold(False)
            else:jobs['A_acquisition']={'passed':False,'skipped_by_policy':'prediction-equivalence gate failed'}
            if ready['B']:
                for name,command in capacity_configs()[1:]:
                    folder=out/'B_capacity'/name;folder.mkdir(parents=True,exist_ok=True)
                    tool('B_'+name,'capacity',[*command,'--output-dir',str(folder)])
            else:jobs['B_remaining']={'passed':False,'skipped_by_policy':'first OOM/recovery gate failed'}
            if ready['C']:
                target=ROOT/'results/timing/longbench';target.mkdir(parents=True,exist_ok=True)
                existing=list(target.glob('*_residualkv_0.9_timing.jsonl'))
                if existing:
                    jobs['C_acquisition']={'passed':False,'skipped_by_policy':'existing ResidualKV timing rows; refusing to mix/resume without review'}
                else:tool('C_acquisition','residual',[])
            else:jobs['C_acquisition']={'passed':False,'skipped_by_policy':'ResidualKV setup/smoke failed; see C logs'}
            write_json(out/'queue_status.json',{'state':'finished','jobs':jobs,'all_commands_successful':all(r['passed'] for r in jobs.values()),
              'note':'Command success does not substitute for final record/score review; preserve checks and raw files.','finished_utc':lab.utc()})
    finally:
        write_json(out/'jobs.json',jobs)
        collect(out)


if __name__=='__main__':main()
