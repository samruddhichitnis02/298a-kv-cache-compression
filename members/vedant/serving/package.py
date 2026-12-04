"""Reproducible portable handoff from committed source plus verified team data (no weights/tokens)."""
import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path
from common import ROOT, sha, DEV_SHA, select_records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    data=args.data_dir/'processed_longbench_dev.jsonl'
    assert sha(data)==DEV_SHA
    select_records(data,ROOT/'harness/subsets/timing_100.json')
    dirty=subprocess.check_output(['git','status','--porcelain','--untracked-files=normal'],cwd=ROOT,text=True)
    if dirty:raise RuntimeError('Commit the audited source before packaging; checkout is not clean')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    paths=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    prefix='298a-kv-cache-compression/'
    manifest={}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as out:
        for name in paths:
            if not name:continue
            path=ROOT/name
            if not path.is_file():raise ValueError(f'Missing committed file: {name}')
            if any(part in ('.venv','__pycache__','.cache','.git') for part in path.relative_to(ROOT).parts):
                raise ValueError('Unexpected generated/cache file tracked in source')
            out.write(path,prefix+name);manifest[name]=sha(path)
        for name in ('processed_longbench_dev.jsonl','dev_ids.json','manifest.json','cleaning_log.csv',
                     'dqi_before_after.csv','preprocessing_truncation_summary.csv'):
            path=args.data_dir/name
            if path.is_file():
                dest='data/processed_longbench/'+name
                out.write(path,prefix+dest);manifest[dest]=sha(path)
        out.writestr(prefix+'PACKAGE_SOURCE.json',json.dumps({'commit':commit,'files':manifest},indent=2)+'\n')
        out.writestr('START_HERE.txt',
            'VEDANT — SERVING MEASUREMENTS\n\nExtract into a fresh named Desktop folder; do not overwrite earlier result folders.\n'
            'Open 298a-kv-cache-compression/members/vedant/serving/README.md.\n'
            'Use the lab-supplied Docker image, no pip/conda installs.\n'
            'This package includes all committed source and the verified 800-record dev file.\n'
            'The serving runner selects the frozen 100 IDs; full 3,731-record data are not needed.\n'
            'Model weights are downloaded at the lab before timing. No model weights, credentials or new GPU results are bundled.\n'
            'TriAttention calibration choice must be explicit; the included old stats are provisional until approved.\n'
            'Portable source commit: '+commit+'\n')
    with zipfile.ZipFile(args.output) as check:
        assert check.testzip() is None
        for name,expected in manifest.items():
            assert hashlib.sha256(check.read(prefix+name)).hexdigest()==expected
    digest=sha(args.output)
    args.output.with_suffix('.sha256').write_text(digest+'  '+args.output.name+'\n')
    print(json.dumps({'zip':str(args.output),'bytes':args.output.stat().st_size,'sha256':digest,'commit':commit,
                      'verified_files':len(manifest)},indent=2))


if __name__=='__main__':main()
