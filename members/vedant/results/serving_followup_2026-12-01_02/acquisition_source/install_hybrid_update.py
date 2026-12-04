"""Install a pinned, checksum-verified serving-only update into the completed lab checkout."""
import argparse
import fcntl
import hashlib
import json
import re
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO='vedantvartakwork/298a-kv-cache-compression'
PREFIX='members/vedant/serving/'
SHARED_UPDATES={'harness/serve.py','harness/capacity.py','members/charvee/run_residualkv_timing.py'}


def digest(content):
    return hashlib.sha256(content).hexdigest()


def safe_target(root,name):
    if (not name.startswith(PREFIX) and name not in SHARED_UPDATES) or '..' in Path(name).parts:
        raise ValueError('Update contains an unexpected path')
    target=(root/name).resolve()
    if root.resolve() not in target.parents:
        raise ValueError('Update escapes project root')
    return target


def validate_base(root,manifest):
    for name,expected in manifest['base_sources'].items():
        if '..' in Path(name).parts or Path(name).is_absolute():
            raise ValueError('Invalid base source path')
        actual=digest((root/name).read_bytes())
        approved=manifest.get('files',{}).get(name) if name in SHARED_UPDATES else None
        if actual!=expected and actual!=approved:
            raise ValueError(f'Shared acquisition code changed: {name}. Stop rather than mixing implementations.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision',required=True)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    args=parser.parse_args()
    if not re.fullmatch('[0-9a-f]{40}',args.revision):
        parser.error('Use the full pinned 40-character commit SHA')
    root=args.root.resolve()
    final_lock=(root/'.vedant_final_sprint.lock').open('a')
    try:fcntl.flock(final_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Final sprint still running; do not update benchmark code.')
    lock=(root/'.vedant_serving.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Serving queue still running; do not update active benchmark code.')
    base=f'https://raw.githubusercontent.com/{REPO}/{args.revision}/'
    def download(name):
        with urllib.request.urlopen(base+name,timeout=60) as response:return response.read()
    manifest=json.loads(download(PREFIX+'HYBRID_UPDATE_MANIFEST.json'))
    validate_base(root,manifest)
    # Download and validate every file before touching the existing runner.
    incoming={}
    for name,expected in manifest['files'].items():
        safe_target(root,name)
        content=download(name)
        if digest(content)!=expected:raise ValueError(f'Download checksum mismatch: {name}')
        incoming[name]=content
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    backup=root/'results'/('serving_code_backup_'+stamp)
    with tempfile.TemporaryDirectory(dir=root,prefix='serving_update_') as folder:
        staged=Path(folder)
        for index,(name,content) in enumerate(incoming.items()):
            target=safe_target(root,name)
            if target.exists():
                saved=backup/name;saved.parent.mkdir(parents=True,exist_ok=True);saved.write_bytes(target.read_bytes())
            (staged/str(index)).write_bytes(content)
        for index,name in enumerate(incoming):
            target=safe_target(root,name);target.parent.mkdir(parents=True,exist_ok=True)
            (staged/str(index)).replace(target)
    print('PASS: verified update installed, including only the three approved PR #132 shared files; backup:',backup)
    print('Previous experiment results, data, packages, model cache and calibration files were not modified.')
    print('Next: run the offline tests, then final_sprint.py --prepare-only and --check-only. Do not rerun the completed hybrid queue.')


if __name__=='__main__':main()
