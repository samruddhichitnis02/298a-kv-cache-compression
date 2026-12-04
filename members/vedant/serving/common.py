"""Standard-library protocol, configuration and provenance for Vedant's timing work."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODEL = 'meta-llama/Llama-3.1-8B-Instruct'
REVISION = '0e9e39f249a16976918f6564b8830bc894c89659'
PROTOCOL = 'team6-serving-audit-v1'
DEV_SHA = 'fc9d8649f535619c6b3dbe31ad158b112131d85230f92cd253c2e32bb1b7a47c'
METHODS = {
    'full': {'press': 'none', 'ratio': 0.},
    'snapkv': {'press': 'snapkv', 'ratio': .9},
    'kvzip': {'press': 'kvzip', 'ratio': .9},
    'restorekv': {'press': 'restorekv', 'ratio': .9},
    'rdkv': {'press': 'rdkv', 'ratio': .9},
    'triattention': {'press': 'triattention', 'ratio': .9},
    'restorekv_pack4': {'press': 'restorekv', 'ratio': .9, 'pack_bits': 4, 'memory_budget': .1},
    'turboquant_mse_3bit': {'press': 'turboquant_mse_3bit', 'ratio': 0.},
}
HYBRID_METHODS = {
    'full': {'press': 'none', 'ratio': 0.},
    'kvzip_pack4': {'press': 'kvzip', 'ratio': .9, 'pack_bits': 4, 'memory_budget': .1},
    'none_pack4': {'press': 'none', 'ratio': 0., 'pack_bits': 4},
    'snapkv_pack2': {'press': 'snapkv', 'ratio': .9, 'pack_bits': 2, 'memory_budget': .1},
    'rdkv_packed': {'press': 'rdkv', 'ratio': .9, 'rdkv_packed': True, 'optional': True},
}
ALL_METHODS = {**METHODS, **HYBRID_METHODS}
HOLD_METHODS = {
    'full': {'press': 'none', 'ratio': 0.},
    'kvzip_pack4_hold': {**HYBRID_METHODS['kvzip_pack4'], 'hold_unpacked': True},
    'none_pack4_hold': {**HYBRID_METHODS['none_pack4'], 'hold_unpacked': True},
    'snapkv_pack2_hold': {**HYBRID_METHODS['snapkv_pack2'], 'hold_unpacked': True},
    'restorekv_pack4_hold': {**METHODS['restorekv_pack4'], 'hold_unpacked': True},
}
ALL_METHODS.update(HOLD_METHODS)
SUITES = {'standard': METHODS, 'hybrid': HYBRID_METHODS, 'hold': HOLD_METHODS}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_rows(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def source_hashes():
    paths = list((ROOT / 'harness').rglob('*.py'))
    for member in ('anees', 'manjot', 'samruddhi', 'vedant', 'charvee'):
        paths += list((ROOT / 'members' / member).glob('*.py'))
    paths += list((ROOT / 'members/vedant/src/turboquant').rglob('*.py'))
    paths += list(Path(__file__).parent.glob('*.py'))
    paths += list((ROOT / 'members/charvee/DeltaKV/src').rglob('*.py'))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}


def select_records(data, subset, *, smoke=False):
    if sha(data) != DEV_SHA:
        raise ValueError('Use the frozen team development file; checksum differs')
    wanted = json.loads(Path(subset).read_text())
    if len(wanted) != len(set(wanted)) or len(wanted) != 100:
        raise ValueError('timing subset must contain 100 unique IDs')
    rows = read_rows(data)
    if len(rows) != len({r['record_id'] for r in rows}) or len(rows) != 800:
        raise ValueError('Expected 800 unique development records')
    selected = [row for row in rows if row['record_id'] in set(wanted)]
    if len(selected) != 100:
        raise ValueError('Not all 100 timing records were found')
    if smoke:
        # Identical to the team's smoke selection: first qasper/lcc <8K in dev order.
        selected = [next(r for r in rows if r['task'] == task and r['prompt_tokens_after'] <= 8000)
                    for task in ('qasper', 'lcc')]
    return selected


def prepare_resume(path, specification, expected_ids):
    """Every method has the same strict, content-based resume contract."""
    path = Path(path)
    identity = fingerprint(specification)
    manifest = path.with_suffix('.run.json')
    if manifest.exists():
        if json.loads(manifest.read_text()) != {'fingerprint': identity, 'specification': specification}:
            raise ValueError('Resume settings/code/device changed; use a new session directory')
    elif path.exists() and path.stat().st_size:
        raise ValueError('Refusing output without a run manifest')
    seen = set()
    if path.exists():
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                rid = row['record_id']
                if rid not in expected_ids or rid in seen or row.get('run_fingerprint') != identity:
                    raise ValueError('Unexpected, duplicated, or mismatched resume row')
                if row.get('status') not in ('ok', 'oom'):
                    raise ValueError('Incomplete row in resume file')
                seen.add(rid)
    if not manifest.exists():
        write_json(manifest, {'fingerprint': identity, 'specification': specification})
    return identity, seen
