"""Explicit pre-departure gates for A (identical answers), B (OOM recovery), C (valid outputs)."""
import math
from pathlib import Path
from common import read_rows, sha

HOLD_REFERENCES={
 'full':('hybrid','full'),
 'kvzip_pack4_hold':('hybrid','kvzip_pack4'),
 'none_pack4_hold':('hybrid','none_pack4'),
 'snapkv_pack2_hold':('hybrid','snapkv_pack2'),
 'restorekv_pack4_hold':('standard','restorekv_pack4'),
}


def equivalent_smoke(path, reference):
    rows=read_rows(path);old=read_rows(reference)
    if len(rows)!=2 or len(old)!=2:raise ValueError('Smoke comparison requires two old and two new records')
    a={r['record_id']:r for r in rows};b={r['record_id']:r for r in old}
    if len(a)!=2 or a.keys()!=b.keys():raise ValueError('Smoke record IDs differ from the earlier packed run')
    for rid,r in a.items():
        if r.get('status')!='ok' or b[rid].get('status')!='ok':raise ValueError('Smoke contains a failed row')
        for key in ('prediction','model_revision','dtype'):
            if r[key]!=b[rid][key]:raise ValueError(f'Hold-unpacked smoke differs: {rid}, field {key}')
        if r.get('hold_unpacked') and r['unpacked_bytes']!=r['unpacked_bytes_observed']:
            raise ValueError('Expected unpacked-copy bytes differ from observed held storage')
    return {'passed':True,'identical_predictions':2,'reference_sha256':sha(reference),'reference':str(reference)}


def capacity_first(result):
    if result.get('press')!='none' or result.get('pack_bits') is not None:
        raise ValueError('Capacity gate needs the uncompressed full-cache run')
    n=result.get('sessions_that_fit',0)
    if not isinstance(n,int) or not 5<=n<=20:
        raise ValueError(f'8K full-cache capacity {n} is not close to the expected roughly 10; inspect before continuing')
    if result.get('stopped_by')!='out of memory while building the next session':
        raise ValueError('Capacity did not stop at the expected allocation limit')
    answered=result.get('answer_at_full_occupancy') or {}
    if answered.get('ok') is not True or not answered.get('answer','').strip():
        raise ValueError('First capacity run failed to answer at full occupancy')
    if not 7500<=result.get('document_tokens',0)<=9000:
        raise ValueError('Capacity gate did not use approximately 8K tokens')
    return {'passed':True,'sessions':n,'answer_at_full_occupancy':True}


def residual_smoke(rows):
    if len(rows)!=2 or len({r['record_id'] for r in rows})!=2:
        raise ValueError('ResidualKV smoke must contain two unique records')
    shares=[]
    for r in rows:
        if r.get('oom') or not r.get('prediction','').strip():raise ValueError('ResidualKV smoke has OOM/empty output')
        timing=r.get('timing',{})
        for value in (r.get('score'),timing.get('ttft_s')):
            if not isinstance(value,(int,float)) or not math.isfinite(value):raise ValueError('ResidualKV score/timing invalid')
        if timing['ttft_s']<=0 or timing.get('repeats')!=3:raise ValueError('ResidualKV smoke timing/repeats invalid')
        share=r.get('document_cache_share_measured',0)
        if not .20<=share<=.40:raise ValueError(f'ResidualKV cache share {share:.3f} far from expected approximately .25–.30')
        shares.append(share)
    return {'passed':True,'records':2,'cache_shares':shares,'expected_approximately':'25–30%, allowing 20–40% smoke variation'}
