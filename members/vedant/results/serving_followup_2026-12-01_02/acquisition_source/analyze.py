"""Validate timing files, compute paired overhead and conservative capacity estimates."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from common import METHODS, SUITES, PROTOCOL, read_rows, write_json


def finite(value):
    return isinstance(value, (int,float)) and not isinstance(value,bool) and math.isfinite(value)


def paired_difference(rows, baseline, key, *, samples=2000, seed=20261125):
    differences = [row['timing'][key] - baseline[row['record_id']]['timing'][key] for row in rows
        if row['record_id'] in baseline and finite(row['timing'].get(key))
        and finite(baseline[row['record_id']]['timing'].get(key))]
    if not differences:
        return None
    rng = random.Random(seed)
    draws = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(samples))
    return {'mean_s': mean(differences), 'ci95_s': [draws[int(samples*.025)],draws[min(samples-1,int(samples*.975))]],
            'paired_records': len(differences), 'resampling_unit': 'record', 'bootstrap_samples': samples}


def capacity(rows, *, tokens, reserve_bytes=2_000_000_000):
    """Planning estimate for shared workspace, not measured concurrent serving.

    Use actual resident storage (including TQ's BF16 cache), request masks, and
    the maximum observed peak excess. The latter includes transient prefill
    expansion and question/decode storage, so this is deliberately conservative.
    """
    if not rows or any(not finite(r.get('peak_gpu_bytes')) for r in rows):
        return None
    bpt = max((r['document_resident_bytes'] + r['method_mask_bytes']) / r['context_tokens'] for r in rows)
    model = max(r['model_gpu_bytes'] for r in rows)
    excess = max(max(0,r['peak_gpu_bytes']-r['model_gpu_bytes']-r['document_resident_bytes']-r['method_mask_bytes']) for r in rows)
    reserve = max(reserve_bytes, excess)
    return {'sessions': max(0, math.floor((32_000_000_000 - model - reserve) / (bpt*tokens))),
        'tokens': tokens, 'resident_bytes_per_token_upper': bpt, 'model_bytes': model,
        'observed_peak_excess_bytes': excess, 'working_reserve_bytes': reserve,
        'fixed_2gb_assumption_supported': excess <= reserve_bytes,
        'kind': 'capacity planning estimate; shared workspace; concurrency/latency SLO not measured'}


def summarize(folder, expected_ids, *, expected_repeats=3, samples=2000, methods=None):
    paths = {method: Path(folder)/(method+'_timing.jsonl') for method in (METHODS if methods is None else methods)}
    runs, issues, identities = {}, [], set()
    for method, path in paths.items():
        if not path.exists():
            issues.append(f'{method}: missing result file')
            continue
        rows = read_rows(path)
        ids = [r['record_id'] for r in rows]
        if len(ids) != len(set(ids)) or set(ids) - set(expected_ids):
            raise ValueError(f'{method}: duplicate/unexpected IDs')
        if set(ids) != set(expected_ids):
            issues.append(f'{method}: {len(rows)}/{len(expected_ids)} records')
        for row in rows:
            if row.get('protocol') != PROTOCOL or row.get('diagnostic_only'):
                raise ValueError('Cannot mix diagnostic/legacy results into audited timing table')
            identities.add((row['session_id'],row['gpu_uuid'],row['model_revision'],row['dtype']))
            if method == 'triattention' and 'provisional' in row.get('calibration_status',''):
                issues.append('triattention: provisional calibration; obtain team approval before final reporting')
            if row.get('status') == 'oom':
                continue
            if row.get('status') != 'ok' or row['timing']['repeats'] != expected_repeats:
                raise ValueError(f'{method}: wrong repeat count or unfinished record')
            if not row['repeat_predictions_equal']:
                issues.append(f'{method}/{row["record_id"]}: repeated generations differ')
            for key in ('prefill_s','pack_s','first_token_s','ttft_s','decode_s'):
                if not finite(row['timing'].get(key)) or row['timing'][key] < 0:
                    raise ValueError(f'{method}: invalid {key}')
            if row['document_resident_bytes'] <= 0 or row['context_tokens'] <= 0:
                raise ValueError(f'{method}: invalid resident memory')
            if not row['prediction'].strip():
                issues.append(f'{method}/{row["record_id"]}: blank answer')
        runs[method] = rows
    if len(identities) > 1:
        raise ValueError('Timings from different GPUs/sessions/models/dtypes cannot share one table')
    if identities and next(iter(identities))[-1] != 'bfloat16':
        raise ValueError('This protocol requires bfloat16')
    for method, rows in runs.items():
        failures = sum(r['status'] == 'oom' for r in rows)
        if failures:
            issues.append(f'{method}: {failures} OOM records; successful-only timings are conditional on fitting')
    baseline = {r['record_id']:r for r in runs.get('full',[]) if r['status']=='ok'}
    table = []
    for method, all_rows in runs.items():
        rows = [r for r in all_rows if r['status']=='ok']
        record = {'method': method, 'records': len(all_rows), 'successes': len(rows),
                  'oom': len(all_rows)-len(rows), 'expected': len(expected_ids)}
        if rows:
            for key in ('prefill_s','pack_s','first_token_s','ttft_s','tokens_per_s'):
                values = [r['timing'][key] for r in rows if finite(r['timing'].get(key))]
                record[key] = mean(values) if values else None
            record['resident_document_gb'] = mean(r['document_resident_bytes'] for r in rows)/1e9
            record['resident_share'] = mean(r['document_resident_bytes']/r['full_document_bytes'] for r in rows)
            if any('unpacked_cache_gb' in r for r in rows):
                record['unpacked_cache_gb'] = mean(r.get('unpacked_bytes',0) for r in rows)/1e9
                record['unpacked_cache_gb_observed'] = mean(r.get('unpacked_bytes_observed',0) for r in rows)/1e9
                record['document_cache_during_answer_gb'] = record['resident_document_gb'] + record['unpacked_cache_gb']
            forecasts=[r['codec_size_forecast_bytes'] for r in rows if r.get('codec_size_forecast_bytes') is not None]
            record['codec_forecast_gb'] = mean(forecasts)/1e9 if forecasts else None
            record['prefill_overhead_vs_full'] = paired_difference(rows,baseline,'prefill_s',samples=samples)
            record['packing_overhead_s'] = record['pack_s']
            record['peak_gpu_gb'] = max((r['peak_gpu_bytes'] for r in rows if r['peak_gpu_bytes'] is not None),default=0)/1e9 or None
            record['capacity'] = {str(n):capacity(rows,tokens=n) for n in (8192,16384,32768)}
            record['memory_note'] = ('BF16 reconstructed cache retained; codec size is a forecast, not retained packed storage'
                if method.startswith('turboquant') else ('packed codec is measured during prefill; BF16 reconstructed cache remains resident' if method == 'rdkv_packed'
                else ('hidden tokens remain resident' if method in ('kvzip','restorekv','rdkv')
                else 'retained cache storage measured, including metadata')))
            record['mean_score_on_this_subset'] = mean(r['score'] for r in all_rows)*100
        table.append(record)
    return {'protocol':PROTOCOL,'status':'ready_for_review' if not issues else 'incomplete_or_requires_review',
            'issues':sorted(set(issues)),'expected_records_per_method':len(expected_ids),'table':table,
            'definitions':{'TTFT':'prefill + packing + question-to-first-token; excludes tokenization/model loading/diagnostic inventory',
                           'decompression':'included in native decode speed; synchronized probe timings reported separately',
                           'confidence_intervals':'paired record bootstrap; not independent generation runs',
                           'capacity':'analytical estimate with observed peak-excess reserve; not measured concurrency'}}


def emit(report, output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    write_json(output/'serving_analysis.json',report)
    fields=['method','records','successes','oom','prefill_s','pack_s','ttft_s','tokens_per_s',
            'resident_document_gb','resident_share','codec_forecast_gb','peak_gpu_gb']
    if any('unpacked_cache_gb' in r for r in report['table']):
        fields += ['unpacked_cache_gb','unpacked_cache_gb_observed','document_cache_during_answer_gb']
    with (output/'serving_table.csv').open('w',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(report['table'])
    def fmt(value):return 'pending' if value is None else f'{value:.3f}'
    lines=['# Serving measurements', '', f"Status: {report['status']}. {report['expected_records_per_method']} records per method.", '',
      '| Method | Complete / expected | OOM | Prefill s | Pack s | TTFT s | Decode tok/s | Resident cache GB | Peak GPU GB |',
      '|---|---|---|---|---|---|---|---|---|']
    for row in report['table']:
        lines.append(f"| {row['method']} | {row['records']}/{row['expected']} | {row['oom']} | " +
          ' | '.join(fmt(row.get(k)) for k in ('prefill_s','pack_s','ttft_s','tokens_per_s','resident_document_gb','peak_gpu_gb'))+' |')
    lines += ['', 'Each cell averages per-record medians; failures remain in the coverage and quality accounting.',
              'Resident cache bytes and codec forecasts are different quantities. Capacity is not measured concurrency.', '']
    for row in report['table']:
        if 'prefill_overhead_vs_full' in row:
            lines.append(f"- {row['method']}: {row['memory_note']}. Paired prefill overhead: {row['prefill_overhead_vs_full']}.")
    with (output/'capacity_estimates.csv').open('w',newline='') as h:
        fields=['method','tokens','sessions','model_bytes','resident_bytes_per_token_upper',
                'observed_peak_excess_bytes','working_reserve_bytes','fixed_2gb_assumption_supported','kind']
        writer=csv.DictWriter(h,fieldnames=fields);writer.writeheader()
        for row in report['table']:
            for estimate in row.get('capacity',{}).values():
                if estimate:writer.writerow({'method':row['method'],**estimate})
    if report['issues']:lines+=['','Review items:']+['- '+x for x in report['issues']]
    (output/'serving_table.md').write_text('\n'.join(lines)+'\n')
    # Graphics are regenerated from real result files only, never placeholder bars.
    if any(row.get('ttft_s') is not None for row in report['table']):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            (output/'PLOTS_PENDING.txt').write_text('Matplotlib unavailable; regenerate locally from serving_analysis.json. Do not install on lab machine.\n')
        else:
            rows=[r for r in report['table'] if r.get('ttft_s') is not None]
            figure,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained')
            for ax,key,label in zip(axes,('ttft_s','tokens_per_s','resident_document_gb'),('TTFT (s)','Decode (tokens/s)','Resident document cache (GB)')):
                usable = [r for r in rows if finite(r.get(key))]
                ax.barh([r['method'] for r in usable],[r[key] for r in usable]);ax.set_xlabel(label)
            figure.savefig(output/'serving_measurements.png',dpi=180);figure.savefig(output/'serving_measurements.svg');plt.close(figure)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--ids',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--profiles',type=Path)
    parser.add_argument('--suite',choices=SUITES,default='standard')
    args=parser.parse_args()
    report=summarize(args.results,json.loads(args.ids.read_text()),methods=SUITES[args.suite])
    emit(report,args.output_dir)
    if args.profiles:emit_profiles(args.profiles,args.output_dir,methods=SUITES[args.suite])
    print(report['status']);print('\n'.join(report['issues']))




def emit_profiles(folder, output, *, methods=None):
    """Separate synchronized hooks: nested compression/reconstruction times never added together."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    records=[]
    for method in (METHODS if methods is None else methods):
        path=Path(folder)/(method+'_timing.jsonl')
        if not path.exists():continue
        for row in read_rows(path):
            if not row.get('diagnostic_only'):
                raise ValueError('Expected separately acquired overhead profiles')
            if row.get('status')!='ok':continue
            per_key=defaultdict(list)
            for probe in row.get('overhead_probes',[]):
                for key,measure in probe.items():per_key[key].append(measure['seconds'])
            for key,values in per_key.items():
                records.append({'method':method,'record_id':row['record_id'],'component':key,
                                'median_s':median(values),'repeats':len(values)})
    fields=['method','record_id','component','median_s','repeats']
    with (output/'overhead_diagnostics.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(records)
    write_json(output/'overhead_diagnostics.json',{'diagnostic_only':True,'rows':records,
        'warning':'Synchronized hooks perturb timing. Compression may include reconstruction: nested totals must not be summed. Empty component list means not instrumented, not zero overhead.'})


if __name__=='__main__':main()
