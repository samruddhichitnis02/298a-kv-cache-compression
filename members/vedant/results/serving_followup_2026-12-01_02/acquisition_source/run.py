"""One serving configuration, strict provenance, matched data and resumable output."""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (ROOT, MODEL, REVISION, PROTOCOL, ALL_METHODS, prepare_resume,
                    select_records, sha, source_hashes, write_json, read_rows)


def utc():
    return datetime.now(timezone.utc).isoformat()


def build_press(config, stats=None):
    sys.path.insert(0, str(ROOT / 'harness'))
    from run_longbench import make_press
    return make_press(config['press'], config['ratio'], triattention_stats=stats,
                      rdkv_packed=config.get('rdkv_packed', False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', required=True, choices=ALL_METHODS)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/processed_longbench/processed_longbench_dev.jsonl')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--profile', action='store_true', help='separate intrusive overhead diagnostic')
    parser.add_argument('--triattention-stats', type=Path)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--revision', default=REVISION)
    args = parser.parse_args()
    subset = ROOT / 'harness/subsets/timing_100.json'
    records = select_records(args.data, subset, smoke=args.smoke or args.profile)
    session = json.loads(args.session.read_text())
    specification = {'protocol': PROTOCOL, 'session': session, 'method': args.method,
        'configuration': ALL_METHODS[args.method], 'model': args.model, 'revision': args.revision,
        'data_sha256': sha(args.data), 'subset_sha256': sha(subset),
        'record_ids': [r['record_id'] for r in records], 'smoke': args.smoke,
        'profile': args.profile, 'repeats': 1 if args.smoke else 3,
        'sources': source_hashes(), 'triattention_stats_sha256': sha(args.triattention_stats) if args.triattention_stats else None,
        'runtime': {name: version(name) for name in ('torch','transformers','kvpress','tokenizers','peft','rapidfuzz','rouge')}}
    destination = args.output_dir / (args.method + '_timing.jsonl')
    run_id, done = prepare_resume(destination, specification, {r['record_id'] for r in records})
    todo = [r for r in records if r['record_id'] not in done]
    def save_summary():
        rows = read_rows(destination)
        write_json(destination.with_suffix('.summary.json'), {'method': args.method, 'records': len(rows),
            'expected': len(records), 'oom': sum(r['oom'] for r in rows),
            'status': 'complete' if len(rows) == len(records) else 'partial',
            'gpu': session['gpu_name'], 'session_id': session['session_id'],
            'run_fingerprint': run_id, 'specification': specification, 'completed_utc': utc()})
    if not todo:
        save_summary()
        print(f'{args.method}: already complete ({len(done)} records).', flush=True)
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from kvpress import KVPressTextGenerationPipeline
    import engine
    sys.path.insert(0, str(ROOT / 'harness'))
    import longbench
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This acquisition runner requires BF16 CUDA; local tests use offline tiny models')
    actual_uuid = subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'], text=True).strip()
    if actual_uuid != session['gpu_uuid']:
        raise ValueError('Physical GPU UUID differs from this session')
    from huggingface_hub.constants import HF_HUB_CACHE
    assets = session['identity']['assets']
    if ALL_METHODS[args.method]['press'] == 'restorekv':
        adapter_ref = Path(HF_HUB_CACHE)/('models--'+assets['adapter_repo'].replace('/','--'))/'refs/main'
        if adapter_ref.read_text().strip() != assets['adapter_revision']:
            raise ValueError('Cached RestoreKV adapter revision changed')
    if torch.cuda.get_device_name(0) != session['gpu_name']:
        raise ValueError('GPU differs from this session manifest')
    print(f'{utc()} loading {args.method}; {len(todo)} records remain', flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16,
                attn_implementation='sdpa', local_files_only=True).to('cuda').eval()
    if getattr(model.config, '_commit_hash', None) != args.revision:
        raise ValueError('Model revision differs from the pinned revision')
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    pipe = KVPressTextGenerationPipeline(model=model, tokenizer=tokenizer)
    config = ALL_METHODS[args.method]
    press = build_press(config, args.triattention_stats)
    # KVzip internally loads a tokenizer by model name. Bind that load to our pinned
    # tokenizer revision, while preserving its own prompt logic and avoiding HTTP.
    loader = AutoTokenizer.from_pretrained
    def pinned_tokenizer(name, *a, **kw):
        if str(name) == args.model:
            kw.update(revision=args.revision, local_files_only=True)
        return loader(name, *a, **kw)
    with patch.object(AutoTokenizer, 'from_pretrained', pinned_tokenizer):
        if config['press'] == 'restorekv':
            press.post_init_from_model(model)
            model.to('cuda')
        model_bytes = torch.cuda.memory_allocated()
        template = tokenizer.chat_template
        args.output_dir.mkdir(parents=True, exist_ok=True)
        warm = True
        with destination.open('a') as handle:
            for number, record in enumerate(todo, 1):
                context, question = longbench.split_prompt(record)
                tokenizer.chat_template = None if record['task'] in longbench.NO_CHAT_TEMPLATE_TASKS else template
                prefix = ''
                if tokenizer.chat_template is None:
                    question, prefix = longbench.split_answer_cue(question)
                options = {key: config.get(key) for key in ('pack_bits','memory_budget')}
                options['hold_unpacked'] = config.get('hold_unpacked', False)
                started = time.perf_counter()
                row = {'record_id': record['record_id'], 'task': record['task'], 'press': config['press'],
                    'method': args.method, 'compression_ratio': config['ratio'], 'pack_bits': config.get('pack_bits'),
                    'memory_budget': config.get('memory_budget'), 'rdkv_packed': config.get('rdkv_packed', False),
                    'hold_unpacked': config.get('hold_unpacked', False),
                    'run_fingerprint': run_id, 'protocol': PROTOCOL, 'dtype': 'bfloat16',
                    'score_scale': '0-1', 'model_revision': args.revision, 'session_id': session['session_id'],
                    'gpu': session['gpu_name'], 'gpu_uuid': session['gpu_uuid'], 'timestamp_utc': utc(),
                    'prompt_tokens': record['prompt_tokens_after'], 'model_gpu_bytes': model_bytes,
                    'diagnostic_only': args.profile, 'calibration_status': session['identity']['stats_label']}
                try:
                    if warm:
                        engine.trial(pipe, press, context, question, prefix, 2, **options)
                        warm = False
                    trials, diagnostics = [], []
                    for repeat in range(specification['repeats']):
                        gc.collect()  # outside measured phases; preserve the warmed allocator
                        with engine.OverheadProbe('cuda') if args.profile else contextlib.nullcontext() as probe:
                            if probe:
                                probe.attach_press(press)
                            trials.append(engine.trial(pipe, press, context, question, prefix,
                                          longbench.MAX_NEW_TOKENS[record['task']], probe=probe, **options))
                            if probe:
                                diagnostics.append(probe.summary())
                    row.update(engine.aggregate(trials))
                    row.update(status='ok', oom=False, score=longbench.score(record['task'], row['prediction'],
                                                               record['answers'], record['all_classes']))
                    if diagnostics:
                        row['overhead_probes'] = diagnostics
                except torch.cuda.OutOfMemoryError as error:
                    row.update(status='oom', oom=True, score=0., prediction='', error=str(error).splitlines()[0])
                    warm = False
                # Unexpected runtime/CUDA faults abort; never relabel them as OOM or success.
                row['seconds'] = time.perf_counter() - started
                handle.write(json.dumps(row, allow_nan=False) + '\n')
                handle.flush()
                print(f"[{number}/{len(todo)}] {args.method} {record['task']} {row['status']} {row['seconds']:.1f}s", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    save_summary()
    print(f'{args.method}: results and summary saved in {args.output_dir}', flush=True)


if __name__ == '__main__':
    main()
