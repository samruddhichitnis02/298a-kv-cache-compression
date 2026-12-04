"""Audited measurements around the unmodified shared serving primitives.

All methods use the same loop. Canonical trials have no per-layer timing hooks.
Optional overhead probes are separate and must not be used as latency results.
"""
from __future__ import annotations

import contextlib
import sys
import time
from statistics import median
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'harness'))
import serve


def tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensors(item)


def storage_bytes(values):
    """Count underlying storage once, including view tails and ragged-head metadata."""
    stores = {}
    for tensor in tensors(values):
        store = tensor.untyped_storage()
        key = (str(tensor.device), store.data_ptr())
        stores[key] = store.nbytes()
    return sum(stores.values())


def cache_storage_bytes(cache):
    return storage_bytes([vars(layer) for layer in cache.layers])


def mask_storage_bytes(model):
    return storage_bytes([getattr(module, 'masked_key_indices', None)
                          for module in serve.attention_layers(model)])


def cuda_memory(device):
    if torch.device(device).type != 'cuda':
        return {'allocated': None, 'reserved': None, 'peak_allocated': None, 'peak_reserved': None}
    return {'allocated': torch.cuda.memory_allocated(device), 'reserved': torch.cuda.memory_reserved(device),
            'peak_allocated': torch.cuda.max_memory_allocated(device),
            'peak_reserved': torch.cuda.max_memory_reserved(device)}


def reset_peak(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)


@torch.inference_mode()
def answer(pipe, cache, question_ids, context_length, max_new_tokens):
    """Shared greedy decoding semantics with first-token EOS honored and cleanup on errors."""
    if max_new_tokens < 1:
        raise ValueError('positive max_new_tokens required')
    model, device = pipe.model, pipe.model.device
    lengths = [cache.get_seq_length(i) for i in range(len(cache.layers))]
    question_ids = question_ids.to(device)
    positions = torch.arange(context_length, context_length + question_ids.shape[1], device=device)[None]
    eos = model.generation_config.eos_token_id
    stop = set(eos if isinstance(eos, list) else ([] if eos is None else [eos]))
    generated = []
    try:
        serve.sync(device)
        start = time.perf_counter()
        outputs = model(input_ids=question_ids, past_key_values=cache, position_ids=positions, logits_to_keep=1)
        generated.append(outputs.logits[0, -1].argmax())
        serve.sync(device)
        first = time.perf_counter()
        positions = positions[:, -1:] + 1
        # Checking the first token too avoids generating past an immediate EOS.
        for step in range(max_new_tokens - 1):
            if generated[-1].item() in stop:
                break
            outputs = model(input_ids=generated[-1].reshape(1, 1), past_key_values=cache,
                            position_ids=positions + step)
            generated.append(outputs.logits[0, -1].argmax())
        serve.sync(device)
        end = time.perf_counter()
        peak = cuda_memory(device)
        # Inspect after stopping the clock but before crop releases the awake copy.
        awake_bytes = storage_bytes([getattr(layer, '_awake', None) for layer in cache.layers])
    finally:
        serve.forget_answer(cache, lengths)
    count = len(generated)
    return str(pipe.tokenizer.decode(torch.stack(generated), skip_special_tokens=True)), {
        'first_token_s': first - start, 'decode_s': end - first, 'new_tokens': count,
        'decoded_tokens_after_first': count - 1,
        'tokens_per_s': (count - 1) / (end - first) if count > 1 and end > first else None,
        'unpacked_bytes_observed': awake_bytes,
        'decode_peak_allocated_bytes': peak['peak_allocated'], 'decode_peak_reserved_bytes': peak['peak_reserved']}


class OverheadProbe:
    """Intrusive synchronized diagnostic, executed separately from headline trials."""
    def __init__(self, device):
        self.device, self.phase = device, 'prefill'
        self.samples = {}
        self.stack = contextlib.ExitStack()

    def wrap(self, owner, name, label):
        original = getattr(owner, name)
        probe = self
        def timed(*args, **kwargs):
            serve.sync(probe.device)
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                serve.sync(probe.device)
                key = f'{probe.phase}.{label}'
                probe.samples.setdefault(key, []).append(time.perf_counter() - start)
        self.stack.enter_context(patch.object(owner, name, timed))

    def __enter__(self):
        self.wrap(serve.PackedLayer, 'unpack', 'packed_unpack')
        return self

    def attach_press(self, press):
        if press is not None:
            name = '_perform_kvzip_compression' if hasattr(press, '_perform_kvzip_compression') else 'compress'
            self.wrap(press, name, 'compression')
        # TQ reconstructs during prefill; count separately, not as decode overhead.
        if press is not None and type(press).__name__ == 'TurboQuantPress':
            from turboquant.mse import TurboQuantMSE
            self.wrap(TurboQuantMSE, 'dequantize', 'turboquant_reconstruction')

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def summary(self):
        return {key: {'seconds': sum(times), 'calls': len(times)} for key, times in self.samples.items()}


@torch.inference_mode()
def trial(pipe, press, context, question, answer_prefix, max_new_tokens, *, pack_bits=None,
          memory_budget=None, probe=None, hold_unpacked=False):
    model, device = pipe.model, pipe.model.device
    encoded = serve.tokenize(pipe, context, [question], answer_prefix)
    requested = getattr(press, 'compression_ratio', None)
    if press is not None and pack_bits and memory_budget is not None:
        press.compression_ratio = serve.eviction_ratio_for_budget(memory_budget, pack_bits,
                                    encoded['context_ids'].shape[1], model)
    try:
        reset_peak(device)
        if probe:
            probe.phase = 'prefill'
        serve.sync(device)
        start = time.perf_counter()
        cache, context_length = serve.prefill(pipe, press, encoded['context_ids'])
        serve.sync(device)
        prefilled = time.perf_counter()
        prefill_memory = cuda_memory(device)
        reset_peak(device)
        if probe:
            probe.phase = 'pack'
        serve.sync(device)
        pack_start = time.perf_counter()
        packed = serve.pack_cache(model, cache, pack_bits, hold_unpacked=hold_unpacked) if pack_bits else None
        serve.sync(device)
        packed_at = time.perf_counter()
        pack_s = packed_at - pack_start if pack_bits else 0.
        pack_memory = cuda_memory(device)
        # Retained storages are measured before the question is appended. Temporary
        # TQ packing buffers are absent here and must not be called resident memory.
        resident = cache_storage_bytes(cache)
        masks = mask_storage_bytes(model)
        full = serve._full_bytes(model, encoded['context_ids'].shape[1])
        post_pack = cuda_memory(device)
        reset_peak(device)
        if probe:
            probe.phase = 'decode'
        prediction, timing = answer(pipe, cache, encoded['questions_ids'][0], context_length, max_new_tokens)
        observed_unpacked = timing.pop('unpacked_bytes_observed')
        decode_memory = cuda_memory(device)
        peaks = [v for v in (prefill_memory['peak_allocated'], pack_memory['peak_allocated'],
                             decode_memory['peak_allocated']) if v is not None]
        peak = max(peaks) if peaks else None
        return {'prediction': prediction,
            'hold_unpacked': hold_unpacked,
            'unpacked_bytes': packed['unpacked_bytes'] if packed and hold_unpacked else 0,
            'unpacked_bytes_observed': observed_unpacked,
            'unpacked_cache_gb': packed['unpacked_bytes'] / 1e9 if packed and hold_unpacked else 0.,
            'effective_compression_ratio': getattr(press, 'compression_ratio', 0.),
            'requested_memory_budget': memory_budget,
            'timing': {**timing, 'prefill_s': prefilled - start, 'pack_s': pack_s,
                       'ttft_s': prefilled - start + pack_s + timing['first_token_s']},
            'context_tokens': int(encoded['context_ids'].shape[1]),
            'question_tokens': int(encoded['questions_ids'][0].shape[1]),
            'document_resident_bytes': resident, 'method_mask_bytes': masks, 'full_document_bytes': full,
            'document_cache_share_measured': resident / full,
            'packed_payload_bytes': packed['packed_bytes'] if packed else None,
            'codec_size_forecast_bytes': getattr(press, 'stats', {}).get('packed_bytes'),
            'peak_gpu_bytes': peak, 'phase_memory': {'prefill': prefill_memory, 'pack': pack_memory,
                                                   'decode': decode_memory, 'post_pack': post_pack}}
    finally:
        serve.clear_masks(model)
        if requested is not None:
            press.compression_ratio = requested


def aggregate(trials):
    result = dict(trials[0])
    result['timing'] = {key: (median(values) if values else None) for key in trials[0]['timing']
        for values in [[t['timing'][key] for t in trials if t['timing'][key] is not None]]}
    result['timing']['repeats'] = len(trials)
    result['repeat_token_counts'] = [t['timing']['new_tokens'] for t in trials]
    result['repeat_predictions_equal'] = len({t['prediction'] for t in trials}) == 1
    result['repeat_timings'] = [t['timing'] for t in trials]
    result['peak_gpu_bytes'] = max((t['peak_gpu_bytes'] for t in trials if t['peak_gpu_bytes'] is not None), default=None)
    # Memory/capacity uses maxima, not an optimistic median or the first repeat.
    result['repeat_memory'] = [{k: t[k] for k in ('document_resident_bytes', 'method_mask_bytes',
                               'question_tokens', 'context_tokens', 'phase_memory', 'peak_gpu_bytes',
                               'unpacked_bytes', 'unpacked_bytes_observed')} for t in trials]
    for key in ('document_resident_bytes', 'method_mask_bytes', 'unpacked_bytes', 'unpacked_bytes_observed'):
        result[key] = max(t[key] for t in trials)
    return result
