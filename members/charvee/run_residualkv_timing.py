"""Serving measurements for ResidualKV on the shared timing records (review point 3).

The shared timing run (harness/run_longbench.py --timing) cannot drive ResidualKV, which runs on the
authors' code. This script measures the same quantities with that code, on the same 100 records:

  1. the document alone goes through ResidualKV, which builds and compresses its cache (prefill_s);
  2. the question is fed into that cache and the answer is decoded greedily (first_token_s, decode_s).

    python members/charvee/run_residualkv_timing.py --limit 2          # check it runs, 2 records
    python members/charvee/run_residualkv_timing.py                    # the 100 timing records

Rows go to results/timing/longbench/ with the same fields as the shared timing rows (prefill_s,
first_token_s, ttft_s, tokens_per_s, measured cache size, peak GPU), so they can sit in the same table.
Each record is run `--repeats` times after one unrecorded warm-up and the median is kept. Rerunning
skips records already done.

Two differences from the other methods must be stated next to these numbers:
  - The question is fed one token at a time (see run_residualkv_needles.py for why), so
    first_token_s includes one forward pass per question token.
  - The earlier ResidualKV quality run gave the model the document and question in one pass. Here they
    are separate, so a prediction can differ from that run. The script prints how many are identical.
    The prompt text is the same as in that run for 88 of the 100 records; for passage_count and
    passage_retrieval_en it keeps the prompt's trailing space, as the shared harness does, where the
    one-pass chat template trimmed it.
"""

import argparse
import json
import statistics
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "harness"))
sys.path.insert(0, str(HERE))

import longbench  # noqa: E402
from run_longbench import code_commit  # noqa: E402
from run_residualkv import BASE_CONFIG, COMPRESSOR, import_deltakv, tensor_bytes  # noqa: E402
from run_residualkv_needles import split_template  # noqa: E402

OUT_DIR = REPO / "results" / "timing" / "longbench"
EARLIER = REPO / "results" / "residualkv" / "longbench"


@torch.no_grad()
def answer(model, tokenizer, cache, text, max_new_tokens, stop):
    """Greedy answer to `text` from `cache`. Returns the answer and its timing, as harness/serve.py does."""
    device = model.device
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(ids.shape[1]):                      # one token at a time; see the module notes
        out = model(input_ids=ids[:, i:i + 1], past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
    generated = [int(out.logits[0, -1].argmax())]
    torch.cuda.synchronize()
    first = time.perf_counter()
    while generated[-1] not in stop and len(generated) < max_new_tokens:
        out = model(input_ids=torch.tensor([[generated[-1]]], device=device), past_key_values=cache,
                    use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        generated.append(int(out.logits[0, -1].argmax()))
    torch.cuda.synchronize()
    end = time.perf_counter()
    kept = [t for t in generated if t not in stop]
    decoded = len(generated) - 1
    return tokenizer.decode(kept, skip_special_tokens=True), {
        "first_token_s": first - start, "decode_s": end - first, "new_tokens": len(generated),
        "question_tokens": int(ids.shape[1]),
        "tokens_per_s": decoded / (end - first) if decoded and end > first else None}


def split_record(tokenizer, record):
    """The document part and the question part of the prompt, joined the way the shared harness joins them."""
    context, question = longbench.split_prompt(record)
    if record["task"] in longbench.NO_CHAT_TEMPLATE_TASKS:
        return tokenizer.bos_token + context, question
    document, suffix = split_template(tokenizer, context)
    return document, question + suffix


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--compressor", default=COMPRESSOR)
    parser.add_argument("--deltakv-repo", default=str(HERE / "DeltaKV"))
    parser.add_argument("--data", type=Path, default=REPO / "data/processed_longbench/processed_longbench_dev.jsonl")
    parser.add_argument("--records", type=Path, default=REPO / "harness/subsets/timing_100.json")
    parser.add_argument("--compression-ratio", type=float, default=0.9)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="only the first N records, for a check")
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    wanted = json.loads(args.records.read_text())
    by_id = {r["record_id"]: r for r in longbench.load_records(args.data)}
    missing = [i for i in wanted if i not in by_id]
    if missing:
        parser.error(f"{len(missing)} of the timing records are not in {args.data}")
    records = [by_id[i] for i in wanted][:args.limit]

    ratio = args.compression_ratio
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model.split('/')[-1]}_residualkv_{ratio}_timing"
    out_file = args.output_dir / f"{stem}.jsonl"
    done = {json.loads(line)["record_id"] for line in out_file.open()} if out_file.exists() else set()
    todo = [r for r in records if r["record_id"] not in done]
    print(f"residualkv ratio={ratio} records={len(records)} ({len(done)} already done) repeats={args.repeats}", flush=True)

    get_generate_api = import_deltakv(args.deltakv_repo)
    from deltakv.get_chat_api import manual_generate
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    model_path = snapshot_download(args.model)
    config = dict(BASE_CONFIG, decode_keep_tokens=1 - ratio, prefill_keep_tokens=1 - ratio)
    _, model = get_generate_api(model_path, config, deltakv_checkpoint_path=snapshot_download(args.compressor),
                                tokenizer_path=model_path, backend="hf", return_kv_cache=True, return_model=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:                     # manual_generate pads; Llama-3.1 has no pad token
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    stop = model.generation_config.eos_token_id
    stop = set(stop if isinstance(stop, list) else [stop])
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    full_per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * 2
    model_gpu_gb = torch.cuda.memory_allocated() / 1e9

    def one_run(record):
        document, question = split_record(tokenizer, record)
        torch.cuda.synchronize()
        start = time.perf_counter()
        # The single token this generates is discarded and never enters the cache.
        _, cache = manual_generate(model, tokenizer, document, return_kv_cache=True, max_new_tokens=1,
                                   do_sample=False, eos_token_id=list(stop))
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - start
        measured = tensor_bytes(cache)
        text, timing = answer(model, tokenizer, cache, question, longbench.MAX_NEW_TOKENS[record["task"]], stop)
        tokens = len(tokenizer(document, add_special_tokens=False).input_ids)
        del cache
        return text, dict(timing, prefill_s=prefill_s, pack_s=0.0, ttft_s=prefill_s + timing["first_token_s"]), measured, tokens

    if todo:                                            # the first call pays one-off start-up costs
        one_run(todo[0])
    with out_file.open("a") as out:
        for i, record in enumerate(todo, 1):
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            try:
                runs = [one_run(record) for _ in range(args.repeats)]
                oom = False
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                runs, oom = [], True
            row = {"record_id": record["record_id"], "task": record["task"], "press": "residualkv",
                   "compression_ratio": ratio, "prompt_tokens": record["prompt_tokens_after"], "oom": oom,
                   "seconds": round(time.perf_counter() - start, 2),
                   "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                   "model_gpu_gb": round(model_gpu_gb, 2), "question_fed_token_by_token": True}
            if oom:
                row.update({"prediction": "", "score": 0.0})
                print(f"[{i}/{len(todo)}] {record['task']:22s} OOM", flush=True)
            else:
                prediction, _, measured, tokens = runs[0]
                keys = ("prefill_s", "pack_s", "first_token_s", "ttft_s", "decode_s", "new_tokens", "tokens_per_s",
                        "question_tokens")
                timing = {k: median([run[1][k] for run in runs]) for k in keys}
                timing["repeats"] = len(runs)
                row.update({
                    "prediction": prediction,
                    "score": longbench.score(record["task"], prediction, record["answers"], record["all_classes"]),
                    "repeat_predictions_equal": len({run[0] for run in runs}) == 1,
                    "context_tokens": tokens, "timing": timing,
                    "document_cache_gb_measured": round(measured / 1e9, 6),
                    "document_cache_share_measured": round(measured / (tokens * full_per_token), 4)})
                print(f"[{i}/{len(todo)}] {record['task']:22s} score={row['score']:.2f} ttft={timing['ttft_s']:.2f}s "
                      f"tok/s={timing['tokens_per_s'] or 0:.1f} cache={100 * row['document_cache_share_measured']:.1f}%",
                      flush=True)
            out.write(json.dumps(row) + "\n")
            out.flush()

    rows = [json.loads(line) for line in out_file.open()]
    good = [r for r in rows if not r["oom"]]
    mean = lambda values: round(statistics.mean(values), 4) if values else None  # noqa: E731
    summary = {
        "args": {k: str(v) for k, v in vars(args).items()}, "gpu": torch.cuda.get_device_name(0),
        "code_commit": code_commit(), "n_records": len(rows), "oom": len(rows) - len(good),
        "versions": {name: version(name) for name in ("torch", "transformers")},
        "score_record_mean": round(100 * statistics.mean(r["score"] for r in rows), 2) if rows else None,
        "prefill_s": mean([r["timing"]["prefill_s"] for r in good]),
        "ttft_s": mean([r["timing"]["ttft_s"] for r in good]),
        "tokens_per_s": mean([r["timing"]["tokens_per_s"] for r in good if r["timing"]["tokens_per_s"]]),
        "document_cache_share_measured": mean([r["document_cache_share_measured"] for r in good]),
        "peak_gpu_gb": max((r["peak_gpu_gb"] for r in rows), default=None),
    }
    earlier = EARLIER / f"{args.model.split('/')[-1]}_residualkv_{ratio}.jsonl"
    if earlier.exists():
        old = {json.loads(line)["record_id"]: json.loads(line) for line in earlier.open()}
        shared = [r for r in rows if r["record_id"] in old]
        if shared:
            summary["against_one_pass_run"] = {
                "records": len(shared),
                "identical_predictions": sum(r["prediction"] == old[r["record_id"]]["prediction"] for r in shared),
                "score_here": round(100 * statistics.mean(r["score"] for r in shared), 2),
                "score_one_pass": round(100 * statistics.mean(old[r["record_id"]]["score"] for r in shared), 2)}
    (args.output_dir / f"{stem}.summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "args"}, indent=1))
    print(f"saved {out_file}")


if __name__ == "__main__":
    main()
