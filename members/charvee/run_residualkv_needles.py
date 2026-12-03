"""ResidualKV on the needle documents: many questions from one compressed cache, and long documents.

The shared runner (harness/run_needles.py) cannot drive ResidualKV, which runs on the authors' code.
This script does the same experiment with that code:

  1. the document is run through ResidualKV on its own, with no question in view, and the compressed
     cache is kept;
  2. each question is answered from a copy of that cache, so one answer cannot affect the next.

    python harness/needles.py --length 16384                                   # once; builds the documents
    python members/charvee/run_residualkv_needles.py --length 16384 --per-task 2      # check it runs
    python members/charvee/run_residualkv_needles.py --length 16384                   # the `many` task
    python members/charvee/run_residualkv_needles.py --length 32768 --tasks single,multikey,multivalue,multiquery

Results go to results/many/ in the same format as harness/run_needles.py, so harness/sprint/make_tables.py
reads them with the other methods. Rerunning skips documents already done.

Each question goes into the cached document one token at a time (see `answer`). Appending it as one
multi-token chunk, as the authors' `manual_generate` does, makes ResidualKV's cache return an empty answer
(<|eot_id|> at once), even with nothing compressed. That was checked on the lab RTX 5090 on November 30:
the same question scored 1.00 in one pass (document + question together), 0.00 when appended as a chunk,
and 1.00 when appended token by token, both uncompressed and at ratio 0.9. Single-token steps are the path
every generated token takes, and in exact arithmetic they give the same result as a chunk; they only add
a few hundredths of a second per question token, which `first_token_s` includes.
"""

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "harness"))
sys.path.insert(0, str(HERE))

import needles  # noqa: E402
from run_residualkv import BASE_CONFIG, COMPRESSOR, import_deltakv, tensor_bytes  # noqa: E402

OUT_DIR = REPO / "results" / "many"


@torch.no_grad()
def answer(model, tokenizer, cache, text, max_new_tokens, stop):
    """Greedy answer to `text` from `cache`, feeding `text` in one token at a time (see the module notes).

    Returns the answer, the seconds until the first answer token is chosen, and the seconds after that.
    """
    device = model.device
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    start = time.perf_counter()
    for i in range(ids.shape[1]):
        out = model(input_ids=ids[:, i:i + 1], past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
    next_id = int(out.logits[0, -1].argmax())
    torch.cuda.synchronize()
    first_token_s = time.perf_counter() - start
    tokens = []
    while next_id not in stop and len(tokens) < max_new_tokens:
        tokens.append(next_id)
        if len(tokens) == max_new_tokens:
            break
        out = model(input_ids=torch.tensor([[next_id]], device=device), past_key_values=cache,
                    use_cache=True, logits_to_keep=1)
        cache, next_id = out.past_key_values, int(out.logits[0, -1].argmax())
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - start - first_token_s
    return tokenizer.decode(tokens, skip_special_tokens=True), first_token_s, decode_s


def split_template(tokenizer, context):
    """The document wrapped in the chat template, and the text that follows a question (as kvpress does)."""
    separator = "#" * (len(context) + 10)
    text = tokenizer.apply_chat_template([{"role": "user", "content": context + separator}],
                                         add_generation_prompt=True, tokenize=False)
    document, suffix = text.split(separator)
    return document, suffix


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--compressor", default=COMPRESSOR)
    parser.add_argument("--deltakv-repo", default=str(HERE / "DeltaKV"))
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--data-dir", type=Path, default=needles.OUT_DIR)
    parser.add_argument("--compression-ratio", type=float, default=0.9)
    parser.add_argument("--tasks", default="many")
    parser.add_argument("--per-task", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    data_file = args.data_dir / f"needles_{args.length}.jsonl"
    if not data_file.exists():
        parser.error(f"{data_file} not found; run: python harness/needles.py --length {args.length}")
    tasks, counts, examples = set(args.tasks.split(",")), defaultdict(int), []
    for line in data_file.open(encoding="utf-8"):
        example = json.loads(line)
        if example["task"] in tasks and (args.per_task is None or counts[example["task"]] < args.per_task):
            counts[example["task"]] += 1
            examples.append(example)

    ratio = args.compression_ratio
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / f"{args.model.split('/')[-1]}_{args.length}_residualkv_{ratio}.jsonl"
    done = {json.loads(line)["id"] for line in out_file.open()} if out_file.exists() else set()
    todo = [e for e in examples if e["id"] not in done]
    print(f"residualkv ratio={ratio} length={args.length} documents={len(examples)} ({len(done)} already done)", flush=True)

    get_generate_api = import_deltakv(args.deltakv_repo)
    from deltakv.get_chat_api import manual_generate
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    model_path = snapshot_download(args.model)
    config = dict(BASE_CONFIG, decode_keep_tokens=1 - ratio, prefill_keep_tokens=1 - ratio)
    _, model = get_generate_api(model_path, config, deltakv_checkpoint_path=snapshot_download(args.compressor),
                                tokenizer_path=model_path, backend="hf", return_kv_cache=True, return_model=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    # manual_generate tokenises with padding=True and uses pad_token_id; Llama-3.1 has no pad token,
    # so set it as DeltaKV's own generate() does (get_chat_api.py), or the first document fails.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    stop = model.generation_config.eos_token_id
    stop = stop if isinstance(stop, list) else [stop]
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    full_per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * 2

    with out_file.open("a") as out:
        for i, example in enumerate(todo, 1):
            document, suffix = split_template(tokenizer, example["context"])
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            answers, timings, cache, oom = [], [], None, False
            try:
                # 1. the document alone: one forward pass builds and compresses the cache.
                #    The single token this generates is discarded and never enters the cache.
                _, cache = manual_generate(model, tokenizer, document, return_kv_cache=True,
                                           max_new_tokens=1, do_sample=False, eos_token_id=stop)
                torch.cuda.synchronize()
                prefill_s = time.perf_counter() - start
                # 2. every question from its own copy of that cache (the copy is timed as part of the question)
                for question in example["questions"]:
                    asked = time.perf_counter()
                    copied = copy.deepcopy(cache)
                    copy_s = time.perf_counter() - asked
                    text, first_token_s, decode_s = answer(
                        model, tokenizer, copied, question["question"] + suffix + question["answer_prefix"],
                        example["max_new_tokens"], set(stop))
                    del copied
                    answers.append(text)
                    timings.append({"first_token_s": round(copy_s + first_token_s, 4), "decode_s": round(decode_s, 4)})
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                oom, answers = True, [""] * len(example["questions"])
                print(f"[{i}/{len(todo)}] {example['task']:11s} OOM", flush=True)
            scores = [needles.score(example, q, a) for a, q in zip(answers, example["questions"])]
            tokens = len(tokenizer(document, add_special_tokens=False).input_ids)
            row = {"id": example["id"], "task": example["task"], "length": args.length, "press": "residualkv",
                   "compression_ratio": ratio, "answers": answers, "scores": scores, "oom": oom,
                   "seconds": round(time.perf_counter() - start, 2),
                   "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            if example.get("longbench_task"):
                row["record_ids"] = [q["record_id"] for q in example["questions"]]
            if not oom:
                measured = tensor_bytes(cache)
                row.update({"context_tokens": tokens, "prefill_s": round(prefill_s, 4), "pack_s": 0.0,
                            "question_timings": timings,
                            "document_cache_gb_measured": round(measured / 1e9, 6),
                            "document_cache_share_measured": round(measured / (tokens * full_per_token), 4)})
                print(f"[{i}/{len(todo)}] {example['task']:11s} score={sum(scores) / len(scores):.2f} "
                      f"({len(scores)} questions)  {row['seconds']:6.1f}s", flush=True)
            out.write(json.dumps(row) + "\n")
            out.flush()
            del cache
    print(f"saved {out_file}")


if __name__ == "__main__":
    main()
