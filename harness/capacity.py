"""How many document caches fit on the GPU at once, measured by filling it.

    python harness/capacity.py --press none --length 8192
    python harness/capacity.py --press snapkv --compression-ratio 0.9 --length 8192
    python harness/capacity.py --press kvzip --pack-bits 4 --memory-budget 0.1 --length 8192

One session is one user's document: it is prefilled, compressed by the press, packed if asked, and
its cache is then kept on the GPU. Sessions are added one after another until there is no room to
build a new one, or `--max-sessions` is reached. So the count already pays for the working memory a
new session needs while it is prefilled, which a calculation from cache sizes has to assume.

The run stops before the GPU is full: a new session is started only if the free memory covers what
the last session needed while it was built, plus `--headroom-gb`. Running into the limit is not
safe on the lab machine (Docker on Windows), where it gives "CUDA driver error: device not ready"
and ends the process, not an out-of-memory error that can be caught. The result file is rewritten
after every session, so a count survives even if the process dies.

After the last session that fits, one question is answered from the first session's cache while all
the others are held, to show the GPU can still serve at that occupancy. The check is skipped for
caches that are hidden by masks and not packed (KVzip, RestoreKV, RDKV without --pack-bits): their
masks live on the model and belong to one session at a time, and they hold the full cache anyway.

The same document is used for every session, so every session has the same size. Writes one JSON
file to --output-dir with the count and the memory after each session.
"""

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
from transformers import pipeline  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import longbench  # noqa: E402
import serve  # noqa: E402
from run_longbench import code_commit, make_press, pick_device  # noqa: E402

REPO = HERE.parent
QUESTION = "\n\nIn one sentence, what is this document about?"


def gigabytes(value):
    return round(value / 1e9, 4)


def document(tokenizer, data, length):
    """Text of about `length` tokens: LongBench contexts joined, then cut to the token count."""
    ids = []
    for line in open(data, encoding="utf-8"):
        ids += tokenizer(json.loads(line)["context"], add_special_tokens=False)["input_ids"]
        if len(ids) >= length:
            break
    if len(ids) < length:
        raise SystemExit(f"{data} has fewer than {length} tokens of text")
    return tokenizer.decode(ids[:length])


def room_for_another(free_bytes, building_bytes, headroom_bytes):
    """Whether a new session can be built: free memory covers the last build's extra memory plus the headroom."""
    return free_bytes >= building_bytes + headroom_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--data", type=Path, default=REPO / "data/processed_longbench/processed_longbench_dev.jsonl")
    parser.add_argument("--length", type=int, default=8192, help="document length in tokens")
    parser.add_argument("--press", default="none")
    parser.add_argument("--compression-ratio", type=float, default=0.0)
    parser.add_argument("--pack-bits", type=int, default=None, choices=[2, 4, 8, 16])
    parser.add_argument("--memory-budget", type=float, default=None)
    parser.add_argument("--triattention-stats", type=Path, default=None)
    parser.add_argument("--max-sessions", type=int, default=400)
    parser.add_argument("--headroom-gb", type=float, default=1.0,
                        help="free GPU memory to keep beyond what building one more session needs")
    parser.add_argument("--output-dir", type=Path, default=REPO / "results/capacity")
    args = parser.parse_args()
    if args.memory_budget is not None and not args.pack_bits:
        parser.error("--memory-budget needs --pack-bits")

    device = pick_device()
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    pipe = pipeline("kv-press-text-generation", model=args.model, device=device, dtype=dtype)
    model = pipe.model
    press = make_press(args.press, args.compression_ratio, triattention_stats=args.triattention_stats)
    inputs = serve.tokenize(pipe, document(pipe.tokenizer, args.data, args.length), [QUESTION])
    context_ids = inputs["context_ids"]
    if press is not None and args.pack_bits and args.memory_budget is not None:
        press.compression_ratio = serve.eviction_ratio_for_budget(args.memory_budget, args.pack_bits,
                                                                  context_ids.shape[1], model)

    def used():
        return torch.cuda.memory_allocated() if device == "cuda" else 0

    def free():
        """Memory a new allocation can use: free on the device, plus what torch holds but is not using."""
        return torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()

    model_bytes = used()
    total = torch.cuda.get_device_properties(0).total_memory if device == "cuda" else None
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else device
    setting = f"budget{args.memory_budget}" if args.memory_budget is not None else str(args.compression_ratio)
    name = f"{args.model.split('/')[-1]}_{args.length}_{args.press}_{setting}" + (f"_pack{args.pack_bits}" if args.pack_bits else "")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / f"{name}.json"
    sessions, steps, stopped_by, context_length, mask = [], [], "max-sessions", None, None
    building, answered, gpu_alive = 0, None, True

    def save(finished):
        per_session = (steps[-1]["allocated_gb"] * 1e9 - model_bytes) / len(sessions) if sessions else None
        result = {
            "finished": finished,
            "model": args.model, "press": args.press, "compression_ratio": getattr(press, "compression_ratio", 0.0),
            "pack_bits": args.pack_bits, "memory_budget": args.memory_budget, "document_tokens": int(context_ids.shape[1]),
            "sessions_that_fit": len(sessions), "stopped_by": stopped_by if finished else "still running, or the process died",
            "headroom_gb": args.headroom_gb, "building_one_session_gb": gigabytes(building),
            "gpu": gpu_name, "gpu_total_gb": gigabytes(total) if total else None, "model_gb": gigabytes(model_bytes),
            "gb_per_session": gigabytes(per_session) if per_session is not None else None,
            "answer_at_full_occupancy": answered, "code_commit": code_commit(), "steps": steps,
        }
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        return result

    with torch.no_grad():
        while len(sessions) < args.max_sessions:
            if device == "cuda":
                if sessions and not room_for_another(free(), building, args.headroom_gb * 1e9):
                    stopped_by = "no room to build another session"
                    break
                torch.cuda.reset_peak_memory_stats()
            before = used()
            try:
                cache, context_length = serve.prefill(pipe, press, context_ids)
                if args.pack_bits:
                    serve.pack_cache(model, cache, args.pack_bits)
                if not sessions:    # masks of the first session, needed again to answer from it
                    mask = [getattr(m, "masked_key_indices", None) for m in serve.attention_layers(model)]
            except torch.OutOfMemoryError:
                stopped_by = "out of memory while building the next session"
                cache = None
                gc.collect()
                torch.cuda.empty_cache()
                break
            except RuntimeError as error:
                if "CUDA" not in str(error):
                    raise
                # the GPU context is gone after a driver error: keep the count, touch the GPU no more
                stopped_by, gpu_alive = f"CUDA error while building the next session: {str(error)[:120]}", False
                break
            if device == "cuda":
                building = max(building, torch.cuda.max_memory_allocated() - before)
            sessions.append(cache)
            steps.append({"sessions": len(sessions), "allocated_gb": gigabytes(used()),
                          "peak_while_building_gb": gigabytes(torch.cuda.max_memory_allocated()) if device == "cuda" else None})
            print(f"sessions {len(sessions):4d}  allocated {steps[-1]['allocated_gb']:.2f} GB", flush=True)
            save(finished=False)

        hidden_only = any(m is not None for m in mask or []) and not args.pack_bits
        if sessions and not hidden_only and gpu_alive:
            for module, m in zip(serve.attention_layers(model), mask):
                module.masked_key_indices = m
            try:
                start = time.perf_counter()
                text, timing = serve.answer(pipe, sessions[0], inputs["questions_ids"][0], context_length, 32)
                answered = {"ok": True, "seconds": round(time.perf_counter() - start, 3),
                            "tokens_per_s": timing["tokens_per_s"], "answer": text[:120]}
            except torch.OutOfMemoryError:
                answered = {"ok": False, "reason": "out of memory while answering at full occupancy"}
            except RuntimeError as error:
                if "CUDA" not in str(error):
                    raise
                answered = {"ok": False, "reason": f"CUDA error while answering at full occupancy: {str(error)[:120]}"}
        if gpu_alive:
            serve.clear_masks(model)

    result = save(finished=True)
    print(f"{args.press}: {len(sessions)} sessions of {int(context_ids.shape[1])} tokens fit ({stopped_by}); "
          f"{result['gb_per_session']} GB each; answer at full occupancy: {answered}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
