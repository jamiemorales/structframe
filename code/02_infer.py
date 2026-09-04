import os
import json
import hashlib
import argparse
from dotenv import load_dotenv
import pandas as pd
import time
import random

load_dotenv()


def dataset_family(dataset):
    ds = dataset.lower()
    if ds.startswith("wikisql"):
        return "wikisql"
    if ds.startswith("wtq"):
        return "wtq"
    raise ValueError(dataset)


def base_questions_path(data_root, dataset):
    family = dataset_family(dataset)
    return os.path.join(
        data_root, family, f"{family}_clean_1k", f"{family}_clean_1k.questions.jsonl"
    )


def tables_path(data_root, dataset):
    family = dataset_family(dataset)
    return os.path.join(data_root, family, dataset, f"{dataset}.tables.jsonl")


def sha1(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def iter_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if line:
                yield idx, json.loads(line)


def load_tables(path):
    tables = {}
    for _, obj in iter_jsonl(path):
        tables[obj["table_id"]] = obj
    return tables


def scan_last_completed(out_path):
    if not os.path.exists(out_path):
        return -1
    last = -1
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("status") == "ok":
                last = max(last, obj.get("q_idx", -1))
    return last


def table_to_markdown(header, rows):
    return pd.DataFrame(rows, columns=header).astype(str).to_markdown(index=False)


def make_prompt(question, table_md):
    return (
        "You are answering a question using ONLY the table.\n"
        "Return ONLY the final answer as a single line.\n\n"
        f"Table:\n{table_md}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def call_with_retry(fn, max_retries=8, base_sleep=1.0, max_sleep=60.0):
    last_err = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:
            msg = str(e).lower()
            if not (
                "rate limit" in msg
                or "429" in msg
                or "overloaded" in msg
                or "temporarily unavailable" in msg
                or "server busy" in msg
            ):
                raise
            last_err = e
            if attempt == max_retries:
                raise
            sleep = min(max_sleep, base_sleep * (2**attempt))
            sleep = sleep * (0.5 + random.random())
            time.sleep(sleep)
    raise last_err


def openai_runner(model_name):
    from openai import OpenAI

    client = OpenAI()

    def run(prompt, max_tokens):
        def do_call():
            return client.responses.create(
                model=model_name,
                input=prompt,
                max_output_tokens=max_tokens,
            )

        resp = call_with_retry(do_call)
        parts = []
        for item in getattr(resp, "output", []) or []:
            content = getattr(item, "content", None)
            if content:
                for block in content:
                    if getattr(block, "type", None) == "output_text":
                        parts.append(getattr(block, "text", ""))
        return "".join(parts).strip()

    return run


def hf_router_chat_runner(model_name, base_url, api_key):
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)

    def run(prompt, max_tokens):
        def do_call():
            return client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "system",
                        "content": "You answer questions using ONLY the provided table. Return ONLY the final answer as a single line.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_tokens=max_tokens,
            )

        resp = call_with_retry(do_call)
        if not resp.choices:
            return ""
        return (resp.choices[0].message.content or "").strip()

    return run


MODEL_SPECS = {
    "gpt5.2": ("openai", "gpt-5.2-2025-12-11"),
    "gpt5-mini": ("openai", "gpt-5-mini-2025-08-07"),
    "gpt5-nano": ("openai", "gpt-5-nano-2025-08-07"),
    "gpt-oss-120b": ("router", "openai/gpt-oss-120b"),
    "gpt-oss-20b": ("router", "openai/gpt-oss-20b"),
    "llama3.3-70b": ("router", "meta-llama/Llama-3.3-70B-Instruct"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data_root", default="data/prep_and_perturb")
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out_dir", default="./runs")
    ap.add_argument("--max_tokens", type=int, default=640)
    ap.add_argument(
        "--hf_base_url",
        default=os.getenv("HF_ROUTER_BASE_URL", "https://router.huggingface.co/v1"),
    )
    ap.add_argument("--hf_token", default=os.getenv("HF_TOKEN", ""))
    args = ap.parse_args()

    if args.model not in MODEL_SPECS:
        raise ValueError(
            f"Unknown model key: {args.model}. Known: {sorted(MODEL_SPECS.keys())}"
        )

    q_path = base_questions_path(args.data_root, args.dataset)
    t_path = tables_path(args.data_root, args.dataset)

    ensure_dir(args.out_dir)
    out_path = os.path.join(args.out_dir, f"{args.dataset}.{args.model}.jsonl")

    last_done = scan_last_completed(out_path) if args.resume else -1
    tables = load_tables(t_path)

    kind, name = MODEL_SPECS[args.model]

    if kind == "openai":
        runner = openai_runner(name)
    elif kind == "router":
        if not args.hf_token:
            raise ValueError("HF_TOKEN missing")
        runner = hf_router_chat_runner(name, args.hf_base_url, args.hf_token)
    else:
        raise ValueError(f"Unsupported kind: {kind}")

    md_cache = {}
    processed = 0

    with open(out_path, "a", encoding="utf-8", buffering=1) as f_out:
        for q_idx, ex in iter_jsonl(q_path):
            if q_idx <= last_done:
                continue
            if processed >= args.n:
                break

            rec = {
                "q_idx": q_idx,
                "id": ex["id"],
                "base_id": ex["id"],
                "dataset": args.dataset,
                "perturb_family": "clean",
                "perturb_level": 0,
                "model": args.model,
                "question": ex["question"],
                "gold": ex.get("gold_answer", ""),
                "status": "ok",
            }

            try:
                table = tables[ex["table_id"]]
                tid = ex["table_id"]

                if tid not in md_cache:
                    md_cache[tid] = table_to_markdown(table["header"], table["rows"])
                prompt = make_prompt(ex["question"], md_cache[tid])
                rec["prompt_sha1"] = sha1(prompt)
                pred = runner(prompt, args.max_tokens)

                rec["prediction"] = (pred or "").strip()

            except Exception as e:
                rec["status"] = "error"
                rec["prediction"] = ""
                rec["error"] = repr(e)

            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            processed += 1


if __name__ == "__main__":
    main()
