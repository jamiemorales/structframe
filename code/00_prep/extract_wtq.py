#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


MULTI_ANSWER_RE = re.compile(r"[\[\]\{\}\|;\n\r\t]")
WHITESPACE_RE = re.compile(r"\s+")


def setup_logger(log_path: Optional[str], verbose: bool) -> logging.Logger:
    logger = logging.getLogger("wtq_preprocess")
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG if verbose else logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_path:
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def stable_id(table_id: str, row_id: str, question: str, gold_cell: Tuple[int, int]) -> str:
    r, c = gold_cell
    payload = f"{table_id}||{row_id}||{r}||{c}||{question}".encode("utf-8")
    h = hashlib.sha1(payload).hexdigest()[:16]
    return f"{table_id}::{row_id}::{r}::{c}::{h}"


def normalize_text(s: str) -> str:
    s = s.strip()
    s = WHITESPACE_RE.sub(" ", s)
    return s


def normalize_for_match(s: str, casefold: bool = True) -> str:
    s = normalize_text(s)
    return s.casefold() if casefold else s


def is_single_valued_answer(ans: str) -> bool:
    ans = ans.strip()
    if ans == "":
        return False
    
    if MULTI_ANSWER_RE.search(ans):
        return False
    return True


def read_table_csv(table_path: str) -> Tuple[List[str], List[List[str]]]:
    with open(table_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if not rows:
        return [], []

    header = [normalize_text(x) for x in rows[0]]
    body = [[normalize_text(x) for x in r] for r in rows[1:]]
    return header, body


def read_qa_csv(qa_path: str) -> List[Dict[str, str]]:
    with open(qa_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if not rows:
        return []

    first = [c.strip().casefold() for c in rows[0]]
    has_header = ("id" in first and "question" in first and "answer" in first)

    out: List[Dict[str, str]] = []
    if has_header:
        header = rows[0]
        idx = {name.strip().casefold(): i for i, name in enumerate(header)}
        for r in rows[1:]:
            if len(r) < 3:
                continue
            out.append({
                "id": r[idx["id"]].strip(),
                "question": r[idx["question"]].strip(),
                "answer": r[idx["answer"]].strip(),
            })
    else:
        for r in rows:
            if len(r) < 3:
                continue
            out.append({
                "id": r[0].strip(),
                "question": r[1].strip(),
                "answer": r[2].strip(),
            })
    return out


def find_wtq_pairs(root_dir: str) -> List[Tuple[str, str, str]]:
    files = os.listdir(root_dir)
    qa_files = [fn for fn in files if fn.endswith("-qa.csv")]

    pairs: List[Tuple[str, str, str]] = []
    for qa_fn in qa_files:
        base = qa_fn[:-7]  
        table_fn = f"{base}.csv"
        qa_path = os.path.join(root_dir, qa_fn)
        table_path = os.path.join(root_dir, table_fn)
        if os.path.exists(table_path):
            pairs.append((base, qa_path, table_path))
    return sorted(pairs, key=lambda x: x[0])


def find_unique_body_cell_match(
    answer_raw: str,
    header: List[str],
    body: List[List[str]],
    casefold: bool = True,
) -> Tuple[str, Optional[Tuple[int, int]], str]:
    ans = normalize_for_match(answer_raw, casefold=casefold)
    if ans == "":
        return "no_match", None, "empty_answer"

    n_cols = len(header)

    if any(len(r) != n_cols for r in body):
        return "ragged_table", None, "body_row_length_mismatch"

    header_matches = 0
    for h in header:
        if normalize_for_match(h, casefold=casefold) == ans:
            header_matches += 1

    matches: List[Tuple[int, int]] = []
    for r, row in enumerate(body):
        for c, val in enumerate(row):
            if normalize_for_match(val, casefold=casefold) == ans:
                matches.append((r, c))

    if matches and header_matches > 0:
        return "header_match", None, "answer_matches_header"

    if len(matches) == 0:
        return "no_match", None, "answer_not_found_in_body"
    if len(matches) > 1:
        return "multi_match", None, "answer_matches_multiple_cells"

    return "ok", matches[0], ""


@dataclass
class EligibleWTQ:
    table_id: str
    qa_file: str
    table_file: str
    row_id: str
    question: str
    answer: str
    gold_cell: Tuple[int, int]


def compute_stats(
    questions: List[Dict[str, Any]],
    tables: Dict[str, Dict[str, Any]],
    drop_counts: Dict[str, int],
) -> Dict[str, Any]:
    table_to_q = defaultdict(list)
    row_counts = []
    col_counts = []

    for q in questions:
        table_to_q[q["table_id"]].append(q["id"])

    for tid, t in tables.items():
        row_counts.append(len(t["rows"]))
        col_counts.append(len(t["header"]))

    qpt = [len(v) for v in table_to_q.values()]
    qpt_sorted = sorted(qpt, reverse=True)

    def safe_mean(xs): return sum(xs) / len(xs) if xs else 0.0
    def safe_median(xs):
        if not xs:
            return 0.0
        xs2 = sorted(xs)
        mid = len(xs2) // 2
        return float(xs2[mid]) if len(xs2) % 2 == 1 else float((xs2[mid - 1] + xs2[mid]) / 2)

    stats = {
        "num_questions": len(questions),
        "num_tables": len(tables),
        "questions_per_table": {
            "mean": safe_mean(qpt),
            "median": safe_median(qpt),
            "min": int(min(qpt)) if qpt else 0,
            "max": int(max(qpt)) if qpt else 0,
            "pct_tables_with_1_question": float(sum(1 for x in qpt if x == 1) / len(qpt)) if qpt else 0.0,
            "top5_questions_per_table": qpt_sorted[:5],
        },
        "table_shape": {
            "rows": {
                "mean": safe_mean(row_counts),
                "median": safe_median(row_counts),
                "min": int(min(row_counts)) if row_counts else 0,
                "max": int(max(row_counts)) if row_counts else 0,
            },
            "cols": {
                "mean": safe_mean(col_counts),
                "median": safe_median(col_counts),
                "min": int(min(col_counts)) if col_counts else 0,
                "max": int(max(col_counts)) if col_counts else 0,
            },
        },
        "drops": drop_counts,
    }

    
    if tables:
        tid_most_q = max(table_to_q.keys(), key=lambda tid: (len(table_to_q[tid]), tid))
        tid_max_rows = max(tables.keys(), key=lambda tid: (len(tables[tid]["rows"]), tid))
        tid_max_cols = max(tables.keys(), key=lambda tid: (len(tables[tid]["header"]), tid))

        def example(tid: str) -> Dict[str, Any]:
            t = tables[tid]
            return {
                "table_id": tid,
                "num_rows": len(t["rows"]),
                "num_cols": len(t["header"]),
                "num_questions_in_sample": len(table_to_q.get(tid, [])),
                "header": t["header"],
                "rows_preview": t["rows"][:3],
            }

        exs = []
        for tid in [tid_most_q, tid_max_rows, tid_max_cols]:
            if tid not in {e["table_id"] for e in exs}:
                exs.append(example(tid))
        stats["example_tables"] = exs[:3]

    return stats


def write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_tables_subset(path: str, tables_subset: Dict[str, Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for tid in sorted(tables_subset.keys()):
            t = tables_subset[tid]
            obj = {
                "table_id": tid,
                "header": t["header"],
                "types": None,
                "rows": t["rows"],
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_allowlist(path: str) -> set:
    allow = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            tid = line.strip()
            if tid:
                allow.add(tid)
    return allow


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wtq_dir", required=True, help="Directory containing WTQ paired CSV files.")
    ap.add_argument("--out_prefix", required=True, help="Output prefix, e.g., wtq_clean_1k")
    ap.add_argument("--target_n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_path", default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--max_per_table", type=int, default=0,
                    help="Optional cap on questions per table_id (0 = no cap).")
    ap.add_argument("--casefold_match", action="store_true",
                    help="If set, match answers case-insensitively (recommended).")
    ap.add_argument("--allowlist", default=None,
                    help="Optional allowlist file with clean table_ids (one per line). Tables not in allowlist are skipped.")
    args = ap.parse_args()

    logger = setup_logger(args.log_path, args.verbose)

    allowset = None
    if args.allowlist:
        allowset = load_allowlist(args.allowlist)
        logger.info("Loaded allowlist with %d table_ids from %s", len(allowset), args.allowlist)

    pairs = find_wtq_pairs(args.wtq_dir)
    logger.info("Found %d table/QA pairs", len(pairs))

    rng = random.Random(args.seed)
    drop_counts = Counter()
    eligible: List[EligibleWTQ] = []
    tables_cache: Dict[str, Dict[str, Any]] = {}

    
    for idx, (table_id, qa_path, table_path) in enumerate(pairs, start=1):
        if allowset is not None and table_id not in allowset:
            drop_counts["table_skipped_not_in_allowlist"] += 1
            continue

        try:
            header, body = read_table_csv(table_path)
            if not header:
                drop_counts["empty_table_header"] += 1
                continue

            
            n_cols = len(header)
            if any(len(r) != n_cols for r in body):
                drop_counts["table_ragged_skipped"] += 1
                continue

            if table_id not in tables_cache:
                tables_cache[table_id] = {"header": header, "rows": body}

            qa_rows = read_qa_csv(qa_path)
            for qa in qa_rows:
                row_id = qa.get("id", "")
                question = qa.get("question", "").strip()
                answer = qa.get("answer", "").strip()

                if question == "" or answer == "":
                    drop_counts["empty_question_or_answer"] += 1
                    continue

                if not is_single_valued_answer(answer):
                    drop_counts["multi_answer_rejected"] += 1
                    continue

                status, gold_cell, _reason = find_unique_body_cell_match(
                    answer_raw=answer,
                    header=header,
                    body=body,
                    casefold=args.casefold_match,
                )
                if status != "ok":
                    drop_counts[status] += 1
                    continue

                eligible.append(EligibleWTQ(
                    table_id=table_id,
                    qa_file=os.path.basename(qa_path),
                    table_file=os.path.basename(table_path),
                    row_id=row_id,
                    question=question,
                    answer=answer,
                    gold_cell=gold_cell,  
                ))

        except Exception as e:
            drop_counts["read_or_parse_error"] += 1
            logger.warning("Skipping pair %s due to error: %s", table_id, str(e))

        if idx % 200 == 0:
            logger.info("Scanned %d/%d pairs; eligible so far: %d", idx, len(pairs), len(eligible))

    logger.info("Eligible pool size: %d", len(eligible))
    if len(eligible) < args.target_n:
        raise RuntimeError(
            f"Not enough eligible WTQ examples ({len(eligible)}) to sample {args.target_n}. "
            "Try casefold matching, reduce target_n, or relax filters."
        )

    
    rng.shuffle(eligible)

    picked: List[EligibleWTQ] = []
    per_table = Counter()

    for ex in eligible:
        if len(picked) >= args.target_n:
            break
        if args.max_per_table and per_table[ex.table_id] >= args.max_per_table:
            continue
        picked.append(ex)
        per_table[ex.table_id] += 1

    if len(picked) < args.target_n:
        raise RuntimeError(
            f"Could only pick {len(picked)} examples under max_per_table={args.max_per_table}. "
            "Increase pool, raise cap, or set max_per_table=0."
        )

    used_table_ids = sorted({p.table_id for p in picked})
    tables_subset = {tid: tables_cache[tid] for tid in used_table_ids}

    questions_out: List[Dict[str, Any]] = []
    for ex in picked:
        r, c = ex.gold_cell
        q = {
            "id": stable_id(ex.table_id, ex.row_id, ex.question, (r, c)),
            "table_id": ex.table_id,
            "question": ex.question,
            "gold_cell": [r, c],
            "gold_answer": ex.answer.strip(),
            "source": {
                "qa_file": ex.qa_file,
                "table_file": ex.table_file,
                "row_id": ex.row_id,
            },
            "table_num_rows": len(tables_subset[ex.table_id]["rows"]),
            "table_num_cols": len(tables_subset[ex.table_id]["header"]),
        }
        questions_out.append(q)

    
    q_path = f"{args.out_prefix}.questions.jsonl"
    t_path = f"{args.out_prefix}.tables.jsonl"
    s_path = f"{args.out_prefix}.stats.json"

    write_jsonl(q_path, questions_out)
    write_tables_subset(t_path, tables_subset)

    stats = compute_stats(
        questions_out,
        {tid: {"header": tables_subset[tid]["header"], "rows": tables_subset[tid]["rows"]} for tid in tables_subset},
        dict(drop_counts),
    )
    stats["seed"] = args.seed
    stats["target_n"] = args.target_n
    stats["wtq_dir"] = os.path.abspath(args.wtq_dir)
    stats["constraints"] = [
        "single-valued answer (reject list/delimiter markers: []{}|;\\n\\t)",
        "answer matches exactly one BODY cell (unique match)",
        "header matches rejected (strict)",
        f"casefold_match={bool(args.casefold_match)}",
        "tables must be rectangular (ragged skipped) or allowlist-filtered",
    ]
    if args.allowlist:
        stats["allowlist"] = os.path.abspath(args.allowlist)
    if args.max_per_table:
        stats["max_per_table"] = args.max_per_table

    with open(s_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    logger.info("Wrote questions: %s (%d)", q_path, len(questions_out))
    logger.info("Wrote tables:    %s (%d)", t_path, len(tables_subset))
    logger.info("Wrote stats:     %s", s_path)


if __name__ == "__main__":
    main()
