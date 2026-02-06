#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import statistics
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

COND_OPS: Dict[int, str] = {0: "=", 1: ">", 2: "<"}


def load_tables(tables_path: str) -> Dict[str, Dict[str, Any]]:
    tables: Dict[str, Dict[str, Any]] = {}
    with open(tables_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "id" not in obj:
                raise ValueError(f"Malformed table line {line_no}: missing 'id'")
            tables[obj["id"]] = obj
    return tables


def try_parse_float(x: Any) -> Optional[float]:
    try:
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            return float(x)
        s = str(x).strip()
        if s == "":
            return None
        s = s.replace(",", "")
        return float(s)
    except Exception:
        return None


def norm_str(s: Any) -> str:
    return str(s).strip().lower()


def cell_satisfies(cell: Any, op_idx: int, cond_val: Any, col_type: str) -> bool:
    op = COND_OPS.get(op_idx)
    if op is None:
        return False
    cell_str = str(cell).strip()
    cond_str = str(cond_val).strip()
    if op == "=":
        cnum = try_parse_float(cell_str)
        vnum = try_parse_float(cond_str)
        if cnum is not None and vnum is not None:
            return cnum == vnum
        return norm_str(cell_str) == norm_str(cond_str)
    cnum = try_parse_float(cell_str)
    vnum = try_parse_float(cond_str)
    if cnum is None or vnum is None:
        return False
    return (cnum > vnum) if op == ">" else (cnum < vnum)


def execute_conds(table: Dict[str, Any], conds: List[List[Any]]) -> List[int]:
    rows = table["rows"]
    types = table.get("types", ["text"] * len(table["header"]))
    matched: List[int] = []
    for r_idx, row in enumerate(rows):
        ok = True
        for col_idx, op_idx, cond_val in conds:
            if op_idx not in COND_OPS:
                ok = False
                break
            if not (0 <= col_idx < len(row)):
                ok = False
                break
            col_type = types[col_idx] if col_idx < len(types) else "text"
            if not cell_satisfies(row[col_idx], op_idx, cond_val, col_type):
                ok = False
                break
        if ok:
            matched.append(r_idx)
    return matched


def table_to_tsv(table: Dict[str, Any], max_rows: Optional[int] = None) -> str:
    header = [str(h) for h in table["header"]]
    rows = table["rows"][:max_rows] if (max_rows is not None) else table["rows"]
    out_lines = ["\t".join(header)]
    for r in rows:
        out_lines.append("\t".join([str(x) for x in r]))
    return "\n".join(out_lines)


def stable_id(table_id: str, question: str, gold_cell: Tuple[int, int]) -> str:
    r, c = gold_cell
    payload = f"{table_id}||{r}||{c}||{question}".encode("utf-8")
    h = hashlib.sha1(payload).hexdigest()[:16]
    return f"{table_id}::{r}::{c}::{h}"


@dataclass
class EligibleExample:
    ex: Dict[str, Any]
    match_row: int
    sel_col: int
    gold_answer: str


def build_sample(
    examples_path: str,
    tables: Dict[str, Dict[str, Any]],
    target_n: int,
    seed: int,
    max_table_rows_for_prompt: Optional[int],
    require_nonempty_gold: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    eligible: List[EligibleExample] = []
    with open(examples_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            if "sql" not in raw or "table_id" not in raw or "question" not in raw:
                continue
            sql = raw["sql"]
            if sql.get("agg") != 0:
                continue
            conds = sql.get("conds", [])
            if any((len(c) != 3) for c in conds):
                continue
            if any((c[1] not in COND_OPS) for c in conds):
                continue  
            table_id = raw["table_id"]
            table = tables.get(table_id)
            if table is None:
                continue
            matched_rows = execute_conds(table, conds)
            if len(matched_rows) != 1:
                continue  
            sel = sql.get("sel")
            if sel is None or not isinstance(sel, int):
                continue
            r = matched_rows[0]
            if not (0 <= r < len(table["rows"])):
                continue
            if not (0 <= sel < len(table["header"])):
                continue
            gold = str(table["rows"][r][sel]).strip()
            if require_nonempty_gold and gold == "":
                continue
            eligible.append(EligibleExample(ex=raw, match_row=r, sel_col=sel, gold_answer=gold))
    if len(eligible) < target_n:
        raise RuntimeError(
            f"Only {len(eligible)} eligible examples found (need {target_n}). "
            f"Consider sampling from a different split or relaxing constraints."
        )
    random.seed(seed)
    picked = random.sample(eligible, target_n)
    used_table_ids = sorted({e.ex["table_id"] for e in picked})
    tables_subset: Dict[str, Dict[str, Any]] = {tid: tables[tid] for tid in used_table_ids}
    questions_out: List[Dict[str, Any]] = []
    for e in picked:
        t = tables_subset[e.ex["table_id"]]
        q = {
            "id": stable_id(e.ex["table_id"], e.ex["question"], (e.match_row, e.sel_col)),
            "table_id": e.ex["table_id"],
            "question": e.ex["question"],
            "sql": e.ex["sql"],  
            "gold_cell": [e.match_row, e.sel_col],
            "gold_answer": e.gold_answer,
            "table_text": table_to_tsv(t, max_rows=max_table_rows_for_prompt),
            "table_num_rows": len(t["rows"]),
            "table_num_cols": len(t["header"]),
        }
        questions_out.append(q)
    return questions_out, tables_subset


def compute_stats(
    questions: List[Dict[str, Any]],
    tables_subset: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
    table_to_qids: Dict[str, List[str]] = collections.defaultdict(list)
    cond_counts: List[int] = []
    sel_cols: List[int] = []
    num_rows: List[int] = []
    num_cols: List[int] = []

    for q in questions:
        tid = q["table_id"]
        table_to_qids[tid].append(q["id"])
        cond_counts.append(len(q["sql"].get("conds", [])))
        sel_cols.append(int(q["sql"]["sel"]))
        num_rows.append(int(q.get("table_num_rows", 0)))
        num_cols.append(int(q.get("table_num_cols", 0)))

    qpt = [len(v) for v in table_to_qids.values()]
    qpt_sorted = sorted(qpt, reverse=True)

    def safe_mean(xs: List[int]) -> float:
        return float(sum(xs) / len(xs)) if xs else 0.0

    def safe_median(xs: List[int]) -> float:
        return float(statistics.median(xs)) if xs else 0.0

    stats: Dict[str, Any] = {
        "num_questions": len(questions),
        "num_tables": len(table_to_qids),
        "questions_per_table": {
            "mean": safe_mean(qpt),
            "median": safe_median(qpt),
            "min": int(min(qpt)) if qpt else 0,
            "max": int(max(qpt)) if qpt else 0,
            "pct_tables_with_1_question": float(sum(1 for x in qpt if x == 1) / len(qpt)) if qpt else 0.0,
            "top5_questions_per_table": qpt_sorted[:5],
        },
        "conditions_per_question": {
            "mean": safe_mean(cond_counts),
            "median": safe_median(cond_counts),
            "min": int(min(cond_counts)) if cond_counts else 0,
            "max": int(max(cond_counts)) if cond_counts else 0,
        },
        "selected_column_index": {
            "mean": safe_mean(sel_cols),
            "median": safe_median(sel_cols),
            "min": int(min(sel_cols)) if sel_cols else 0,
            "max": int(max(sel_cols)) if sel_cols else 0,
        },
        "table_shape": {
            "rows": {
                "mean": safe_mean(num_rows),
                "median": safe_median(num_rows),
                "min": int(min(num_rows)) if num_rows else 0,
                "max": int(max(num_rows)) if num_rows else 0,
            },
            "cols": {
                "mean": safe_mean(num_cols),
                "median": safe_median(num_cols),
                "min": int(min(num_cols)) if num_cols else 0,
                "max": int(max(num_cols)) if num_cols else 0,
            },
        },
    }

    def top_by_key(key_fn):
        best_tid = None
        best_val = None
        for tid, t in tables_subset.items():
            v = key_fn(tid, t)
            if best_val is None or v > best_val or (v == best_val and tid < (best_tid or tid)):
                best_tid = tid
                best_val = v
        return best_tid, best_val

    tid_most_q = max(table_to_qids.keys(), key=lambda tid: (len(table_to_qids[tid]), tid))
    tid_max_rows, _ = top_by_key(lambda tid, t: len(t["rows"]))
    tid_max_cols, _ = top_by_key(lambda tid, t: len(t["header"]))

    def table_example(tid: str) -> Dict[str, Any]:
        t = tables_subset[tid]
        return {
            "table_id": tid,
            "num_rows": len(t["rows"]),
            "num_cols": len(t["header"]),
            "num_questions_in_sample": len(table_to_qids.get(tid, [])),
            "header": t["header"],
            "rows_preview": t["rows"][:3], 
        }

    examples = []
    for tid in [tid_most_q, tid_max_rows, tid_max_cols]:
        if tid and tid not in {e["table_id"] for e in examples}:
            examples.append(table_example(tid))

    if len(examples) < 3:
        for tid in sorted(tables_subset.keys()):
            if tid not in {e["table_id"] for e in examples}:
                examples.append(table_example(tid))
            if len(examples) == 3:
                break

    stats["example_tables"] = examples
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
                "types": t.get("types"),
                "rows": t["rows"],
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples_path", required=True, help="Path to WikiSQL *.jsonl file (questions).")
    ap.add_argument("--tables_path", required=True, help="Path to WikiSQL *.tables.jsonl file.")
    ap.add_argument("--out_prefix", required=True, help="Output prefix, e.g., wikisql_clean_1k")
    ap.add_argument("--target_n", type=int, default=1000, help="Number of questions to sample.")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    ap.add_argument(
        "--max_table_rows_for_prompt",
        type=int,
        default=None,
        help="If set, truncate table_text serialization to this many rows (LLM prompt convenience only).",
    )
    args = ap.parse_args()

    tables = load_tables(args.tables_path)
    questions, tables_subset = build_sample(
        examples_path=args.examples_path,
        tables=tables,
        target_n=args.target_n,
        seed=args.seed,
        max_table_rows_for_prompt=args.max_table_rows_for_prompt,
    )

    q_path = f"{args.out_prefix}.questions.jsonl"
    t_path = f"{args.out_prefix}.tables.jsonl"
    s_path = f"{args.out_prefix}.stats.json"

    write_jsonl(q_path, questions)
    write_tables_subset(t_path, tables_subset)

    stats = compute_stats(questions, tables_subset)
    stats["source_examples_path"] = args.examples_path
    stats["source_tables_path"] = args.tables_path
    stats["seed"] = args.seed
    stats["target_n"] = args.target_n
    stats["constraints"] = [
        "sql.agg == 0",
        "conds operator_index in {0:'=',1:'>',2:'<'} (exclude OP)",
        "WHERE matches exactly 1 row",
        "gold_answer is selected cell (row, sel_col)",
    ]

    with open(s_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"Wrote questions: {q_path} ({len(questions)} examples)")
    print(f"Wrote tables:    {t_path} ({len(tables_subset)} tables)")
    print(f"Wrote stats:     {s_path}")


if __name__ == "__main__":
    main()
