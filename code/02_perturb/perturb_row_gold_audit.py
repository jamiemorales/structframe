#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from typing import Dict, List, Tuple, Optional


def load_gold_rows(questions_path: str):
    gold_rows_by_table = defaultdict(list)
    total = 0
    with open(questions_path, "r", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            tid = q["table_id"]
            r, c = q["gold_cell"]
            gold_rows_by_table[tid].append((q["id"], r, c))
            total += 1
    return gold_rows_by_table, total


def run(questions_path: str, row_audit_path: str, out_path: str):
    gold_rows_by_table, total_q = load_gold_rows(questions_path)

    moved_questions = 0
    unmoved_questions = 0
    missing_mapping_tables = 0
    affected_examples = []

    with open(row_audit_path, "r", encoding="utf-8") as f:
        for line in f:
            audit = json.loads(line)
            tid = audit["table_id"]
            if tid not in gold_rows_by_table:
                continue

            old_to_new = audit.get("old_to_new")  
            if old_to_new is None:
                missing_mapping_tables += 1
                continue

            for qid, gold_r, gold_c in gold_rows_by_table[tid]:
                new_r = old_to_new[gold_r]
                if new_r != gold_r:
                    moved_questions += 1
                    if len(affected_examples) < 10:
                        affected_examples.append({
                            "question_id": qid,
                            "table_id": tid,
                            "gold_row_before": gold_r,
                            "gold_row_after": new_r,
                            "gold_col": gold_c,
                        })
                else:
                    unmoved_questions += 1

    denom = moved_questions + unmoved_questions
    pct_moved = (moved_questions / denom) if denom else 0.0

    summary = {
        "questions_total": total_q,
        "questions_evaluated_with_mapping": denom,
        "questions_gold_row_moved": moved_questions,
        "pct_gold_row_moved": pct_moved,
        "tables_missing_full_mapping": missing_mapping_tables,
        "examples": affected_examples,
        "note": "Requires row audit created with --emit_full_mapping (or mapping_max_rows large enough).",
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote gold-row movement audit: {out_path}")
    print(f"Gold row moved: {moved_questions}/{denom} ({pct_moved:.2%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True, help="Questions JSONL (contains gold_cell).")
    ap.add_argument("--row_audit", required=True, help="Row shuffle audit JSONL.")
    ap.add_argument("--out", required=True, help="Output JSON (summary).")
    args = ap.parse_args()

    run(args.questions, args.row_audit, args.out)


if __name__ == "__main__":
    main()
