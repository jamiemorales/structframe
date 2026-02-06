#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict


def load_gold_cols(questions_path: str):
    gold_by_table = defaultdict(list)
    total = 0

    with open(questions_path, "r", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            tid = q["table_id"]
            r, c = q["gold_cell"]
            gold_by_table[tid].append((q["id"], r, c))
            total += 1

    return gold_by_table, total


def run(questions_path: str, col_audit_path: str, out_path: str):
    gold_by_table, total_q = load_gold_cols(questions_path)

    moved = 0
    unmoved = 0
    missing_mapping_tables = 0
    examples = []

    with open(col_audit_path, "r", encoding="utf-8") as f:
        for line in f:
            audit = json.loads(line)
            tid = audit["table_id"]
            if tid not in gold_by_table:
                continue

            old_to_new = audit.get("old_to_new")  
            if old_to_new is None:
                missing_mapping_tables += 1
                continue

            for qid, gold_r, gold_c in gold_by_table[tid]:
                new_c = old_to_new[gold_c]
                if new_c != gold_c:
                    moved += 1
                    if len(examples) < 10:
                        examples.append({
                            "question_id": qid,
                            "table_id": tid,
                            "gold_col_before": gold_c,
                            "gold_col_after": new_c,
                            "gold_row": gold_r,
                        })
                else:
                    unmoved += 1

    denom = moved + unmoved
    pct_moved = (moved / denom) if denom else 0.0

    summary = {
        "questions_total": total_q,
        "questions_evaluated_with_mapping": denom,
        "questions_gold_col_moved": moved,
        "pct_gold_col_moved": pct_moved,
        "tables_missing_full_mapping": missing_mapping_tables,
        "examples": examples,
        "note": "Requires column audit created with --emit_full_mapping (or mapping_max_cols large enough).",
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote gold-column movement audit: {out_path}")
    print(f"Gold col moved: {moved}/{denom} ({pct_moved:.2%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True, help="Questions JSONL (contains gold_cell).")
    ap.add_argument("--col_audit", required=True, help="Column shuffle audit JSONL.")
    ap.add_argument("--out", required=True, help="Output JSON (summary).")
    args = ap.parse_args()

    run(args.questions, args.col_audit, args.out)


if __name__ == "__main__":
    main()
