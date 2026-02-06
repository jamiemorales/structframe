import json
import argparse
from collections import defaultdict


def load_gold_cells(questions_path):
    gold_cells = defaultdict(set)
    gold_map = defaultdict(list)

    with open(questions_path, "r", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            tid = q["table_id"]
            r, c = q["gold_cell"]
            gold_cells[tid].add((r, c))
            gold_map[(tid, r, c)].append(q["id"])

    return gold_cells, gold_map


def run(questions_path, audit_path, out_path):
    gold_cells, gold_map = load_gold_cells(questions_path)

    summary = {
        "tables_with_gold": 0,
        "tables_with_gold_perturbed": 0,
        "total_gold_cells": 0,
        "gold_cells_perturbed": 0,
        "examples": [],
    }

    with open(audit_path, "r", encoding="utf-8") as f:
        for line in f:
            audit = json.loads(line)
            tid = audit["table_id"]

            if tid not in gold_cells:
                continue

            summary["tables_with_gold"] += 1
            gold_set = gold_cells[tid]
            summary["total_gold_cells"] += len(gold_set)

            changed = set(
                (c["row"], c["col"])
                for c in audit.get("sample_changes", [])
            )

            hit = gold_set & changed
            if hit:
                summary["tables_with_gold_perturbed"] += 1
                summary["gold_cells_perturbed"] += len(hit)

                for (r, c) in list(hit)[:3]:
                    summary["examples"].append({
                        "table_id": tid,
                        "row": r,
                        "col": c,
                        "question_ids": gold_map[(tid, r, c)],
                    })

    
    summary["pct_tables_with_gold_perturbed"] = (
        summary["tables_with_gold_perturbed"] / summary["tables_with_gold"]
        if summary["tables_with_gold"] else 0.0
    )

    summary["pct_gold_cells_perturbed"] = (
        summary["gold_cells_perturbed"] / summary["total_gold_cells"]
        if summary["total_gold_cells"] else 0.0
    )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Gold-cell audit written to:", out_path)
    print("Gold cells perturbed:",
          f"{summary['gold_cells_perturbed']}/{summary['total_gold_cells']}",
          f"({summary['pct_gold_cells_perturbed']:.2%})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    run(
        questions_path=args.questions,
        audit_path=args.audit,
        out_path=args.out,
    )
