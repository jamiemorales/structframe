#!/usr/bin/env python3
import argparse
import json
from collections import Counter
from typing import Dict, Any, List, Tuple


def tok_count(s: str) -> int:
    return len([t for t in s.strip().split() if t])


def run(audit_path: str, out_path: str, top_k: int, example_k: int) -> None:
    total_tables = 0
    total_cols = 0
    collisions_tables = 0
    collisions_total = 0
    char_before = []
    char_after = []
    tok_before = []
    tok_after = []

    out_headers_counter = Counter()
    in_headers_counter = Counter()

    examples: List[Dict[str, Any]] = []

    with open(audit_path, "r", encoding="utf-8") as f:
        for line in f:
            audit = json.loads(line)
            total_tables += 1
            ncols = audit.get("num_cols", 0)
            total_cols += ncols

            colls = int(audit.get("collisions_resolved", 0))
            if colls > 0:
                collisions_tables += 1
                collisions_total += colls

            for m in audit.get("header_map", []):
                old = str(m["old"])
                new = str(m["new"])

                in_headers_counter[old] += 1
                out_headers_counter[new] += 1

                char_before.append(len(old))
                char_after.append(len(new))

                tok_before.append(tok_count(old))
                tok_after.append(tok_count(new))

                red = len(old) - len(new)
                
                examples.append({
                    "table_id": audit.get("table_id"),
                    "old": old,
                    "new": new,
                    "char_before": len(old),
                    "char_after": len(new),
                    "char_reduction": red,
                    "tok_before": tok_count(old),
                    "tok_after": tok_count(new),
                })

    def safe_mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    def safe_median(xs):
        if not xs:
            return 0.0
        xs2 = sorted(xs)
        mid = len(xs2) // 2
        return float(xs2[mid]) if len(xs2) % 2 == 1 else float((xs2[mid - 1] + xs2[mid]) / 2)

    def safe_min(xs):
        return min(xs) if xs else 0

    def safe_max(xs):
        return max(xs) if xs else 0

    
    char_reduction = [b - a for b, a in zip(char_before, char_after)]
    tok_reduction = [b - a for b, a in zip(tok_before, tok_after)]

    
    examples_sorted = sorted(examples, key=lambda e: (e["char_reduction"], e["tok_before"]), reverse=True)[:example_k]

    stats: Dict[str, Any] = {
        "audit_path": audit_path,
        "tables": total_tables,
        "columns_total": total_cols,
        "columns_per_table": {
            "mean": safe_mean([total_cols / total_tables]) if total_tables else 0.0,
        },
        "collisions": {
            "tables_with_collisions": collisions_tables,
            "pct_tables_with_collisions": (collisions_tables / total_tables) if total_tables else 0.0,
            "collisions_total": collisions_total,
            "collisions_per_table_mean": (collisions_total / total_tables) if total_tables else 0.0,
        },
        "header_length_chars": {
            "before": {
                "mean": safe_mean(char_before),
                "median": safe_median(char_before),
                "min": safe_min(char_before),
                "max": safe_max(char_before),
            },
            "after": {
                "mean": safe_mean(char_after),
                "median": safe_median(char_after),
                "min": safe_min(char_after),
                "max": safe_max(char_after),
            },
            "reduction": {
                "mean": safe_mean(char_reduction),
                "median": safe_median(char_reduction),
                "min": safe_min(char_reduction),
                "max": safe_max(char_reduction),
            },
        },
        "header_length_tokens": {
            "before": {
                "mean": safe_mean(tok_before),
                "median": safe_median(tok_before),
                "min": safe_min(tok_before),
                "max": safe_max(tok_before),
            },
            "after": {
                "mean": safe_mean(tok_after),
                "median": safe_median(tok_after),
                "min": safe_min(tok_after),
                "max": safe_max(tok_after),
            },
            "reduction": {
                "mean": safe_mean(tok_reduction),
                "median": safe_median(tok_reduction),
                "min": safe_min(tok_reduction),
                "max": safe_max(tok_reduction),
            },
        },
        "top_outputs": out_headers_counter.most_common(top_k),
        "top_inputs": in_headers_counter.most_common(top_k),
        "examples_largest_reductions": examples_sorted,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("Wrote header perturbation stats:", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True, help="Header perturbation audit JSONL.")
    ap.add_argument("--out", required=True, help="Output stats JSON.")
    ap.add_argument("--top_k", type=int, default=50, help="Top-K most common headers to list.")
    ap.add_argument("--example_k", type=int, default=20, help="Number of example mappings to include.")
    args = ap.parse_args()

    run(audit_path=args.audit, out_path=args.out, top_k=args.top_k, example_k=args.example_k)


if __name__ == "__main__":
    main()
