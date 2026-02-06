#!/usr/bin/env python3
import argparse
import csv
import os


def find_table_files(root_dir: str):
    return sorted(fn for fn in os.listdir(root_dir) if fn.endswith(".csv") and not fn.endswith("-qa.csv"))


def read_csv(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.reader(f))


def is_clean(rows) -> bool:
    if not rows:
        return False
    header = rows[0]
    n_cols = len(header)
    if n_cols < 2:
        return False

    for r in rows[1:]:
        if len(r) != n_cols:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wtq_dir", required=True)
    ap.add_argument("--out_allowlist", required=True)
    ap.add_argument("--out_report", default=None, help="Optional JSON report.")
    args = ap.parse_args()

    total = 0
    clean = 0
    bad = 0
    bad_examples = []

    allow = []

    for fn in find_table_files(args.wtq_dir):
        table_id = fn[:-4]
        path = os.path.join(args.wtq_dir, fn)
        total += 1
        try:
            rows = read_csv(path)
        except Exception:
            bad += 1
            if len(bad_examples) < 20:
                bad_examples.append({"table_id": table_id, "reason": "read_error"})
            continue

        if is_clean(rows):
            clean += 1
            allow.append(table_id)
        else:
            bad += 1
            if len(bad_examples) < 20:
                header_len = len(rows[0]) if rows else 0
                lens = []
                for rr in rows[1:]:
                    if len(rr) != header_len:
                        lens.append(len(rr))
                        if len(lens) >= 8:
                            break
                bad_examples.append({
                    "table_id": table_id,
                    "header_len": header_len,
                    "offending_row_lens_sample": lens,
                    "reason": "ragged_rows_or_invalid_header",
                })

    with open(args.out_allowlist, "w", encoding="utf-8") as f:
        for tid in allow:
            f.write(tid + "\n")

    print(f"Wrote allowlist: {args.out_allowlist}")
    print(f"Tables total={total} clean={clean} bad={bad} (bad_pct={bad/total:.2%} if total>0)")

    if args.out_report:
        import json
        report = {
            "tables_total": total,
            "tables_clean": clean,
            "tables_bad": bad,
            "pct_bad": (bad / total) if total else 0.0,
            "bad_examples": bad_examples,
        }
        with open(args.out_report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Wrote report: {args.out_report}")


if __name__ == "__main__":
    main()
