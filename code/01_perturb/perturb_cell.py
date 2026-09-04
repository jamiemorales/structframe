#!/usr/bin/env python3
import argparse
import hashlib
import json
import logging
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


SEVERITY_SPECS = {
    1: (2, 2),  
    2: (3, 3),  
}


def stable_int_seed(global_seed: int, table_id: str) -> int:
    h = hashlib.sha1(f"{global_seed}||{table_id}".encode("utf-8")).hexdigest()
    return int(h[:12], 16)  


def is_numeric_only(s: str) -> bool:
    try:
        float(s.strip().replace(",", ""))
        return True
    except Exception:
        return False


def perturb_string_local(s: str, severity: int, rng: random.Random) -> str:
    if severity not in SEVERITY_SPECS:
        return s

    k, radius = SEVERITY_SPECS[severity]
    if len(s) < (4 if k == 2 else 5):
        return s

    chars = list(s)
    n = len(chars)

    if k == 2:
        i = rng.randrange(0, n)
        window = list(range(max(0, i - radius), min(n, i + radius + 1)))
        if len(window) < 2:
            return s
        j = rng.choice([x for x in window if x != i])
        chars[i], chars[j] = chars[j], chars[i]
        return "".join(chars)

    i = rng.randrange(0, n)
    window = list(range(max(0, i - radius), min(n, i + radius + 1)))
    if len(window) < 3:
        return s
    a, b, c = rng.sample(window, 3)

    chars[a], chars[b], chars[c] = chars[c], chars[a], chars[b]
    return "".join(chars)


@dataclass
class CellChange:
    row: int
    col: int
    before: str
    after: str


def collect_eligible_cells(
    rows: List[List[Any]],
    min_len: int,
    skip_numeric: bool,
) -> List[Tuple[int, int]]:
    eligible: List[Tuple[int, int]] = []
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            s = str(val)
            if len(s) < min_len:
                continue
            if skip_numeric and is_numeric_only(s):
                continue
            eligible.append((r, c))
    return eligible


def perturb_table_cells(
    table: Dict[str, Any],
    severity: int,
    cell_fraction: float,
    global_seed: int,
    min_cell_len: int,
    skip_numeric: bool,
    audit_cell_examples: int,
    logger: logging.Logger,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:

    table_id = table.get("table_id") or table.get("id")
    if not table_id:
        raise ValueError("Table record missing 'table_id' (or 'id').")

    header = table.get("header")
    rows = table.get("rows")
    types = table.get("types")

    if header is None or rows is None:
        raise ValueError(f"Table {table_id} missing header/rows.")

    new_rows = [list(r) for r in rows]

    rng = random.Random(stable_int_seed(global_seed, str(table_id)))

    eligible = collect_eligible_cells(new_rows, min_cell_len, skip_numeric)
    eligible_count = len(eligible)

    chosen: List[Tuple[int, int]] = []
    changes: List[CellChange] = []

    if eligible_count > 0:
        k = int(eligible_count * cell_fraction)
        if k < 1:
            k = 1
        if k > eligible_count:
            k = eligible_count

        chosen = rng.sample(eligible, k)

        for (r, c) in chosen:
            before = str(new_rows[r][c])
            after = perturb_string_local(before, severity, rng)
            new_rows[r][c] = after
            if after != before:
                changes.append(CellChange(row=r, col=c, before=before, after=after))

    perturbed = {
        "table_id": table_id,
        "header": header,
        "types": types,
        "rows": new_rows,
    }


    sample_changes = changes[:audit_cell_examples]
    audit = {
        "table_id": table_id,
        "severity": severity,
        "cell_fraction": cell_fraction,
        "min_cell_len": min_cell_len,
        "skip_numeric": skip_numeric,
        "num_rows": len(rows),
        "num_cols": len(header),
        "eligible_cells": eligible_count,
        "chosen_cells": len(chosen),
        "changed_cells": len(changes),
        "changed_cell_coords": [[ch.row, ch.col] for ch in changes],
        "sample_changes": [
            {
                "row": ch.row,
                "col": ch.col,
                "before": ch.before,
                "after": ch.after,
            }
            for ch in sample_changes
        ],
    }

    logger.debug(
        "Table %s: eligible=%d chosen=%d changed=%d",
        table_id, eligible_count, len(chosen), len(changes)
    )

    return perturbed, audit


def setup_logger(log_path: Optional[str], verbose: bool) -> logging.Logger:
    logger = logging.getLogger("cell_perturb")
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


def run(
    in_tables: str,
    out_tables: str,
    severity: int,
    cell_fraction: float,
    seed: int,
    audit_path: Optional[str],
    log_path: Optional[str],
    verbose: bool,
    min_cell_len: int,
    skip_numeric: bool,
    audit_cell_examples: int,
) -> None:
    logger = setup_logger(log_path=log_path, verbose=verbose)
    logger.info("Starting cell perturbation")
    logger.info("Input tables: %s", in_tables)
    logger.info("Output tables: %s", out_tables)
    logger.info("Severity: %d (k=%d, radius=%d)", severity, *SEVERITY_SPECS[severity])
    logger.info("Cell fraction: %.2f", cell_fraction)
    logger.info("Global seed: %d (per-table deterministic)", seed)
    logger.info("Eligibility: min_len=%d, skip_numeric=%s", min_cell_len, skip_numeric)
    if audit_path:
        logger.info("Audit JSONL: %s", audit_path)

    totals = {
        "tables": 0,
        "eligible_cells": 0,
        "chosen_cells": 0,
        "changed_cells": 0,
        "tables_with_zero_eligible": 0,
    }

    audit_f = open(audit_path, "w", encoding="utf-8") if audit_path else None

    with open(in_tables, "r", encoding="utf-8") as fin, open(out_tables, "w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue
            table = json.loads(line)

            perturbed, audit = perturb_table_cells(
                table=table,
                severity=severity,
                cell_fraction=cell_fraction,
                global_seed=seed,
                min_cell_len=min_cell_len,
                skip_numeric=skip_numeric,
                audit_cell_examples=audit_cell_examples,
                logger=logger,
            )

            fout.write(json.dumps(perturbed, ensure_ascii=False) + "\n")

            totals["tables"] += 1
            totals["eligible_cells"] += audit["eligible_cells"]
            totals["chosen_cells"] += audit["chosen_cells"]
            totals["changed_cells"] += audit["changed_cells"]
            if audit["eligible_cells"] == 0:
                totals["tables_with_zero_eligible"] += 1

            if audit_f:
                audit_f.write(json.dumps(audit, ensure_ascii=False) + "\n")

            if line_no % 200 == 0:
                logger.info("Processed %d lines...", line_no)

    if audit_f:
        audit_f.close()

    
    avg_eligible = totals["eligible_cells"] / totals["tables"] if totals["tables"] else 0.0
    avg_chosen = totals["chosen_cells"] / totals["tables"] if totals["tables"] else 0.0
    avg_changed = totals["changed_cells"] / totals["tables"] if totals["tables"] else 0.0

    logger.info("Done.")
    logger.info("Tables processed: %d", totals["tables"])
    logger.info("Total eligible cells: %d (avg %.2f/table)", totals["eligible_cells"], avg_eligible)
    logger.info("Total chosen cells: %d (avg %.2f/table)", totals["chosen_cells"], avg_chosen)
    logger.info("Total changed cells: %d (avg %.2f/table)", totals["changed_cells"], avg_changed)
    logger.info("Tables with zero eligible cells: %d", totals["tables_with_zero_eligible"])

    if totals["chosen_cells"] > 0:
        logger.info("Change rate among chosen cells: %.2f%%",
                    100.0 * totals["changed_cells"] / totals["chosen_cells"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_tables", required=True, help="Input tables JSONL (subset tables).")
    ap.add_argument("--out_tables", required=True, help="Output perturbed tables JSONL.")
    ap.add_argument("--severity", type=int, choices=[1, 2], required=True, help="Perturbation severity level.")
    ap.add_argument("--cell_fraction", type=float, default=0.20, help="Fraction of eligible cells per table.")
    ap.add_argument("--seed", type=int, default=42, help="Global seed; per-table deterministic seeding is derived.")
    ap.add_argument("--audit_path", default=None, help="Optional JSONL audit output path.")
    ap.add_argument("--log_path", default=None, help="Optional log file path (in addition to console).")
    ap.add_argument("--verbose", action="store_true", help="Enable debug logging to console.")
    ap.add_argument("--min_cell_len", type=int, default=4, help="Minimum cell string length to be eligible.")
    ap.add_argument("--no_skip_numeric", action="store_true", help="If set, numeric-only cells are eligible too.")
    ap.add_argument("--audit_cell_examples", type=int, default=5, help="Max changed-cell examples stored per table.")
    args = ap.parse_args()

    run(
        in_tables=args.in_tables,
        out_tables=args.out_tables,
        severity=args.severity,
        cell_fraction=args.cell_fraction,
        seed=args.seed,
        audit_path=args.audit_path,
        log_path=args.log_path,
        verbose=args.verbose,
        min_cell_len=args.min_cell_len,
        skip_numeric=(not args.no_skip_numeric),
        audit_cell_examples=args.audit_cell_examples,
    )


if __name__ == "__main__":
    main()
