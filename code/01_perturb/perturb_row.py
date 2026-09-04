#!/usr/bin/env python3
import argparse
import hashlib
import json
import logging
import random
from typing import Any, Dict, List, Optional, Tuple


def stable_int_seed(global_seed: int, table_id: str) -> int:
    h = hashlib.sha1(f"{global_seed}||{table_id}".encode("utf-8")).hexdigest()
    return int(h[:12], 16)


def setup_logger(log_path: Optional[str], verbose: bool) -> logging.Logger:
    logger = logging.getLogger("row_perturb")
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


def compute_old_to_new(new_to_old: List[int]) -> List[int]:
    n = len(new_to_old)
    old_to_new = [0] * n
    for new_pos, old_pos in enumerate(new_to_old):
        old_to_new[old_pos] = new_pos
    return old_to_new


def mapping_hash(old_to_new: List[int]) -> str:
    payload = ",".join(map(str, old_to_new)).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:16]


def apply_row_shuffle(
    table: Dict[str, Any],
    global_seed: int,
    emit_full_mapping: bool,
    mapping_max_rows: int,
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

    n_rows = len(rows)

    rng = random.Random(stable_int_seed(global_seed, str(table_id)))
    new_to_old = list(range(n_rows))
    rng.shuffle(new_to_old)
    old_to_new = compute_old_to_new(new_to_old)

    perturbed = {
        "table_id": table_id,
        "header": header,
        "types": types,
        "rows": [rows[i] for i in new_to_old],
    }

    is_noop = (new_to_old == list(range(n_rows)))
    k = min(10, n_rows)

    audit: Dict[str, Any] = {
        "table_id": table_id,
        "num_rows": n_rows,
        "num_cols": len(header),
        "seed_mode": "per-table",
        "global_seed": global_seed,
        "is_noop": is_noop,
        "mapping_hash": mapping_hash(old_to_new) if n_rows > 0 else None,
        "perm_preview_new_to_old": new_to_old[:k],   
        "perm_preview_old_to_new": old_to_new[:k],  
        "new_to_old": None,
        "old_to_new": None,
    }

    if emit_full_mapping and n_rows <= mapping_max_rows:
        audit["new_to_old"] = new_to_old
        audit["old_to_new"] = old_to_new

    logger.debug("Table %s: rows=%d noop=%s", table_id, n_rows, is_noop)
    return perturbed, audit


def run(
    in_tables: str,
    out_tables: str,
    seed: int,
    audit_path: Optional[str],
    log_path: Optional[str],
    verbose: bool,
    emit_full_mapping: bool,
    mapping_max_rows: int,
) -> None:
    logger = setup_logger(log_path=log_path, verbose=verbose)
    logger.info("Starting row-order perturbation (full row permutation)")
    logger.info("Input tables:  %s", in_tables)
    logger.info("Output tables: %s", out_tables)
    logger.info("Global seed:   %d (per-table deterministic)", seed)
    logger.info("Emit full mapping: %s (max rows: %d)", emit_full_mapping, mapping_max_rows)
    if audit_path:
        logger.info("Audit JSONL:   %s", audit_path)

    totals = {"tables": 0, "total_rows": 0, "noop_tables": 0, "tables_with_full_mapping": 0}

    audit_f = open(audit_path, "w", encoding="utf-8") if audit_path else None

    with open(in_tables, "r", encoding="utf-8") as fin, open(out_tables, "w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue
            table = json.loads(line)

            perturbed, audit = apply_row_shuffle(
                table=table,
                global_seed=seed,
                emit_full_mapping=emit_full_mapping,
                mapping_max_rows=mapping_max_rows,
                logger=logger,
            )

            fout.write(json.dumps(perturbed, ensure_ascii=False) + "\n")
            if audit_f:
                audit_f.write(json.dumps(audit, ensure_ascii=False) + "\n")

            totals["tables"] += 1
            totals["total_rows"] += audit["num_rows"]
            if audit["is_noop"]:
                totals["noop_tables"] += 1
            if audit.get("old_to_new") is not None:
                totals["tables_with_full_mapping"] += 1

            if line_no % 200 == 0:
                logger.info("Processed %d lines...", line_no)

    if audit_f:
        audit_f.close()

    avg_rows = totals["total_rows"] / totals["tables"] if totals["tables"] else 0.0
    logger.info("Done.")
    logger.info("Tables processed: %d", totals["tables"])
    logger.info("Average rows/table: %.2f", avg_rows)
    logger.info("No-op tables (0–1 row or identity): %d", totals["noop_tables"])
    if emit_full_mapping:
        logger.info("Tables with full mapping stored: %d", totals["tables_with_full_mapping"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_tables", required=True, help="Input tables JSONL (subset tables).")
    ap.add_argument("--out_tables", required=True, help="Output perturbed tables JSONL.")
    ap.add_argument("--seed", type=int, default=42, help="Global seed; per-table deterministic derived.")
    ap.add_argument("--audit_path", default=None, help="Optional JSONL audit output path.")
    ap.add_argument("--log_path", default=None, help="Optional log file path (in addition to console).")
    ap.add_argument("--verbose", action="store_true", help="Enable debug logging to console.")
    ap.add_argument("--emit_full_mapping", action="store_true",
                    help="If set, store full row-index mappings in audit for tables up to --mapping_max_rows.")
    ap.add_argument("--mapping_max_rows", type=int, default=200,
                    help="Max rows for which full mapping is stored when --emit_full_mapping is set.")
    args = ap.parse_args()

    run(
        in_tables=args.in_tables,
        out_tables=args.out_tables,
        seed=args.seed,
        audit_path=args.audit_path,
        log_path=args.log_path,
        verbose=args.verbose,
        emit_full_mapping=args.emit_full_mapping,
        mapping_max_rows=args.mapping_max_rows,
    )


if __name__ == "__main__":
    main()
