#!/usr/bin/env python3
import argparse
import hashlib
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple


STOPWORDS = {
    "of", "the", "and", "for", "in", "on", "to", "a", "an", "by", "with", "from"
}

PHRASE_MAP = {
    "date of birth": "DOB",
    "birth date": "DOB",
    "social security number": "SSN",
    "zip code": "ZIP",
    "postal code": "ZIP",
    "year of birth": "YOB",
    "place of birth": "POB",
    "first name": "FNAME",
    "last name": "LNAME",
    "full name": "NAME",
    "phone number": "PHONE",
    "telephone number": "TEL",
    "email address": "EMAIL",
    "e mail": "EMAIL",
}

TOKEN_MAP = {
    "department": "DEPT",
    "dep": "DEPT",
    "number": "NO",
    "no.": "NO",
    "num": "NO",
    "count": "CT",
    "quantity": "QTY",
    "total": "TOT",
    "average": "AVG",
    "mean": "AVG",
    "maximum": "MAX",
    "minimum": "MIN",
    "percentage": "PCT",
    "percent": "PCT",
    "international": "INTL",
    "national": "NATL",
    "address": "ADDR",
    "street": "ST",
    "avenue": "AVE",
    "road": "RD",
    "telephone": "TEL",
    "phone": "PHONE",
    "mobile": "MOB",
    "identifier": "ID",
    "id": "ID",
    "code": "CD",
    "description": "DESC",
    "category": "CAT",
    "information": "INFO",
    "rating": "RATE",
    "score": "SCR",
    "year": "YR",
    "month": "MO",
    "day": "DY",
    "date": "DT",
    "birth": "B",
}


TOKEN_SPLIT_RE = re.compile(r"[ \t\r\n\-_\/\\\.,:;()\[\]{}]+")
NONALNUM_RE = re.compile(r"[^A-Za-z0-9]+")


def stable_int_seed(global_seed: int, table_id: str) -> int:
    h = hashlib.sha1(f"{global_seed}||{table_id}".encode("utf-8")).hexdigest()
    return int(h[:12], 16)


def setup_logger(log_path: Optional[str], verbose: bool) -> logging.Logger:
    logger = logging.getLogger("header_perturb")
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


def normalize_phrase(s: str) -> str:
    s = s.strip().lower()
    s = NONALNUM_RE.sub(" ", s)
    s = " ".join(s.split())
    return s


def tokenize_header(s: str) -> List[str]:
    parts = [p for p in TOKEN_SPLIT_RE.split(s.strip()) if p]
    return parts


def abbreviate_tokens(tokens: List[str]) -> List[str]:
    out = []
    for t in tokens:
        t_norm = normalize_phrase(t) 
        t_norm = t_norm.split(" ")[0] if t_norm else ""
        if not t_norm:
            continue

        if t_norm in STOPWORDS:
            continue

        if t_norm.isdigit():
            out.append(t_norm)
            continue

        if t.isupper() and len(t) <= 6:
            out.append(t)
            continue

        if t_norm in TOKEN_MAP:
            out.append(TOKEN_MAP[t_norm])
        else:
            out.append(t_norm.upper())
    return out


def acronymize(tokens: List[str]) -> str:
    letters = []
    for t in tokens:
        if not t:
            continue
        if t.isdigit():
            letters.append(t)
            continue
        for ch in t:
            if ch.isalnum():
                letters.append(ch.upper())
                break
    return "".join(letters)


def transform_header(header: str, severity: int) -> str:
    h_norm = normalize_phrase(header)
    if h_norm in PHRASE_MAP:
        return PHRASE_MAP[h_norm]

    tokens = tokenize_header(header)
    abbr_tokens = abbreviate_tokens(tokens)

    if severity == 1:
        out = " ".join(abbr_tokens).strip()
        if len(out) < 2:
            return header.strip().upper()
        return out

        if not abbr_tokens:
            return header.strip().upper()

    acr = acronymize(abbr_tokens)
    if len(acr) < 2 and len(tokens) >= 2:
        out = " ".join(abbr_tokens).strip()
        return out if out else header.strip().upper()
    return acr


def make_unique(headers: List[str]) -> Tuple[List[str], int]:
    seen: Dict[str, int] = {}
    out: List[str] = []
    collisions = 0

    for h in headers:
        if h not in seen:
            seen[h] = 1
            out.append(h)
        else:
            seen[h] += 1
            collisions += 1
            out.append(f"{h}_{seen[h]}") 
    return out, collisions


def perturb_table_headers(
    table: Dict[str, Any],
    severity: int,
    global_seed: int,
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

    new_header_raw = [transform_header(h, severity) for h in header]
    new_header, collisions = make_unique(new_header_raw)

    perturbed = {
        "table_id": table_id,
        "header": new_header,
        "types": types,
        "rows": rows, 
    }

    audit = {
        "table_id": table_id,
        "severity": severity,
        "num_rows": len(rows),
        "num_cols": len(header),
        "collisions_resolved": collisions,
        "header_map": [{"old": o, "new": n} for o, n in zip(header, new_header)],
    }

    logger.debug("Table %s: cols=%d collisions=%d", table_id, len(header), collisions)
    return perturbed, audit


def run(
    in_tables: str,
    out_tables: str,
    severity: int,
    seed: int,
    audit_path: Optional[str],
    log_path: Optional[str],
    verbose: bool,
) -> None:
    logger = setup_logger(log_path=log_path, verbose=verbose)
    logger.info("Starting header perturbation (acronyms/abbreviations)")
    logger.info("Input tables:  %s", in_tables)
    logger.info("Output tables: %s", out_tables)
    logger.info("Severity:      %d (1=abbrev, 2=acronym)", severity)
    logger.info("Global seed:   %d (reserved for determinism)", seed)
    if audit_path:
        logger.info("Audit JSONL:   %s", audit_path)

    totals = {
        "tables": 0,
        "total_cols": 0,
        "tables_with_collisions": 0,
        "total_collisions": 0,
    }

    audit_f = open(audit_path, "w", encoding="utf-8") if audit_path else None

    with open(in_tables, "r", encoding="utf-8") as fin, open(out_tables, "w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue
            table = json.loads(line)

            perturbed, audit = perturb_table_headers(
                table=table,
                severity=severity,
                global_seed=seed,
                logger=logger,
            )

            fout.write(json.dumps(perturbed, ensure_ascii=False) + "\n")
            if audit_f:
                audit_f.write(json.dumps(audit, ensure_ascii=False) + "\n")

            totals["tables"] += 1
            totals["total_cols"] += audit["num_cols"]
            if audit["collisions_resolved"] > 0:
                totals["tables_with_collisions"] += 1
                totals["total_collisions"] += audit["collisions_resolved"]

            if line_no % 200 == 0:
                logger.info("Processed %d lines...", line_no)

    if audit_f:
        audit_f.close()

    avg_cols = totals["total_cols"] / totals["tables"] if totals["tables"] else 0.0
    logger.info("Done.")
    logger.info("Tables processed: %d", totals["tables"])
    logger.info("Average cols/table: %.2f", avg_cols)
    logger.info("Tables with collisions: %d", totals["tables_with_collisions"])
    logger.info("Total collisions resolved: %d", totals["total_collisions"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_tables", required=True)
    ap.add_argument("--out_tables", required=True)
    ap.add_argument("--severity", type=int, choices=[1, 2], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--audit_path", default=None)
    ap.add_argument("--log_path", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    run(
        in_tables=args.in_tables,
        out_tables=args.out_tables,
        severity=args.severity,
        seed=args.seed,
        audit_path=args.audit_path,
        log_path=args.log_path,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
