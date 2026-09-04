import os
import re
import json
import csv
import time
import glob
import random
import argparse
import pandas as pd
from collections import Counter, defaultdict


def iter_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def strip_outer_quotes(s):
    s = str(s).strip()
    if len(s) >= 2 and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'")):
        return s[1:-1].strip()
    return s


def normalize_answer(s):
    if s is None:
        return ""
    s = strip_outer_quotes(str(s).strip())
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def split_listish(s):
    s = normalize_answer(s)
    if not s:
        return []
    parts = [p.strip() for p in re.split(r"\s*(?:,|;|\||/)\s*", s) if p.strip()]
    return parts if parts else [s]


def tokenize(s):
    s = normalize_answer(s)
    if not s:
        return []
    return re.findall(r"[a-z0-9]+(?::[a-z0-9]+)*", s)


def em_score(pred, gold):
    p_parts = split_listish(pred)
    g_parts = split_listish(gold)
    if not p_parts and not g_parts:
        return 1
    if len(p_parts) <= 1 and len(g_parts) <= 1:
        return int(normalize_answer(pred) == normalize_answer(gold))
    return int(sorted(p_parts) == sorted(g_parts))


def f1_for_tokens(p_toks, g_toks):
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    p_cnt = Counter(p_toks)
    g_cnt = Counter(g_toks)
    common = p_cnt & g_cnt
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def f1_score(pred, gold):
    p_parts = split_listish(pred)
    g_parts = split_listish(gold)
    if len(p_parts) <= 1 and len(g_parts) <= 1:
        return f1_for_tokens(tokenize(pred), tokenize(gold))
    if not p_parts and not g_parts:
        return 1.0
    if not p_parts or not g_parts:
        return 0.0
    scores = []
    for gp in g_parts:
        gt = tokenize(gp)
        best = 0.0
        for pp in p_parts:
            best = max(best, f1_for_tokens(tokenize(pp), gt))
        scores.append(best)
    return sum(scores) / len(scores) if scores else 0.0


def default_perturb_from_dataset(dataset):
    ds = str(dataset).lower()
    if "clean" in ds:
        return "clean", 0
    m = re.search(r"(hdr|header)[_\-]l(\d+)", ds)
    if m:
        return "hdr", int(m.group(2))
    m = re.search(r"cell[_\-]l(\d+)", ds)
    if m:
        return "cell", int(m.group(1))
    if "row" in ds:
        return "row", 1
    if "col" in ds:
        return "col", 1
    return "other", 1


def perturb_str(ptype, plevel):
    ptype = str(ptype or "").strip().lower()
    try:
        plevel = int(plevel)
    except Exception:
        plevel = 0
    if ptype == "clean":
        return "clean"
    if ptype in ("cell", "hdr"):
        return f"{ptype}_L{plevel}"
    if ptype in ("row", "col"):
        return ptype
    if ptype:
        return f"{ptype}_L{plevel}"
    return "unknown"


def call_with_retry(fn, max_retries=8, base_sleep=1.0, max_sleep=60.0):
    last_err = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:
            msg = str(e).lower()
            is_rate = ("rate limit" in msg) or ("429" in msg)
            is_over = ("overloaded" in msg) or ("temporarily unavailable" in msg) or ("server busy" in msg)
            if not (is_rate or is_over):
                raise
            last_err = e
            if attempt == max_retries:
                raise
            sleep = min(max_sleep, base_sleep * (2 ** attempt))
            sleep *= (0.5 + random.random())
            time.sleep(sleep)
    raise last_err


def make_judge_prompt(question, gold, pred):
    return (
        "You are grading a table-question-answering system.\n"
        "Given a question, a gold answer, and a model prediction, decide if the prediction should be counted as correct.\n"
        "Be strict: the prediction must contain all and only the correct answer(s).\n"
        "Ignore superficial formatting differences (quotes, casing, extra spaces, comma order).\n\n"
        f"QUESTION: {question}\n"
        f"GOLD: {gold}\n"
        f"PREDICTION: {pred}\n\n"
        "Return ONLY one character: 1 if correct, 0 if incorrect.\n"
        "Answer:"
    )


def resolve_judge_config(args):
    base_url = args.judge_base_url or os.getenv("JUDGE_BASE_URL") or "https://router.huggingface.co/v1"
    model = args.judge_model or os.getenv("JUDGE_MODEL") or "Qwen/Qwen2.5-72B-Instruct"
    api_key = (
        args.judge_api_key
        or os.getenv("JUDGE_API_KEY")
        or os.getenv("HF_TOKEN")
        or os.getenv("JUDGE_TOKEN")
        or ""
    )
    if not api_key:
        api_key = input("Judge API key not found in env. Paste key (used only for this run): ").strip()
    if not api_key:
        raise ValueError("Judge API key is required")
    return base_url, model, api_key


def build_judge(base_url, model, api_key):
    from openai import OpenAI
    client = OpenAI(base_url=base_url, api_key=api_key)

    def judge_one(question, gold, pred):
        prompt = make_judge_prompt(question, gold, pred)

        def do_call():
            return client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a strict grader. Output only 0 or 1."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_tokens=2,
            )

        resp = call_with_retry(do_call)
        txt = (resp.choices[0].message.content or "").strip()
        m = re.search(r"[01]", txt)
        return int(m.group(0)) if m else 0

    return judge_one


def parse_gold_hit_filename(path):
    base = os.path.basename(path)
    suffix = ".per_question_gold_hit.jsonl"
    if not base.endswith(suffix):
        raise ValueError(base)
    return base[: -len(suffix)]


def load_gold_hit_map(glob_pattern):
    gold_hit_map = {}
    if not glob_pattern:
        return gold_hit_map
    for p in sorted(glob.glob(glob_pattern)):
        dataset = parse_gold_hit_filename(p)
        per_id = {}
        for r in iter_jsonl(p):
            per_id[str(r["id"])] = bool(r["gold_cell_perturbed"])
        gold_hit_map[dataset] = per_id
    return gold_hit_map


def parse_run_filename(path):
    base = os.path.basename(path)
    if not base.endswith(".jsonl"):
        raise ValueError(base)
    base = base[:-6]
    parts = base.split(".")
    if len(parts) < 2:
        raise ValueError(f"Unexpected run filename: {base}")
    model = parts[-1]
    dataset = ".".join(parts[:-1])
    return dataset, model


def parse_csv_set(s):
    s = (s or "").strip()
    if not s:
        return None
    items = [x.strip() for x in s.split(",") if x.strip()]
    return set(items) if items else None


def parse_pairs(s):
    s = (s or "").strip()
    if not s:
        return []
    out = []
    for part in s.split(";"):
        part = part.strip()
        if not part:
            continue
        bits = [x.strip() for x in part.split(",") if x.strip()]
        if len(bits) != 2:
            continue
        out.append((bits[0], bits[1]))
    return out


def paired_bootstrap_delta(xs, ys, n_boot, seed):
    rng = random.Random(seed)
    n = len(xs)
    diffs = []
    for _ in range(n_boot):
        s = 0.0
        for _j in range(n):
            i = rng.randrange(n)
            s += (xs[i] - ys[i])
        diffs.append(s / n)
    diffs.sort()
    mean = sum(diffs) / len(diffs)
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[int(0.975 * len(diffs))]
    p = min(
        (sum(1 for d in diffs if d <= 0.0) / len(diffs)),
        (sum(1 for d in diffs if d >= 0.0) / len(diffs)),
    )
    p = 2 * p
    p = max(0.0, min(1.0, p))
    return mean, lo, hi, p


def holm_bonferroni(pvals):
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for k, i in enumerate(order):
        val = (m - k) * pvals[i]
        val = max(val, prev)
        val = min(1.0, val)
        adj[i] = val
        prev = val
    return adj


def apply_holm_by_family(rows, family_cols):
    if not rows:
        return rows
    buckets = defaultdict(list)
    for i, r in enumerate(rows):
        key = tuple(r.get(c, "") for c in family_cols)
        buckets[key].append(i)
    for _key, idxs in buckets.items():
        pvals = [rows[i]["p_two_sided"] for i in idxs]
        adj = holm_bonferroni(pvals)
        for i, ph in zip(idxs, adj):
            rows[i]["p_holm"] = ph
    for r in rows:
        if "p_holm" not in r:
            r["p_holm"] = 1.0
    return rows


def build_pairwise(df, group_cols, metric, n_boot, seed, pairs):
    key_cols = group_cols + ["ex_key"]
    out_rows = []

    grouped = df.groupby(group_cols, sort=False) if group_cols else [((), df)]
    for gkey, g in grouped:
        by_model = {}
        for m, gm in g.groupby("model", sort=False):
            tmp = gm[key_cols + [metric]].copy()
            tmp = tmp.dropna(subset=[metric])
            by_model[m] = tmp

        ms = sorted(by_model.keys())
        use_pairs = pairs if pairs else [(ms[i], ms[j]) for i in range(len(ms)) for j in range(i + 1, len(ms))]

        for a, b in use_pairs:
            if a not in by_model or b not in by_model:
                continue
            ma = by_model[a]
            mb = by_model[b]
            merged = ma.merge(mb, on=key_cols, suffixes=("_a", "_b"))
            if len(merged) == 0:
                continue
            xa = merged[f"{metric}_a"].astype(float).tolist()
            xb = merged[f"{metric}_b"].astype(float).tolist()
            mean, lo, hi, pval = paired_bootstrap_delta(xa, xb, n_boot=n_boot, seed=seed)

            row = {
                "metric": metric,
                "model_a": a,
                "model_b": b,
                "n": len(merged),
                "delta_a_minus_b": mean,
                "ci95_low": lo,
                "ci95_high": hi,
                "p_two_sided": pval,
                "delta_pp": mean * 100.0,
                "ci95_low_pp": lo * 100.0,
                "ci95_high_pp": hi * 100.0,
            }
            if group_cols:
                if isinstance(gkey, tuple):
                    for k, v in zip(group_cols, gkey):
                        row[k] = v
                else:
                    row[group_cols[0]] = gkey
            out_rows.append(row)

    if group_cols:
        out_rows.sort(key=lambda r: tuple(r.get(c, "") for c in group_cols) + (r["metric"], r["model_a"], r["model_b"]))
    else:
        out_rows.sort(key=lambda r: (r["metric"], r["model_a"], r["model_b"]))

    return out_rows


def dedupe_keys(df, keys, sort_cols, label):
    dup = df.duplicated(keys, keep=False)
    if dup.any():
        print(f"\n=== WARNING: duplicates detected for {label} keys={keys} (showing up to 50) ===")
        show_cols = list(dict.fromkeys(keys + ["dataset", "perturb", "perturb_type", "perturb_level", "model", "ex_key", "_run_file", "id", "base_id"]))
        show_cols = [c for c in show_cols if c in df.columns]
        print(df.loc[dup, show_cols].head(50).to_string(index=False))
        before = len(df)
        df = df.sort_values(sort_cols).drop_duplicates(keys, keep="first").reset_index(drop=True)
        after = len(df)
        print(f"Dropped {before - after} rows deterministically.")
    return df


def aggregate_by_dataset_model(df):
    agg = df.groupby(["dataset", "model"], sort=False).agg(
        n=("ex_key", "count"),
        em=("em", "mean"),
        f1=("f1", "mean"),
        laj=("laj", "mean"),
        laj_coverage=("judge_used", "mean"),
    ).reset_index()
    agg["em"] *= 100.0
    agg["f1"] *= 100.0
    agg["laj"] *= 100.0
    agg["laj_coverage"] *= 100.0
    return agg.sort_values(["dataset", "model"]).reset_index(drop=True)


def aggregate_by_dataset_perturb_model(df):
    agg = df.groupby(["dataset", "perturb_type", "perturb_level", "perturb", "model"], sort=False).agg(
        n=("ex_key", "count"),
        em=("em", "mean"),
        f1=("f1", "mean"),
        laj=("laj", "mean"),
        laj_coverage=("judge_used", "mean"),
    ).reset_index()
    agg["em"] *= 100.0
    agg["f1"] *= 100.0
    agg["laj"] *= 100.0
    agg["laj_coverage"] *= 100.0
    return agg.sort_values(["dataset", "perturb_type", "perturb_level", "perturb", "model"]).reset_index(drop=True)


def aggregate_by_dataset_perturb_goldhit_model(df):
    d = df[df["gold_cell_perturbed"].notna()].copy()
    if d.empty:
        return d
    agg = d.groupby(["dataset", "perturb_type", "perturb_level", "perturb", "gold_cell_perturbed", "model"], sort=False).agg(
        n=("ex_key", "count"),
        em=("em", "mean"),
        f1=("f1", "mean"),
        laj=("laj", "mean"),
        laj_coverage=("judge_used", "mean"),
    ).reset_index()
    agg["em"] *= 100.0
    agg["f1"] *= 100.0
    agg["laj"] *= 100.0
    agg["laj_coverage"] *= 100.0
    return agg.sort_values(["dataset", "perturb_type", "perturb_level", "perturb", "gold_cell_perturbed", "model"]).reset_index(drop=True)


def print_table(df, title, cols):
    if df.empty:
        return
    view = df.copy()
    for c in ("em", "f1", "laj", "laj_coverage"):
        if c in view.columns:
            def fmt(x):
                if pd.isna(x):
                    return ""
                return f"{float(x):.2f}"
            view[c] = view[c].map(fmt)
    print(f"\n=== {title} ===")
    print(view[cols].to_string(index=False))


def print_significance_summary(sig_rows, top_k=25):
    print("\n=== Significance summary ===")
    if not sig_rows:
        print("No pairwise comparisons produced (check overlap and that LaJ has judged rows).")
        return
    sdf = pd.DataFrame(sig_rows)
    for c in ["p_two_sided", "p_holm", "delta_pp", "ci95_low_pp", "ci95_high_pp"]:
        if c in sdf.columns:
            sdf[c] = pd.to_numeric(sdf[c], errors="coerce")
    total = len(sdf)
    n05 = int((sdf["p_holm"] <= 0.05).sum()) if "p_holm" in sdf.columns else 0
    n01 = int((sdf["p_holm"] <= 0.01).sum()) if "p_holm" in sdf.columns else 0
    print(f"Comparisons: {total} | p_holm<=0.05: {n05} | p_holm<=0.01: {n01}")
    cols = ["dataset", "perturb", "metric", "model_a", "model_b", "n", "delta_pp", "ci95_low_pp", "ci95_high_pp", "p_two_sided", "p_holm"]
    cols = [c for c in cols if c in sdf.columns]
    top = sdf.sort_values(["p_holm", "dataset", "perturb", "metric", "model_a", "model_b"], na_position="last").head(top_k).copy()
    def fmt4(x):
        if pd.isna(x):
            return ""
        return f"{float(x):.4f}"
    for c in ["delta_pp", "ci95_low_pp", "ci95_high_pp", "p_two_sided", "p_holm"]:
        if c in top.columns:
            top[c] = top[c].map(fmt4)
    print(f"\nTop {min(top_k, len(top))} by Holm-corrected p-value:")
    print(top[cols].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_glob", required=True)
    ap.add_argument("--gold_hit_glob", default="",
                     help="Optional glob for *.per_question_gold_hit.jsonl files (from perturb_cell_gold_audit.py) "
                          "to stratify accuracy by whether the gold cell was perturbed.")
    ap.add_argument("--out_dir", default="./eval_out")
    ap.add_argument("--datasets", default="")
    ap.add_argument("--models", default="")
    ap.add_argument("--example_ids", default="")
    ap.add_argument("--example_ids_file", default="")
    ap.add_argument("--max_examples_per_group", type=int, default=0)
    ap.add_argument("--do_laj", action="store_true")
    ap.add_argument("--judge_only_on_disagree", action="store_true")
    ap.add_argument("--skip_judge_if_f1_ge", type=float, default=0.999)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--pairs", default="")
    ap.add_argument("--sig_top_k", type=int, default=25)
    ap.add_argument("--judge_model", default="")
    ap.add_argument("--judge_base_url", default="")
    ap.add_argument("--judge_api_key", default="")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if "," in args.runs_glob:
        run_paths = [x.strip() for x in args.runs_glob.split(",") if x.strip()]
    else:
        run_paths = sorted(glob.glob(args.runs_glob))
    if not run_paths:
        raise ValueError("No run files found")

    include_datasets = parse_csv_set(args.datasets)
    include_models = parse_csv_set(args.models)

    include_ids = None
    if args.example_ids_file:
        ids = set()
        with open(args.example_ids_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    ids.add(line)
        include_ids = ids
    elif args.example_ids:
        include_ids = parse_csv_set(args.example_ids)

    rows = []
    for p in run_paths:
        ds_from_name, m_from_name = parse_run_filename(p)
        for r in iter_jsonl(p):
            ds = r.get("dataset") or ds_from_name
            m = r.get("model") or m_from_name
            if include_datasets and ds not in include_datasets:
                continue
            if include_models and m not in include_models:
                continue
            rid = str(r.get("id", "") or "")
            bid = str(r.get("base_id", "") or "")
            if include_ids is not None and rid not in include_ids and bid not in include_ids:
                continue
            if str(r.get("status", "")) != "ok":
                continue
            r["_run_file"] = os.path.basename(p)
            r["dataset"] = ds
            r["model"] = m
            rows.append(r)

    if not rows:
        raise ValueError("No rows loaded from runs after filters")

    df = pd.DataFrame(rows)

    for col in ["gold", "prediction", "question", "dataset", "model", "id"]:
        if col not in df.columns:
            raise ValueError(f"Missing required column in runs: {col}")
        df[col] = df[col].fillna("")

    if "base_id" not in df.columns:
        df["base_id"] = ""
    else:
        df["base_id"] = df["base_id"].fillna("")

    if "perturb_type" not in df.columns or "perturb_level" not in df.columns:
        pt = []
        pl = []
        for ds in df["dataset"].astype(str).tolist():
            a, b = default_perturb_from_dataset(ds)
            pt.append(a)
            pl.append(b)
        df["perturb_type"] = pt
        df["perturb_level"] = pl
    else:
        df["perturb_type"] = df["perturb_type"].fillna("")
        df["perturb_level"] = df["perturb_level"].fillna(0)

    df["perturb_level"] = df["perturb_level"].apply(lambda x: int(x) if str(x).strip() != "" else 0)
    df["perturb"] = [perturb_str(a, b) for a, b in zip(df["perturb_type"], df["perturb_level"])]

    df["ex_key"] = df["base_id"].astype(str)
    df.loc[df["ex_key"].str.len() == 0, "ex_key"] = df.loc[df["ex_key"].str.len() == 0, "id"].astype(str)

    gold_hit_map = load_gold_hit_map(args.gold_hit_glob)
    df["gold_cell_perturbed"] = df.apply(
        lambda row: gold_hit_map.get(row["dataset"], {}).get(str(row["id"])),
        axis=1,
    )

    df["_stable_key"] = (
        df["dataset"].astype(str)
        + "||" + df["perturb"].astype(str)
        + "||" + df["model"].astype(str)
        + "||" + df["ex_key"].astype(str)
        + "||" + df["_run_file"].astype(str)
    )
    df = df.sort_values(["_stable_key"]).reset_index(drop=True)

    print("\n=== Perturb detection sanity ===")
    det = df.groupby(["dataset", "perturb_type", "perturb_level", "perturb"], sort=False).size().reset_index(name="n_rows")
    print(det.to_string(index=False))

    if args.max_examples_per_group and args.max_examples_per_group > 0:
        df = df.sort_values(["dataset", "perturb", "model", "ex_key"]).groupby(["dataset", "perturb", "model"], sort=False).head(args.max_examples_per_group)
        df = df.reset_index(drop=True)
        print(f"\nCapped to max_examples_per_group={args.max_examples_per_group} per (dataset, perturb, model). Rows now: {len(df)}")

    judge = None
    judge_model = ""
    judge_base_url = ""
    if args.do_laj:
        judge_base_url, judge_model, judge_api_key = resolve_judge_config(args)
        judge = build_judge(judge_base_url, judge_model, judge_api_key)

    perex_path = os.path.join(args.out_dir, "per_example_scored.csv")
    ems = []
    f1s = []
    lajs = []
    judge_used = []
    judge_skip_reason = []
    audit = defaultdict(lambda: defaultdict(int))

    with open(perex_path, "w", encoding="utf-8", newline="") as f_out:
        w = csv.writer(f_out)
        w.writerow([
            "run_file",
            "dataset",
            "perturb_type",
            "perturb_level",
            "perturb",
            "base_id",
            "id",
            "ex_key",
            "question",
            "gold",
            "prediction",
            "model",
            "em",
            "f1",
            "laj",
            "judge_used",
            "judge_skip_reason",
            "gold_cell_perturbed",
        ])

        for r in df.itertuples(index=False):
            run_file = str(getattr(r, "_run_file", ""))
            dataset = str(getattr(r, "dataset", ""))
            ptype = str(getattr(r, "perturb_type", ""))
            plevel = int(getattr(r, "perturb_level", 0))
            perturb = str(getattr(r, "perturb", ""))
            base_id = str(getattr(r, "base_id", ""))
            rid = str(getattr(r, "id", ""))
            ex_key = str(getattr(r, "ex_key", ""))
            question = str(getattr(r, "question", ""))
            gold = str(getattr(r, "gold", ""))
            pred = str(getattr(r, "prediction", ""))
            model = str(getattr(r, "model", ""))
            gold_cell_perturbed = getattr(r, "gold_cell_perturbed", None)

            em = int(em_score(pred, gold))
            f1 = float(f1_score(pred, gold))

            laj = None
            used = 0
            reason = "no_laj"

            if args.do_laj:
                need_judge = True
                reason = "judge_default"

                if args.judge_only_on_disagree:
                    if em == 1:
                        need_judge = False
                        reason = "skip_em1"
                    elif f1 >= float(args.skip_judge_if_f1_ge):
                        need_judge = False
                        reason = "skip_high_f1"
                    else:
                        reason = "judge_borderline"

                if not gold.strip() or not pred.strip():
                    need_judge = False
                    reason = "skip_empty_gold_or_pred"

                if need_judge:
                    laj = int(judge(question, gold, pred))
                    used = 1
                    reason = "judged"
                else:
                    laj = None
                    used = 0
            else:
                laj = None
                used = 0

            ems.append(em)
            f1s.append(f1)
            lajs.append(laj)
            judge_used.append(int(used))
            judge_skip_reason.append(reason)

            audit[(dataset, model)]["n"] += 1
            if args.do_laj:
                if used:
                    audit[(dataset, model)]["n_judged"] += 1
                if reason == "skip_em1":
                    audit[(dataset, model)]["n_skipped_em1"] += 1
                elif reason == "skip_high_f1":
                    audit[(dataset, model)]["n_skipped_high_f1"] += 1
                elif reason == "skip_empty_gold_or_pred":
                    audit[(dataset, model)]["n_empty_gold_or_pred"] += 1

            w.writerow([
                run_file,
                dataset,
                ptype,
                plevel,
                perturb,
                base_id,
                rid,
                ex_key,
                question,
                gold,
                pred,
                model,
                em,
                f"{f1:.6f}",
                "" if laj is None else int(laj),
                used,
                reason,
                "" if pd.isna(gold_cell_perturbed) else bool(gold_cell_perturbed),
            ])

    df["em"] = ems
    df["f1"] = f1s
    df["laj"] = pd.to_numeric(pd.Series(lajs), errors="coerce")
    df["judge_used"] = judge_used
    df["judge_skip_reason"] = judge_skip_reason

    df = dedupe_keys(
        df,
        keys=["dataset", "perturb", "model", "ex_key"],
        sort_cols=["dataset", "perturb", "model", "ex_key", "_run_file", "id", "base_id"],
        label="pairing",
    )
    df = dedupe_keys(
        df,
        keys=["dataset", "model", "ex_key"],
        sort_cols=["dataset", "perturb", "model", "ex_key", "_run_file", "id", "base_id"],
        label="dataset",
    )

    summary_ds = aggregate_by_dataset_model(df)
    summary_ds_path = os.path.join(args.out_dir, "summary_by_dataset_model.csv")
    summary_ds[["dataset", "model", "n", "em", "f1", "laj", "laj_coverage"]].to_csv(summary_ds_path, index=False)

    summary_pert = aggregate_by_dataset_perturb_model(df)
    summary_pert_path = os.path.join(args.out_dir, "summary_by_dataset_perturb_model.csv")
    summary_pert[["dataset", "perturb_type", "perturb_level", "perturb", "model", "n", "em", "f1", "laj", "laj_coverage"]].to_csv(summary_pert_path, index=False)

    summary_goldhit = aggregate_by_dataset_perturb_goldhit_model(df)
    summary_goldhit_path = os.path.join(args.out_dir, "summary_by_dataset_perturb_goldhit_model.csv")
    if not summary_goldhit.empty:
        summary_goldhit[["dataset", "perturb_type", "perturb_level", "perturb", "gold_cell_perturbed", "model", "n", "em", "f1", "laj", "laj_coverage"]].to_csv(summary_goldhit_path, index=False)

    audit_path = os.path.join(args.out_dir, "judge_audit_by_dataset_model.csv")
    with open(audit_path, "w", encoding="utf-8", newline="") as f_a:
        w = csv.writer(f_a)
        w.writerow(["dataset", "model", "n", "n_judged", "n_skipped_em1", "n_skipped_high_f1", "n_empty_gold_or_pred"])
        for (ds, m), d in sorted(audit.items(), key=lambda x: (x[0][0], x[0][1])):
            w.writerow([
                ds, m,
                d.get("n", 0),
                d.get("n_judged", 0),
                d.get("n_skipped_em1", 0),
                d.get("n_skipped_high_f1", 0),
                d.get("n_empty_gold_or_pred", 0),
            ])

    pairs = parse_pairs(args.pairs)
    metrics = ["em", "f1"] + (["laj"] if args.do_laj else [])

    sig_rows = []
    for metric in metrics:
        sig_rows.extend(build_pairwise(
            df,
            group_cols=["dataset", "perturb_type", "perturb_level", "perturb"],
            metric=metric,
            n_boot=args.bootstrap,
            seed=args.seed,
            pairs=pairs,
        ))

    sig_rows = apply_holm_by_family(sig_rows, family_cols=["dataset", "perturb_type", "metric"])

    sig_path = os.path.join(args.out_dir, "pairwise_significance_by_dataset_perturb.csv")
    with open(sig_path, "w", encoding="utf-8", newline="") as f_sig:
        w = csv.writer(f_sig)
        w.writerow([
            "dataset", "perturb_type", "perturb_level", "perturb",
            "metric", "model_a", "model_b", "n",
            "delta_a_minus_b", "ci95_low", "ci95_high", "p_two_sided", "p_holm",
            "delta_pp", "ci95_low_pp", "ci95_high_pp",
        ])
        for r in sig_rows:
            w.writerow([
                r.get("dataset", ""), r.get("perturb_type", ""), r.get("perturb_level", ""), r.get("perturb", ""),
                r["metric"], r["model_a"], r["model_b"], r["n"],
                f"{r['delta_a_minus_b']:.6f}", f"{r['ci95_low']:.6f}", f"{r['ci95_high']:.6f}", f"{r['p_two_sided']:.6f}", f"{r.get('p_holm', 1.0):.6f}",
                f"{r['delta_pp']:.4f}", f"{r['ci95_low_pp']:.4f}", f"{r['ci95_high_pp']:.4f}",
            ])

    print_table(summary_ds, "Summary by dataset x model", ["dataset", "model", "n", "em", "f1", "laj", "laj_coverage"])
    print_table(summary_pert, "Summary by dataset x perturb x model", ["dataset", "perturb", "model", "n", "em", "f1", "laj", "laj_coverage"])
    print_significance_summary(sig_rows, top_k=max(1, int(args.sig_top_k)))

    print(f"\nWrote: {perex_path}")
    print(f"Wrote: {summary_ds_path}")
    print(f"Wrote: {summary_pert_path}")
    if not summary_goldhit.empty:
        print(f"Wrote: {summary_goldhit_path}")
    print(f"Wrote: {audit_path}")
    print(f"Wrote: {sig_path}")
    if args.do_laj:
        print(f"Judge: base_url={judge_base_url} model={judge_model}")
    print(f"Bootstrap: n={args.bootstrap} seed={args.seed}")
    print(f"Rows evaluated (OK): {len(df)}")


if __name__ == "__main__":
    main()
