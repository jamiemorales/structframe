import argparse
import csv
import os
from collections import defaultdict
import numpy as np


def dataset_family(dataset):
    ds = dataset.lower()
    if ds.startswith("wikisql"):
        return "wikisql"
    if ds.startswith("wtq"):
        return "wtq"
    raise ValueError(dataset)


def paired_bootstrap_delta(xs, ys, n_boot, seed):
    rng = np.random.default_rng(seed)
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    n = len(xs)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = (xs[idx] - ys[idx]).mean(axis=1)
    diffs.sort()
    mean = float(diffs.mean())
    lo = float(diffs[int(0.025 * n_boot)])
    hi = float(diffs[int(0.975 * n_boot)])
    p = min(float((diffs <= 0.0).mean()), float((diffs >= 0.0).mean()))
    return mean, lo, hi, min(1.0, 2 * p)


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


def effective_laj_value(row):
    reason = row["judge_skip_reason"]
    if reason in ("skip_em1", "skip_high_f1"):
        return 1.0
    if row["judge_used"] == "1" and row["laj"] != "":
        return float(row["laj"])
    return float(row["em"])


METRICS = {
    "em": lambda row: float(row["em"]),
    "f1": lambda row: float(row["f1"]),
    "laj": effective_laj_value,
}


def load_metric_by_group(path, metric_fn):
    by_group = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            family = dataset_family(row["dataset"])
            key = (family, row["model"], row["perturb"])
            by_group[key][row["ex_key"]] = metric_fn(row)
    return by_group


def run_metric(by_group, bootstrap, seed, metric_name):
    family_models = sorted(set((f, m) for (f, m, p) in by_group.keys()))
    out_rows = []
    for family, model in family_models:
        clean = by_group.get((family, model, "clean"))
        if not clean:
            continue
        perturbs = sorted(
            p for (f, m, p) in by_group.keys()
            if f == family and m == model and p != "clean"
        )
        group_rows = []
        pvals = []
        for perturb in perturbs:
            pert = by_group[(family, model, perturb)]
            keys = sorted(set(clean.keys()) & set(pert.keys()))
            if not keys:
                continue
            xs = [pert[k] for k in keys]
            ys = [clean[k] for k in keys]
            mean, lo, hi, p = paired_bootstrap_delta(xs, ys, bootstrap, seed)
            group_rows.append({
                "dataset_family": family,
                "model": model,
                "perturb": perturb,
                "metric": metric_name,
                "n": len(keys),
                "delta": mean,
                "ci95_low": lo,
                "ci95_high": hi,
                "p_two_sided": p,
            })
            pvals.append(p)
        adj = holm_bonferroni(pvals)
        for row, p_holm in zip(group_rows, adj):
            row["p_holm"] = p_holm
        out_rows.extend(group_rows)
    return out_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_example_csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    all_rows = []
    for metric_name, metric_fn in METRICS.items():
        by_group = load_metric_by_group(args.per_example_csv, metric_fn)
        all_rows.extend(run_metric(by_group, args.bootstrap, args.seed, metric_name))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "dataset_family", "model", "perturb", "metric", "n",
            "delta", "ci95_low", "ci95_high", "p_two_sided", "p_holm",
        ])
        for row in all_rows:
            w.writerow([
                row["dataset_family"], row["model"], row["perturb"], row["metric"], row["n"],
                f"{row['delta']:.6f}", f"{row['ci95_low']:.6f}", f"{row['ci95_high']:.6f}",
                f"{row['p_two_sided']:.6f}", f"{row['p_holm']:.6f}",
            ])

    print(f"Wrote: {args.out}")


if __name__ == "__main__":
    main()
