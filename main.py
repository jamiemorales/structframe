import argparse
import os
import sys
import subprocess
from dotenv import load_dotenv

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(REPO_ROOT, ".env"))
ORIG_ROOT = os.path.join("data", "prep_and_perturb")

FAMILIES = ["wtq", "wikisql"]
MODELS = ["gpt5.2", "gpt5-mini", "gpt5-nano", "gpt-oss-120b", "gpt-oss-20b", "llama3.3-70b"]
PERTURB_SPECS = [
    ("cell", 1, "perturb_cell.py"),
    ("cell", 2, "perturb_cell.py"),
    ("hdr", 1, "perturb_hdr.py"),
    ("hdr", 2, "perturb_hdr.py"),
    ("row", None, "perturb_row.py"),
    ("col", None, "perturb_col.py"),
]
INFER_SUFFIXES = ["clean_1k", "cell_L1", "cell_L2", "hdr_L1", "hdr_L2", "row", "col"]
MAPPING_MAX = {
    ("wikisql", "row"): 200,
    ("wtq", "row"): 500,
    ("wikisql", "col"): 50,
    ("wtq", "col"): 200,
}


def dataset_name(family, ptype, level):
    if level is None:
        return f"{family}_{ptype}"
    return f"{family}_{ptype}_L{level}"


def run_cmd(cmd):
    print("  $ " + " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True)


def confirm(prompt):
    while True:
        resp = input(f"{prompt} [y/n] ").strip().lower()
        if resp in ("y", "yes"):
            return True
        if resp in ("", "n", "no"):
            return False
        print("Please answer y or n.")


def print_step(title, description, inputs, outputs):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)
    print(description)
    print()
    print("Inputs:")
    for p in inputs:
        print(f"  - {p}")
    print("Outputs:")
    for p in outputs:
        print(f"  - {p}")
    print()


def stage_prep(out_root, target_n):
    print_step(
        "STAGE 1: PREP",
        "Samples a clean QA benchmark with a single answer per question from the raw WTQ and WikiSQL "
        f"source data ({target_n} questions per dataset), recording each question's "
        "exact gold answer cell (row, col) in the table.",
        inputs=[
            os.path.join(ORIG_ROOT, "wtq", "wtq_orig_all", "*.csv (raw WTQ table/QA pairs)"),
            os.path.join(ORIG_ROOT, "wikisql", "wikisql_orig_all", "train.jsonl + train.tables.jsonl"),
        ],
        outputs=[
            os.path.join(out_root, "wtq", "wtq_clean_1k", "wtq_clean_1k.{questions,tables}.jsonl"),
            os.path.join(out_root, "wikisql", "wikisql_clean_1k", "wikisql_clean_1k.{questions,tables}.jsonl"),
        ],
    )
    if not confirm("Run Prep?"):
        return

    wtq_orig = os.path.join(ORIG_ROOT, "wtq", "wtq_orig_all")
    wtq_out = os.path.join(out_root, "wtq", "wtq_clean_1k")
    os.makedirs(wtq_out, exist_ok=True)
    allowlist = os.path.join(wtq_out, "wtq_tables_allowlist.txt")

    run_cmd([
        sys.executable, "code/00_prep/qualify_wtq.py",
        "--wtq_dir", wtq_orig,
        "--out_allowlist", allowlist,
        "--out_report", os.path.join(wtq_out, "wtq_tables_allowlist.report.json"),
    ])
    run_cmd([
        sys.executable, "code/00_prep/extract_wtq.py",
        "--wtq_dir", wtq_orig,
        "--out_prefix", os.path.join(wtq_out, "wtq_clean_1k"),
        "--target_n", str(target_n),
        "--seed", "42",
        "--casefold_match",
        "--allowlist", allowlist,
        "--log_path", os.path.join(wtq_out, "wtq_clean_1k.log"),
    ])

    wikisql_orig = os.path.join(ORIG_ROOT, "wikisql", "wikisql_orig_all")
    wikisql_out = os.path.join(out_root, "wikisql", "wikisql_clean_1k")
    os.makedirs(wikisql_out, exist_ok=True)
    run_cmd([
        sys.executable, "code/00_prep/extract_wikisql.py",
        "--examples_path", os.path.join(wikisql_orig, "train.jsonl"),
        "--tables_path", os.path.join(wikisql_orig, "train.tables.jsonl"),
        "--out_prefix", os.path.join(wikisql_out, "wikisql_clean_1k"),
        "--target_n", str(target_n),
        "--seed", "42",
    ])


def stage_perturb(out_root):
    print_step(
        "STAGE 2: PERTURB",
        "Applies structural perturbations to the clean tables from Prep: cell "
        "scrambling (severity 1/2), header abbreviation (severity 1/2), row "
        "shuffling and column swapping. Also audits how often each perturbation "
        "landed on a question's gold answer cell.",
        inputs=[
            os.path.join(out_root, "{wtq,wikisql}", "*_clean_1k", "*_clean_1k.{questions,tables}.jsonl"),
        ],
        outputs=[
            os.path.join(out_root, "{wtq,wikisql}", "*_{cell_L1,cell_L2,hdr_L1,hdr_L2,row,col}",
                         "*.{tables,audit,gold_audit}.jsonl"),
            os.path.join(out_root, "{wtq,wikisql}", "*_cell_L{1,2}", "*.per_question_gold_hit.jsonl"),
        ],
    )
    if not confirm("Run Perturb?"):
        return

    for family in FAMILIES:
        clean_dir = os.path.join(out_root, family, f"{family}_clean_1k")
        in_tables = os.path.join(clean_dir, f"{family}_clean_1k.tables.jsonl")
        questions = os.path.join(clean_dir, f"{family}_clean_1k.questions.jsonl")

        for ptype, level, script in PERTURB_SPECS:
            ds = dataset_name(family, ptype, level)
            ds_dir = os.path.join(out_root, family, ds)
            os.makedirs(ds_dir, exist_ok=True)
            out_tables = os.path.join(ds_dir, f"{ds}.tables.jsonl")
            audit_path = os.path.join(ds_dir, f"{ds}.audit.jsonl")

            cmd = [
                sys.executable, f"code/01_perturb/{script}",
                "--in_tables", in_tables,
                "--out_tables", out_tables,
                "--seed", "42",
                "--audit_path", audit_path,
                "--log_path", os.path.join(ds_dir, f"{ds}.log"),
            ]
            if level is not None:
                cmd += ["--severity", str(level)]
            if ptype == "row":
                cmd += ["--emit_full_mapping", "--mapping_max_rows", str(MAPPING_MAX[(family, "row")])]
            elif ptype == "col":
                cmd += ["--emit_full_mapping", "--mapping_max_cols", str(MAPPING_MAX[(family, "col")])]
            run_cmd(cmd)

            gold_out = os.path.join(ds_dir, f"{ds}.gold_audit.json")
            if ptype == "cell":
                run_cmd([
                    sys.executable, "code/01_perturb/perturb_cell_gold_audit.py",
                    "--questions", questions,
                    "--audit", audit_path,
                    "--out", gold_out,
                    "--per_question_out", os.path.join(ds_dir, f"{ds}.per_question_gold_hit.jsonl"),
                ])
            elif ptype == "hdr":
                run_cmd([
                    sys.executable, "code/01_perturb/perturb_hdr_gold_audit.py",
                    "--audit", audit_path,
                    "--out", gold_out,
                ])
            elif ptype == "row":
                run_cmd([
                    sys.executable, "code/01_perturb/perturb_row_gold_audit.py",
                    "--questions", questions,
                    "--row_audit", audit_path,
                    "--out", gold_out,
                ])
            elif ptype == "col":
                run_cmd([
                    sys.executable, "code/01_perturb/perturb_col_gold_audit.py",
                    "--questions", questions,
                    "--col_audit", audit_path,
                    "--out", gold_out,
                ])


def stage_infer(prep_root, out_dir, n_per_combo, smoke):
    n_combos = len(FAMILIES) * len(INFER_SUFFIXES) * len(MODELS)
    print_step(
        "STAGE 3: INFER",
        "Asks each model each question against its (clean or perturbed) table, for "
        f"every dataset x perturbation x model combination ({n_combos} combinations, "
        f"{n_per_combo} question(s) each). This calls real, billed model APIs "
        "(OpenAI for gpt5.*, Hugging Face router for gpt-oss/llama) and requires "
        "OPENAI_API_KEY and HF_TOKEN to be set.",
        inputs=[
            os.path.join(prep_root, "{wtq,wikisql}", "*", "*.{questions,tables}.jsonl"),
        ],
        outputs=[
            os.path.join(out_dir, "{dataset}.{model}.jsonl"),
        ],
    )
    if smoke:
        print(f"Smoke test: only {n_per_combo} question(s) per combination will be sent.")
    if not confirm("Run Infer?"):
        return

    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY is not set; gpt5.* models will fail.")
    if not os.getenv("HF_TOKEN"):
        print("Warning: HF_TOKEN is not set; gpt-oss/llama models will fail.")

    os.makedirs(out_dir, exist_ok=True)
    for family in FAMILIES:
        for suffix in INFER_SUFFIXES:
            dataset = f"{family}_{suffix}"
            for model in MODELS:
                run_cmd([
                    sys.executable, "code/02_infer.py",
                    "--dataset", dataset,
                    "--data_root", prep_root,
                    "--model", model,
                    "--n", str(n_per_combo),
                    "--out_dir", out_dir,
                    "--resume",
                ])


def stage_eval(prep_root, infer_out_dir, out_dir, bootstrap):
    print_step(
        "STAGE 4: EVAL",
        "Scores every model prediction against its gold answer (exact match and "
        "token F1), stratifies cell perturbation accuracy by whether the gold cell "
        "itself was perturbed and runs paired bootstrap significance tests between "
        "models within each dataset/perturbation condition.",
        inputs=[
            os.path.join(infer_out_dir, "*.jsonl"),
            os.path.join(prep_root, "{wtq,wikisql}", "*_cell_L*", "*.per_question_gold_hit.jsonl"),
        ],
        outputs=[
            os.path.join(out_dir, "per_example_scored.csv"),
            os.path.join(out_dir, "summary_by_dataset_model.csv"),
            os.path.join(out_dir, "summary_by_dataset_perturb_model.csv"),
            os.path.join(out_dir, "summary_by_dataset_perturb_goldhit_model.csv"),
            os.path.join(out_dir, "judge_audit_by_dataset_model.csv"),
            os.path.join(out_dir, "pairwise_significance_by_dataset_perturb.csv"),
        ],
    )
    if not confirm("Run Eval?"):
        return

    os.makedirs(out_dir, exist_ok=True)
    run_cmd([
        sys.executable, "code/03_eval.py",
        "--runs_glob", os.path.join(infer_out_dir, "*.jsonl"),
        "--gold_hit_glob", os.path.join(prep_root, "*", "*_cell_L*", "*.per_question_gold_hit.jsonl"),
        "--bootstrap", str(bootstrap),
        "--out_dir", out_dir,
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke_test", action="store_true",
                     help="Run the full pipeline at tiny scale, isolated under data/smoke/, "
                          "so nothing production gets overwritten.")
    args = ap.parse_args()
    os.chdir(REPO_ROOT)

    if args.smoke_test:
        print("Running in SMOKE TEST mode: outputs isolated under data/smoke/, "
              "small sample sizes, real (but tiny) API calls in Infer.")
        prep_root = os.path.join("data", "smoke", "prep_and_perturb")
        infer_out_dir = os.path.join("data", "smoke", "infer")
        eval_out_dir = os.path.join("data", "smoke", "eval")
        target_n = 20
        infer_n = 3
        bootstrap = 200
    else:
        prep_root = ORIG_ROOT
        infer_out_dir = os.path.join("data", "infer")
        eval_out_dir = os.path.join("data", "eval")
        target_n = 1000
        infer_n = 1000
        bootstrap = 10000

    stage_prep(prep_root, target_n)
    stage_perturb(prep_root)
    stage_infer(prep_root, infer_out_dir, infer_n, args.smoke_test)
    stage_eval(prep_root, infer_out_dir, eval_out_dir, bootstrap)


if __name__ == "__main__":
    main()
