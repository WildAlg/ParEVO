"""
Batch evaluate ablation-study solutions at a fixed thread count (t=32).

Scans eca_variant_study/solution/<setup>/<problem_id>.cpp (or
solution/<model-slug>/<setup>/<problem_id>.cpp when --model-slug is given)
for every (setup, problem_id) pair and runs the DMOJ judge.

Results are written incrementally to:
    eca_variant_study/batch_results/batch_results_t32.csv       (default)
    eca_variant_study/batch_results/<model-slug>_t32.csv        (with --model-slug)

Each cell stores avg_time in seconds, or -1 for a compile/judge failure,
or is left empty if the solution file does not exist.

Usage:
    python batch_evaluate.py [--repeat 5] [--rerun]
    python batch_evaluate.py --model-slug Qwen3_30B_A3B --setups best_of_n,best_of_n_cot,self_refine,eca_base,eca_no_diversity,eca_sft
"""

import os
import sys
import csv
import argparse
import traceback
from pathlib import Path

# ── Thread count must be set BEFORE importing run_judge / parlay ──────────────
THREAD_COUNT = 32
os.environ["PARLAY_NUM_THREADS"] = str(THREAD_COUNT)
os.environ.setdefault("CCD_LANGUAGE", "cpp")
os.environ.setdefault("CCD_LLM_PROVIDER", "gemini-2.5-pro")

PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PARENT_DIR)

from run_judge import Judge  # noqa: E402  (must come after env setup)


def extract_cpp_code(raw: str) -> str:
    """Strip markdown fences and think-blocks from LLM-generated C++ source."""
    import re
    raw = raw.strip()
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    fence_match = re.search(r"```[a-zA-Z+#]*\n", raw)
    if fence_match:
        start = fence_match.end()
        close_match = re.search(r"\n```", raw[start:])
        end = start + close_match.start() if close_match else len(raw)
        return raw[start:end].strip().replace("`", "")
    include_pos = raw.find("#include")
    if include_pos >= 0:
        return raw[include_pos:].strip().replace("`", "")
    return raw.replace("`", "")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
RESULTS_DIR  = BASE_DIR / "batch_results"

# ── Default study configuration ───────────────────────────────────────────────
# Edit these lists to control which problems / setups are evaluated and
# in what order they appear in the heatmap.

# PROBLEM_IDS = [
#     "cco08p4",
#     "coci19c1p3",
#     "coci11c1p3",
#     "coci23c2p2",
# ]

PROBLEM_IDS = [
    "cco08p4",
    "coci19c1p3",
    "coci11c1p3",
    "coci23c2p2",
    "ccc16j3",
    "cco13p2",
    "cco15p6",
    "coci06c1p5",
    "coci06c6p3",
    "coci10c1p4",
    "coci12c1p4",
    "coci17c4p1",
    "coci17c5p3",
    "coci18c6p5",
    "coci20c2p5",
    "coci22c3p1",
    "crci08p1",
]

# Ordered list — column order in the CSV and heatmap.
# Comment out any setup that hasn't been run yet.
DEFAULT_SETUPS = [
    "best_of_n",
    "best_of_n_cot",
    # "best_of_n_finetuned",
    "self_refine",
    # "self_refine_llm_only",
    "eca_base",
    # "eca_no_exec_feedback",
    # "eca_with_race_detector",
    "eca_no_diversity",
    # "eca_iter5",
    # "eca_iter15",
    # "eca_finetuned",
    "eca_sft"
]

# ── CSV helpers ───────────────────────────────────────────────────────────────

def load_csv(csv_path: Path) -> dict:
    """Return {(problem_id, setup): avg_time} for all non-empty cells."""
    results = {}
    if not csv_path.exists():
        return results
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = row.get("problem_id", "").strip()
            if not pid:
                continue
            for setup, val in row.items():
                if setup == "problem_id" or val.strip() == "":
                    continue
                try:
                    results[(pid, setup)] = float(val)
                except ValueError:
                    results[(pid, setup)] = val
    return results


def save_csv(csv_path: Path, results: dict, setups: list[str]):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["problem_id"] + setups)
        writer.writeheader()
        for pid in PROBLEM_IDS:
            row = {"problem_id": pid}
            for setup in setups:
                key = (pid, setup)
                row[setup] = results[key] if key in results else ""
            writer.writerow(row)

# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(problem_id: str, solution_path: Path, repeat: int) -> float:
    """
    Run the judge and return avg_time (seconds).
    Returns -1 on compile error or wrong answer.
    """
    with open(solution_path) as f:
        source = f.read()
    source = extract_cpp_code(source)

    judge = Judge(problem_id, time_limit=2, memory_limit=262144, language="cpp")
    result = judge.evaluate(source, repeat=repeat, display_result=True)

    if result.get("compile_error"):
        print(f"    COMPILE ERROR: {result['compile_error'][:200]}")
        return -1

    if not result.get("passed"):
        print(f"    WRONG ANSWER: {result.get('passed_tests', 0)}/{result.get('total_tests', 0)} tests")
        if result.get("feedback"):
            print(f"    {result['feedback'][:200]}")
        return -1

    return result["avg_time"]

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeat", type=int, default=5,
                        help="Timing repetitions per solution (default: 5)")
    parser.add_argument("--rerun", action="store_true",
                        help="Ignore cached results and re-evaluate everything")
    parser.add_argument(
        "--model-slug", default=None,
        help="Model slug subdirectory under solution/ and batch_results/. "
             "E.g. --model-slug Qwen3_30B_A3B looks up solution/Qwen3_30B_A3B/<setup>/<pid>.cpp "
             "and writes batch_results/Qwen3_30B_A3B_t32.csv.",
    )
    parser.add_argument(
        "--setups", default=None,
        help="Comma-separated list of setup names to evaluate. "
             "Overrides the hardcoded DEFAULT_SETUPS list.",
    )
    args = parser.parse_args()

    setups = (
        [s.strip() for s in args.setups.split(",") if s.strip()]
        if args.setups
        else DEFAULT_SETUPS
    )
    solution_dir = (
        BASE_DIR / "solution" / args.model_slug if args.model_slug
        else BASE_DIR / "solution"
    )
    csv_name = (
        f"{args.model_slug}_t{THREAD_COUNT}.csv" if args.model_slug
        else f"batch_results_t{THREAD_COUNT}.csv"
    )
    csv_path = RESULTS_DIR / csv_name

    results = {} if args.rerun else load_csv(csv_path)

    print(f"Thread count : {THREAD_COUNT}  (PARLAY_NUM_THREADS={os.environ['PARLAY_NUM_THREADS']})")
    print(f"Problems     : {PROBLEM_IDS}")
    print(f"Setups       : {setups}")
    print(f"Solution dir : {solution_dir}")
    print(f"Repeat runs  : {args.repeat}")
    print(f"CSV output   : {csv_path}")
    print()

    for setup in setups:
        setup_dir = solution_dir / setup
        if not setup_dir.exists():
            print(f"[skip] setup '{setup}' — solution folder not found")
            continue

        print(f"── {setup} ──")
        for pid in PROBLEM_IDS:
            key = (pid, setup)
            if key in results and not args.rerun:
                val = results[key]
                print(f"  {pid}: cached ({val*1000:.1f} ms)" if isinstance(val, float) and val >= 0
                      else f"  {pid}: cached (ERR)")
                continue

            sol = setup_dir / f"{pid}.cpp"
            if not sol.exists():
                print(f"  {pid}: no solution file")
                continue

            print(f"  {pid} ... ", end="", flush=True)
            try:
                avg_time = evaluate(pid, sol, args.repeat)
                results[key] = avg_time
                if avg_time >= 0:
                    print(f"{avg_time * 1000:.1f} ms")
                # error message already printed inside evaluate()
            except Exception:
                print(f"ERROR\n{traceback.format_exc()}")
                results[key] = -1

            save_csv(csv_path, results, setups)   # incremental write

    print()
    print(f"Done. Results saved to: {csv_path}")


if __name__ == "__main__":
    main()
