#!/usr/bin/env python3
"""
Extract the best solution found within the first N iterations of an
OpenEvolve run and save it as a separate variant for budget-ablation analysis.

Reads:
    results/<source>/<problem_id>/evaluation_results.csv
      (columns: timestamp, iteration, combined_score, ..., code)

Writes:
    solution/eca_iter{N}/<problem_id>.cpp   for each budget N

Usage:
    # Extract eca_iter5 and eca_iter15 from eca_base logs
    python extract_best_by_budget.py cco08p4 coci19c1p3 coci11c1p3 coci23c2p2

    # Use a different source setup
    python extract_best_by_budget.py --source eca_with_race_detector cco08p4

    # Different budgets
    python extract_best_by_budget.py --budgets 5 10 20 cco08p4
"""

import sys
import os
import csv
import re
import argparse
from pathlib import Path

BASE_DIR = Path(__file__).parent


# ── Code cleanup (same logic as the rest of the pipeline) ────────────────────

def extract_cpp_code(raw: str) -> str:
    raw = raw.strip()
    fence_match = re.search(r"```[a-zA-Z+#]*\n", raw)
    if fence_match:
        start = fence_match.end()
        close_match = re.search(r"\n```", raw[start:])
        end = start + close_match.start() if close_match else len(raw)
        return raw[start:end].strip()
    include_pos = raw.find("#include")
    if include_pos >= 0:
        return raw[include_pos:].strip()
    return raw


# ── Core extraction ───────────────────────────────────────────────────────────

def extract_best_within_budget(
    problem_id: str,
    source_setup: str,
    budget: int,
) -> tuple[str | None, float, int]:
    """
    Read evaluation_results.csv for the given problem / source setup,
    filter to rows with iteration <= budget, and return
      (best_code, best_score, best_iteration).

    Returns (None, 0.0, 0) if no usable rows are found.
    """
    csv_path = BASE_DIR / "results" / source_setup / problem_id / "evaluation_results.csv"

    if not csv_path.exists():
        print(f"  [WARN] Not found: {csv_path}")
        return None, 0.0, 0

    best_code  = None
    best_score = -1.0
    best_iter  = 0
    total_rows = 0

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        # Validate columns
        if "iteration" not in reader.fieldnames or "code" not in reader.fieldnames:
            print(f"  [WARN] Missing expected columns in {csv_path}")
            print(f"         Found: {reader.fieldnames}")
            return None, 0.0, 0

        for row in reader:
            try:
                iteration = int(row["iteration"])
            except (ValueError, KeyError):
                continue

            if iteration > budget:
                continue

            total_rows += 1

            try:
                score = float(row.get("combined_score", 0.0))
            except ValueError:
                score = 0.0

            if score > best_score:
                code = extract_cpp_code(row.get("code", ""))
                if code:
                    best_score = score
                    best_code  = code
                    best_iter  = iteration

    print(f"  budget={budget:2d}: scanned {total_rows} rows → "
          f"best_score={best_score:.4f} at iter={best_iter}")

    return best_code, best_score, best_iter


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extract best-within-budget solutions from an OpenEvolve log.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--source", default="eca_base",
                        help="Source setup whose evaluation_results.csv to read "
                             "(default: eca_base).")
    parser.add_argument("--budgets", default="5,15",
                        help="Comma-separated iteration budgets to extract (default: '5,15').")
    parser.add_argument("problems", nargs="+",
                        help="Problem IDs to process.")
    args = parser.parse_args()
    budgets = [int(x) for x in args.budgets.split(",")]

    print(f"Source setup : {args.source}")
    print(f"Budgets      : {budgets}")
    print(f"Problems     : {args.problems}")
    print()

    for pid in args.problems:
        print(f"[{pid}]")
        for budget in sorted(budgets):
            setup_name    = f"eca_iter{budget}"
            solution_path = BASE_DIR / "solution" / setup_name / f"{pid}.cpp"

            code, score, best_iter = extract_best_within_budget(pid, args.source, budget)

            if code:
                solution_path.parent.mkdir(parents=True, exist_ok=True)
                with open(solution_path, "w") as f:
                    f.write(code)
                print(f"         → saved to {solution_path}")
            else:
                print(f"         → no solution found within {budget} iterations")
        print()

    print("Done.")


if __name__ == "__main__":
    main()
