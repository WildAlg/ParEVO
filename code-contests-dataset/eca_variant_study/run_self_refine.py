#!/usr/bin/env python3
"""
Ablation Study - Variant: Self-Refine
Setup names: self_refine | self_refine_llm_only

Iteratively refines a single solution using LLM feedback for N iterations.
Two feedback modes (selected via --llm-only flag):

  self_refine (default):
    Each iteration the LLM receives actual compiler output, test pass/fail,
    and wall-clock timing from the DMOJ judge, then rewrites the solution.

  self_refine_llm_only (--llm-only):
    No execution results are shown to the LLM. The LLM critiques its own
    code for parallelism and performance opportunities, then rewrites it.
    The judge still runs each iteration so we can track the best solution,
    but that output is NOT fed back into the prompt.

Budget: N=30 iterations per problem (1 LLM call + 1 judge eval each),
matching best_of_n and ECA.

Usage:
    python run_self_refine.py cco08p4 coci19c1p3        # exec-feedback mode
    python run_self_refine.py --llm-only cco08p4        # LLM-only feedback
    python run_self_refine.py --n 10 cco08p4            # custom iteration count
"""

import sys
import os

os.environ.setdefault("CCD_LANGUAGE", "cpp")
os.environ.setdefault("CCD_LLM_PROVIDER", "gemini-2.5-pro")

PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PARENT_DIR)

from dotenv import load_dotenv
load_dotenv(os.path.join(PARENT_DIR, ".env"))

import csv
import json
import asyncio
import logging
import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime
from openai import AsyncOpenAI, RateLimitError, APITimeoutError, APIConnectionError, APIStatusError

from run_judge import Judge

# ---- Constants ----
DEFAULT_N_ITERATIONS = 30
TEMPERATURE = 1.0

# Retry settings for transient API errors (rate limits, timeouts, etc.)
MAX_RETRIES      = 20
INITIAL_BACKOFF  = 5.0
MAX_BACKOFF      = 120.0
API_TIMEOUT      = 600

DEFAULT_MODEL    = "gemini-2.5-pro"
DEFAULT_API_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
MODEL_NAME = DEFAULT_MODEL  # kept for internal use
API_BASE   = DEFAULT_API_BASE

BASE_DIR = Path(__file__).parent
PROBLEMS_CSV = Path(PARENT_DIR) / "problems.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ---- Token tracking ----

@dataclass
class TokenTracker:
    calls: list = field(default_factory=list)

    def record(self, prompt_tokens: int, completion_tokens: int):
        self.calls.append({
            "timestamp":         datetime.now().isoformat(),
            "prompt_tokens":     prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens":      prompt_tokens + completion_tokens,
        })

    @property
    def total_prompt(self)     -> int: return sum(c["prompt_tokens"]     for c in self.calls)
    @property
    def total_completion(self) -> int: return sum(c["completion_tokens"] for c in self.calls)
    @property
    def total(self)            -> int: return self.total_prompt + self.total_completion
    @property
    def num_calls(self)        -> int: return len(self.calls)

    def save_csv(self, path: Path):
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["call", "timestamp", "prompt_tokens",
                             "completion_tokens", "total_tokens", "cumulative_total"])
            cumulative = 0
            for i, c in enumerate(self.calls, 1):
                cumulative += c["total_tokens"]
                writer.writerow([i, c["timestamp"], c["prompt_tokens"],
                                  c["completion_tokens"], c["total_tokens"], cumulative])

    def as_dict(self) -> dict:
        return {
            "total_prompt_tokens":     self.total_prompt,
            "total_completion_tokens": self.total_completion,
            "total_tokens":            self.total,
            "num_llm_calls":           self.num_calls,
        }


# ---- Helpers ----

def load_problems_csv():
    data = {}
    with open(PROBLEMS_CSV, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=" ", quotechar="|", quoting=csv.QUOTE_MINIMAL)
        for row in reader:
            if len(row) >= 2:
                data[row[0]] = row[1]
    return data


def extract_cpp_code(raw: str) -> str:
    """
    Robustly extract C++ source from a raw LLM response.
    Strips <think>...</think> blocks (Qwen3 thinking mode) first, then:
    1. Find the first opening fence and take content to closing fence / EOF.
    2. Fall back to first '#include'.
    3. Last resort: return stripped raw string.
    """
    raw = raw.strip()
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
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


def evaluate_solution(problem_id: str, code: str | None) -> dict:
    if not code:
        return {
            "passed": False, "passed_tests": 0, "total_tests": 0,
            "avg_time": 0.0, "score": 0.0,
            "compile_error": "no code generated", "feedback": "",
        }
    try:
        judge = Judge(problem_id, time_limit=2, language="cpp")
        result = judge.evaluate(code, repeat=5)
        result["score"] = (
            1.0 / result["avg_time"] if result.get("passed") and result["avg_time"] > 0
            else (1000.0 if result.get("passed") else 0.0)
        )
        return result
    except Exception as e:
        log.error(f"  Judge error: {e}")
        return {
            "passed": False, "passed_tests": 0, "total_tests": 0,
            "avg_time": 0.0, "score": 0.0,
            "compile_error": str(e), "feedback": "",
        }


def format_exec_feedback(result: dict) -> str:
    """Turn judge output into a human-readable feedback string for the LLM."""
    parts = []
    compile_err = result.get("compile_error", "").strip()
    if compile_err:
        parts.append(f"COMPILE ERROR:\n{compile_err}")
        return "\n".join(parts)

    passed = result.get("passed_tests", 0)
    total  = result.get("total_tests", 0)
    avg_t  = result.get("avg_time", 0.0)
    max_t  = result.get("max_time", 0.0)

    if result.get("passed"):
        parts.append(f"All {total}/{total} tests PASSED.")
        parts.append(f"Average wall time: {avg_t:.4f}s  |  Max wall time: {max_t:.4f}s")
        parts.append("The solution is correct but may still be faster. Reduce wall time further.")
    else:
        parts.append(f"FAILED: passed {passed}/{total} tests.")
        feedback = result.get("feedback", "").strip()
        if feedback:
            parts.append(f"Judge feedback:\n{feedback}")
        if avg_t > 0:
            parts.append(f"Average wall time before failure: {avg_t:.4f}s")

    return "\n".join(parts)


# ---- Prompts ----

SYSTEM_PROMPT_TEMPLATE = """You are an expert C++ competitive programmer focused on parallel performance.

PROBLEM:
{problem_description}

REQUIREMENTS:
1. Write a complete, correct, and fast parallel C++ program.
2. Read input from stdin (cin). Write output to stdout (cout).
3. The parlay library MUST be the core of parallel computation.
4. Use parlay/sequence.h, parlay/primitives.h, parlay/parallel.h as needed.
5. `parlay::parallel_for` does not guarantee ordering — never use it with I/O.
6. Use standard C++ STL where appropriate.
7. Handle all edge cases.

OUTPUT FORMAT: Return ONLY raw C++ source code. No markdown fences, no explanations."""


def initial_user_prompt() -> str:
    return "Write a complete, correct, high-performance parallel C++ solution."


def refine_with_exec_prompt(current_code: str, exec_feedback: str, iteration: int) -> str:
    return f"""Iteration {iteration} feedback from the judge:

{exec_feedback}

Your current code:
```cpp
{current_code}
```

Rewrite the complete C++ program to fix any errors and improve parallel performance.
Return ONLY the raw C++ source code."""


def refine_llm_only_prompt(current_code: str, iteration: int) -> str:
    return f"""Iteration {iteration}. Review your solution below for parallel performance.

Your current code:
```cpp
{current_code}
```

Think about:
- Are you using parlay primitives (parallel_for, map, filter, reduce, sort) as much as possible?
- Are there sequential bottlenecks that could be parallelised?
- Is the algorithm optimal in terms of work and span?
- Can memory allocation, I/O parsing, or output formatting be made faster?

Rewrite the complete C++ program with these improvements.
Return ONLY the raw C++ source code."""


# ---- Core loop ----

def _is_retryable(exc: Exception) -> bool:
    """Return True for transient errors that should be retried."""
    if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError)):
        return True
    if isinstance(exc, APIStatusError) and exc.status_code in (429, 500, 502, 503, 529):
        return True
    return False


async def llm_call(
    client: AsyncOpenAI,
    system_msg: str,
    user_msg: str,
    model_name: str = DEFAULT_MODEL,
    token_tracker: "TokenTracker | None" = None,
) -> str | None:
    backoff = INITIAL_BACKOFF
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = await client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user",   "content": user_msg},
                ],
                temperature=TEMPERATURE,
                max_tokens=32768,
                timeout=API_TIMEOUT,
            )
            usage = getattr(response, "usage", None)
            if usage and token_tracker is not None:
                token_tracker.record(
                    getattr(usage, "prompt_tokens",     0) or 0,
                    getattr(usage, "completion_tokens", 0) or 0,
                )
            raw = response.choices[0].message.content or ""
            return extract_cpp_code(raw)
        except Exception as e:
            if _is_retryable(e) and attempt < MAX_RETRIES:
                log.warning(f"  Retryable API error (attempt {attempt + 1}/{MAX_RETRIES + 1}): {e}. "
                            f"Waiting {backoff:.0f}s ...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, MAX_BACKOFF)
            else:
                log.error(f"  API error after {attempt + 1} attempt(s): {e}")
                return None


def load_checkpoint(log_file: Path) -> tuple[int, str | None, str | None, float]:
    """
    Parse an existing evaluation_log.csv and return:
      (last_completed_iter, current_code, best_code, best_score)

    last_completed_iter  : 0-indexed number of the last finished iteration,
                           or -1 if no completed iterations exist.
    current_code         : code produced at the last completed iteration.
    best_code / best_score: best solution seen across all logged rows.

    Only rows whose 'iteration' column is a plain integer are considered
    (rows like "3→eval" are skipped for resume purposes but included when
    scanning for best score).
    """
    if not log_file.exists():
        return -1, None, None, -1.0

    with open(log_file, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    if len(rows) <= 1:          # header only or empty
        return -1, None, None, -1.0

    header   = rows[0]
    data     = rows[1:]
    iter_col = header.index("iteration") if "iteration" in header else 0
    score_col = header.index("score")    if "score"     in header else 6
    code_col  = header.index("code")     if "code"      in header else -1

    best_score = -1.0
    best_code: str | None = None
    last_iter = -1
    current_code: str | None = None

    for row in data:
        if len(row) <= max(iter_col, score_col):
            continue
        raw_iter = row[iter_col]
        code     = row[code_col] if code_col < len(row) else ""
        try:
            score = float(row[score_col])
        except ValueError:
            score = 0.0

        if score > best_score and code:
            best_score = score
            best_code  = code

        # Only integer rows define completed main iterations
        try:
            iter_num = int(raw_iter)
        except ValueError:
            continue        # skip "3→eval" style rows

        if iter_num > last_iter:
            last_iter    = iter_num
            current_code = code

    return last_iter, current_code, best_code, best_score


async def run_self_refine(
    problem_id: str,
    problem_description: str,
    n_iterations: int,
    llm_only: bool,
    model_name: str = DEFAULT_MODEL,
    api_base: str = DEFAULT_API_BASE,
    api_key: str = "",
    model_slug: str | None = None,
):
    setup_name = "self_refine_llm_only" if llm_only else "self_refine"

    if not api_key:
        api_key = os.getenv("GEMINI2_API_KEY") or ""
    if not api_key:
        raise ValueError("API key not set. Check your .env file.")

    client        = AsyncOpenAI(api_key=api_key, base_url=api_base)
    token_tracker = TokenTracker()

    # Output paths (model_slug prefix when provided)
    result_base = BASE_DIR / "results" / model_slug if model_slug else BASE_DIR / "results"
    sol_base    = BASE_DIR / "solution" / model_slug if model_slug else BASE_DIR / "solution"

    result_dir    = result_base / setup_name / problem_id
    solution_path = sol_base    / setup_name / f"{problem_id}.cpp"
    result_dir.mkdir(parents=True, exist_ok=True)
    solution_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = result_dir / "evaluation_log.csv"

    # ---- Resume detection ----
    last_completed, current_code, best_code, best_score = load_checkpoint(log_file)
    start_iteration = last_completed  # 0-indexed; last_completed == -1 means start fresh

    if start_iteration >= 0:
        log.info(f"[{problem_id}] Resuming {setup_name} from iteration "
                 f"{start_iteration + 1}/{n_iterations} "
                 f"(best_score so far: {best_score:.4f})")
        if start_iteration + 1 >= n_iterations:
            log.info(f"[{problem_id}] Already completed {n_iterations} iterations — nothing to do. "
                     "Pass a larger --n to extend.")
            return best_score, best_code
    else:
        log.info(f"[{problem_id}] Starting {setup_name} ({n_iterations} iterations)")
        # Write header for a fresh log
        with open(log_file, "w", newline="") as f:
            csv.writer(f).writerow([
                "iteration", "timestamp", "passed", "tests_passed", "tests_total",
                "avg_time", "score", "compile_error", "feedback_given_to_llm", "code",
            ])

    system_msg = SYSTEM_PROMPT_TEMPLATE.format(problem_description=problem_description)

    for iteration in range(start_iteration + 1, n_iterations):
        log.info(f"[{problem_id}]  Iteration {iteration + 1}/{n_iterations}")

        # ---- Build the user prompt ----
        if current_code is None:   # true only on the very first iteration (no resume)
            user_msg = initial_user_prompt()
            feedback_logged = "(initial generation)"
        elif llm_only:
            user_msg = refine_llm_only_prompt(current_code, iteration + 1)
            feedback_logged = "(llm self-critique only)"
        else:
            # Evaluate current code to get exec feedback
            result = evaluate_solution(problem_id, current_code)
            exec_fb = format_exec_feedback(result)
            user_msg = refine_with_exec_prompt(current_code, exec_fb, iteration + 1)
            feedback_logged = exec_fb

            # Log the evaluation that drove this refinement step
            with open(log_file, "a", newline="") as f:
                csv.writer(f, quoting=csv.QUOTE_ALL).writerow([
                    f"{iteration}→eval",
                    datetime.now().isoformat(),
                    result.get("passed", False),
                    result.get("passed_tests", 0),
                    result.get("total_tests", 0),
                    result.get("avg_time", 0.0),
                    result.get("score", 0.0),
                    result.get("compile_error", ""),
                    exec_fb,
                    current_code or "",
                ])

            # Track best from pre-refinement eval
            if result.get("score", 0.0) > best_score:
                best_score = result["score"]
                best_code  = current_code

        # ---- LLM call ----
        new_code = await llm_call(client, system_msg, user_msg,
                                  model_name=model_name, token_tracker=token_tracker)
        if new_code is None:
            log.warning(f"[{problem_id}]  Iteration {iteration + 1}: LLM call failed, keeping current code.")
            new_code = current_code

        current_code = new_code

        # ---- Evaluate the newly generated/refined code ----
        result = evaluate_solution(problem_id, current_code)
        score  = result.get("score", 0.0)

        with open(log_file, "a", newline="") as f:
            csv.writer(f, quoting=csv.QUOTE_ALL).writerow([
                iteration + 1,
                datetime.now().isoformat(),
                result.get("passed", False),
                result.get("passed_tests", 0),
                result.get("total_tests", 0),
                result.get("avg_time", 0.0),
                score,
                result.get("compile_error", ""),
                feedback_logged,
                current_code or "",
            ])

        log.info(
            f"[{problem_id}]  Iter {iteration + 1}: score={score:.4f}  "
            f"passed={result.get('passed')}  "
            f"({result.get('passed_tests', 0)}/{result.get('total_tests', 0)} tests)"
        )

        if score > best_score:
            best_score = score
            best_code  = current_code

    # ---- Save best solution ----
    if best_code:
        with open(solution_path, "w") as f:
            f.write(best_code)
        log.info(f"[{problem_id}] Best score: {best_score:.4f} -> {solution_path}")
    else:
        log.warning(f"[{problem_id}] No passing solution found.")

    # Save token usage CSV
    token_tracker.save_csv(result_dir / "token_usage.csv")

    # Merge with any existing summary so we don't lose original timestamp
    summary_file = result_dir / "summary.json"
    summary = {}
    if summary_file.exists():
        with open(summary_file) as f:
            summary = json.load(f)
    summary.update({
        "problem_id":        problem_id,
        "setup":             setup_name,
        "model":             model_name,
        "api_base":          api_base,
        "n_iterations":      n_iterations,
        "llm_only":          llm_only,
        "best_score":        best_score,
        "has_solution":      bool(best_code),
        "solution_path":     str(solution_path) if best_code else None,
        "last_updated":      datetime.now().isoformat(),
        "total_prompt_tokens":     (summary.get("total_prompt_tokens",     0)
                                    + token_tracker.total_prompt),
        "total_completion_tokens": (summary.get("total_completion_tokens", 0)
                                    + token_tracker.total_completion),
        "total_tokens":            (summary.get("total_tokens",            0)
                                    + token_tracker.total),
        "num_llm_calls":           (summary.get("num_llm_calls",           0)
                                    + token_tracker.num_calls),
    })
    if "timestamp" not in summary:
        summary["timestamp"] = summary["last_updated"]
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    return best_score, best_code


# ---- Entry point ----

async def main_async(problem_ids: list[str], n_iterations: int, llm_only: bool,
                     model_name: str = DEFAULT_MODEL, api_base: str = DEFAULT_API_BASE,
                     api_key: str = "", model_slug: str | None = None):
    desc_map = load_problems_csv()
    for pid in problem_ids:
        if pid not in desc_map:
            log.warning(f"Problem {pid} not found in problems.csv — skipping.")
            continue
        await run_self_refine(pid, desc_map[pid], n_iterations, llm_only,
                              model_name=model_name, api_base=api_base,
                              api_key=api_key, model_slug=model_slug)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Self-refine ablation: iteratively improve a solution using LLM feedback.\n"
            "Default mode feeds actual compiler/runtime output to the LLM.\n"
            "Use --llm-only to have the LLM critique its own code without execution results."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "problems", nargs="+",
        help="One or more problem IDs to run.",
    )
    parser.add_argument(
        "--n", type=int, default=DEFAULT_N_ITERATIONS,
        help=f"Number of refinement iterations (default: {DEFAULT_N_ITERATIONS})",
    )
    parser.add_argument(
        "--llm-only", action="store_true",
        help=(
            "Use LLM self-critique only — do not pass compiler/runtime output to the LLM. "
            "Setup name becomes 'self_refine_llm_only'."
        ),
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"Model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--api-base", default=DEFAULT_API_BASE,
        help=f"OpenAI-compatible API base URL (default: {DEFAULT_API_BASE})",
    )
    parser.add_argument(
        "--api-key-env", default="GEMINI2_API_KEY",
        help="Comma-separated env var names for API key lookup (default: GEMINI2_API_KEY)",
    )
    parser.add_argument(
        "--model-slug", default=None,
        help="Override directory slug for results/solution paths. "
             "E.g. --model-slug Qwen3_30B_A3B",
    )
    args = parser.parse_args()

    api_key = "EMPTY"
    for env_var in (args.api_key_env or "GEMINI2_API_KEY").split(","):
        val = os.getenv(env_var.strip())
        if val:
            api_key = val
            break

    asyncio.run(main_async(args.problems, args.n, args.llm_only,
                           model_name=args.model, api_base=args.api_base,
                           api_key=api_key, model_slug=args.model_slug))


if __name__ == "__main__":
    main()
