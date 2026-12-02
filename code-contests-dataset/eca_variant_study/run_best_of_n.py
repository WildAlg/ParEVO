#!/usr/bin/env python3
"""
Ablation Study - Variant: Best-of-N Sampling
Setup name: best_of_n

Generates N independent solutions using an LLM (default: gemini-2.5-pro, no evolution/ECA).
Evaluates each with the DMOJ judge, picks the best by score.
Budget: N=30 LLM calls per problem (matching ECA's 30 iterations).

Usage:
    python run_best_of_n.py cco08p4 coci19c1p3
    python run_best_of_n.py --n 10 cco08p4
    python run_best_of_n.py --setup best_of_n_cot --chain-of-thought cco08p4
    python run_best_of_n.py --model Qwen3-30B-A3B --api-base http://localhost:8084/v1 \\
                            --api-key-env VLLM_API_KEY --model-slug Qwen3_30B_A3B cco08p4
"""

import sys
import os

# Set required env vars before config.py import
os.environ.setdefault("CCD_LANGUAGE", "cpp")
os.environ.setdefault("CCD_LLM_PROVIDER", "gemini-2.5-pro")

# Add code_contest_dataset/ to path (parent of this eca_variant_study/ dir)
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
DEFAULT_SETUP   = "best_of_n"
DEFAULT_N       = 30
DEFAULT_MODEL   = "gemini-2.5-pro"
DEFAULT_API_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MAX_CONCURRENT = 5
TEMPERATURE = 1.0

# Retry settings for transient API errors (rate limits, timeouts, etc.)
MAX_RETRIES      = 20
INITIAL_BACKOFF  = 5.0
MAX_BACKOFF      = 120.0
API_TIMEOUT      = 600

BASE_DIR = Path(__file__).parent
PROBLEMS_CSV = Path(PARENT_DIR) / "problems.csv"

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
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

    def save_csv(self, path: Path, append: bool = False):
        """Write token usage to CSV. If append=True, continue call numbering from the last row."""
        call_offset  = 0
        cumul_offset = 0
        if append and path.exists():
            with open(path, newline="") as f:
                rows = list(csv.reader(f))
            if len(rows) > 1:
                try:
                    call_offset  = int(rows[-1][0])
                    cumul_offset = int(rows[-1][5])
                except (IndexError, ValueError):
                    pass
        mode = "a" if (append and path.exists()) else "w"
        with open(path, mode, newline="") as f:
            writer = csv.writer(f)
            if mode == "w":
                writer.writerow(["call", "timestamp", "prompt_tokens",
                                 "completion_tokens", "total_tokens", "cumulative_total"])
            cumulative = cumul_offset
            for i, c in enumerate(self.calls, call_offset + 1):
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

def get_model_config(finetuned: bool) -> tuple[str, str, str]:
    """Return (model_name, api_base, api_key) for base or finetuned model (legacy path)."""
    if finetuned:
        port_file = Path(PARENT_DIR) / ".." / "vertexai-finetune" / "server" / "port.txt"
        with open(port_file) as f:
            port = f.read().strip()
        return "gemini-2.5-pro-tuned", f"http://localhost:{port}/v1", "vertexai"
    return DEFAULT_MODEL, DEFAULT_API_BASE, os.getenv("GEMINI2_API_KEY") or ""


def resolve_model(args) -> tuple[str, str, str]:
    """Return (model_name, api_base, api_key) from CLI args, falling back to legacy --finetuned."""
    if getattr(args, "model", None) and args.model != DEFAULT_MODEL:
        api_key = "EMPTY"
        for env_var in (args.api_key_env or "GEMINI2_API_KEY").split(","):
            val = os.getenv(env_var.strip())
            if val:
                api_key = val
                break
        return args.model, args.api_base or DEFAULT_API_BASE, api_key
    if getattr(args, "finetuned", False):
        return get_model_config(True)
    api_key = "EMPTY"
    for env_var in (args.api_key_env or "GEMINI2_API_KEY").split(","):
        val = os.getenv(env_var.strip())
        if val:
            api_key = val
            break
    return DEFAULT_MODEL, DEFAULT_API_BASE, api_key


def load_problems_csv():
    """Load problems.csv into a dict {problem_id: description}."""
    data = {}
    with open(PROBLEMS_CSV, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter=' ', quotechar='|', quoting=csv.QUOTE_MINIMAL)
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


def make_system_prompt(problem_description: str, cot: bool = False) -> str:
    thinking_block = ""
    if cot:
        thinking_block = (
            "Before writing your implementation, think through:\n"
            "- The most efficient parallel algorithm for this problem\n"
            "- Which parlay primitives best apply "
            "(parallel_for, map, filter, reduce, sort, etc.)\n"
            "- How to minimise sequential bottlenecks and optimise work/span\n"
            "- Edge cases and correctness guarantees\n\n"
            "After your reasoning, output the final implementation.\n\n"
        )
    return f"""You are an expert C++ competitive programmer. Your task is to write a COMPLETE, CORRECT, and FAST parallel C++ solution.

PROBLEM:
{problem_description}

REQUIREMENTS:
1. Write a complete C++ parallel program that compiles and runs correctly.
2. Read input from standard input (cin). Write output to standard output (cout).
3. Handle all edge cases mentioned in the problem.
4. Optimize for speed — use efficient algorithms and data structures.
5. The parlay library MUST be used as the core computation of the program.

AVAILABLE LIBRARIES:
- Standard C++ libraries (iostream, algorithm, vector, map, etc.)
- The parlay library (parlay/sequence.h, parlay/primitives.h, parlay/parallel.h, etc.)

NOTE:
- `parlay::parallel_for` does not guarantee ordering — do NOT use it with I/O operations.

CODE STYLE:
- C++ style comments only: // and /* */
- Include all necessary headers.
- Write clean, readable code.

{thinking_block}OUTPUT FORMAT:
Return ONLY the complete C++ source code. No markdown fences, no explanations, no extra text.
"""


def make_user_prompt(cot: bool = False) -> str:
    if cot:
        return "Think through the algorithm carefully, then write the complete C++ parallel solution."
    return "Write the complete C++ parallel solution now."


def load_checkpoint(log_file: Path) -> dict[int, dict]:
    """Read evaluation_log.csv and return {0-based sample idx: row} for completed samples."""
    if not log_file.exists():
        return {}
    completed: dict[int, dict] = {}
    with open(log_file, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                idx = int(row["sample"]) - 1  # CSV stores 1-based
                completed[idx] = row
            except (ValueError, KeyError):
                pass
    return completed


# ---- Core logic ----

def _is_retryable(exc: Exception) -> bool:
    """Return True for transient errors that should be retried."""
    if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError)):
        return True
    if isinstance(exc, APIStatusError) and exc.status_code in (429, 500, 502, 503, 529):
        return True
    return False


async def generate_one(client: AsyncOpenAI, model_name: str, problem_description: str,
                       sample_idx: int, token_tracker: TokenTracker,
                       cot: bool = False) -> str | None:
    """Call LLM API once and return stripped C++ code."""
    backoff = INITIAL_BACKOFF
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = await client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": make_system_prompt(problem_description, cot)},
                    {"role": "user",   "content": make_user_prompt(cot)},
                ],
                temperature=TEMPERATURE,
                max_tokens=32768 if cot else 16384,
                timeout=API_TIMEOUT,
            )
            usage = getattr(response, "usage", None)
            if usage:
                token_tracker.record(
                    getattr(usage, "prompt_tokens",     0) or 0,
                    getattr(usage, "completion_tokens", 0) or 0,
                )
            raw = response.choices[0].message.content or ""
            return extract_cpp_code(raw)
        except Exception as e:
            if _is_retryable(e) and attempt < MAX_RETRIES:
                log.warning(f"  Sample {sample_idx + 1}: retryable error (attempt {attempt + 1}/{MAX_RETRIES + 1}): {e}. "
                            f"Waiting {backoff:.0f}s ...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, MAX_BACKOFF)
            else:
                log.error(f"  Sample {sample_idx + 1}: API error after {attempt + 1} attempt(s): {e}")
                return None


def evaluate_solution(problem_id: str, code: str | None) -> dict:
    """Run DMOJ judge on code, return result dict with 'score' key added."""
    if not code:
        return {"passed": False, "passed_tests": 0, "total_tests": 0,
                "avg_time": 0.0, "score": 0.0, "compile_error": "no code generated"}
    try:
        judge = Judge(problem_id, time_limit=2, language="cpp")
        result = judge.evaluate(code, repeat=5)
        if result["passed"]:
            result["score"] = 1.0 / result["avg_time"] if result["avg_time"] > 0 else 1000.0
        else:
            result["score"] = 0.0
        return result
    except Exception as e:
        log.error(f"  Judge error: {e}")
        return {"passed": False, "passed_tests": 0, "total_tests": 0,
                "avg_time": 0.0, "score": 0.0, "compile_error": str(e)}


async def run_best_of_n(
    problem_id: str,
    problem_description: str,
    n_samples: int,
    setup_name: str,
    model_name: str,
    api_base: str,
    api_key: str,
    max_concurrent: int = DEFAULT_MAX_CONCURRENT,
    cot: bool = False,
    model_slug: str | None = None,
):
    """
    Main routine for one problem:
      1. Generate n_samples solutions (up to max_concurrent in parallel).
      2. Evaluate each sequentially with the judge.
      3. Save the best solution and a log.
    Supports checkpoint/resume: already-evaluated samples in evaluation_log.csv are skipped.
    """
    log.info(f"[{problem_id}] Best-of-{n_samples} starting  setup={setup_name}  "
             f"model={model_name}  cot={cot}")

    if not api_key:
        raise ValueError("API key not set. Check your .env file.")

    client        = AsyncOpenAI(api_key=api_key, base_url=api_base)
    token_tracker = TokenTracker()

    # Prepare output dirs (model_slug prefix when provided)
    result_base = BASE_DIR / "results" / model_slug if model_slug else BASE_DIR / "results"
    sol_base    = BASE_DIR / "solution" / model_slug if model_slug else BASE_DIR / "solution"

    result_dir   = result_base / setup_name / problem_id
    solution_dir = sol_base    / setup_name
    result_dir.mkdir(parents=True, exist_ok=True)
    solution_dir.mkdir(parents=True, exist_ok=True)

    log_file = result_dir / "evaluation_log.csv"

    # ── Resume detection ──────────────────────────────────────────────────────
    completed = load_checkpoint(log_file)
    is_resume = bool(completed)

    if is_resume:
        log.info(f"[{problem_id}] Resuming: {len(completed)}/{n_samples} samples already done.")
    else:
        log.info(f"[{problem_id}] Fresh run — writing log header.")
        with open(log_file, "w", newline="") as f:
            csv.writer(f).writerow([
                "sample", "timestamp", "passed", "tests_passed", "tests_total",
                "avg_time", "score", "compile_error", "code",
            ])

    # Seed best from already-evaluated samples
    best_code:  str | None = None
    best_score = -1.0
    for row in completed.values():
        try:
            score = float(row.get("score") or 0)
        except ValueError:
            score = 0.0
        if score > best_score:
            best_score = score
            best_code  = row.get("code") or None

    # Only generate and evaluate samples not yet in the log
    missing = [i for i in range(n_samples) if i not in completed]

    if not missing:
        log.info(f"[{problem_id}] All {n_samples} samples already evaluated — nothing to do.")
    else:
        log.info(f"[{problem_id}] Generating {len(missing)} remaining sample(s) "
                 f"(skipping {len(completed)} already done)  model={model_name}")

        sem = asyncio.Semaphore(max_concurrent)

        async def bounded_generate(idx):
            async with sem:
                log.info(f"[{problem_id}]  Generating sample {idx + 1}/{n_samples} ...")
                return idx, await generate_one(client, model_name, problem_description,
                                               idx, token_tracker, cot=cot)

        generated = await asyncio.gather(*[bounded_generate(i) for i in missing])

        # Evaluate sequentially (judge uses subprocesses; keep it simple)
        for idx, code in sorted(generated, key=lambda x: x[0]):
            log.info(f"[{problem_id}]  Evaluating sample {idx + 1}/{n_samples} ...")
            result = evaluate_solution(problem_id, code)
            score  = result.get("score", 0.0)

            with open(log_file, "a", newline="") as f:
                csv.writer(f, quoting=csv.QUOTE_ALL).writerow([
                    idx + 1,
                    datetime.now().isoformat(),
                    result.get("passed", False),
                    result.get("passed_tests", 0),
                    result.get("total_tests", 0),
                    result.get("avg_time", 0.0),
                    score,
                    result.get("compile_error", ""),
                    code or "",
                ])

            log.info(f"[{problem_id}]  Sample {idx + 1}: score={score:.4f}  "
                     f"passed={result.get('passed')}  "
                     f"({result.get('passed_tests', 0)}/{result.get('total_tests', 0)} tests)")

            if score > best_score:
                best_score = score
                best_code  = code

    # Save best solution
    solution_path = solution_dir / f"{problem_id}.cpp"
    if best_code:
        with open(solution_path, "w") as f:
            f.write(best_code)
        log.info(f"[{problem_id}] Best score: {best_score:.4f} -> {solution_path}")
    else:
        log.warning(f"[{problem_id}] No passing solution found (best_score={best_score:.4f})")

    # Token usage CSV (append on resume)
    token_tracker.save_csv(result_dir / "token_usage.csv", append=is_resume)

    # Save summary (accumulate token counts across resume sessions)
    summary_file = result_dir / "summary.json"
    summary: dict = {}
    if is_resume and summary_file.exists():
        with open(summary_file) as f:
            summary = json.load(f)
    summary.update({
        "problem_id":    problem_id,
        "setup":         setup_name,
        "model":         model_name,
        "api_base":      api_base,
        "n_samples":     n_samples,
        "cot":           cot,
        "best_score":    best_score,
        "has_solution":  bool(best_code),
        "solution_path": str(solution_path) if best_code else None,
        "last_updated":  datetime.now().isoformat(),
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

    log.info(f"[{problem_id}] Done. best_score={best_score:.4f}  "
             f"total_tokens={token_tracker.total}  "
             f"solution={'saved' if best_code else 'NONE'}")

    return best_score, best_code


def reeval_problem(problem_id: str, setup_name: str, model_slug: str | None = None):
    """
    Re-read evaluation_log.csv for a problem, apply extract_cpp_code to every
    stored raw response, re-evaluate with the judge, and write:
      - evaluation_log_reeval.csv  (cleaned code + fresh judge results)
      - summary.json               (updated best_score / has_solution)
    The original evaluation_log.csv is left untouched.
    """
    result_base  = BASE_DIR / "results" / model_slug if model_slug else BASE_DIR / "results"
    result_dir   = result_base / setup_name / problem_id
    log_file     = result_dir / "evaluation_log.csv"
    reeval_file  = result_dir / "evaluation_log_reeval.csv"
    summary_file = result_dir / "summary.json"

    if not log_file.exists():
        log.error(f"[{problem_id}] evaluation_log.csv not found — run normally first.")
        return

    with open(log_file, newline="") as f:
        rows = list(csv.reader(f))

    header, data_rows = rows[0], rows[1:]
    if not data_rows:
        log.warning(f"[{problem_id}] No data rows in evaluation_log.csv.")
        return

    try:
        code_col = header.index("code")
    except ValueError:
        code_col = -1

    log.info(f"[{problem_id}] Re-evaluating {len(data_rows)} samples ...")

    with open(reeval_file, "w", newline="") as f:
        csv.writer(f).writerow([
            "sample", "timestamp", "passed", "tests_passed", "tests_total",
            "avg_time", "score", "compile_error", "cleaned_code",
        ])

    best_code:  str | None = None
    best_score = -1.0

    for row in data_rows:
        raw_code  = row[code_col] if code_col < len(row) else ""
        sample_id = row[0]
        cleaned   = extract_cpp_code(raw_code)

        log.info(f"[{problem_id}]  Re-evaluating sample {sample_id} ...")
        result = evaluate_solution(problem_id, cleaned)
        score  = result.get("score", 0.0)

        with open(reeval_file, "a", newline="") as f:
            csv.writer(f, quoting=csv.QUOTE_ALL).writerow([
                sample_id,
                datetime.now().isoformat(),
                result.get("passed", False),
                result.get("passed_tests", 0),
                result.get("total_tests",  0),
                result.get("avg_time",     0.0),
                score,
                result.get("compile_error", ""),
                cleaned,
            ])

        log.info(f"[{problem_id}]  Sample {sample_id}: score={score:.4f}  "
                 f"passed={result.get('passed')}  "
                 f"({result.get('passed_tests', 0)}/{result.get('total_tests', 0)} tests)")

        if score > best_score:
            best_score = score
            best_code  = cleaned

    sol_base      = BASE_DIR / "solution" / model_slug if model_slug else BASE_DIR / "solution"
    solution_dir  = sol_base / setup_name
    solution_dir.mkdir(parents=True, exist_ok=True)
    solution_path = solution_dir / f"{problem_id}.cpp"
    if best_code:
        with open(solution_path, "w") as f:
            f.write(best_code)
        log.info(f"[{problem_id}] Best score after re-eval: {best_score:.4f} -> {solution_path}")
    else:
        log.warning(f"[{problem_id}] Still no passing solution after re-eval.")

    existing = {}
    if summary_file.exists():
        with open(summary_file) as f:
            existing = json.load(f)
    existing.update({
        "best_score":    best_score,
        "has_solution":  bool(best_code),
        "solution_path": str(solution_path) if best_code else None,
        "reeval_timestamp": datetime.now().isoformat(),
        "reeval_log":    str(reeval_file),
    })
    with open(summary_file, "w") as f:
        json.dump(existing, f, indent=2)


async def main_async(problem_ids: list[str], n_samples: int, setup_name: str,
                     model_name: str, api_base: str, api_key: str,
                     max_concurrent: int = DEFAULT_MAX_CONCURRENT,
                     cot: bool = False,
                     model_slug: str | None = None):
    desc_map = load_problems_csv()
    for pid in problem_ids:
        if pid not in desc_map:
            log.warning(f"Problem {pid} not found in problems.csv — skipping.")
            continue
        await run_best_of_n(pid, desc_map[pid], n_samples, setup_name,
                            model_name, api_base, api_key,
                            max_concurrent=max_concurrent, cot=cot,
                            model_slug=model_slug)


def main():
    parser = argparse.ArgumentParser(
        description="Best-of-N ablation: generate N solutions, pick the best.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "problems", nargs="+",
        help="One or more problem IDs to run.",
    )
    parser.add_argument(
        "--n", type=int, default=DEFAULT_N,
        help=f"Number of samples per problem (default: {DEFAULT_N})",
    )
    parser.add_argument(
        "--setup", default=DEFAULT_SETUP,
        help=f"Setup/experiment name for the results directory (default: {DEFAULT_SETUP}). "
             "E.g. --setup best_of_n_cot",
    )
    parser.add_argument(
        "--chain-of-thought", action="store_true",
        help="Enable chain-of-thought prompting: ask the model to reason before writing code. "
             "Increases max_tokens and timeout. Pair with --setup best_of_n_cot.",
    )
    parser.add_argument(
        "--max-concurrent", type=int, default=DEFAULT_MAX_CONCURRENT,
        help=f"Max concurrent generation requests (default: {DEFAULT_MAX_CONCURRENT})",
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
        help="Override directory slug. Use with finetuned/alternative models to store results "
             "under a specific folder. E.g. --model-slug Qwen3_30B_A3B",
    )
    parser.add_argument(
        "--finetuned", action="store_true",
        help="(Legacy) Use finetuned gemini-2.5-pro endpoint. Prefer --model/--api-base instead.",
    )
    parser.add_argument(
        "--reeval", action="store_true",
        help="Re-evaluate existing results after applying code cleanup. "
             "Reads evaluation_log.csv, extracts C++ from each raw response, "
             "re-runs the judge, writes evaluation_log_reeval.csv + updates summary.json.",
    )
    args = parser.parse_args()

    # Determine setup name (legacy --finetuned overrides only if --setup not given)
    setup_name = args.setup
    if args.finetuned and args.setup == DEFAULT_SETUP:
        setup_name = "best_of_n_finetuned"

    model_name, api_base, api_key = resolve_model(args)

    if args.reeval:
        for pid in args.problems:
            reeval_problem(pid, setup_name, args.model_slug)
    else:
        asyncio.run(main_async(
            args.problems, args.n, setup_name,
            model_name, api_base, api_key,
            max_concurrent=args.max_concurrent,
            cot=args.chain_of_thought,
            model_slug=args.model_slug,
        ))


if __name__ == "__main__":
    main()
