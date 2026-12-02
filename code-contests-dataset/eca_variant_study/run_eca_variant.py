#!/usr/bin/env python3
"""
Ablation Study - ECA Variants
Wraps / customises run_openevolve.py with toggleable flags.

Two execution backends:
  MAP-Elites ON  (default)     : uses OpenEvolve controller (same as production pipeline)
  MAP-Elites OFF (--no-diversity): custom performance-ranked loop, no OpenEvolve

Toggleable ablation flags:
  --no-exec-feedback   LLM receives no compiler/runtime output (empty artifacts)
  --race-detector      Enable ThreadSanitizer feedback (OFF by default)
  --no-diversity       Replace MAP-Elites with top-K performance ranking
  --finetuned          Use finetuned gemini-2.5-pro endpoint instead of base model

Iteration budget: --iterations N  (default 30, same as production)

Token usage is recorded per LLM call for every variant so results can be
compared later (e.g., performance vs tokens heatmap).

Usage examples:
    # Full ECA baseline
    python run_eca_variant.py --setup eca_base cco08p4 coci19c1p3

    # Ablations
    python run_eca_variant.py --setup eca_no_exec_feedback --no-exec-feedback cco08p4
    python run_eca_variant.py --setup eca_race_detector    --race-detector    cco08p4
    python run_eca_variant.py --setup eca_no_diversity     --no-diversity      cco08p4
    python run_eca_variant.py --setup eca_iter5            --iterations 5      cco08p4
    python run_eca_variant.py --setup eca_finetuned        --finetuned         cco08p4
    python run_eca_variant.py --setup eca_finetuned_full   --finetuned         cco08p4

    # Custom iteration count
    python run_eca_variant.py --setup eca_iter15 --iterations 15 cco08p4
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
import tempfile
import shutil
import uuid
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field

from openai import AsyncOpenAI, RateLimitError, APITimeoutError, APIConnectionError, APIStatusError

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
PROBLEMS_CSV = Path(PARENT_DIR) / "problems.csv"

# ── Default model (base gemini-2.5-pro) ───────────────────────────────────────
BASE_MODEL_NAME = "gemini-2.5-pro"
BASE_API_BASE   = "https://generativelanguage.googleapis.com/v1beta/openai/"

# ── Default ECA hyperparams ───────────────────────────────────────────────────
DEFAULT_ITERATIONS    = 30
DEFAULT_NUM_TOP       = 3    # programs shown to LLM from top-score tier
DEFAULT_NUM_DIVERSE   = 5    # programs shown from diversity tier (MAP-Elites)

# Retry settings for transient API errors (rate limits, timeouts, etc.)
MAX_RETRIES      = 20
INITIAL_BACKOFF  = 5.0
MAX_BACKOFF      = 120.0
API_TIMEOUT      = 600


def _is_retryable(exc: Exception) -> bool:
    """Return True for transient errors that should be retried."""
    if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError)):
        return True
    if isinstance(exc, APIStatusError) and exc.status_code in (429, 500, 502, 503, 529):
        return True
    return False


# ═══════════════════════════════════════════════════════════════════════════════
# Token tracking
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class TokenTracker:
    """Accumulates token usage across all LLM calls for one problem run."""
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
        """Save per-call token log with running cumulative total."""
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

    def make_litellm_hook(self):
        """Return a function suitable for litellm.success_callback."""
        tracker = self
        def _hook(kwargs, completion_response, start_time, end_time):
            try:
                usage = getattr(completion_response, "usage", None)
                if usage:
                    tracker.record(
                        getattr(usage, "prompt_tokens",     0) or 0,
                        getattr(usage, "completion_tokens", 0) or 0,
                    )
            except Exception:
                pass
        return _hook


# ═══════════════════════════════════════════════════════════════════════════════
# Shared helpers
# ═══════════════════════════════════════════════════════════════════════════════

def load_problems_csv() -> dict[str, str]:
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

    Strategy:
    1. Strip <think>...</think> blocks (Qwen3 and similar models).
    2. Find the first opening fence (```cpp / ```c++ / ``` etc.) and take
       content up to the next closing ``` or end-of-string.
    3. If no fence is present, fall back to the first '#include' occurrence.
    4. Return the raw string stripped as a last resort.
    """
    import re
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


def get_model_config(finetuned: bool) -> tuple[str, str, str]:
    """Return (model_name, api_base, api_key) for base or finetuned gemini model."""
    if finetuned:
        port_file = Path(PARENT_DIR) / ".." / "vertexai-finetune" / "server" / "port.txt"
        with open(port_file) as f:
            port = f.read().strip()
        return "gemini-2.5-pro-tuned", f"http://localhost:{port}/v1", "vertexai"
    return (
        BASE_MODEL_NAME,
        BASE_API_BASE,
        os.getenv("GEMINI2_API_KEY") or "",
    )


def resolve_model(args) -> tuple[str, str, str]:
    """Resolve (model_name, api_base, api_key) from parsed args.

    Priority: --model/--api-base/--api-key-env override > --finetuned > default gemini.
    """
    if args.model:
        api_key = "EMPTY"
        for env_var in (args.api_key_env or "GEMINI2_API_KEY").split(","):
            val = os.getenv(env_var.strip())
            if val:
                api_key = val
                break
        return args.model, args.api_base or BASE_API_BASE, api_key
    return get_model_config(args.finetuned)


def evaluate_solution_direct(problem_id: str, code: str | None) -> dict:
    """Run DMOJ judge directly (used by the custom no-diversity loop)."""
    from run_judge import Judge
    if not code:
        return {"passed": False, "passed_tests": 0, "total_tests": 0,
                "avg_time": 0.0, "score": 0.0, "compile_error": "no code", "feedback": ""}
    try:
        judge = Judge(problem_id, time_limit=2, language="cpp")
        result = judge.evaluate(code, repeat=5)
        result["score"] = (
            1.0 / result["avg_time"] if result.get("passed") and result["avg_time"] > 0
            else (1000.0 if result.get("passed") else 0.0)
        )
        return result
    except Exception as e:
        log.error(f"Judge error: {e}")
        return {"passed": False, "passed_tests": 0, "total_tests": 0,
                "avg_time": 0.0, "score": 0.0, "compile_error": str(e), "feedback": ""}


def save_run_results(
    result_dir: Path,
    solution_path: Path,
    best_code: str | None,
    best_score: float,
    token_tracker: TokenTracker,
    meta: dict,
):
    """Persist best solution, token CSV, and summary JSON."""
    result_dir.mkdir(parents=True, exist_ok=True)
    solution_path.parent.mkdir(parents=True, exist_ok=True)

    if best_code:
        best_code = extract_cpp_code(best_code)
        with open(solution_path, "w") as f:
            f.write(best_code)

    token_tracker.save_csv(result_dir / "token_usage.csv")

    summary = {
        **meta,
        "best_score":   best_score,
        "has_solution": bool(best_code),
        "solution_path": str(solution_path) if best_code else None,
        "timestamp":    datetime.now().isoformat(),
        **token_tracker.as_dict(),
    }
    with open(result_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


# ═══════════════════════════════════════════════════════════════════════════════
# System prompt (shared by both backends)
# ═══════════════════════════════════════════════════════════════════════════════

def make_system_prompt(problem_description: str) -> str:
    return f"""You are an expert C++ competitive programmer. Your task is to write a COMPLETE, CORRECT, and FAST C++ solution.

PROBLEM:
{problem_description}

REQUIREMENTS:
1. Write a complete C++ parallel program that compiles and runs correctly.
2. Read input from standard input (cin). Write output to standard output (cout).
3. Handle all edge cases mentioned in the problem.
4. Optimize for speed — use efficient algorithms and data structures.
5. Use C++ STL where appropriate (vector, map, set, priority_queue, etc.).
6. The parlay library MUST be used as the core computation of the program.

AVAILABLE LIBRARIES:
- Standard C++ libraries (iostream, algorithm, vector, map, etc.)
- The parlay library (parlay/sequence.h, parlay/primitives.h, parlay/parallel.h, etc.)

NOTE:
- `parlay::parallel_for` does not guarantee ordering — do NOT use it with I/O operations.

CODE STYLE:
- C++ style comments only: // and /* */
- Include all necessary headers.
- Write clean, readable code.

OUTPUT FORMAT:
Return ONLY the complete C++ source code. No markdown fences, no explanations, no extra text."""


# ═══════════════════════════════════════════════════════════════════════════════
# Backend A: OpenEvolve (MAP-Elites ON)
# ═══════════════════════════════════════════════════════════════════════════════

def prepare_evaluator(
    problem_id: str,
    problem_dir: Path,
    starting_iteration: int,
    temp_dir: str,
    include_exec_feedback: bool,
    include_race_detector: bool,
) -> str:
    """
    Generate a self-contained evaluator Python file for OpenEvolve.

    include_exec_feedback : if False, artifacts passed to the LLM are empty
                            (LLM gets no compiler/runtime signal).
    include_race_detector : if True, ThreadSanitizer is run and its output
                            is included in the artifacts feedback string.
    """
    parent_dir   = str(Path(__file__).parent.parent.absolute())
    results_file = str(problem_dir.absolute() / "evaluation_results.csv")
    race_arg     = ", detect_race_condition=True" if include_race_detector else ""

    if include_exec_feedback:
        artifacts_block = """\
    feedback_msg = judge_result.get('feedback', '')
    compile_err  = judge_result.get('compile_error', '')
    passed_tests = judge_result['passed_tests']
    total_tests  = judge_result['total_tests']
    if combined_score == 0.0:
        correctness_note = (
            "IMPORTANT: This solution is INCORRECT. "
            f"It passed {passed_tests}/{total_tests} tests and has combined_score=0. "
            "Do NOT optimize this code — rewrite it to correctly solve the problem first."
        )
    else:
        correctness_note = f"Solution is correct ({passed_tests}/{total_tests} tests passed). Optimize for speed."
    eval_artifacts = {
        "correctness":   correctness_note,
        "feedback":      feedback_msg,
        "compile_error": compile_err,
    }"""
    else:
        artifacts_block = """\
    # --no-exec-feedback: LLM receives no runtime/compiler signal
    eval_artifacts = {}"""

    evaluator_code = f'''
import sys, csv, os
from datetime import datetime
from pathlib import Path
from openevolve.evaluation_result import EvaluationResult

sys.path.insert(0, r"{parent_dir}")
from run_judge import Judge

PROBLEM_ID      = "{problem_id}"
RESULTS_FILE    = Path(r"{results_file}")
ITERATION_COUNTER = [{starting_iteration}]


def _extract_cpp_code(raw):
    import re
    raw = raw.strip()
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    fence_match = re.search(r"```[a-zA-Z+#]*\\n", raw)
    if fence_match:
        start = fence_match.end()
        close_match = re.search(r"\\n```", raw[start:])
        end = start + close_match.start() if close_match else len(raw)
        return raw[start:end].strip().replace("`", "")
    include_pos = raw.find("#include")
    if include_pos >= 0:
        return raw[include_pos:].strip().replace("`", "")
    return raw.replace("`", "")

def evaluate(program_path):
    judge = Judge(PROBLEM_ID, time_limit=2, language="cpp")

    with open(program_path, "r") as f:
        code = f.read()

    code = _extract_cpp_code(code)

    judge_result = judge.evaluate(code, repeat=5{race_arg})

    if judge_result["passed"]:
        combined_score = 1.0 / judge_result["avg_time"] if judge_result["avg_time"] > 0 else 1000.0
    else:
        combined_score = 0.0

    ITERATION_COUNTER[0] += 1

    with open(RESULTS_FILE, "a", newline="", encoding="utf-8") as f:
        csv.writer(f, quoting=csv.QUOTE_ALL).writerow([
            datetime.now().isoformat(),
            ITERATION_COUNTER[0],
            combined_score,
            judge_result["passed"],
            judge_result["passed_tests"],
            judge_result["total_tests"],
            judge_result.get("avg_time",      0.0),
            judge_result.get("variance_time", 0.0),
            judge_result.get("max_time",      0.0),
            judge_result.get("total_time",    0.0),
            judge_result.get("compile_error", ""),
            code,
        ])

{artifacts_block}

    return EvaluationResult(
        metrics={{
            "combined_score": combined_score,
            "passed":         judge_result["passed"],
            "tests_passed":   judge_result["passed_tests"],
            "tests_total":    judge_result["total_tests"],
            "avg_time":       judge_result.get("avg_time", 0.0),
        }},
        artifacts=eval_artifacts,
    )
'''
    eval_file = os.path.join(temp_dir, f"evaluator_{uuid.uuid4().hex[:8]}.py")
    with open(eval_file, "w") as f:
        f.write(evaluator_code)
    return eval_file


def _get_starting_iteration(checkpoint_path, results_file: Path) -> int:
    if checkpoint_path and os.path.exists(checkpoint_path):
        metadata = os.path.join(checkpoint_path, "metadata.json")
        if os.path.exists(metadata):
            with open(metadata) as f:
                return json.load(f).get("last_iteration", 0)
        name = os.path.basename(checkpoint_path)
        if name.startswith("checkpoint_"):
            try:
                return int(name.split("_")[1])
            except ValueError:
                pass
    if results_file.exists():
        with open(results_file, encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            last = 0
            for row in reader:
                if row and len(row) > 1:
                    try:
                        last = int(row[1])
                    except ValueError:
                        pass
            return last
    return 0


def _find_latest_checkpoint(problem_dir: Path):
    base = problem_dir / "openevolve_output" / "checkpoints"
    if not base.exists():
        return None
    checkpoints = [d for d in base.iterdir() if d.is_dir() and d.name.startswith("checkpoint_")]
    if not checkpoints:
        return None
    nums = []
    for cp in checkpoints:
        try:
            nums.append((int(cp.name.split("_")[1]), cp))
        except (ValueError, IndexError):
            pass
    return str(max(nums, key=lambda x: x[0])[1]) if nums else None


async def run_via_openevolve(
    problem_id: str,
    problem_dir: Path,
    problem_description: str,
    token_tracker: TokenTracker,
    n_iterations: int,
    include_exec_feedback: bool,
    include_race_detector: bool,
    num_top: int,
    num_diverse: int,
    model_name: str,
    api_base: str,
    api_key: str,
):
    """Run ECA with MAP-Elites via OpenEvolve."""
    from openevolve.controller import OpenEvolve
    from openevolve.config import Config, LLMModelConfig
    import litellm

    # Register token tracking hook
    hook = token_tracker.make_litellm_hook()
    if not hasattr(litellm, "success_callback") or litellm.success_callback is None:
        litellm.success_callback = []
    litellm.success_callback.append(hook)

    results_file = problem_dir / "evaluation_results.csv"
    if not results_file.exists():
        with open(results_file, "w", newline="", encoding="utf-8") as f:
            csv.writer(f, quoting=csv.QUOTE_ALL).writerow([
                "timestamp", "iteration", "combined_score", "passed",
                "tests_passed", "tests_total", "avg_time", "variance_time",
                "max_time", "total_time", "compile_error", "code",
            ])

    checkpoint_path    = _find_latest_checkpoint(problem_dir)
    starting_iteration = _get_starting_iteration(checkpoint_path, results_file)
    temp_dir           = tempfile.mkdtemp(prefix="openevolve_eval_")

    try:
        evaluator_file = prepare_evaluator(
            problem_id, problem_dir, starting_iteration, temp_dir,
            include_exec_feedback, include_race_detector,
        )

        initial_program = """\
//EVOLVE-BLOCK-START
#include <iostream>
#include <parlay/sequence.h>
#include <parlay/primitives.h>
using namespace std;

int main() {
    // TODO: Implement solution
    return 0;
}
//EVOLVE-BLOCK-END
"""
        initial_file = problem_dir / "initial_program.cpp"
        initial_file.write_text(initial_program)

        config = Config()
        config.max_iterations      = max(1, n_iterations - starting_iteration)
        config.checkpoint_interval = 5
        config.max_code_length     = 100_000
        config.diff_based_evolution = False
        config.allow_full_rewrites  = True

        config.llm.models = [LLMModelConfig(
            name=model_name,
            api_key=api_key,
            api_base=api_base,
            weight=1,
            temperature=0.7,
            top_p=0.9,
            max_tokens=int(os.getenv("CCD_LLM_MAX_TOKEN", 65536)),
            timeout=600,
            retries=20,
            retry_delay=10,
        )]

        config.database.population_size = 30
        config.database.num_islands     = 1

        config.evaluator.timeout            = 600
        config.evaluator.cascade_evaluation = False
        config.evaluator.enable_artifacts   = True   # always collect; artifacts dict controls what LLM sees

        config.prompt.system_message      = make_system_prompt(problem_description)
        config.prompt.num_top_programs    = num_top
        config.prompt.num_diverse_programs = num_diverse
        config.prompt.include_artifacts   = True

        controller = OpenEvolve(
            initial_program_path=str(initial_file),
            evaluation_file=evaluator_file,
            config=config,
            output_dir=str(problem_dir / "openevolve_output"),
        )

        log.info(f"[{problem_id}] OpenEvolve: {n_iterations} iters | "
                 f"top={num_top} diverse={num_diverse} | "
                 f"exec_feedback={include_exec_feedback} race={include_race_detector}")

        best_program = await controller.run(checkpoint_path=checkpoint_path)

        best_code  = best_program.code  if best_program else None
        best_score = best_program.metrics.get("combined_score", 0.0) if best_program else 0.0
        return best_code, best_score

    finally:
        try:
            shutil.rmtree(temp_dir)
        except Exception:
            pass
        # Remove our hook to avoid leaking into other runs
        try:
            litellm.success_callback.remove(hook)
        except (ValueError, AttributeError):
            pass


# ═══════════════════════════════════════════════════════════════════════════════
# Backend B: Custom loop (MAP-Elites OFF, performance-ranked selection only)
# ═══════════════════════════════════════════════════════════════════════════════

def _format_top_programs(population: list[dict], num_top: int) -> str:
    top = sorted(population, key=lambda x: x["score"], reverse=True)[:num_top]
    parts = []
    for rank, entry in enumerate(top, 1):
        score   = entry["score"]
        avg_t   = entry["metrics"].get("avg_time", 0.0)
        passed  = entry["metrics"].get("passed", False)
        status  = f"avg_time={avg_t:.4f}s" if passed else "FAILING"
        parts.append(
            f"### Rank {rank}  (score={score:.4f}, {status})\n"
            f"```cpp\n{entry['code']}\n```"
        )
    return "\n\n".join(parts)


def _format_exec_feedback(result: dict) -> str:
    compile_err = (result.get("compile_error") or "").strip()
    if compile_err:
        return f"COMPILE ERROR:\n{compile_err}"
    passed = result.get("passed_tests", 0)
    total  = result.get("total_tests", 0)
    avg_t  = result.get("avg_time", 0.0)
    max_t  = result.get("max_time", 0.0)
    fb     = (result.get("feedback") or "").strip()
    if result.get("passed"):
        msg = (f"All {total}/{total} tests PASSED.\n"
               f"avg_time={avg_t:.4f}s  max_time={max_t:.4f}s\n"
               "Reduce wall time further.")
    else:
        msg = f"FAILED: {passed}/{total} tests passed.\n"
        if fb:
            msg += f"Judge feedback:\n{fb}\n"
        if avg_t > 0:
            msg += f"avg_time before failure: {avg_t:.4f}s"
    return msg


def _refine_user_prompt(
    population: list[dict],
    num_top: int,
    last_result: dict | None,
    iteration: int,
    include_exec_feedback: bool,
) -> str:
    top_block = _format_top_programs(population, num_top)
    parts = [
        f"## Iteration {iteration} — Top solutions by performance score\n",
        top_block,
    ]
    if include_exec_feedback and last_result is not None:
        parts.append(f"\n## Last evaluation result\n{_format_exec_feedback(last_result)}")
    parts.append(
        "\nGenerate an improved C++ solution that outperforms the above. "
        "Return ONLY the raw C++ source code."
    )
    return "\n".join(parts)


async def run_no_diversity(
    problem_id: str,
    problem_dir: Path,
    problem_description: str,
    token_tracker: TokenTracker,
    n_iterations: int,
    include_exec_feedback: bool,
    include_race_detector: bool,
    num_top: int,
    model_name: str,
    api_base: str,
    api_key: str,
) -> tuple[str | None, float]:
    """
    Custom evolutionary loop without MAP-Elites.
    Selection is purely performance-ranked (top-K by score).
    Does not use OpenEvolve.
    """
    client = AsyncOpenAI(api_key=api_key, base_url=api_base)
    system_msg = make_system_prompt(problem_description)

    # Per-iteration evaluation log (separate from summary)
    eval_log = problem_dir / "evaluation_log.csv"
    problem_dir.mkdir(parents=True, exist_ok=True)
    with open(eval_log, "w", newline="") as f:
        csv.writer(f).writerow([
            "iteration", "timestamp", "passed", "tests_passed", "tests_total",
            "avg_time", "score", "compile_error",
        ])

    population: list[dict] = []
    best_code:  str | None = None
    best_score = -1.0
    last_result: dict | None = None

    for iteration in range(n_iterations):
        log.info(f"[{problem_id}] no-diversity iter {iteration + 1}/{n_iterations}")

        # ── Build user prompt ──────────────────────────────────────────────────
        if iteration == 0:
            user_msg = "Write a complete, correct, high-performance parallel C++ solution."
        else:
            user_msg = _refine_user_prompt(
                population, num_top, last_result, iteration + 1, include_exec_feedback
            )

        # ── LLM call with retry ──────────────────────────────────────────────
        code = None
        backoff = INITIAL_BACKOFF
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = await client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_msg},
                        {"role": "user",   "content": user_msg},
                    ],
                    temperature=0.7,
                    max_tokens=int(os.getenv("CCD_LLM_MAX_TOKEN", 65536)),
                    timeout=API_TIMEOUT,
                )
                code = extract_cpp_code(response.choices[0].message.content or "")
                if response.usage:
                    token_tracker.record(
                        response.usage.prompt_tokens     or 0,
                        response.usage.completion_tokens or 0,
                    )
                break
            except Exception as e:
                if _is_retryable(e) and attempt < MAX_RETRIES:
                    log.warning(f"[{problem_id}] Retryable error at iter {iteration + 1} "
                                f"(attempt {attempt + 1}/{MAX_RETRIES + 1}): {e}. "
                                f"Waiting {backoff:.0f}s ...")
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, MAX_BACKOFF)
                else:
                    log.error(f"[{problem_id}] LLM error at iter {iteration + 1} "
                              f"after {attempt + 1} attempt(s): {e}")
                    code = best_code
                    break

        if not code:
            continue

        # ── Evaluate ──────────────────────────────────────────────────────────
        # Import here (after env vars are set) to avoid early DMOJ init
        result      = evaluate_solution_direct(problem_id, code)
        last_result = result
        score       = result.get("score", 0.0)

        with open(eval_log, "a", newline="") as f:
            csv.writer(f, quoting=csv.QUOTE_ALL).writerow([
                iteration + 1,
                datetime.now().isoformat(),
                result.get("passed", False),
                result.get("passed_tests", 0),
                result.get("total_tests",  0),
                result.get("avg_time",     0.0),
                score,
                result.get("compile_error", ""),
            ])

        log.info(f"[{problem_id}]  score={score:.4f}  "
                 f"passed={result.get('passed')}  "
                 f"({result.get('passed_tests', 0)}/{result.get('total_tests', 0)} tests)")

        population.append({
            "code":    code,
            "score":   score,
            "metrics": result,
            "iteration": iteration + 1,
        })

        if score > best_score:
            best_score = score
            best_code  = code

    return best_code, best_score


# ═══════════════════════════════════════════════════════════════════════════════
# Orchestration
# ═══════════════════════════════════════════════════════════════════════════════

async def run_variant(
    problem_id: str,
    problem_description: str,
    setup_name: str,
    n_iterations: int,
    no_diversity: bool,
    include_exec_feedback: bool,
    include_race_detector: bool,
    num_top: int,
    num_diverse: int,
    finetuned: bool,
    model_name: str = "",
    api_base: str = "",
    api_key: str = "",
    model_slug: str = "",
):
    if not model_name:
        model_name, api_base, api_key = get_model_config(finetuned)
    if not api_key:
        raise ValueError("API key not found. Check GEMINI2_API_KEY / --api-key-env in .env")

    # model_slug prefixes the results path; omit for backward-compatible gemini runs
    result_base   = BASE_DIR / "results" / model_slug if model_slug else BASE_DIR / "results"
    solution_base = BASE_DIR / "solution" / model_slug if model_slug else BASE_DIR / "solution"

    problem_dir   = result_base   / setup_name / problem_id
    solution_path = solution_base / setup_name / f"{problem_id}.cpp"
    problem_dir.mkdir(parents=True, exist_ok=True)

    token_tracker = TokenTracker()

    meta = {
        "problem_id":            problem_id,
        "setup":                 setup_name,
        "model":                 model_name,
        "n_iterations":          n_iterations,
        "no_diversity":          no_diversity,
        "include_exec_feedback": include_exec_feedback,
        "include_race_detector": include_race_detector,
        "num_top_programs":      num_top,
        "num_diverse_programs":  0 if no_diversity else num_diverse,
        "finetuned":             finetuned,
    }

    log.info(f"[{problem_id}] Starting variant '{setup_name}'  "
             f"backend={'custom-loop' if no_diversity else 'openevolve'}  "
             f"model={model_name}")

    if no_diversity:
        best_code, best_score = await run_no_diversity(
            problem_id, problem_dir, problem_description,
            token_tracker, n_iterations, include_exec_feedback,
            include_race_detector, num_top,
            model_name, api_base, api_key,
        )
    else:
        best_code, best_score = await run_via_openevolve(
            problem_id, problem_dir, problem_description,
            token_tracker, n_iterations, include_exec_feedback,
            include_race_detector, num_top, num_diverse,
            model_name, api_base, api_key,
        )

    save_run_results(problem_dir, solution_path, best_code, best_score, token_tracker, meta)

    log.info(f"[{problem_id}] Done. best_score={best_score:.4f}  "
             f"total_tokens={token_tracker.total}  "
             f"solution={'saved' if best_code else 'NONE'}")


async def main_async(args):
    desc_map = load_problems_csv()
    model_name, api_base, api_key = resolve_model(args)
    for pid in args.problems:
        if pid not in desc_map:
            log.warning(f"Problem {pid} not found in problems.csv — skipping.")
            continue
        await run_variant(
            problem_id            = pid,
            problem_description   = desc_map[pid],
            setup_name            = args.setup,
            n_iterations          = args.iterations,
            no_diversity          = args.no_diversity,
            include_exec_feedback = not args.no_exec_feedback,
            include_race_detector = args.race_detector,
            num_top               = args.num_top,
            num_diverse           = args.num_diverse,
            finetuned             = args.finetuned,
            model_name            = model_name,
            api_base              = api_base,
            api_key               = api_key,
            model_slug            = args.model_slug or "",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="ECA ablation variants with configurable flags.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("problems", nargs="+", help="Problem IDs to run.")
    parser.add_argument("--setup", required=True,
                        help="Setup name (controls output path, e.g. 'eca_base').")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS,
                        help=f"Number of iterations (default: {DEFAULT_ITERATIONS}).")
    parser.add_argument("--no-diversity", action="store_true",
                        help="Disable MAP-Elites; use custom performance-ranked loop instead of OpenEvolve.")
    parser.add_argument("--no-exec-feedback", action="store_true",
                        help="LLM receives no compiler/runtime output (empty artifacts).")
    parser.add_argument("--race-detector", action="store_true",
                        help="Enable ThreadSanitizer feedback (OFF by default).")
    parser.add_argument("--finetuned", action="store_true",
                        help="Use finetuned gemini-2.5-pro endpoint.")
    parser.add_argument("--model", default=None,
                        help="Override model name (takes precedence over --finetuned).")
    parser.add_argument("--api-base", default=None,
                        help="Override OpenAI-compatible API base URL.")
    parser.add_argument("--api-key-env", default=None,
                        help="Comma-separated env var names for API key lookup.")
    parser.add_argument("--model-slug", default=None,
                        help="Subdirectory slug prepended to results/solution paths. "
                             "Use to keep different models' results separate.")
    parser.add_argument("--num-top", type=int, default=DEFAULT_NUM_TOP,
                        help=f"Programs from top-score tier shown to LLM (default: {DEFAULT_NUM_TOP}).")
    parser.add_argument("--num-diverse", type=int, default=DEFAULT_NUM_DIVERSE,
                        help=f"Programs from diversity tier shown to LLM, MAP-Elites only "
                             f"(default: {DEFAULT_NUM_DIVERSE}).")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
