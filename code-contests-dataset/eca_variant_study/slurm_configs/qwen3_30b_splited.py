#!/usr/bin/env python3
"""
Slurm script configuration for Qwen3-30B-A3B — 30-iteration budget.

Self-hosted via vLLM on H200. Problem-level parallelization: one SLURM job
per (setup, problem). Results stored under results/Qwen3-30B-A3B-splited/
(separate from the 30-iter run).

Run this file to (re)generate all Slurm scripts:
    python slurm_configs/qwen3_30b_splited.py

Scripts are written to:
    slurm_scripts/Qwen3-30B-A3B-splited/
        <setup_name>/
            run_<problem>.sh   (one per problem)
            submit_all.sh      (per-setup)
        submit_all.sh          (master)
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from generate_slurm import (ModelConfig, ModelVariant, ScriptSpec,
                            generate_per_problem_scripts, generate_manual_scripts)


_VLLM_DIR = os.environ.get("CCD_VLLM_DIR", str(Path(__file__).resolve().parents[3] / "vllm_model_serve"))

MODEL_SLUG = "Qwen3-30B-A3B-splited"

# ── Model variants ────────────────────────────────────────────────────────────

BASE = ModelVariant(
    model_name       = "Qwen3-30B-A3B",
    api_base         = f"http://$(cat {_VLLM_DIR}/qwen_base_server_addr.txt)/v1",
    api_key_env      = "VLLM_API_KEY",
    serve_local_type = "base",
)

# SFT finetuned model — treated as an ECA variant, NOT a separate model family.
FINETUNED = ModelVariant(
    model_name       = "qwen3-30b-sft-stage2-merged",
    api_base         = f"http://$(cat {_VLLM_DIR}/qwen_server_addr.txt)/v1",
    api_key_env      = "VLLM_API_KEY",
    serve_local_type = "sft",
)


# ── Problems ─────────────────────────────────────────────────────────────────

PROBLEMS = [
    # "cco08p4",
    # "coci19c1p3",
    # "coci11c1p3",
    # "coci23c2p2",
    # "ccc16j3",
    # "cco13p2",
    # "cco15p6",
    # "coci06c1p5",
    # "coci06c6p3",
    # "coci10c1p4",
    "coci12c1p4",
    "coci17c4p1",
    # "coci17c5p3",
    # "coci18c6p5",
    # "coci20c2p5",
    "coci22c3p1",
    "crci08p1",
]


# ── Script specs ─────────────────────────────────────────────────────────────
# 30 iterations for all iterative setups (self_refine, eca_base, eca_no_diversity).
# best_of_n keeps n=30 for parity (30 independent samples).

SCRIPTS = [
    # index 0 — best-of-N sampling
    ScriptSpec(
        filename   = "run_best_of_n.sh",
        job_name   = "dmoj-bon-qwen3-30",
        runner     = "run_best_of_n.py",
        time       = "2:00:00",
        cpus       = 16,
        mem        = "64G",
        extra_args = ["--setup best_of_n", "--n 30", "--max-concurrent 5"],
        problems   = PROBLEMS,
        uses_api   = True,
        variant    = "base",
    ),
    # index 1 — best-of-N with chain-of-thought
    ScriptSpec(
        filename   = "run_best_of_n_cot.sh",
        job_name   = "dmoj-bon-cot-qwen3-30",
        runner     = "run_best_of_n.py",
        time       = "2:00:00",
        cpus       = 16,
        mem        = "64G",
        extra_args = ["--setup best_of_n_cot", "--chain-of-thought",
                      "--n 30", "--max-concurrent 5"],
        problems   = PROBLEMS,
        uses_api   = True,
        variant    = "base",
    ),
    # index 2 — iterative self-refinement
    ScriptSpec(
        filename   = "run_self_refine.sh",
        job_name   = "dmoj-sr-qwen3-30",
        runner     = "run_self_refine.py",
        time       = "2:00:00",
        cpus       = 16,
        mem        = "128G",
        extra_args = ["--n 30"],
        problems   = PROBLEMS,
        uses_api   = True,
        variant    = "base",
    ),
    # index 3 — ECA base
    ScriptSpec(
        filename   = "run_eca.sh",
        job_name   = "dmoj-eca-qwen3-30",
        runner     = "run_eca_variant.py",
        time       = "2:00:00",
        cpus       = 16,
        mem        = "64G",
        extra_args = ["--setup eca_base", "--iterations 30"],
        problems   = PROBLEMS,
        uses_api   = True,
        variant    = "base",
    ),
    # index 4 — ECA with SFT finetuned model
    ScriptSpec(
        filename   = "run_eca_sft.sh",
        job_name   = "dmoj-eca-sft-qwen3-30",
        runner     = "run_eca_variant.py",
        time       = "2:00:00",
        cpus       = 16,
        mem        = "128G",
        extra_args = ["--setup eca_sft", "--iterations 30"],
        problems   = PROBLEMS,
        uses_api   = True,
        variant    = "finetuned",
    ),
    # index 5 — ECA no diversity (top-K loop)
    ScriptSpec(
        filename   = "run_eca_no_diversity.sh",
        job_name   = "dmoj-eca-nodiv-qwen3-30",
        runner     = "run_eca_variant.py",
        time       = "2:00:00",
        cpus       = 16,
        mem        = "64G",
        extra_args = ["--setup eca_no_diversity", "--no-diversity", "--iterations 30"],
        problems   = PROBLEMS,
        uses_api   = True,
        variant    = "base",
    ),
]

# Manual scripts (batch_evaluate) — not auto-submitted.
SETUPS_FOR_BATCH_EVAL = ",".join([
    "best_of_n",
    "best_of_n_cot",
    "self_refine",
    "eca_base",
    "eca_sft",
    "eca_no_diversity",
])

MANUAL_SCRIPTS = [
    ScriptSpec(
        filename   = "run_batch_evaluate.sh",
        job_name   = "dmoj-batch-eval-qwen3-30",
        runner     = "batch_evaluate.py",
        time       = "1:30:00",
        cpus       = 32,
        mem        = "64G",
        extra_args = [f"--setups {SETUPS_FOR_BATCH_EVAL}", "--repeat 5"],
        problems   = [],
        uses_api   = False,
        variant    = "base",
    ),
]


# ── Config ───────────────────────────────────────────────────────────────────

CONFIG = ModelConfig(
    base      = BASE,
    finetuned = FINETUNED,
    scripts   = SCRIPTS,

    base_server_job_id      = None,
    finetuned_server_job_id = None,
    server_ready_delay_min  = 5,
)


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Generating per-problem Slurm scripts for: {MODEL_SLUG}")
    generate_per_problem_scripts(CONFIG, model_slug_override=MODEL_SLUG, local_gpu=True)
    print()
    print("Generating manual scripts (batch_evaluate) ...")
    generate_manual_scripts(CONFIG, MANUAL_SCRIPTS, model_slug_override=MODEL_SLUG)
    print("Done.")
