#!/usr/bin/env python3
"""
Slurm script configuration for Gemini 3 Pro — 100-iteration budget.

API-only model. Problem-level parallelization: one SLURM job per (setup, problem).
Results stored under results/gemini-3-pro-100iter/ (separate from the 30-iter run).

Run this file to (re)generate all Slurm scripts:
    python slurm_configs/gemini_3_pro_100iter.py

Scripts are written to:
    slurm_scripts/gemini-3-pro-100iter/
        <setup_name>/
            run_<problem>.sh   (one per problem)
            submit_all.sh      (per-setup)
        submit_all.sh          (master)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from generate_slurm import (ModelConfig, ModelVariant, ScriptSpec,
                            generate_per_problem_scripts, generate_manual_scripts)


# ── Model ────────────────────────────────────────────────────────────────────

MODEL_SLUG = "gemini-3-pro-100iter"

BASE = ModelVariant(
    model_name  = "gemini-3-pro-preview",
    api_base    = "https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key_env = "GEMINI3_API_KEY,OPENAI_API_KEY",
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
# 100 iterations for all iterative setups (self_refine, eca_base, eca_no_diversity).
# best_of_n keeps n=100 for parity (100 independent samples).

SCRIPTS = [
    # index 0
    ScriptSpec(
        filename   = "run_best_of_n.sh",
        job_name   = "dmoj-bon-g3-100",
        runner     = "run_best_of_n.py",
        time       = "6:00:00",
        cpus       = 16,
        mem        = "64G",
        extra_args = ["--setup best_of_n", "--n 100", "--max-concurrent 5"],
        problems   = PROBLEMS,
        uses_api   = True,
        variant    = "base",
    ),
    # index 1
    ScriptSpec(
        filename   = "run_self_refine.sh",
        job_name   = "dmoj-sr-g3-100",
        runner     = "run_self_refine.py",
        time       = "24:00:00",
        cpus       = 16,
        mem        = "128G",
        extra_args = ["--n 100"],
        problems   = PROBLEMS,
        uses_api   = True,
        variant    = "base",
    ),
    # index 2
    ScriptSpec(
        filename   = "run_eca.sh",
        job_name   = "dmoj-eca-g3-100",
        runner     = "run_eca_variant.py",
        time       = "24:00:00",
        cpus       = 16,
        mem        = "64G",
        extra_args = ["--setup eca_base", "--iterations 100"],
        problems   = PROBLEMS,
        uses_api   = True,
        variant    = "base",
    ),
    # index 3
    ScriptSpec(
        filename   = "run_eca_no_diversity.sh",
        job_name   = "dmoj-eca-nodiv-g3-100",
        runner     = "run_eca_variant.py",
        time       = "24:00:00",
        cpus       = 16,
        mem        = "64G",
        extra_args = ["--setup eca_no_diversity", "--no-diversity", "--iterations 100"],
        problems   = PROBLEMS,
        uses_api   = True,
        variant    = "base",
    ),
    # index 4
    ScriptSpec(
        filename   = "run_best_of_n_cot.sh",
        job_name   = "dmoj-bon-cot-g3-100",
        runner     = "run_best_of_n.py",
        time       = "12:00:00",
        cpus       = 16,
        mem        = "128G",
        extra_args = ["--setup best_of_n_cot", "--chain-of-thought",
                      "--n 100", "--max-concurrent 5"],
        problems   = PROBLEMS,
        uses_api   = True,
        variant    = "base",
    ),
]

# Manual scripts (batch_evaluate) — not auto-submitted, generated
# as single all-problem scripts in a separate "manual/" folder.
SETUPS_FOR_BATCH_EVAL = ",".join([
    "best_of_n",
    "best_of_n_cot",
    "self_refine",
    "eca_base",
    "eca_no_diversity",
])

MANUAL_SCRIPTS = [
    ScriptSpec(
        filename   = "run_batch_evaluate.sh",
        job_name   = "dmoj-batch-eval-g3-100",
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
    finetuned = None,
    scripts   = SCRIPTS,
)


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Generating per-problem Slurm scripts for: {MODEL_SLUG}")
    generate_per_problem_scripts(CONFIG, model_slug_override=MODEL_SLUG)
    print()
    print("Generating manual scripts (batch_evaluate) ...")
    generate_manual_scripts(CONFIG, MANUAL_SCRIPTS, model_slug_override=MODEL_SLUG)
    print("Done.")
