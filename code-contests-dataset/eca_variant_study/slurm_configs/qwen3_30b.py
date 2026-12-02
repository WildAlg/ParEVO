#!/usr/bin/env python3
"""
Slurm script configuration for Qwen3-30B-A3B (base) and
qwen3-30b-sft-stage2-merged (SFT finetuned, used as an ECA variant).

Both models are served locally via vLLM.  The server address is read at
job runtime from the addr files written by the vLLM SLURM jobs:
    qwen_base_server_addr.txt  →  Qwen3-30B-A3B   (port 8084)
    qwen_server_addr.txt       →  SFT model        (port 8082)

The finetuned variant is NOT a new model family — it is one ECA variant
among several.  Its results are stored under the base model's directory
slug (Qwen3_30B_A3B) via the auto-injected --model-slug flag, keeping
all Qwen3 results co-located for easy comparison.

Run this file to (re)generate all Slurm scripts:
    python slurm_configs/qwen3_30b.py

Scripts are written to:
    slurm_scripts/Qwen3_30B_A3B/

Prerequisites:
    - Both vLLM servers must be running before submitting the generation jobs:
          sbatch vllm_model_serve/qwen_base_server.sh   # base model
          sbatch vllm_model_serve/qwen_server.sh        # SFT model
    - VLLM_API_KEY must be set in code_contest_dataset/.env (any non-empty string):
          echo "VLLM_API_KEY=vllm" >> code_contest_dataset/.env
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from generate_slurm import ModelConfig, ModelVariant, ScriptSpec, generate_scripts, generate_local_scripts

_VLLM_DIR = os.environ.get("CCD_VLLM_DIR", str(Path(__file__).resolve().parents[3] / "vllm_model_serve"))

# ── Model variants ────────────────────────────────────────────────────────────

BASE = ModelVariant(
    model_name       = "Qwen3-30B-A3B",
    api_base         = f"http://$(cat {_VLLM_DIR}/qwen_base_server_addr.txt)/v1",
    api_key_env      = "VLLM_API_KEY",
    serve_local_type = "base",
)

# SFT finetuned model — treated as an ECA variant, NOT a separate model family.
# Results are stored under the base model's directory slug via --model-slug.
FINETUNED = ModelVariant(
    model_name       = "qwen3-30b-sft-stage2-merged",
    api_base         = f"http://$(cat {_VLLM_DIR}/qwen_server_addr.txt)/v1",
    api_key_env      = "VLLM_API_KEY",
    serve_local_type = "sft",
)


# ── Problem list ──────────────────────────────────────────────────────────────

PROBLEMS = [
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


# ── Script specs ──────────────────────────────────────────────────────────────

SETUPS_FOR_BATCH_EVAL = ",".join([
    "best_of_n",
    "best_of_n_cot",
    "self_refine",
    "eca_base",
    "eca_sft",
    "eca_no_diversity",
])

SCRIPTS = [
    # index 0 — simpler baseline (best-of-N sampling)
    ScriptSpec(
        filename   = "run_best_of_n.sh",
        job_name   = "dmoj-bon-qwen3",
        runner     = "run_best_of_n.py",
        time       = "4:00:00",
        cpus       = 16,
        mem        = "64G",
        extra_args = ["--setup best_of_n", "--n 30", "--max-concurrent 5"],
        problems   = PROBLEMS,
        uses_api   = True,
        variant    = "base",
    ),
    # index 1 — best-of-N with chain-of-thought prompting
    ScriptSpec(
        filename   = "run_best_of_n_cot.sh",
        job_name   = "dmoj-bon-cot-qwen3",
        runner     = "run_best_of_n.py",
        time       = "8:00:00",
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
        job_name   = "dmoj-sr-qwen3",
        runner     = "run_self_refine.py",
        time       = "12:00:00",
        cpus       = 16,
        mem        = "128G",
        extra_args = ["--n 30"],
        problems   = PROBLEMS,
        uses_api   = True,
        variant    = "base",
    ),
    # index 3 — ECA variant: base Qwen3 model
    ScriptSpec(
        filename   = "run_eca.sh",
        job_name   = "dmoj-eca-qwen3",
        runner     = "run_eca_variant.py",
        time       = "12:00:00",
        cpus       = 16,
        mem        = "64G",
        extra_args = ["--setup eca_base", "--iterations 30"],
        problems   = PROBLEMS,
        uses_api   = True,
        variant    = "base",
    ),
    # index 4 — ECA variant: SFT finetuned model (stored under base slug)
    ScriptSpec(
        filename   = "run_eca_sft.sh",
        job_name   = "dmoj-eca-sft-qwen3",
        runner     = "run_eca_variant.py",
        time       = "12:00:00",
        cpus       = 16,
        mem        = "128G",
        extra_args = ["--setup eca_sft", "--iterations 30"],
        problems   = PROBLEMS,
        uses_api   = True,
        variant    = "finetuned",
    ),
    # index 5 — ECA ablation: no MAP-Elites diversity (top-K loop)
    ScriptSpec(
        filename   = "run_eca_no_diversity.sh",
        job_name   = "dmoj-eca-nodiv-qwen3",
        runner     = "run_eca_variant.py",
        time       = "12:00:00",
        cpus       = 16,
        mem        = "64G",
        extra_args = ["--setup eca_no_diversity", "--no-diversity", "--iterations 30"],
        problems   = PROBLEMS,
        uses_api   = True,
        variant    = "base",
    ),
    # index 6 — batch evaluation of all Qwen3 setups
    ScriptSpec(
        filename   = "run_batch_evaluate.sh",
        job_name   = "dmoj-batch-eval-qwen3",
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


# ── Config object ─────────────────────────────────────────────────────────────

CONFIG = ModelConfig(
    base         = BASE,
    finetuned    = FINETUNED,
    scripts      = SCRIPTS,

    # Set these to the SLURM job IDs of the running vLLM server jobs, then
    # re-run this file to regenerate submit_all.sh with the correct dependencies.
    #   sbatch vllm_model_serve/qwen_base_server.sh  → gives BASE job ID
    #   sbatch vllm_model_serve/qwen_server.sh       → gives FINETUNED job ID
    base_server_job_id      = None,  # e.g. 7654321
    finetuned_server_job_id = None,  # e.g. 7654322
    server_ready_delay_min  = 5,
)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Generating Slurm scripts for: {CONFIG.base.model_name}")
    generate_scripts(CONFIG)
    print()
    print("Generating self-hosted (local vLLM) variants ...")
    generate_local_scripts(CONFIG)
    print("Done.")
