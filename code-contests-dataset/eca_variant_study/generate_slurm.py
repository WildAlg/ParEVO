#!/usr/bin/env python3
"""
Generic Slurm script generator for the DMOJ ECA variant study.

Define a ModelConfig in a slurm_configs/<name>.py file, then run that file
directly to (re)generate all scripts under slurm_scripts/<model_slug>/.

This module contains only the engine (dataclasses + generate_scripts()) — no
model-specific values are hardcoded here.

Usage:
    python slurm_configs/qwen3_30b.py
"""

from __future__ import annotations

import os

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class ModelVariant:
    """API credentials and endpoint for one model variant."""
    model_name: str
    api_base: str
    api_key_env: str = "GEMINI2_API_KEY"  # comma-separated env vars to try in order
    serve_local_type: str = ""  # arg to pass to serve_local.sh: "base", "sft", or "" (not supported)


@dataclass
class ScriptSpec:
    """Configuration for one Slurm job script."""
    filename: str           # output filename, e.g. "run_eca.sh"
    job_name: str           # sbatch --job-name
    runner: str             # python script to invoke, e.g. "run_eca_variant.py"
    time: str               # wall-clock limit, e.g. "4:00:00"
    cpus: int               # --cpus-per-task (also sets PARLAY_NUM_THREADS)
    mem: str                # --mem, e.g. "32G"
    extra_args: list[str]   # additional CLI args for the runner (one element per arg)
    problems: list[str]     # positional problem args (empty = none)
    uses_api: bool = True   # True  → emit --model/--api-base/--api-key-env/--model-slug
                            # False → emit --model-slug for result path lookup only
    variant: str = "base"   # "base" or "finetuned" — which ModelVariant's credentials to use


@dataclass
class ModelConfig:
    """Complete configuration for one model (base + optional finetuned variant)."""
    base: ModelVariant
    finetuned: Optional[ModelVariant]   # None = no finetuned variant

    # Cluster-specific settings: set these environment variables for your cluster.
    slurm_partition: str     = os.environ.get("SLURM_PARTITION", "your_partition")
    slurm_gpu_partition: str = os.environ.get("SLURM_GPU_PARTITION", "your_gpu_partition")   # used by local (self-hosted) scripts
    slurm_account: str   = os.environ.get("SLURM_ACCOUNT", "your_account")
    slurm_mail_type: str = "ALL"
    vllm_serve_dir: str  = os.environ.get("CCD_VLLM_DIR", str(Path(__file__).resolve().parents[2] / "vllm_model_serve"))

    python: str    = os.environ.get("CCD_PYTHON", "python")
    study_dir: str = str(Path(__file__).resolve().parent)

    # SLURM job IDs of the model server jobs (set after submitting the server).
    # Jobs submitted via submit_all.sh start >= server_ready_delay_min minutes
    # after the server job starts (SLURM dependency: after:<job_id>+<delay>).
    # None = no dependency set for that variant's scripts.
    base_server_job_id:      Optional[int] = None
    finetuned_server_job_id: Optional[int] = None
    server_ready_delay_min:  int           = 5

    scripts: list[ScriptSpec] = field(default_factory=list)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _slug(name: str) -> str:
    return re.sub(r'[^a-zA-Z0-9_\-]', '_', name)


def _render(config: ModelConfig, spec: ScriptSpec, variant: ModelVariant,
            is_finetuned: bool) -> str:
    base_slug = _slug(config.base.model_name)
    log_dir   = f"{config.study_dir}/slurm_scripts/{base_slug}/logs"
    log_base  = spec.filename.replace(".sh", "")

    lines: list[str] = []

    if spec.uses_api:
        lines.append(
            f"PARLAY_NUM_THREADS={spec.cpus} CCD_LANGUAGE=cpp"
            f' "$PYTHON" {spec.runner}'
        )
        lines.append(f"    --model {variant.model_name}")
        lines.append(f'    --api-base "{variant.api_base}"')
        lines.append(f'    --api-key-env "{variant.api_key_env}"')
        lines.append(f"    --model-slug {base_slug}")
    else:
        # No API calls (batch_evaluate, …): still pass --model-slug for path lookup
        lines.append(
            f"PARLAY_NUM_THREADS={spec.cpus} CCD_LANGUAGE=cpp"
            f' "$PYTHON" {spec.runner}'
        )
        lines.append(f"    --model-slug {base_slug}")

    for arg in spec.extra_args:
        lines.append(f"    {arg}")
    for prob in spec.problems:
        lines.append(f"    {prob}")

    cmd = " \\\n".join(lines)

    return f"""\
#!/bin/bash
#SBATCH --job-name={spec.job_name}
#SBATCH -p {config.slurm_partition}
#SBATCH -t {spec.time}
#SBATCH -A {config.slurm_account}
#SBATCH --cpus-per-task={spec.cpus}
#SBATCH --mem={spec.mem}
#SBATCH --mail-type={config.slurm_mail_type}
#SBATCH -o {log_dir}/{log_base}_%j.out
#SBATCH -e {log_dir}/{log_base}_%j.err

conda activate gemini-env
module load GCCcore/13.3.0

PYTHON={config.python}
STUDY_DIR={config.study_dir}

cd "$STUDY_DIR"

{cmd}
"""


def _render_submit_script(config: ModelConfig,
                          api_specs: list[tuple[ScriptSpec, bool]]) -> str:
    """Render submit_all.sh for all API-using scripts."""
    delay = config.server_ready_delay_min

    def dep_str(is_finetuned: bool) -> str:
        job_id = config.finetuned_server_job_id if is_finetuned else config.base_server_job_id
        if job_id is None:
            return "NONE"
        return f"after:{job_id}+{delay}"

    submit_lines = []
    for spec, is_finetuned in api_specs:
        dep = dep_str(is_finetuned)
        server_label = "finetuned server" if is_finetuned else "base server"
        submit_lines.append(f'  _submit "{spec.filename}" "{dep}"  # {server_label}')
    submit_block = "\n".join(submit_lines)

    base_id = config.base_server_job_id      or "NOT SET"
    ft_id   = config.finetuned_server_job_id or "NOT SET"

    check_lines = []
    seen: set[str] = set()
    for spec, is_finetuned in api_specs:
        job_id = config.finetuned_server_job_id if is_finetuned else config.base_server_job_id
        label  = "finetuned server" if is_finetuned else "base server"
        if job_id is None:
            key = f"NONE:{label}"
            if key not in seen:
                seen.add(key)
                check_lines.append(f'_check_server_job "NONE" "{label}"')
        else:
            key = str(job_id)
            if key not in seen:
                seen.add(key)
                check_lines.append(f'_check_server_job "{job_id}" "{label}"')
    check_block = "\n".join(check_lines)

    return f"""\
#!/bin/bash
# Submit all generation jobs with a start-after dependency on the model server(s).
#
# Usage:
#   bash submit_all.sh               # submit all jobs
#   bash submit_all.sh eca eca_sft   # submit only scripts whose filename contains
#                                    # any of the given substrings
#
# Server job dependencies (set in slurm_configs and regenerated):
#   Base model server job ID:      {base_id}
#   Finetuned model server job ID: {ft_id}
#   Delay after server start:      {delay} minutes
#
# To update job IDs: edit base_server_job_id / finetuned_server_job_id in the
# slurm_configs file and re-run it to regenerate this script.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
FILTER=("$@")
WARNINGS=0

# ── Pre-flight: validate server job IDs ──────────────────────────────────────

_check_server_job() {{
    local job_id="$1"
    local label="$2"

    if [ "$job_id" = "NONE" ]; then
        echo "  WARN  [$label] No job ID configured — jobs will be submitted without a server dependency."
        WARNINGS=$((WARNINGS + 1))
        return
    fi

    local squeue_out
    squeue_out=$(squeue --jobs="$job_id" --noheader --format="%T" 2>/dev/null || true)
    if [ -n "$squeue_out" ]; then
        echo "  OK    [$label] job $job_id is currently: $squeue_out"
        return
    fi

    local sacct_state
    sacct_state=$(sacct --jobs="$job_id" --noheader --format=State 2>/dev/null \
                  | head -1 | tr -d ' ' || true)
    if [ -n "$sacct_state" ]; then
        echo "  WARN  [$label] job $job_id has already ended (state: $sacct_state)."
        echo "        The server is likely not running. Submitted jobs will start immediately"
        echo "        but may fail if the server is not restarted before they begin."
        WARNINGS=$((WARNINGS + 1))
    else
        echo "  ERROR [$label] job $job_id not found in squeue or sacct."
        echo "        This job ID may be wrong. Aborting to avoid broken dependencies."
        exit 1
    fi
}}

echo "==> Checking server job IDs ..."
{check_block}

if [ "$WARNINGS" -gt 0 ]; then
    echo ""
    echo "  $WARNINGS warning(s) above. Proceeding with submission in 5 seconds (Ctrl-C to abort)."
    sleep 5
fi
echo ""

# ── Submission ────────────────────────────────────────────────────────────────

_submit() {{
    local filename="$1"
    local dep="$2"

    if [ "${{#FILTER[@]}}" -gt 0 ]; then
        local matched=0
        for kw in "${{FILTER[@]}}"; do
            [[ "$filename" == *"$kw"* ]] && matched=1 && break
        done
        [ "$matched" -eq 0 ] && echo "  skip    $filename" && return
    fi

    if [ "$dep" = "NONE" ]; then
        echo -n "  submit  $filename (no dependency) ... "
        sbatch "$SCRIPT_DIR/$filename"
    else
        echo -n "  submit  $filename (--dependency=$dep) ... "
        sbatch --dependency="$dep" "$SCRIPT_DIR/$filename"
    fi
}}

echo "==> Submitting jobs ..."
{submit_block}
"""


# ── Public API ────────────────────────────────────────────────────────────────

def generate_scripts(config: ModelConfig, output_dir: Optional[Path] = None) -> None:
    """Write one .sh file per ScriptSpec, plus submit_all.sh.

    Scripts are written to  slurm_scripts/<model_slug>/  (or output_dir if given).
    Skips any finetuned-variant spec when config.finetuned is None.
    """
    slug = _slug(config.base.model_name)
    if output_dir is None:
        output_dir = Path(__file__).parent / "slurm_scripts" / slug
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)

    api_specs: list[tuple[ScriptSpec, bool]] = []

    for spec in config.scripts:
        is_finetuned = (spec.variant == "finetuned")

        if is_finetuned and config.finetuned is None:
            print(f"  SKIP  {spec.filename}  (no finetuned variant defined)")
            continue

        variant = config.finetuned if is_finetuned else config.base
        content = _render(config, spec, variant, is_finetuned)

        out_path = output_dir / spec.filename
        out_path.write_text(content)
        out_path.chmod(0o755)
        print(f"  wrote {out_path}")

        if spec.uses_api:
            api_specs.append((spec, is_finetuned))

    submit_path = output_dir / "submit_all.sh"
    submit_path.write_text(_render_submit_script(config, api_specs))
    submit_path.chmod(0o755)
    print(f"  wrote {submit_path}")


# ── Local (self-hosted) rendering ────────────────────────────────────────────

def _render_local(config: ModelConfig, spec: ScriptSpec, variant: ModelVariant,
                  is_finetuned: bool) -> str:
    """Render a self-hosted script: requests its own H200, starts vLLM locally.

    The server is launched on a job-local port on 127.0.0.1.
    No shared address files are written.
    """
    base_slug = _slug(config.base.model_name)
    log_dir   = f"{config.study_dir}/slurm_scripts/{base_slug}_local/logs"
    log_base  = spec.filename.replace(".sh", "")

    serve_type = variant.serve_local_type

    if spec.uses_api and serve_type:
        server_block = f"""\
# ── Start local vLLM server ──────────────────────────────────────────────────
PORT=$(python3 -c "import socket; s=socket.socket(); s.bind(('',0)); p=s.getsockname()[1]; s.close(); print(p)")
echo "[$(date)] Starting vLLM server ({serve_type}) on localhost:$PORT ..."
bash "{config.vllm_serve_dir}/serve_local.sh" {serve_type} "$PORT" &

echo "[$(date)] Waiting for vLLM server to be ready (timeout 10 min) ..."
WAIT_DEADLINE=$(( $(date +%s) + 600 ))
until curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1; do
    if [ $(date +%s) -ge $WAIT_DEADLINE ]; then
        echo "ERROR: vLLM server did not become ready within 10 minutes. Aborting."
        exit 1
    fi
    sleep 10
done
echo "[$(date)] vLLM server ready on port $PORT"
echo ""
"""
        local_api_base = "http://localhost:$PORT/v1"
    else:
        server_block   = ""
        local_api_base = ""

    lines: list[str] = []
    if spec.uses_api:
        lines.append(
            f"PARLAY_NUM_THREADS={spec.cpus} CCD_LANGUAGE=cpp"
            f' "$PYTHON" {spec.runner}'
        )
        lines.append(f"    --model {variant.model_name}")
        lines.append(f'    --api-base "{local_api_base}"')
        lines.append(f'    --api-key-env "{variant.api_key_env}"')
        lines.append(f"    --model-slug {base_slug}")
    else:
        lines.append(
            f"PARLAY_NUM_THREADS={spec.cpus} CCD_LANGUAGE=cpp"
            f' "$PYTHON" {spec.runner}'
        )
        lines.append(f"    --model-slug {base_slug}")

    for arg in spec.extra_args:
        lines.append(f"    {arg}")
    for prob in spec.problems:
        lines.append(f"    {prob}")

    cmd = " \\\n".join(lines)

    if spec.uses_api and serve_type:
        partition_line = f"#SBATCH -p {config.slurm_gpu_partition}"
        extra_sbatch   = "#SBATCH --gres=gpu:h200:1\n#SBATCH --nodes=1"
        mem            = "64G"
    else:
        partition_line = f"#SBATCH -p {config.slurm_partition}"
        extra_sbatch   = ""
        mem            = spec.mem

    if extra_sbatch:
        extra_sbatch += "\n"

    return f"""\
#!/bin/bash
#SBATCH --job-name={spec.job_name}-local
{partition_line}
#SBATCH -t {spec.time}
#SBATCH -A {config.slurm_account}
#SBATCH --cpus-per-task={spec.cpus}
#SBATCH --mem={mem}
{extra_sbatch}#SBATCH --mail-type={config.slurm_mail_type}
#SBATCH -o {log_dir}/{log_base}_%j.out
#SBATCH -e {log_dir}/{log_base}_%j.err

conda activate gemini-env
module load GCCcore/13.3.0

PYTHON={config.python}
STUDY_DIR={config.study_dir}

cd "$STUDY_DIR"

{server_block}{cmd}
"""


def _render_submit_local(filenames: list[str]) -> str:
    submit_lines = "\n".join(f'  _submit "{fn}"' for fn in filenames)
    return f"""\
#!/bin/bash
# Submit all self-hosted (local vLLM) jobs.
# Each job requests its own H200 GPU and starts its own server — no shared server needed.
#
# Usage:
#   bash submit_all_local.sh               # submit all
#   bash submit_all_local.sh eca bon       # submit only scripts whose filename matches

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
FILTER=("$@")

_submit() {{
    local filename="$1"
    if [ "${{#FILTER[@]}}" -gt 0 ]; then
        local matched=0
        for kw in "${{FILTER[@]}}"; do
            [[ "$filename" == *"$kw"* ]] && matched=1 && break
        done
        [ "$matched" -eq 0 ] && echo "  skip    $filename" && return
    fi
    echo -n "  submit  $filename ... "
    sbatch "$SCRIPT_DIR/$filename"
}}

echo "==> Submitting self-hosted jobs ..."
{submit_lines}
"""


def _render_per_problem(config: ModelConfig, spec: ScriptSpec, variant: ModelVariant,
                        is_finetuned: bool, problem: str,
                        model_slug_override: str, log_dir: str,
                        local_gpu: bool = False) -> str:
    """Render a SLURM script that runs a single problem for one setup.

    If local_gpu is True, requests an H200 GPU and starts a local vLLM server
    (like generate_local_scripts), instead of connecting to a shared server.
    """
    log_base = f"{spec.job_name}_{problem}"

    serve_type = variant.serve_local_type if local_gpu else ""
    use_local_server = local_gpu and spec.uses_api and serve_type

    if use_local_server:
        server_block = f"""\
# ── Start local vLLM server ──────────────────────────────────────────────────
PORT=$(python3 -c "import socket; s=socket.socket(); s.bind(('',0)); p=s.getsockname()[1]; s.close(); print(p)")
echo "[$(date)] Starting vLLM server ({serve_type}) on localhost:$PORT ..."
bash "{config.vllm_serve_dir}/serve_local.sh" {serve_type} "$PORT" &

echo "[$(date)] Waiting for vLLM server to be ready (timeout 10 min) ..."
WAIT_DEADLINE=$(( $(date +%s) + 600 ))
until curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1; do
    if [ $(date +%s) -ge $WAIT_DEADLINE ]; then
        echo "ERROR: vLLM server did not become ready within 10 minutes. Aborting."
        exit 1
    fi
    sleep 10
done
echo "[$(date)] vLLM server ready on port $PORT"
echo ""
"""
        api_base_str = "http://localhost:$PORT/v1"
    else:
        server_block = ""
        api_base_str = variant.api_base

    lines: list[str] = []
    if spec.uses_api:
        lines.append(
            f"PARLAY_NUM_THREADS={spec.cpus} CCD_LANGUAGE=cpp"
            f' "$PYTHON" {spec.runner}'
        )
        lines.append(f"    --model {variant.model_name}")
        lines.append(f'    --api-base "{api_base_str}"')
        lines.append(f'    --api-key-env "{variant.api_key_env}"')
        lines.append(f"    --model-slug {model_slug_override}")
    else:
        lines.append(
            f"PARLAY_NUM_THREADS={spec.cpus} CCD_LANGUAGE=cpp"
            f' "$PYTHON" {spec.runner}'
        )
        lines.append(f"    --model-slug {model_slug_override}")

    for arg in spec.extra_args:
        lines.append(f"    {arg}")
    lines.append(f"    {problem}")

    cmd = " \\\n".join(lines)

    if use_local_server:
        partition_line = f"#SBATCH -p {config.slurm_gpu_partition}"
        extra_sbatch   = "#SBATCH --gres=gpu:h200:1\n#SBATCH --nodes=1\n"
        mem            = "64G"
    else:
        partition_line = f"#SBATCH -p {config.slurm_partition}"
        extra_sbatch   = ""
        mem            = spec.mem

    return f"""\
#!/bin/bash
#SBATCH --job-name={spec.job_name}-{problem}
{partition_line}
#SBATCH -t {spec.time}
#SBATCH -A {config.slurm_account}
#SBATCH --cpus-per-task={spec.cpus}
#SBATCH --mem={mem}
{extra_sbatch}#SBATCH --mail-type={config.slurm_mail_type}
#SBATCH -o {log_dir}/{log_base}_%j.out
#SBATCH -e {log_dir}/{log_base}_%j.err

conda activate gemini-env
module load GCCcore/13.3.0

PYTHON={config.python}
STUDY_DIR={config.study_dir}

cd "$STUDY_DIR"

{server_block}{cmd}
"""


def _render_setup_submit(filenames: list[str]) -> str:
    """Render a per-setup submit_all.sh that submits all problem scripts."""
    submit_lines = "\n".join(f'  _submit "{fn}"' for fn in filenames)
    return f"""\
#!/bin/bash
# Submit all problem-level jobs for this setup.
# Usage:
#   bash submit_all.sh                  # submit all
#   bash submit_all.sh coci crci        # only scripts matching keywords

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
FILTER=("$@")

_submit() {{
    local filename="$1"
    if [ "${{#FILTER[@]}}" -gt 0 ]; then
        local matched=0
        for kw in "${{FILTER[@]}}"; do
            [[ "$filename" == *"$kw"* ]] && matched=1 && break
        done
        [ "$matched" -eq 0 ] && echo "  skip    $filename" && return
    fi
    echo -n "  submit  $filename ... "
    sbatch "$SCRIPT_DIR/$filename"
}}

echo "==> Submitting jobs ..."
{submit_lines}
"""


def _render_master_submit(setup_dirs: list[str]) -> str:
    """Render the top-level submit_all.sh that delegates to per-setup submit scripts."""
    lines = []
    for d in setup_dirs:
        lines.append(f'echo ""')
        lines.append(f'echo "==> [{d}]"')
        lines.append(f'bash "$SCRIPT_DIR/{d}/submit_all.sh" "$@"')
    block = "\n".join(lines)
    return f"""\
#!/bin/bash
# Master submit: delegates to each setup's submit_all.sh.
# Usage:
#   bash submit_all.sh                  # submit everything
#   bash submit_all.sh coci crci        # filter keywords passed to each sub-script

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"

{block}

echo ""
echo "==> All setups submitted."
"""


def generate_per_problem_scripts(config: ModelConfig,
                                 model_slug_override: str,
                                 output_dir: Optional[Path] = None,
                                 local_gpu: bool = False) -> None:
    """Generate one SLURM script per (setup, problem) pair.

    If local_gpu is True, each job requests its own H200 GPU and starts a local
    vLLM server instead of connecting to a shared server.

    Folder structure:
        <output_dir>/
        ├── <setup_name>/
        │   ├── run_<problem>.sh   (one per problem)
        │   └── submit_all.sh
        ├── logs/
        └── submit_all.sh          (master)
    """
    if output_dir is None:
        output_dir = Path(__file__).parent / "slurm_scripts" / model_slug_override
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = str(output_dir / "logs")
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)

    setup_dirs: list[str] = []

    for spec in config.scripts:
        is_finetuned = (spec.variant == "finetuned")

        if is_finetuned and config.finetuned is None:
            print(f"  SKIP  {spec.filename}  (no finetuned variant)")
            continue

        variant = config.finetuned if is_finetuned else config.base

        # Derive setup name from filename
        setup_name = spec.filename.replace("run_", "").replace(".sh", "")

        setup_dir = output_dir / setup_name
        setup_dir.mkdir(parents=True, exist_ok=True)

        filenames: list[str] = []

        for problem in spec.problems:
            filename = f"run_{problem}.sh"
            content  = _render_per_problem(
                config, spec, variant, is_finetuned, problem,
                model_slug_override, log_dir, local_gpu=local_gpu,
            )
            out_path = setup_dir / filename
            out_path.write_text(content)
            out_path.chmod(0o755)
            filenames.append(filename)
            print(f"  wrote {out_path}")

        # Per-setup submit_all.sh
        submit_path = setup_dir / "submit_all.sh"
        submit_path.write_text(_render_setup_submit(filenames))
        submit_path.chmod(0o755)
        print(f"  wrote {submit_path}")

        setup_dirs.append(setup_name)

    # Master submit_all.sh
    master_path = output_dir / "submit_all.sh"
    master_path.write_text(_render_master_submit(setup_dirs))
    master_path.chmod(0o755)
    print(f"  wrote {master_path}")


def generate_manual_scripts(config: ModelConfig,
                            manual_specs: list[ScriptSpec],
                            model_slug_override: str,
                            output_dir: Optional[Path] = None) -> None:
    """Generate single all-problem scripts for manual use (batch_evaluate, etc.).

    These are NOT included in submit_all.sh — they go in a separate manual/ folder.
    """
    if output_dir is None:
        output_dir = Path(__file__).parent / "slurm_scripts" / model_slug_override / "manual"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)
    log_dir = str(output_dir / "logs")

    for spec in manual_specs:
        is_finetuned = (spec.variant == "finetuned")
        if is_finetuned and config.finetuned is None:
            continue
        variant = config.finetuned if is_finetuned else config.base

        log_base = spec.filename.replace(".sh", "")

        lines: list[str] = []
        lines.append(
            f"PARLAY_NUM_THREADS={spec.cpus} CCD_LANGUAGE=cpp"
            f' "$PYTHON" {spec.runner}'
        )
        lines.append(f"    --model-slug {model_slug_override}")
        for arg in spec.extra_args:
            lines.append(f"    {arg}")
        for prob in spec.problems:
            lines.append(f"    {prob}")
        cmd = " \\\n".join(lines)

        content = f"""\
#!/bin/bash
#SBATCH --job-name={spec.job_name}
#SBATCH -p {config.slurm_partition}
#SBATCH -t {spec.time}
#SBATCH -A {config.slurm_account}
#SBATCH --cpus-per-task={spec.cpus}
#SBATCH --mem={spec.mem}
#SBATCH --mail-type={config.slurm_mail_type}
#SBATCH -o {log_dir}/{log_base}_%j.out
#SBATCH -e {log_dir}/{log_base}_%j.err

conda activate gemini-env
module load GCCcore/13.3.0

PYTHON={config.python}
STUDY_DIR={config.study_dir}

cd "$STUDY_DIR"

{cmd}
"""
        out_path = output_dir / spec.filename
        out_path.write_text(content)
        out_path.chmod(0o755)
        print(f"  wrote {out_path}")


def generate_local_scripts(config: ModelConfig, output_dir: Optional[Path] = None) -> None:
    """Write self-hosted script variants — each job requests its own H200 GPU.

    Scripts land in  slurm_scripts/<model_slug>_local/  (or output_dir).
    Skips specs whose variant's serve_local_type is empty (can't self-host).
    """
    slug = _slug(config.base.model_name)
    if output_dir is None:
        output_dir = Path(__file__).parent / "slurm_scripts" / f"{slug}_local"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)

    written: list[str] = []

    for spec in config.scripts:
        is_finetuned = (spec.variant == "finetuned")

        if is_finetuned and config.finetuned is None:
            print(f"  SKIP  {spec.filename}  (no finetuned variant)")
            continue

        variant = config.finetuned if is_finetuned else config.base

        if spec.uses_api and not variant.serve_local_type:
            print(f"  SKIP  {spec.filename}  (variant has no serve_local_type)")
            continue

        content = _render_local(config, spec, variant, is_finetuned)
        out_path = output_dir / spec.filename
        out_path.write_text(content)
        out_path.chmod(0o755)
        print(f"  wrote {out_path}")
        if spec.uses_api:
            written.append(spec.filename)

    submit_path = output_dir / "submit_all_local.sh"
    submit_path.write_text(_render_submit_local(written))
    submit_path.chmod(0o755)
    print(f"  wrote {submit_path}")
