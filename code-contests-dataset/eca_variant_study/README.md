# Ablation-study scripts

These scripts produce the search-strategy and iteration-budget ablations. They import `run_judge` and `config` from the parent directory, so run them from inside this folder.

- `run_eca_variant.py`: ECA variants (`eca_base`, `eca_no_diversity`, `eca_sft`, with race detector)
- `run_best_of_n.py`: Best-of-N and Best-of-N + CoT
- `run_self_refine.py`: Self-Refine
- `extract_best_by_budget.py`: derives the best program within a given iteration budget (e.g. 5 and 15) from an `eca_base` log
- `batch_evaluate.py`: re-evaluates all saved solutions with the judge (`--repeat 5`, at the thread count in `PARLAY_NUM_THREADS`)
- `generate_slurm.py`, `slurm_configs/`: generate SLURM job scripts for each model and setup. Set `SLURM_PARTITION`, `SLURM_GPU_PARTITION`, `SLURM_ACCOUNT`, `CCD_PYTHON` and, for self-hosted models, `CCD_VLLM_DIR` for your cluster.

## openevolve
The ECA runs use [openevolve](https://github.com/codelion/openevolve) at commit `648ccfb`. `openevolve_local_changes.diff` contains our changes to its core. They attach each program's evaluation feedback (artifacts) to the programs shown in the prompt, and add exponential backoff for rate-limited API calls. Apply the diff inside the openevolve checkout with `git apply`.
