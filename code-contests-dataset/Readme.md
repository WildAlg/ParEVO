**Note: most of the functionalities requires problem testcases (available upon request).**

## Prerequisite

`pip install dmoj`
(If the install fail on linux: try `sudo apt install libseccomp-dev` first)

```
git clone --recursive https://github.com/DMOJ/judge-server.git
cd judge-server
pip install -e .
```

Get the dmoj problem testcases zip (available upon request) and unzip it under [./dmoj_problems](./dmoj_problems). Run `python prepare.py` to unzip the test cases in the [./dmoj_problems](./dmoj_problems).


## Main Files
- `judge.yml`: Dmoj judger required environment setup
- `config.py`: Configurations shared among all scripts
- `problem_classify.py`: Use a LLM to classify graph / parallel problems
- `problems.csv`: A list of [id, description, solution] of dmoj problems
- `run_judge.py`: A custom judger that given source code, can compile the program and run test cases with statistics
- `run_openevolve.py`: A workflow that runs openevolve on a problem with config specified in `config.py`
- `batch_evaluate.py`: Re-evaluates saved solutions with the judge at a fixed thread count
- `eca_variant_study/`: Scripts for the ablation studies (best-of-N, self-refine, ECA variants, iteration budgets); see [eca_variant_study/README.md](eca_variant_study/README.md)
- `viewer.py`: Hosts or generate html of a website that previews the result (codes and scores) from `run_openevolve.py`, usage `python viewer.py {problem_id}` or `python viewer.py --export {problem_id}`
- `dmoj_training_problems/{problem_id}/`: The ECA running results of `{problem_id}` with gemini 3 pro.
    - baseline.cpp: The first valid solution
    - best_iter_x.cpp: Best valid solution over first x iterations
    - evaluation_results.csv: A csv log of all iterations scores, runtimes, errors, and codes

## Toolchain configuration
`run_judge.py` finds the compiler and libraries through these environment variables. If they are not set, it derives them from the tools found on `PATH`. We used GCC 13.3.0, Rust 1.83.0 and OpenSSL 3.

| Variable | Meaning | Default |
|---|---|---|
| `CCD_GCC_ROOT` | GCC installation prefix (contains `bin/g++`) | prefix of `g++` on `PATH` |
| `CCD_OPENSSL_ROOT` | OpenSSL prefix (contains `lib64/`, `include/`) | `/usr` |
| `CCD_RUST_LIB` | Rust library directory | `lib/` next to `rustc` on `PATH` |
| `CCD_BINUTILS_BIN` | Directory containing `ld` | directory of `ld` on `PATH` |
| `CCD_SOFTWARE_ROOT` | Directory tree the DMOJ sandbox may read (compiler and libraries) | `CCD_GCC_ROOT` |
| `CCD_VLLM_API_BASE` | Endpoint of a self-hosted model server (vLLM) | `http://localhost:8082/v1` |

`run_judge.py` also raises the stack limit to 32 MB, so deeply recursive solutions run as they did in our experiments.

## Slurm Modules
```sh
module load Rust/1.83.0-GCCcore-13.3.0
module load OpenSSL/3 
module load miniconda
module load GCC/13.3.0      
module load GCCcore/13.3.0 

conda activate huggingface
```

## Visualizer
See viewer.py

## Openevolve
Use `run_openevolve.py` with suitable parameters in `config.py`