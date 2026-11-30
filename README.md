# COMP 311 Lab 5 — Is a GPU Always Faster?

Start with [LAB.md](LAB.md) for the experiment and submission instructions. Record your work in [answers.md](answers.md). The platform setup commands are below.

## 1. Install the environment

### Apple Silicon Mac: native Python

Use macOS 14 or newer, native ARM64 **Python 3.11**. Install Python
3.11 first if necessary (for example, `brew install python@3.11` with Homebrew).
The Python supplied with macOS may be too old. Do not reopen this path in a
Linux dev container, and do not use a Rosetta terminal.

From this folder:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-macos.txt
python -m pip check
python scripts/check_environment.py --device mps
```

Select `.venv/bin/python` in VS Code's **Python: Select Interpreter** command.
Reactivate the venv in new terminals with `source .venv/bin/activate`.
The same environment runs both `--device cpu` and `--device mps`.

**Intel Mac:** use the same Python 3.11 commands, but check `--device cpu`.
The requirements select Torch 2.2.2 for Intel (instead of 2.7.1 on Apple Silicon).
Use the paired reference data for GPU comparisons.

### Windows/Linux with NVIDIA: CUDA dev container

Install VS Code with the Dev Containers extension and Docker. On Windows use
Docker Desktop with the WSL2 backend and a compatible NVIDIA Windows driver;
keep the repository in the WSL filesystem if possible. On Linux configure
Docker with NVIDIA Container Toolkit and a compatible NVIDIA host driver.
Verify `nvidia-smi` works on the host first. No separate host Python or CUDA
Toolkit installation is needed for these scripts.

Open this folder in VS Code → **Dev Containers: Reopen in Container** →
**Lab 5 CUDA**. The first build downloads Torch and the Python dependencies.
This configuration uses Torch 2.7.1 with CUDA 12.8; the GPU and host driver must
support that runtime. If startup fails, save the error and use the CPU configuration.

Inside the container:

```bash
python -m pip check
python scripts/check_environment.py --device cuda
```

Run both CPU and CUDA measurements inside this same container.

### Windows/Linux without supported GPU access

Select **Lab 5 CPU** instead. This configuration does not request a GPU.
Run `python scripts/check_environment.py --device cpu` inside it. Complete local CPU experiments and use the supplied pair in `reference-results/` for comparisons. An ARM Linux CPU container must run natively,
not with amd64 emulation.

The model cache lives in `.cache/` in this folder, including in the container.
It survives reopening/rebuilding, and is excluded from Git.
Allow several GB of free disk for packages/cache (CUDA container images need
more).

After setup, continue with **Part 1** of [LAB.md](LAB.md). The handout gives the commands, CSV columns, and timing boundaries for each experiment.
