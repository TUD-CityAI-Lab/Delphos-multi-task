# Multitask Reinforcement Learning for Assisting Choice Model Specification.

## Repository Structure

### Running MT-Delphos

- `code/`: Core source code for the Delphos agent, MDP environment, Apollo estimation backend, training pipeline, and inference/experiment scripts.
- `checkpoints/`: Pre-trained single-task and multi-task model weights across different dataset scaling regimes, ready for evaluation or fine-tuning.
- `dataset/`: Discrete choice datasets, task configuration files, and cached estimation results used for training and inference.

### Paper Figures, Tables & Benchmarks

- `learning/`: Training-curve analysis notebook and exported learning-curve figures used in the paper.
- `inference/`: Zero-shot and held-out transfer results, analysis notebooks, and the generated figures, LaTeX/CSV tables, and final estimated specifications used in the paper.
- `benchmark/`: Variable Neighborhood Search (VNS) baseline scripts and comparison results.

---

## Installation & Requirements

See `requirements_share.txt` for the exact package versions.

1. Python (`3.12.11`):

   ```bash
   pyenv install 3.12.11
   pyenv local 3.12.11
   python -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip setuptools wheel
   pip install -r requirements_share.txt
   ```

2. R (`>= 4.3.0`) and Apollo (`0.3.7`):
   ```bash
   Rscript -e 'install.packages("apollo", repos="https://cloud.r-project.org")'
   ```

---

## Quick Start

Run commands from the repository root:

- Multi-task training (5, 10, 15, or 20 datasets):
  ```bash
  python code/experiments/3_training_MT_Delphos_20_datasets.py
  ```
- Zero-shot inference (Swissmetro or Decisions):
  ```bash
  python code/experiments/5_inference_zero_swissmetro.py
  python code/experiments/5_inference_zero_decisions.py
  ```
- Few-shot fine-tuning:
  ```bash
  python code/experiments/6_inference_few.py
  ```
- Final specification estimation (80% in-sample estimation and 20% frozen-parameter OOS-LL evaluation):
  ```bash
  python code/experiments/7_estimate_final_specifications.py
  ```
