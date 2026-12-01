# Project Improvement Ideas: Delphos Multitask Framework

This document outlines potential features, architectural changes, and community-focused improvements for the Delphos multi-task RL framework. These ideas are focused on making the repository robust, scalable, and easy for end-users to contribute to.

## 1. Database & Cache Management

### 1.1 Centralized SQLite Tracking (Single Author)
Since you are the primary maintainer updating the evaluation cache, you can track the master `rewards.sqlite` using **Git LFS (Large File Storage)**. 
- **How it works:** Git LFS replaces the heavy database with a tiny text pointer in the main repo, while pushing the actual binary to the Git server.
- **Benefit:** You can update the database, push it like a normal file, and your repo size stays small.

### 1.2 Parquet Export/Import for Community Users
To make it easy for collaborators to download the precomputed rewards without dealing with massive Git histories or binary conflicts:
- **Export Script:** Create a utility (e.g., `scripts/export_cache.py`) that dumps the current `rewards.sqlite` into a highly compressed `rewards.parquet` file.
- **Git Tracking:** Track the `rewards.parquet` file in standard Git (it compresses tabular data exceptionally well).
- **Import Script:** Create an initialization script (`scripts/init_cache.py`) that users run when they clone the repo. It reads the `.parquet` file and automatically rebuilds their local SQLite databases. 

### 1.3 Cloud-Hosted Cache (Advanced)
Instead of tracking Parquet files in Git, use the **Hugging Face Hub** or an **S3 Bucket**. The `env/environment.py` could be updated to automatically download the latest `rewards.parquet` from the cloud if the user's local cache is empty.

---

## 2. Framework Extensibility & Contribution

### 2.1 Standardized Dataset Ingestion CLI
Currently, adding a new dataset requires manual updates to `configs/task_configuration.py` and careful schema mapping. 
- **Idea:** Build a command-line interface (CLI) tool (e.g., `python -m scripts.add_dataset --csv path/to/data.csv --target Choice`).
- **Benefit:** The tool could automatically profile the CSV, detect panel structures, and generate the boilerplate Python configuration code, drastically lowering the barrier for researchers to contribute new transport scenarios.

### 2.2 Backend Agnosticism (Python Native Estimators)
While Apollo is the gold standard for complex choice models, the dependency on R and `rpy2` can be difficult for some Python developers to install.
- **Idea:** Implement a secondary Python-native MNL backend (e.g., using **PyTorch** or **Biogeme**).
- **Benefit:** Users could run basic linear model precomputations significantly faster natively in Python, falling back to Apollo only when evaluating advanced specifications like Box-Cox or Mixed Logit.

---

## 3. Training & Evaluation Enhancements

### 3.1 Out-of-Sample Validation Telemetry
The `apollo_runner.py` already implements an 80/20 Train/Test split. However, the RL agent currently focuses on the in-sample Likelihood (`LLout`).
- **Idea:** Update the SQLite schema to explicitly record `LL_test` alongside `LLout`.
- **Benefit:** Researchers can use the agent not just to find the best-fitting model, but to study **overfitting** in discrete choice models by observing the gap between training and validation rewards.

### 3.2 TensorBoard / Weights & Biases Integration
Currently, training logs are output to text/CSV.
- **Idea:** Add integration for modern experiment trackers like W&B. 
- **Benefit:** It would allow you to visualize the agent's exploration live. You could build dashboards showing the frequency of specific transformations (e.g., "Is the agent learning to prefer Box-Cox transformations over time?").

---

## 4. Stability & Developer Experience (DevX)

### 4.1 Continuous Integration (CI) Smoke Tests
As the shared repository grows, users might submit pull requests with new tasks that accidentally break the Apollo backend.
- **Idea:** Set up a GitHub Action that automatically runs `python scripts/test_apollo_backend.py` on every PR.
- **Benefit:** Guarantees that the repository is always in a working state and that new configurations are valid R/Apollo syntax.

### 4.2 Docker / DevContainer Support
Setting up `rpy2` alongside Python 3.12 and the correct version of R/Apollo is the biggest hurdle for new contributors.
- **Idea:** Provide a `Dockerfile` and a `.devcontainer` configuration.
- **Benefit:** A contributor can open the repository in VS Code, click "Reopen in Container," and have a perfectly configured environment (like the `Hermes` pyenv) running in minutes without installing anything locally.
