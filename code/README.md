# Delphos Core Modules Documentation

Welcome to the `code/` directory, the heart of the Delphos framework. This directory contains all the foundational modules required to model, train, and evaluate the multitask reinforcement learning (RL) agent for Discrete Choice Model (DCM) specification.

## Directory Structure

The framework is strictly divided into specialized modules to ensure a clean separation of concerns:

- **`mdp/` (Markov Decision Process)**: Defines the RL environment mechanics.
  - `task.py`: The single source of truth for a dataset. It parses `dataset.yaml` files and generates the structural tensors (bitmasks) needed for the RL agent.
  - `state_manager.py` & `action_manager.py`: Handle the state encoding (which utility terms are currently active) and action decoding (which modifications the agent can perform).
  - `task_runtime.py`: Combines tasks and managers to generate the environment in which the agent plays out its episodes.
  - `reward.py`: Calculates the reward signal (e.g., AIC improvement) based on the model's log-likelihood.

- **`env/` (Environment & Evaluation)**: Integrates the RL framework with external econometric software.
  - `environment.py` & `apollo_runner.py`: Orchestrate the translation of the agent's symbolic states into R scripts, invoke the Apollo package to estimate the models, and return the log-likelihoods. Includes robust caching (`result_cache_sqlite.py`) to prevent redundant estimations.

- **`configs/` (Task Registry)**: 
  - `task_registry.py`: The central hub where all datasets are instantiated. It uses `Task.from_yaml()` to dynamically build task pipelines from lightweight YAML configuration files.

- **`agent/` (RL Architectures)**: 
  - `delphos_agent.py`: Contains the `DelphosAgent` and the permutation-invariant `DeepSetEncoder`, allowing the agent to process variable-length utility specifications regardless of the order they were added.
  - `dqn.py`: The Double Deep Q-Network implementation.

- **`training/` & `transfer/` (Execution Loops)**:
  - `training/trainer.py`: Manages the multitask training loop. It handles epsilon-greedy exploration, experience replay collection, and gradient updates across multiple simultaneous tasks.
  - `transfer/`: Contains scripts and scenarios for benchmarking the trained agent on *unseen* datasets (zero-shot or few-shot transfer learning).

- **`scripts/` (User Entry Points)**: 
  - Executable scripts used to launch training or diagnostics. Example: `run_small_full_pipeline.py`.

---

## How to Use Delphos (User Guide)

Using Delphos to train an agent on your custom discrete choice datasets involves three main steps:

### 1. Define Your Dataset (`dataset.yaml`)
You do not need to write complex Python code to configure a new dataset. Delphos is entirely YAML-driven. Create a `dataset.yaml` file in your dataset folder that defines the alternatives, attributes, covariates, and baseline metrics.

```yaml
# Example: dataset.yaml
alternatives:
  alt1: { id: 1, avail: "avail_1" }
  alt2: { id: 2, avail: "avail_2" }

attributes:
  time:
    id: 2
    mapping: { alt1: "time_1", alt2: "time_2" }

covariates:
  income:
    id: 1
    levels: [1, 2, 3]

# Required metrics for reward calculation
ll_null: -1000.0
ll_linear: -800.0
n_obs: 2500
path_choice_dataset: "my_data_formatted.csv"
```

### 2. Register the Task
Once your YAML file is ready, add it to the task registry in `code/configs/task_registry.py`. Use the built-in `Task.from_yaml()` class method:

```python
from mdp.task import Task
from configs.task_configuration import PROJECT_ROOT

TASKS_YAML: list[Task] = [
    Task.from_yaml(0, PROJECT_ROOT.parent / "dataset/my_custom_dataset/dataset.yaml"),
]
```
The framework will automatically parse the file, map the IDs, build the PyTorch attribute/covariate masks, and expose the `Task` to the MDP core.

### 3. Run the Pipeline
Use one of the entry points in `code/scripts/` to launch the training. For example, to validate the infrastructure and begin training:

```bash
python code/scripts/run_small_full_pipeline.py
```

**What happens next?**
1. **Infrastructure Validation**: Delphos verifies your YAML configurations and builds the action spaces.
2. **Rollouts**: The agent executes pre-train random rollouts to initialize the cache and test the Apollo integration.
3. **Training**: The agent explores the specification space, estimations are offloaded to R/Apollo, and the DeepSetEncoder updates its policy based on the AIC rewards.
4. **Inference**: After training, you can use `transfer/run_transfer_benchmark.py` to test how well your agent specifies models on entirely new datasets.
