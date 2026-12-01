from pathlib import Path
import sys
import random
import shutil
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mdp.task import Task
from mdp.runtime import build_runtimes
from agent.delphos import Delphos
from agent.replay_buffer import make_replay_buffer
from agent.encoder import ZStateConfig
from trainer.trainer import Trainer
from mdp.state import Specification
from mdp.action import ActionSpace

print(f"\nROOT: {ROOT}")

# =====================================================
# Tasks
# =====================================================
task_1  = Task.from_yaml(0, yaml_path="./dataset/dataset_1/dataset.yaml") # Apollo mode choice
task_2  = Task.from_yaml(1, yaml_path="./dataset/dataset_2/dataset.yaml") # Apollo route choice
task_3  = Task.from_yaml(2, yaml_path="./dataset/dataset_3/dataset.yaml") # Decisions
task_4  = Task.from_yaml(3, yaml_path="./dataset/dataset_4/dataset.yaml") # Siwssmetro
task_5  = Task.from_yaml(4, yaml_path="./dataset/dataset_5/dataset.yaml") # Netherlands 1987
task_6  = Task.from_yaml(5, yaml_path="./dataset/dataset_6/dataset.yaml") # Norway vtt 
task_7  = Task.from_yaml(6, yaml_path="./dataset/dataset_7/dataset.yaml") # Arentze
task_8  = Task.from_yaml(7, yaml_path="./dataset/dataset_8/dataset.yaml") # Spain
task_9  = Task.from_yaml(8, yaml_path="./dataset/dataset_9/dataset.yaml") # LPMC
task_10 = Task.from_yaml(9, yaml_path="./dataset/dataset_10/dataset.yaml") # Optima
task_11 = Task.from_yaml(10, yaml_path="./dataset/dataset_11/dataset.yaml") # VoT 2016

all_tasks       = [task_1, task_2, task_3, task_4, task_5, task_6, task_7, task_8, task_9, task_10, task_11]
training_tasks  = [task_1, task_2, task_5, task_6, task_7, task_8, task_9, task_10, task_11]
inference_tasks = [task_3, task_4]
linear_additive = True

# Create shared catalogue and action space based on all tasks
runtimes_all, catalogue = build_runtimes(all_tasks, linear_additive, device="cpu")

specification_manager = Specification(catalogue=catalogue)
action_space = ActionSpace(task_1, catalogue, specification_manager, linear_additive=linear_additive)

# Setup seed and target learn steps
seed = 123
conf_freq = 1000
TARGET_LEARN_STEPS = 10_000

print(f"\n{'='*50}")
print(f"Starting experiments for SEED: {seed}")
print(f"{'='*50}\n")

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# Function to create identical agent instances
def create_agent():
    return Delphos(
        num_actions=action_space.n_actions,
        z_cfg=ZStateConfig(
            K=catalogue.n_attributes,
            T=catalogue.n_transformations,
            G=catalogue.n_tastes,
            C=catalogue.n_covariates,
            context_dim=catalogue.context_dim,
        )
    )

# =====================================================
# Training Status Overview
# =====================================================
print(f"\n{'='*70}")
print(f"TRAINING STATUS OVERVIEW — SINGLE TASK (Seed {seed}, Target: {TARGET_LEARN_STEPS:,} steps)")
print(f"{'='*70}")
for t_idx, current_task in enumerate(training_tasks, start=1):
    c_name = f"single_agent_task_{t_idx}_seed_{seed}"
    c_dir = Path(f"checkpoints/1_dataset/{c_name}")
    finished, steps = Trainer.is_training_finished(c_dir, required_learn_steps=TARGET_LEARN_STEPS)
    if finished:
        print(f"  [{t_idx}/9] {current_task.name} ({current_task.yaml_path}): COMPLETED ({steps:,}/{TARGET_LEARN_STEPS:,} steps) -> Will skip")
    elif steps > 0:
        print(f"  [{t_idx}/9] {current_task.name} ({current_task.yaml_path}): INCOMPLETE ({steps:,}/{TARGET_LEARN_STEPS:,} steps) -> Will RESTART from scratch")
    else:
        print(f"  [{t_idx}/9] {current_task.name} ({current_task.yaml_path}): PENDING (not started) -> Will train")
print(f"{'='*70}\n")

# =====================================================
# 1. Single Task Agents DeepSet-Q (Strict Sequential Order)
# =====================================================
print(f"\n--- Training Single Task Agents - Seed {seed} ---")

for t_idx, current_task in enumerate(training_tasks, start=1):
    conf_name_single = f"single_agent_task_{t_idx}_seed_{seed}"
    conf_dir_single = Path(f"checkpoints/1_dataset_round/{conf_name_single}")

    finished, steps = Trainer.is_training_finished(conf_dir_single, required_learn_steps=TARGET_LEARN_STEPS)

    if finished:
        print(f"\n{'='*60}")
        print(f"Skipping Task {t_idx}/9 ({current_task.name}): Training already completed ({steps:,}/{TARGET_LEARN_STEPS:,} steps).")
        print(f"{'='*60}\n")
        continue

    if steps > 0:
        print(f"\n{'='*60}")
        print(f"Task {t_idx}/9 ({current_task.name}): Found incomplete checkpoint ({steps:,}/{TARGET_LEARN_STEPS:,} steps).")
        print(f"Cleaning previous incomplete checkpoint and restarting training from scratch...")
        print(f"{'='*60}\n")
        shutil.rmtree(conf_dir_single, ignore_errors=True)
    else:
        print(f"\n{'='*60}")
        print(f"Task {t_idx}/9 ({current_task.name}): Starting fresh single-task training (0/{TARGET_LEARN_STEPS:,} steps)...")
        print(f"{'='*60}\n")

    # Single isolated task runtime - no randomization/shuffling across tasks
    aux_runtimes = {current_task.id: runtimes_all[current_task.id]}

    agent_single = create_agent()
    replay_buffer_single = make_replay_buffer(10_000, 'uniform')

    trainer_single = Trainer(
        agent=agent_single,
        runtimes=aux_runtimes,
        catalogue=catalogue,
        linear_additive=linear_additive,
        replay_buffer=replay_buffer_single,
        batch_size=64,
        horizon_kappa=2.0,
        seed=seed,
        checkpoint_dir=conf_dir_single,
        checkpoint_frequency=conf_freq,
    )

    print(f"Training Single Agent [{t_idx}/9] for {current_task.name} (Task ID {current_task.id}, Seed {seed})...")
    print(f"YAML: {current_task.yaml_path}")
    print(f"Checkpoint Dir: {conf_dir_single}\n")

    trainer_single.train()


    
