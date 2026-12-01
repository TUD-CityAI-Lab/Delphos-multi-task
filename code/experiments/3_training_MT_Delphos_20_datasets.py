from pathlib import Path
import sys
import os
import random
import shutil
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mdp.task import Task
from mdp.runtime import build_runtimes, build_runtime
from agent.delphos import Delphos
from agent.replay_buffer import make_replay_buffer
from agent.encoder import ZStateConfig
from trainer.trainer import Trainer
from mdp.state import Specification
from mdp.action import ActionSpace
from env.result_cache import get_result_cache

print(f"\nROOT: {ROOT}")

# =====================================================
# Tasks
# =====================================================
task_1  = Task.from_yaml(0, yaml_path="./dataset/dataset_1/dataset.yaml")
task_2  = Task.from_yaml(1, yaml_path="./dataset/dataset_2/dataset.yaml")
task_3  = Task.from_yaml(2, yaml_path="./dataset/dataset_3/dataset.yaml")
task_4  = Task.from_yaml(3, yaml_path="./dataset/dataset_4/dataset.yaml")
task_5  = Task.from_yaml(4, yaml_path="./dataset/dataset_5/dataset.yaml")
task_6  = Task.from_yaml(5, yaml_path="./dataset/dataset_6/dataset.yaml")
task_7  = Task.from_yaml(6, yaml_path="./dataset/dataset_7/dataset.yaml")
task_8  = Task.from_yaml(7, yaml_path="./dataset/dataset_8/dataset.yaml")
task_9  = Task.from_yaml(8, yaml_path="./dataset/dataset_9/dataset.yaml")
task_10 = Task.from_yaml(9, yaml_path="./dataset/dataset_10/dataset.yaml")
task_11 = Task.from_yaml(10, yaml_path="./dataset/dataset_11/dataset.yaml")
task_12 = Task.from_yaml(11, yaml_path="./dataset/dataset_12/dataset.yaml")
task_13 = Task.from_yaml(12, yaml_path="./dataset/dataset_13/dataset.yaml")
task_14 = Task.from_yaml(13, yaml_path="./dataset/dataset_14/dataset.yaml")
task_15 = Task.from_yaml(14, yaml_path="./dataset/dataset_15/dataset.yaml")
task_16 = Task.from_yaml(15, yaml_path="./dataset/dataset_16/dataset.yaml")
task_17 = Task.from_yaml(16, yaml_path="./dataset/dataset_17/dataset.yaml")
task_18 = Task.from_yaml(17, yaml_path="./dataset/dataset_18/dataset.yaml")
task_19 = Task.from_yaml(18, yaml_path="./dataset/dataset_19/dataset.yaml")
task_20 = Task.from_yaml(19, yaml_path="./dataset/dataset_20/dataset.yaml")
task_21 = Task.from_yaml(20, yaml_path="./dataset/dataset_21/dataset.yaml")
task_22 = Task.from_yaml(21, yaml_path="./dataset/dataset_22/dataset.yaml")



all_tasks       = [task_1, task_2, task_3, task_4, task_5, task_6, task_7, task_8, task_9, task_10, 
                    task_11, task_12, task_13, task_14, task_15, task_16, task_17, task_18, task_19,
                    task_20, task_21, task_22]
training_tasks  = [task_1, task_2, task_5, task_6, task_7, task_8, task_9, task_10, task_11, task_12,
                   task_13, task_14, task_15, task_16, task_17, task_18, task_19, task_20, task_21, task_22]
inference_tasks = [task_3, task_4]
linear_additive = True

# Datasets 1-22 (All datasets)
target_tasks_20  = training_tasks

# Create shared catalogue and action space based on all tasks
runtimes_full, catalogue = build_runtimes(all_tasks, linear_additive, device="cpu")

# Select runtimes for the 10 training tasks from the shared global catalogue
runtimes_10_20 = {task.id: runtimes_full[task.id] for task in target_tasks_20}

specification_manager = Specification(catalogue=catalogue)
action_space = ActionSpace(task_1, catalogue, specification_manager, linear_additive=linear_additive)

def main():
    # Setup seeds (e.g. 10 seeds starting from 123)
    seeds = [123 + i for i in range(10)]
    conf_freq = 1000
    TARGET_LEARN_STEPS = 10_000
    NUM_WORKERS = int(os.environ.get("DELPHOS_WORKERS", min(len(target_tasks_20), max(1, (os.cpu_count() or 4) - 2))))

    # =====================================================
    # Preload In-Memory Caches
    # =====================================================
    print(f"\nPreloading in-memory caches for {len(target_tasks_20)} tasks (Workers: {NUM_WORKERS})...")
    for t in target_tasks_20:
        c = get_result_cache(t.rewards_path, preload=True)
        print(f"  {t.name}: {len(c._mem_cache):,} specifications cached in RAM")

    # =====================================================
    # Training Status Overview
    # =====================================================
    print(f"\n{'='*70}")
    print(f"TRAINING STATUS OVERVIEW — 20 DATASETS (Target: {TARGET_LEARN_STEPS:,} learn steps)")
    print(f"{'='*70}")
    for s in seeds:
        c_dir = Path(f"checkpoints/20_datasets/MT_Delphos_20_datasets_seed_{s}")
        finished, steps = Trainer.is_training_finished(c_dir, required_learn_steps=TARGET_LEARN_STEPS)
        if finished:
            print(f"  Seed {s}: COMPLETED ({steps:,}/{TARGET_LEARN_STEPS:,} steps) -> Will skip")
        elif steps > 0:
            print(f"  Seed {s}: INCOMPLETE ({steps:,}/{TARGET_LEARN_STEPS:,} steps) -> Will RESUME from checkpoint")
        else:
            print(f"  Seed {s}: PENDING (not started) -> Will train")
    print(f"{'='*70}\n")

    for seed in seeds:
        conf_name = f"MT_Delphos_20_datasets_seed_{seed}"
        conf_dir = Path(f"checkpoints/20_datasets/{conf_name}")

        finished, steps = Trainer.is_training_finished(conf_dir, required_learn_steps=TARGET_LEARN_STEPS)

        if finished:
            print(f"\n{'='*60}")
            print(f"Skipping Seed {seed}: Training already completed ({steps:,}/{TARGET_LEARN_STEPS:,} learn steps).")
            print(f"{'='*60}\n")
            continue

        print(f"\n{'='*60}")
        print(f"Starting 20 Dataset Training for SEED: {seed}")
        print(f"Datasets: {[t.name for t in target_tasks_20]}")
        print(f"Context Dim: {catalogue.context_dim} | State Dim: {64 + catalogue.context_dim}")
        print(f"{'='*60}\n")
       
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        # Function to create identical context-aware agent instances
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
        # Multi-Task Agent (Trained on 20 datasets)
        # =====================================================
        agent_20 = create_agent()
        replay_buffer_20 = make_replay_buffer(10_000, 'uniform')

        trainer_20 = Trainer(
            agent=agent_20,
            runtimes=runtimes_10_20,
            catalogue=catalogue,
            linear_additive=linear_additive,
            replay_buffer=replay_buffer_20,
            batch_size=64,
            horizon_kappa=2.0,
            seed=seed,
            checkpoint_dir=conf_dir,
            checkpoint_frequency=conf_freq,
            num_workers=NUM_WORKERS,
        )

        ckpt_path = conf_dir / "latest_checkpoint.pt"
        if steps > 0 and ckpt_path.exists():
            print(f"\n[Seed {seed}] Incomplete checkpoint found ({steps:,}/{TARGET_LEARN_STEPS:,} learn steps).")
            print(f"[Seed {seed}] Resuming training from checkpoint...\n")
            trainer_20.load_checkpoint(ckpt_path, load_mode="resume")
        else:
            print(f"\n[Seed {seed}] Starting fresh training (0/{TARGET_LEARN_STEPS:,} learn steps)...\n")

        print(f"\nTraining Delphos Agent on 20 Datasets (Seed {seed})...")
        trainer_20.train()


if __name__ == "__main__":
    main()

