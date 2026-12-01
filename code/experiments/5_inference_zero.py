from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from mdp.task import Task
from mdp.runtime import build_runtimes
from agent.delphos import Delphos
from agent.delphos_dqn import DelphosDQN
from agent.replay_buffer import make_replay_buffer
from agent.encoder import ZStateConfig
from trainer.trainer import Trainer
from mdp.state import Specification
from mdp.action import ActionSpace
from inference.inference_zero_shot_learning import run_zero_shot_inference

STRATEGY_CONFIGS = {
    "greedy": {"name": "greedy", "epsilon": 0.0, "temperature": 1.0, "top_k": 5},
    #"stochastic": {"name": "stochastic", "epsilon": 0.05, "temperature": 1.0, "top_k": 5},
    #"topk": {"name": "topk", "epsilon": 0.0, "temperature": 1.0, "top_k": 5},
    #"boltzmann": {"name": "boltzmann", "epsilon": 0.0, "temperature": 1.0, "top_k": 5},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run zero-shot inference and keep sampling until each policy reaches "
            "the requested number of converged unique models, or until the "
            "maximum attempt budget is exhausted."
        )
    )
    parser.add_argument("--n-models", type=int, default=100, help="Target number of converged unique models.")
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=10,
        help="Maximum proposal attempts per checkpoint/task/strategy.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Global reproducibility seed.")
    parser.add_argument("--seed-start", type=int, default=123, help="First checkpoint seed to scan.")
    parser.add_argument("--n-seeds", type=int, default=10, help="Number of consecutive checkpoint seeds to scan.")
    parser.add_argument(
        "--eval-task-ids",
        type=int,
        nargs="+",
        default=[2, 3],
        help="Zero-based dataset/task IDs to evaluate. Defaults to Decisions and Swissmetro.",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=sorted(STRATEGY_CONFIGS),
        default=list(STRATEGY_CONFIGS),
        help="Inference strategies to evaluate.",
    )
    parser.add_argument(
        "--agent-families",
        nargs="+",
        choices=["single_agent", "episode_full_agent", "full_agent", "dqn_single_agent"],
        default=["full_agent", "dqn_single_agent"],
        help="Checkpoint families to evaluate when matching files exist.",
    )
    parser.add_argument(
        "--max-multitask-tasks",
        type=int,
        default=10,
        help="Largest training-task count to scan for Delphos checkpoint families.",
    )
    parser.add_argument(
        "--max-dqn-tasks",
        type=int,
        default=9,
        help="Largest training-task count to scan for DQN checkpoints.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Do not rerun an output folder when the requested files are already present.",
    )
    parser.add_argument(
        "--save-attempt-log",
        dest="save_attempt_log",
        action="store_true",
        default=True,
        help="Save zero_shot_attempts.csv with every attempt, including duplicates and reward=-1 proposals.",
    )
    parser.add_argument(
        "--no-attempt-log",
        dest="save_attempt_log",
        action="store_false",
        help="Only save unique zero_shot_results.csv files.",
    )
    return parser.parse_args()


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tasks() -> list[Task]:
    return [
        Task.from_yaml(task_id, yaml_path=str(PROJECT_ROOT / "dataset" / f"dataset_{task_id + 1}" / "dataset.yaml"))
        for task_id in range(11)
    ]


def build_checkpoint_names(args: argparse.Namespace, seed: int) -> list[str]:
    checkpoint_names: list[str] = []

    for family in args.agent_families:
        if family == "dqn_single_agent":
            for task_count in range(1, args.max_dqn_tasks + 1):
                checkpoint_names.append(f"dqn_single_agent_task_{task_count}_seed_{seed}")
            continue

        for task_count in range(1, args.max_multitask_tasks + 1):
            checkpoint_names.append(f"{family}_task_{task_count}_seed_{seed}")

    return checkpoint_names


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    print(f"\nROOT: {ROOT}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Global random seed set to: {args.seed} for reproducibility")
    print(f"Target converged unique models per run: {args.n_models}")
    print(f"Maximum attempts per run: {args.max_attempts}")
    print(f"Strategies: {', '.join(args.strategies)}")
    print(f"Agent families: {', '.join(args.agent_families)}")
    print(f"Attempt log: {'enabled' if args.save_attempt_log else 'disabled'}")

    all_tasks = load_tasks()
    inference_tasks = [all_tasks[task_id] for task_id in args.eval_task_ids]
    linear_additive = True

    _, catalogue = build_runtimes(all_tasks, linear_additive, device="cpu")
    specification_manager = Specification(catalogue=catalogue)
    action_space = ActionSpace(all_tasks[0], catalogue, specification_manager, linear_additive=linear_additive)

    def create_delphos_agent() -> Delphos:
        return Delphos(
            num_actions=action_space.n_actions,
            z_cfg=ZStateConfig(
                K=catalogue.n_attributes,
                T=catalogue.n_transformations,
                G=catalogue.n_tastes,
                C=catalogue.n_covariates,
                context_dim=catalogue.context_dim,
            ),
        )

    def create_dqn_agent() -> DelphosDQN:
        return DelphosDQN(
            num_actions=action_space.n_actions,
            z_cfg=ZStateConfig(
                K=catalogue.n_attributes,
                T=catalogue.n_transformations,
                G=catalogue.n_tastes,
                C=catalogue.n_covariates,
                context_dim=0,
                head_flag=False,
            ),
            encoder_kind="onehot",
        )

    checkpoints_base = PROJECT_ROOT / "checkpoints"
    strategies = [STRATEGY_CONFIGS[name] for name in args.strategies]
    checkpoint_seeds = [args.seed_start + offset for offset in range(args.n_seeds)]

    for seed in checkpoint_seeds:
        print(f"\n{'=' * 50}")
        print(f"Starting inference for trained-agent seed: {seed}")
        print(f"{'=' * 50}\n")

        for cp_name in build_checkpoint_names(args, seed):
            cp_dir = checkpoints_base / cp_name
            latest_cp = cp_dir / "latest_checkpoint.pt"

            if not latest_cp.exists():
                continue

            print(f"\nFound checkpoint: {cp_name}. Running inference...")

            agent = create_dqn_agent() if "dqn_" in cp_name else create_delphos_agent()
            dummy_buffer = make_replay_buffer(100, "uniform")
            trainer = Trainer(
                agent=agent,
                runtimes={},
                catalogue=catalogue,
                linear_additive=linear_additive,
                replay_buffer=dummy_buffer,
                batch_size=64,
                horizon_kappa=2.0,
                seed=args.seed,
                checkpoint_dir=None,
            )

            try:
                trainer.load_checkpoint(latest_cp)
                print(f"Successfully loaded checkpoint: {latest_cp}")
            except Exception as exc:
                print(f"Error loading checkpoint {latest_cp}: {exc}")
                continue

            for task in inference_tasks:
                print(f"  -> Testing on {task.name}")

                for strat in strategies:
                    strat_name = strat["name"]
                    output_dir = cp_dir / "inference_results" / f"task_{task.id}" / strat_name
                    unique_path = output_dir / "greedy_zero_shot_results.csv"
                    attempts_path = output_dir / "greedy_zero_shot_attempts.csv"

                    if args.skip_existing and unique_path.exists() and (
                        not args.save_attempt_log or attempts_path.exists()
                    ):
                        print(f"     -> Strategy: {strat_name}; existing output found, skipping")
                        continue

                    print(f"     -> Strategy: {strat_name}")
                    output_dir.mkdir(parents=True, exist_ok=True)

                    try:
                        result = run_zero_shot_inference(
                            trainer=trainer,
                            task=task,
                            n_models=args.n_models,
                            max_attempts=args.max_attempts,
                            strategy=strat_name,
                            epsilon=strat["epsilon"],
                            temperature=strat["temperature"],
                            top_k=strat["top_k"],
                            overwrite=True,
                            return_attempt_log=args.save_attempt_log,
                        )

                        if args.save_attempt_log:
                            df, attempts_df = result
                            if not attempts_df.empty:
                                attempts_df.insert(0, "checkpoint_name", cp_name)
                                attempts_df.insert(1, "checkpoint_seed", seed)
                            attempts_df.to_csv(attempts_path, index=False)
                        else:
                            df = result

                        df.to_csv(unique_path, index=False)

                        converged_count = int(df.get("is_converged", df["reward"] != -1.0).sum()) if not df.empty else 0
                        attempts_used = int(df.attrs.get("attempts", args.max_attempts))
                        status = "target met" if converged_count >= args.n_models else "shortfall"
                        print(
                            f"        Results saved to {unique_path} "
                            f"({len(df)} unique models, {converged_count} converged, "
                            f"{attempts_used} attempts; {status})"
                        )
                        if args.save_attempt_log:
                            print(f"        Attempt log saved to {attempts_path} ({len(attempts_df)} attempts)")

                    except Exception as exc:
                        print(f"        Error running inference on {task.name} with {strat_name}: {exc}")


if __name__ == "__main__":
    main()
