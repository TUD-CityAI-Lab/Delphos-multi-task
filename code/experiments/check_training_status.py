"""
code/experiments/check_training_status.py

Utility to inspect training progress and checkpoint status across seeds and experiments.
"""

from pathlib import Path
import sys
import argparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trainer.trainer import Trainer


def check_experiment(experiment_dir: Path, seeds: list[int], required_learn_steps: int = 10_000, prefix: str = "MT_Delphos"):
    print(f"\n{'='*85}")
    print(f"EXPERIMENT: {experiment_dir.name} (Directory: {experiment_dir})")
    print(f"Target Learn Steps: {required_learn_steps:,}")
    print(f"{'-'*85}")
    print(f"{'Seed':<8} | {'Status':<14} | {'Learn Steps':<18} | {'Episodes':<12} | {'Rounds':<10} | {'Time (min)':<12}")
    print(f"{'-'*85}")

    for seed in seeds:
        matching_dirs = [d for d in experiment_dir.glob(f"*{seed}*") if d.is_dir()]
        if not matching_dirs:
            conf_dir = experiment_dir / f"{prefix}_{experiment_dir.name}_seed_{seed}"
        else:
            conf_dir = matching_dirs[0]

        status = Trainer.get_training_status(conf_dir, required_learn_steps=required_learn_steps)
        time_min = round(status.get("total_training_time_seconds", 0.0) / 60.0, 1)
        step_str = f"{status['learn_steps']:,} / {required_learn_steps:,}"
        ep_str = f"{status['episodes']:,}"
        round_str = f"{status['rounds']:,}"

        status_label = status["status"]
        if status_label == "COMPLETED":
            tag = "COMPLETED"
        elif status_label == "INCOMPLETE":
            tag = "INCOMPLETE"
        else:
            tag = "NOT STARTED"

        print(f"{seed:<8} | {tag:<14} | {step_str:<18} | {ep_str:<12} | {round_str:<10} | {time_min:<12}")

    print(f"{'='*85}\n")


def main():
    parser = argparse.ArgumentParser(description="Check Delphos training checkpoint status.")
    parser.add_argument("--exp", type=str, default="10_datasets", help="Experiment name (folder under checkpoints/), or 'all'")
    parser.add_argument("--target-steps", type=int, default=10_000, help="Target learn steps per seed (default: 10,000)")
    parser.add_argument("--num-seeds", type=int, default=10, help="Number of seeds (default: 10)")
    parser.add_argument("--start-seed", type=int, default=123, help="Start seed (default: 123)")
    args = parser.parse_args()

    checkpoints_base = ROOT.parent / "checkpoints"
    seeds = [args.start_seed + i for i in range(args.num_seeds)]

    if args.exp == "all":
        exps = [d for d in checkpoints_base.iterdir() if d.is_dir()]
        for exp_dir in sorted(exps):
            check_experiment(exp_dir, seeds, required_learn_steps=args.target_steps)
    else:
        exp_dir = checkpoints_base / args.exp
        if not exp_dir.exists() and (checkpoints_base / f"{args.exp}_datasets").exists():
            exp_dir = checkpoints_base / f"{args.exp}_datasets"
        check_experiment(exp_dir, seeds, required_learn_steps=args.target_steps)


if __name__ == "__main__":
    main()
