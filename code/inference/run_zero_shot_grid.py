"""
code/inference/run_zero_shot_grid.py

: author: Gabriel Nova
: date: Oct 2026
: purpose: Automated zero-shot inference grid runner across agent training dataset scaling
           (5, 10, 15, 20 datasets), transfer evaluation tasks (Swissmetro, Decisions),
           search exploration strategies (greedy, boltzmann, topk, stochastic),
           hyperparameter sweeps, and budgets (time: 5, 10, 15, 20 min; models: 100, 200, 300).

Outputs are isolated in:
    inference/<dataset_name>/<configuration_id>/
        - zero_shot_results.csv (all in-sample models, dominated and non-dominated)
        - pareto_front.csv      (in-sample non-dominated Pareto front)
        - pareto_held_out.csv   (out-of-sample test split evaluation ONLY for Pareto front models)
        - zero_shot_attempts.csv(proposal history with estimation time & cache retrieval flags)
        - inference_summary.json(full metadata and diagnostics)
        - pareto_front.png / .pdf (publication figure of in-sample Pareto front)
        - pareto_held_out.png / .pdf (publication figure of out-of-sample generalization)
"""

from __future__ import annotations

import argparse
import fcntl
import itertools
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch

# Path setup
ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference import (
    run_zero_shot_inference,
    evaluate_pareto_held_out,
    slice_zero_shot_run,
)
from inference.inference_utils import (
    setup_inference_trainer,
    get_inference_task,
    save_inference_run,
)

# =============================================================================
# Grid Defaults and Hyperparameter Options
# =============================================================================

CHECKPOINT_CONFIGS = {
    5: "checkpoints/5_datasets/MT_Delphos_5_datasets_seed_{seed}",
    10: "checkpoints/10_datasets/MT_Delphos_10_datasets_seed_{seed}",
    15: "checkpoints/15_datasets/MT_Delphos_15_datasets_seed_{seed}",
    20: "checkpoints/20_datasets/MT_Delphos_20_datasets_seed_{seed}",
}

TASK_NAMES = ["swissmetro", "decisions"]

# Hyperparameter search grids per strategy
HYPERPARAMETER_GRIDS = {
    "greedy": [
        {"strategy": "greedy", "epsilon": 0.0, "temperature": 1.0, "top_k": 5}
    ],
    "stochastic": [
        {"strategy": "stochastic", "epsilon": eps, "temperature": 1.0, "top_k": 5}
        for eps in [0.05, 0.10, 0.20, 0.30]
    ],
    "boltzmann": [
        {"strategy": "boltzmann", "epsilon": 0.0, "temperature": temp, "top_k": 5}
        for temp in [0.05, 0.10, 0.50, 1.00]
    ],
    "topk": [
        {"strategy": "topk", "epsilon": 0.0, "temperature": temp, "top_k": k}
        for k in [3, 5, 10]
        for temp in [0.10, 0.50, 1.00]
    ],
}

TIME_BUDGETS_SECONDS = [300, 600, 900, 1200]  # 5, 10, 15, 20 minutes
MODEL_BUDGETS_COUNT = [100, 200, 300]         # 100, 200, 300 converged models


# =============================================================================
# Helper Utilities
# =============================================================================

def format_config_id(
    n_datasets: int,
    strategy: str,
    params: dict[str, Any],
    budget_label: Optional[str] = None,
) -> str:
    """Generate a clean, unambiguous configuration ID for directory naming."""
    parts = [f"ds{n_datasets:02d}", strategy]

    if strategy == "stochastic":
        parts.append(f"eps{params['epsilon']:.2f}")
    elif strategy == "boltzmann":
        parts.append(f"temp{params['temperature']:.2f}")
    elif strategy == "topk":
        parts.append(f"k{params['top_k']}_temp{params['temperature']:.2f}")

    if budget_label:
        parts.append(budget_label)

    return "_".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run zero-shot inference grid across dataset scaling, strategies, hyperparameters, and budgets."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["swissmetro", "decisions"],
        default=["swissmetro", "decisions"],
        help="Target inference evaluation tasks.",
    )
    parser.add_argument(
        "--checkpoints",
        type=int,
        nargs="+",
        choices=[5, 10, 15, 20],
        default=[5, 10, 15, 20],
        help="Agent checkpoints by number of training datasets (5, 10, 15, 20).",
    )
    parser.add_argument(
        "--ckpt-seed",
        type=int,
        default=123,
        help="Agent checkpoint training seed to load weights from (default: 123).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Legacy alias for --ckpt-seed.",
    )
    parser.add_argument(
        "--seeds",
        "--search-seeds",
        type=int,
        nargs="+",
        default=[123],
        help="Inference search exploration seeds (default: [123]).",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=["greedy", "stochastic", "boltzmann", "topk"],
        default=["greedy", "stochastic", "boltzmann", "topk"],
        help="Search exploration strategies to evaluate.",
    )
    parser.add_argument(
        "--budget-types",
        choices=["both", "time", "models"],
        default="both",
        help="Which budget types to run: 'time' (5, 10, 15, 20 min with n_models=None), 'models' (100, 200, 300 models with max_time=None), or 'both' (separately).",
    )
    parser.add_argument(
        "--time-budgets",
        type=int,
        nargs="+",
        default=TIME_BUDGETS_SECONDS,
        help="Time budgets in seconds (default: 300 600 900 1200 for 5, 10, 15, 20 min).",
    )
    parser.add_argument(
        "--model-budgets",
        type=int,
        nargs="+",
        default=MODEL_BUDGETS_COUNT,
        help="Converged unique models budgets (default: 100 200 300).",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=4,
        help="Number of parallel worker processes for Apollo estimation.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "inference",
        help="Root output directory (default: <project>/inference).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="Skip configuration folders where inference_summary.json already exists.",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_false",
        dest="skip_existing",
        help="Force re-running existing configuration folders.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Display the full plan of configurations and exit without executing.",
    )
    args = parser.parse_args()
    if args.seed is not None:
        args.ckpt_seed = args.seed
    return args


# =============================================================================
# Main Grid Execution Pipeline
# =============================================================================

def run_grid(args: argparse.Namespace) -> None:
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    master_summary_csv = output_root / "master_grid_summary.csv"

    # Assemble all strategy parameter combinations
    active_param_configs: list[dict[str, Any]] = []
    for strat in args.strategies:
        active_param_configs.extend(HYPERPARAMETER_GRIDS[strat])

    # Assemble discrete budgets to evaluate separately
    budgets_to_run: list[tuple[str, str, Optional[float], Optional[int]]] = []
    if args.budget_types in ("both", "time"):
        for s in args.time_budgets:
            budgets_to_run.append((f"time{s // 60:02d}m", "time", float(s), None))
    if args.budget_types in ("both", "models"):
        for m in args.model_budgets:
            budgets_to_run.append((f"models{m:03d}", "models", None, int(m)))

    print("=" * 80)
    print("DELPHOS ZERO-SHOT INFERENCE GRID SEARCH")
    print("=" * 80)
    print(f"Checkpoints (datasets): {args.checkpoints} (ckpt_seed: {args.ckpt_seed})")
    print(f"Search Seeds:           {args.seeds}")
    print(f"Evaluation tasks:       {args.datasets}")
    print(f"Strategies:             {args.strategies}")
    print(f"Hyperparam configs:     {len(active_param_configs)} variations per checkpoint/task")
    print(f"Budget types:           {args.budget_types} ({len(budgets_to_run)} separate budget runs per policy)")
    if args.budget_types in ("both", "time"):
        print(f"  - Time budgets (s):   {args.time_budgets} ({[s // 60 for s in args.time_budgets]} minutes; n_models=None)")
    if args.budget_types in ("both", "models"):
        print(f"  - Model budgets:      {args.model_budgets} converged models (max_time=None)")
    print(f"Parallel workers:       {args.n_workers}")
    print(f"Output directory:       {output_root}")
    print(f"Skip existing:          {args.skip_existing}")
    print("=" * 80)

    total_runs = (
        len(args.checkpoints)
        * len(args.datasets)
        * len(active_param_configs)
        * len(budgets_to_run)
        * len(args.seeds)
    )
    print(f"Total separate search runs to execute: {total_runs}\n")

    if args.dry_run:
        print("[DRY RUN MODE] Listing configurations that will be run separately:")
        for n_ds in args.checkpoints:
            for task_name in args.datasets:
                for p_cfg in active_param_configs:
                    base_id = format_config_id(n_ds, p_cfg["strategy"], p_cfg)
                    for b_label, b_type, t_sec, m_cnt in budgets_to_run:
                        for s_seed in args.seeds:
                            cfg_id = f"{base_id}_{b_label}_seed_{s_seed}"
                            print(f"  - [{n_ds} datasets] [{task_name}] {cfg_id} (time={t_sec}, models={m_cnt})")
        return

    # Iterate through checkpoints
    for n_datasets in args.checkpoints:
        ckpt_rel_pattern = CHECKPOINT_CONFIGS[n_datasets].format(seed=args.ckpt_seed)
        ckpt_path = PROJECT_ROOT / ckpt_rel_pattern / "latest_checkpoint.pt"

        if not ckpt_path.exists():
            print(f"\n[Warning] Checkpoint not found: {ckpt_path}. Skipping {n_datasets} datasets.")
            continue

        print(f"\n{'#' * 80}")
        print(f"Loading Checkpoint for {n_datasets} Training Datasets: {ckpt_path.parent.name}")
        print(f"{'#' * 80}")

        trainer, catalogue, _ = setup_inference_trainer(
            checkpoint_path=ckpt_path,
            project_root=PROJECT_ROOT,
        )

        for task_name in args.datasets:
            task = get_inference_task(task_name, project_root=PROJECT_ROOT)
            task_out_dir = output_root / task_name
            task_out_dir.mkdir(parents=True, exist_ok=True)

            print(f"\n>>> Target Inference Dataset: {task.name.upper()} (Task ID: {task.id})")

            for p_cfg in active_param_configs:
                strategy = p_cfg["strategy"]
                eps = p_cfg["epsilon"]
                temp = p_cfg["temperature"]
                k_val = p_cfg["top_k"]

                base_cfg_id = format_config_id(n_datasets, strategy, p_cfg)

                # Execute each budget as an independent separate run
                for b_label, b_type, t_sec, m_cnt in budgets_to_run:
                    cfg_id = f"{base_cfg_id}_{b_label}"
                    cfg_out_dir = task_out_dir / cfg_id
                    cfg_out_dir.mkdir(parents=True, exist_ok=True)

                    seed_summaries: list[dict[str, Any]] = []

                    for s_seed in args.seeds:
                        seed_dir = task_out_dir / f"{cfg_id}_seed_{s_seed}"
                        summary_json = seed_dir / "inference_summary.json"

                        if args.skip_existing and summary_json.exists():
                            print(f"  [Skip] Seed {s_seed} for {cfg_id} already completed.")
                            try:
                                with open(summary_json, "r") as f:
                                    seed_summaries.append(json.load(f))
                            except Exception:
                                pass
                            continue

                        print(f"\n--- Running: {cfg_id} (Seed: {s_seed}, Budget: {b_type}={'None' if b_type != 'time' else str(t_sec)+'s'}, models={'None' if b_type != 'models' else m_cnt}) ---")

                        random.seed(s_seed)
                        np.random.seed(s_seed)
                        torch.manual_seed(s_seed)

                        t_run_start = time.time()
                        results_df, attempts_df = run_zero_shot_inference(
                            trainer=trainer,
                            task=task,
                            n_models=m_cnt,             # None when b_type == 'time'
                            max_attempts=None,
                            max_time_seconds=t_sec,     # None when b_type == 'models'
                            strategy=strategy,
                            epsilon=eps,
                            temperature=temp,
                            top_k=k_val,
                            n_workers=args.n_workers,
                            time_mode="simulated",
                            return_attempt_log=True,
                        )
                        run_wall_time = time.time() - t_run_start
                        print(f"  Completed in {run_wall_time:.1f}s wall time. Explored {len(results_df)} models ({results_df.attrs.get('converged_unique_models', 0)} converged).")

                        # Extract Pareto front
                        pareto_df = results_df[results_df.get("is_pareto", False)]
                        held_out_df = None
                        if not pareto_df.empty:
                            print(f"  Evaluating {len(pareto_df)} Pareto front model(s) on held-out test split...")
                            held_out_df = evaluate_pareto_held_out(
                                pareto_df=pareto_df,
                                test_task=results_df.attrs["test_task"],
                                runtime=results_df.attrs["runtime"],
                                n_workers=args.n_workers,
                                train_task=results_df.attrs["train_task"],
                            )

                        # Save results, attempts, summary JSON, and publication figures
                        extra_meta = {
                            "configuration_id": cfg_id,
                            "seed": s_seed,
                            "ckpt_seed": args.ckpt_seed,
                            "n_training_datasets": n_datasets,
                            "strategy": strategy,
                            "epsilon": eps,
                            "temperature": temp,
                            "top_k": k_val,
                            "budget_type": b_type,
                            "budget_value": t_sec if b_type == "time" else m_cnt,
                            "wall_time_seconds": round(run_wall_time, 2),
                        }
                        save_inference_run(
                            results_df=results_df,
                            held_out_df=held_out_df,
                            attempts_df=attempts_df,
                            checkpoint_path=ckpt_path,
                            output_dir=seed_dir,
                            task_name=task_name,
                            strategy=strategy,
                            extra_metadata=extra_meta,
                            save_plots=True,
                        )

                        best_train_ll = float(results_df["LLout"].max()) if "LLout" in results_df and results_df["LLout"].notna().any() else None
                        best_test_ll = float(held_out_df["LLout_test"].max()) if (held_out_df is not None and not held_out_df.empty and "LLout_test" in held_out_df and held_out_df["LLout_test"].notna().any()) else None

                        summary_row = {
                            "configuration_id": cfg_id,
                            "seed": s_seed,
                            "ckpt_seed": args.ckpt_seed,
                            "task_name": task_name,
                            "n_training_datasets": n_datasets,
                            "strategy": strategy,
                            "epsilon": eps,
                            "temperature": temp,
                            "top_k": k_val,
                            "budget_type": b_type,
                            "budget_value": t_sec if b_type == "time" else m_cnt,
                            "elapsed_simulated_seconds": results_df.attrs.get("elapsed_simulated_seconds"),
                            "elapsed_wall_seconds": round(run_wall_time, 2),
                            "total_cpu_seconds": results_df.attrs.get("total_cpu_seconds"),
                            "unseen_models_estimated": results_df.attrs.get("unseen_models_estimated"),
                            "cached_models_retrieved": results_df.attrs.get("cached_models_retrieved"),
                            "converged_models": int(results_df.get("is_converged", False).sum()),
                            "unique_models": len(results_df),
                            "pareto_models": len(pareto_df),
                            "best_train_LLout": best_train_ll,
                            "best_test_LLout": best_test_ll,
                        }
                        seed_summaries.append(summary_row)

                    # Collect all completed seeds on disk for this configuration
                    for existing_seed_summary in task_out_dir.glob(f"{cfg_id}_seed_*/inference_summary.json"):
                        try:
                            with open(existing_seed_summary, "r") as f:
                                d = json.load(f)
                            if not any(s.get("seed") == d.get("seed") for s in seed_summaries):
                                seed_summaries.append(d)
                        except Exception:
                            pass

                    if seed_summaries:
                        seed_summaries = sorted(seed_summaries, key=lambda s: s.get("seed", 0))
                        best_test_lls = [s["best_test_LLout"] for s in seed_summaries if s.get("best_test_LLout") is not None]
                        best_train_lls = [s["best_train_LLout"] for s in seed_summaries if s.get("best_train_LLout") is not None]
                        pareto_counts = [s["pareto_models"] for s in seed_summaries if s.get("pareto_models") is not None]
                        seeds_evaluated = [s["seed"] for s in seed_summaries if s.get("seed") is not None]

                        multi_summary = {
                            "configuration_id": cfg_id,
                            "task_name": task_name,
                            "n_training_datasets": n_datasets,
                            "strategy": strategy,
                            "epsilon": eps,
                            "temperature": temp,
                            "top_k": k_val,
                            "budget_type": b_type,
                            "budget_value": t_sec if b_type == "time" else m_cnt,
                            "seeds_evaluated": seeds_evaluated,
                            "n_seeds": len(seeds_evaluated),
                            "best_in_sampleLL_mean": float(np.mean(best_train_lls)) if best_train_lls else None,
                            "best_in_sampleLL_std": float(np.std(best_train_lls)) if best_train_lls else None,
                            "best_LL_out_sample_mean": float(np.mean(best_test_lls)) if best_test_lls else None,
                            "best_LL_out_sample_std": float(np.std(best_test_lls)) if best_test_lls else None,
                            "best_test_LLout_mean": float(np.mean(best_test_lls)) if best_test_lls else None,
                            "best_train_LLout_mean": float(np.mean(best_train_lls)) if best_train_lls else None,
                            "pareto_models_mean": float(np.mean(pareto_counts)) if pareto_counts else None,
                        }
                        with open(cfg_out_dir / "multi_seed_summary.json", "w") as f:
                            json.dump(multi_summary, f, indent=4)

                        master_row = {
                            "configuration_id": cfg_id,
                            "task_name": task_name,
                            "n_training_datasets": n_datasets,
                            "strategy": strategy,
                            "epsilon": eps,
                            "temperature": temp,
                            "top_k": k_val,
                            "budget_type": b_type,
                            "budget_value": t_sec if b_type == "time" else m_cnt,
                            "best_in_sampleLL_mean": multi_summary["best_in_sampleLL_mean"],
                            "best_in_sampleLL_std": multi_summary["best_in_sampleLL_std"],
                            "best_LL_out_sample_mean": multi_summary["best_LL_out_sample_mean"],
                            "best_LL_out_sample_std": multi_summary["best_LL_out_sample_std"],
                            "pareto_models_mean": multi_summary["pareto_models_mean"],
                            "n_seeds": len(seeds_evaluated),
                            "seeds_completed": ",".join(str(s) for s in seeds_evaluated),
                        }
                        # Update master records with file locking
                        lock_path = output_root / ".master_grid_summary.lock"
                        with open(lock_path, "w") as lock_file:
                            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                            try:
                                cur_records = []
                                if master_summary_csv.exists():
                                    try:
                                        cur_records = pd.read_csv(master_summary_csv).to_dict("records")
                                    except Exception:
                                        cur_records = []
                                cur_records = [r for r in cur_records if not (r.get("configuration_id") == cfg_id and r.get("task_name") == task_name)]
                                cur_records.append(master_row)
                                df = pd.DataFrame(cur_records)
                                df.to_csv(master_summary_csv, index=False)
                            finally:
                                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    print("\n" + "=" * 80)
    print(f"GRID EXECUTION COMPLETE! Master summary saved to: {master_summary_csv}")
    print("=" * 80)


if __name__ == "__main__":
    cli_args = parse_args()
    run_grid(cli_args)
