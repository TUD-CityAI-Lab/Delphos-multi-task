"""
code/experiments/5_inference_swissmetro.py

: author: Gabriel Nova
: date: Oct 2026
: purpose: Zero-shot inference, parallel Apollo search, Pareto front discovery,
           and held-out test evaluation on the Swissmetro dataset.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference import run_zero_shot_inference, evaluate_pareto_held_out
from inference.inference_utils import setup_inference_trainer, get_inference_task, save_inference_run

# =============================================================================
# Configuration
# =============================================================================
_CHECKPOINT = "checkpoints/20_datasets/MT_Delphos_20_datasets_seed_123_final_inference/latest_checkpoint.pt"
_STRATEGY = "topk"                                    # choices: 'greedy', 'boltzmann', 'topk', 'stochastic'
_N_MODELS = None                                        # target number of converged unique models (or None to run by time)
_MAX_ATTEMPTS = None                                    # maximum proposal attempts budget (or None to run by time)
_MAX_TIME_SECONDS = 12000                                # time limit in seconds (or None to use models/attempts)
_N_WORKERS = 4                                          # parallel Apollo estimation worker processes
_OUTPUT_DIR = PROJECT_ROOT / "inference" / "swissmetro" # root-level output directory


def main():
    # 1. Initialize trainer with loaded checkpoint and retrieve Swissmetro task
    trainer, _, _ = setup_inference_trainer(_CHECKPOINT)
    task = get_inference_task("swissmetro")

    # 2. Run zero-shot search with parallel Apollo estimation (80% train split by ID)
    results_df, attempts_df = run_zero_shot_inference(
        trainer=trainer,
        task=task,
        n_models=_N_MODELS,
        max_attempts=_MAX_ATTEMPTS,
        max_time_seconds=_MAX_TIME_SECONDS,
        strategy=_STRATEGY,
        n_workers=_N_WORKERS,
        return_attempt_log=True,
    )

    # 3. Evaluate Pareto front models on held-out 20% test data
    pareto_df = results_df[results_df.get("is_pareto", False)]
    held_out_df = None
    if not pareto_df.empty:
        print(f"Evaluating {len(pareto_df)} Pareto front model(s) on held-out 20% test data...")
        held_out_df = evaluate_pareto_held_out(
            pareto_df=pareto_df,
            test_task=results_df.attrs["test_task"],
            runtime=results_df.attrs["runtime"],
            n_workers=_N_WORKERS,
            train_task=results_df.attrs["train_task"],
        )

    # 4. Save results to disk
    save_inference_run(
        results_df=results_df,
        held_out_df=held_out_df,
        attempts_df=attempts_df,
        checkpoint_path=_CHECKPOINT,
        output_dir=_OUTPUT_DIR,
        task_name="swissmetro",
        strategy=_STRATEGY,
    )


if __name__ == "__main__":
    main()
