"""
code/experiments/7_estimate_final_specifications.py

: author: Gabriel Nova
: date: Nov 26, 2026
: purpose: Identify the best out-of-sample (OOS-LL) Delphos specifications on
           Swissmetro and Decisions, estimate them with Apollo across the 80%
           training and 20% held-out splits, and retain full Apollo outputs.
"""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.apollo.estimator import run_apollo_estimation, run_apollo_ll_evaluation
from inference.inference_utils import load_all_tasks
from inference.inference_zero_shot_learning import (
    spec_key_to_apollo_spec,
    split_task_dataset,
)
from mdp.runtime import build_runtimes

FINAL_MODELS = [
    {
        "name": "swissmetro",
        "task_index": 3,
        "run_dir": PROJECT_ROOT
        / "inference"
        / "swissmetro"
        / "ds20_boltzmann_temp0.05_time20m_seed_125",
        "fallback_spec_key": "1113_2216_3222_4110_5000_6110_7000",
    },
    {
        "name": "decisions",
        "task_index": 2,
        "run_dir": PROJECT_ROOT
        / "inference"
        / "decisions"
        / "ds20_boltzmann_temp0.05_time20m_seed_124",
        "fallback_spec_key": "1115_2121_3125_4320_5000_6000_7000",
    },
]

OUTPUT_ROOT = PROJECT_ROOT / "inference" / "final_specifications"


def select_best_oos_spec_key(run_dir: Path, fallback_key: str) -> str:
    """Return the specification_key with highest valid OOS-LL in pareto_held_out.csv."""
    held_out_csv = run_dir / "pareto_held_out.csv"
    if not held_out_csv.exists():
        return fallback_key

    df = pd.read_csv(held_out_csv)
    if df.empty or "LLout_test" not in df.columns:
        return fallback_key

    if "test_converged" in df.columns:
        conv_mask = df["test_converged"].astype(str).str.lower().isin(["true", "1", "yes"])
        df = df[conv_mask]

    df = df.dropna(subset=["LLout_test"])
    if df.empty:
        return fallback_key

    best_row = df.loc[pd.to_numeric(df["LLout_test"], errors="coerce").idxmax()]
    key_col = "specification_key" if "specification_key" in df.columns else "specification"
    return str(best_row[key_col])


def estimate_and_save(
    dataset_name: str,
    spec_key: str,
    runtime,
    train_task,
    test_task,
    output_root: Path,
) -> None:
    """
    Estimate a specification with Apollo on `train_task` (80% split), then evaluate
    true out-of-sample log-likelihood on `test_task` (20% held-out split) with
    parameters frozen at the training estimates (`apollo_llCalc`).
    """
    train_out_dir = output_root / f"{dataset_name}_train_80"
    apollo_spec = spec_key_to_apollo_spec(spec_key, runtime=runtime, task=train_task)
    train_summary, trained_beta = run_apollo_estimation(
        task=train_task,
        apollo_specification=apollo_spec,
        output_directory=train_out_dir,
        info=False,
        save=True,
        save_summary_file=True,
        return_estimates=True,
    )
    train_ll = float(train_summary["LLout"].iloc[0])
    train_n = int(train_summary["numResids"].iloc[0])
    train_k = int(train_summary["nFreeParams"].iloc[0])
    print(
        f"[{dataset_name} | train_80] spec={spec_key} k={train_k} N={train_n} "
        f"LL={train_ll:.2f} LL/N={train_ll / train_n:.4f} -> {train_out_dir}"
    )

    test_out_dir = output_root / f"{dataset_name}_test_20"
    test_summary = run_apollo_ll_evaluation(
        task=test_task,
        apollo_specification=apollo_spec,
        trained_beta=trained_beta,
        output_directory=test_out_dir,
        info=False,
        save_summary_file=True,
    )
    test_ll = float(test_summary["LLout"].iloc[0])
    test_n = int(test_summary["numResids"].iloc[0])
    test_k = int(test_summary["nFreeParams"].iloc[0])
    print(
        f"[{dataset_name} | test_20 (OOS)] spec={spec_key} k={test_k} N={test_n} "
        f"OOS-LL={test_ll:.2f} OOS-LL/N={test_ll / test_n:.4f} -> {test_out_dir}"
    )


def main() -> None:
    all_tasks = load_all_tasks(PROJECT_ROOT)
    runtimes, _ = build_runtimes(all_tasks, linear_additive=True, device="cpu")

    for cfg in FINAL_MODELS:
        task = all_tasks[cfg["task_index"]]
        train_task, test_task = split_task_dataset(
            task, train_ratio=0.8, seed=42, overwrite=False
        )
        spec_key = select_best_oos_spec_key(cfg["run_dir"], cfg["fallback_spec_key"])
        estimate_and_save(
            dataset_name=cfg["name"],
            spec_key=spec_key,
            runtime=runtimes[task.id],
            train_task=train_task,
            test_task=test_task,
            output_root=OUTPUT_ROOT,
        )


if __name__ == "__main__":
    main()
