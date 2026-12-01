"""
env/environment.py

: author: Gabriel Nova
: date: Jun 2026
: version: 2.0.0
: purpose: Delphos estimation environment.
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional
import pandas as pd
from mdp.task import Task
from env.result_cache import ResultCache, get_result_cache
from env.apollo.schema import ApolloSpecification
from env.apollo.estimator import ensure_apollo_ready, run_apollo_estimation


# ==========================================================
# Evaluation
# ==========================================================
def evaluate_specification(
    task: Task,
    apollo_specification: ApolloSpecification,
    info: bool = False,
    save: bool = False,
    save_summary_file: bool = False,
    debug_apollo: bool = False,
    debug_path: Optional[Path] = None,
    output_directory: Optional[Path | str] = None,
    raise_on_error: bool = False,
    max_free_parameters: Optional[int] = 50,
) -> pd.DataFrame:
    
    specification_key = apollo_specification.specification_key
    task_name = task.name
    cache = get_result_cache(task.rewards_path)

    outputs_path = (
        Path(output_directory)
        if output_directory is not None
        else task.dataset_path.parent / "outputs"
    )
    outputs_path.mkdir(parents=True, exist_ok=True)

    # =====================================================
    # Cache lookup (fast RAM path)
    # =====================================================
    cached = cache.lookup(task_name=task_name, specification=specification_key)
    if not cached.empty:
        is_success = int(cached.iloc[0]["successfulEstimation"]) == 1
        is_skipped = int(cached.iloc[0]["skipped"]) == 1
        has_file = not save or not is_success or (outputs_path / f"{specification_key}_output.txt").exists()
        if (is_success or is_skipped) and has_file and not debug_apollo:
            if info:
                print(f"Evaluated | {task_name} | {specification_key}")
            return cached

    ensure_apollo_ready()    

    # =====================================================
    # Write debug files early if debugging is enabled
    # =====================================================
    if debug_apollo and debug_path is not None:
        debug_path.mkdir(parents=True, exist_ok=True)
        beta_names = list(apollo_specification.apollo_beta.keys())
        (debug_path / "apollo_beta.txt").write_text("\n".join(beta_names), encoding="utf-8")
        (debug_path / "apollo_fixed.txt").write_text("\n".join(apollo_specification.apollo_fixed), encoding="utf-8")
        (debug_path / "apollo_probabilities.R").write_text(apollo_specification.probability_code, encoding="utf-8")

    # =====================================================
    # Cache lookup
    # =====================================================
    cached = cache.lookup(
        task_name=task_name, 
        specification=specification_key
    )
    if not cached.empty:
        is_success = int(cached.iloc[0]["successfulEstimation"]) == 1
        is_skipped = int(cached.iloc[0]["skipped"]) == 1
        has_file = not save or not is_success or (outputs_path / f"{specification_key}_output.txt").exists()
        # If it is a failed estimation and we are debugging, bypass cache to capture the actual error.txt
        if (is_success or is_skipped) and has_file and not debug_apollo:
            if info:
                print(f"Evaluated | {task_name} | {specification_key}")
            return cached

    # =====================================================
    # Skip large models
    # =====================================================
    n_free_parameters = (len(apollo_specification.apollo_beta)
                        - len(apollo_specification.apollo_fixed))

    if (max_free_parameters is not None and n_free_parameters > max_free_parameters):
        outcome = cache.skipped(
            task_name=task_name,
            specification=specification_key,
            n_free_parameters=n_free_parameters,
        )
        cache.upsert(outcome)
        if info:
            print(f"Skipped | {task_name} | {specification_key}")            
        return outcome

    # =====================================================
    # Apollo estimation
    # =====================================================

    try:
        outcome = run_apollo_estimation(
            task=task,
            apollo_specification=apollo_specification,
            output_directory=outputs_path,
            info=info,
            save=save,
            save_summary_file=save_summary_file,
            debug_apollo=debug_apollo,
            debug_path=debug_path,
        )
    except Exception as e:
        print(f"EXCEPTION CAUGHT IN evaluate_specification: {e}")
        import traceback
        traceback.print_exc()
        outcome = cache.failed(task_name=task_name, specification=specification_key)
        try:
            cache.upsert(outcome)
        except Exception as cache_err:
            print(f"[Cache Warning] Could not persist failed specification to cache: {cache_err}")
        if raise_on_error:
            raise
        return outcome

    # =====================================================
    # Cache result
    # =====================================================

    outcome["task_name"] = task_name
    outcome["specification"] = specification_key
    try:
        cache.upsert(outcome)
    except Exception as cache_err:
        print(f"[Cache Warning] Could not persist specification to cache: {cache_err}")
    return outcome


