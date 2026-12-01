from __future__ import annotations

from pathlib import Path
import sys
from typing import Iterable
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.task_registry import TASKS
from mdp.task import Task
from mdp.catalogue import Catalogue
from mdp.state import Specification, Term
from env.apollo.generator import ApolloGenerator
from env.environment import evaluate_specification

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def build_specification_manager(tasks: list[Task]) -> Specification:
    catalogue = Catalogue.from_tasks(tasks)
    return Specification(catalogue=catalogue, device="cpu")


def candidate_specs_for_task(task: Task) -> list[list[Term]]:
    attr_ids = list(task.attribute_ids)
    cov_ids = list(task.covariate_ids)

    has_cov = len(cov_ids) > 0
    c1 = cov_ids[0] if has_cov else 0
    c2 = cov_ids[1] if len(cov_ids) > 1 else c1 if has_cov else 0

    out: list[list[Term]] = []

    # 1. ASC only
    out.append([
        Term(attribute_id=1, transform_id=1, taste_id=1, covariate_id=0)
    ])

    # 2. Linear generic on first real attribute
    if len(attr_ids) > 1:
        out.append([
            Term(attribute_id=1, transform_id=1, taste_id=1, covariate_id=0),
            Term(attribute_id=attr_ids[1], transform_id=1, taste_id=1, covariate_id=0),
        ])

    # 3. Linear specific on first two real attributes
    if len(attr_ids) > 2:
        out.append([
            Term(attribute_id=1, transform_id=1, taste_id=1, covariate_id=0),
            Term(attribute_id=attr_ids[1], transform_id=1, taste_id=2, covariate_id=0),
            Term(attribute_id=attr_ids[2], transform_id=1, taste_id=2, covariate_id=0),
        ])

    # 4. Log generic with covariate
    if len(attr_ids) > 1:
        out.append([
            Term(attribute_id=1, transform_id=1, taste_id=1, covariate_id=0),
            Term(attribute_id=attr_ids[1], transform_id=2, taste_id=1, covariate_id=c1),
        ])

    # 5. Mixed specification
    if len(attr_ids) > 3:
        out.append([
            Term(attribute_id=1, transform_id=1, taste_id=1, covariate_id=0),
            Term(attribute_id=attr_ids[1], transform_id=1, taste_id=1, covariate_id=0),
            Term(attribute_id=attr_ids[2], transform_id=2, taste_id=2, covariate_id=c1),
            Term(attribute_id=attr_ids[3], transform_id=1, taste_id=1, covariate_id=c2 if has_cov else 0),
        ])

    # 6. Box-Cox generic
    if len(attr_ids) > 1:
        out.append([
            Term(attribute_id=1, transform_id=1, taste_id=1, covariate_id=0),
            Term(attribute_id=attr_ids[1], transform_id=3, taste_id=1, covariate_id=0),
        ])

    # 7. Maximum Complexity (All attributes Box-Cox, specific, with rotating covariates)
    if len(attr_ids) > 1:
        max_complex = [
            Term(attribute_id=1, transform_id=1, taste_id=1, covariate_id=0)
        ]
        for i, attr_id in enumerate(attr_ids[1:]):
            cov_to_use = cov_ids[i % len(cov_ids)] if has_cov else 0
            max_complex.append(
                Term(attribute_id=attr_id, transform_id=3, taste_id=2, covariate_id=cov_to_use)
            )
        out.append(max_complex)

    # 8. No ASC, only linear generic (tests if model runs without base constants)
    if len(attr_ids) > 1:
        out.append([
            Term(attribute_id=attr_ids[1], transform_id=1, taste_id=1, covariate_id=0)
        ])

    # 9. Invalid/Out-of-bounds (Deliberately bad specification to test graceful failure)
    # We use a transformation ID of 999 which should be caught before R execution.
    if len(attr_ids) > 1:
        out.append([
            Term(attribute_id=1, transform_id=1, taste_id=1, covariate_id=0),
            Term(attribute_id=attr_ids[1], transform_id=999, taste_id=1, covariate_id=0),
        ])

    return out


def run_one(task: Task, spec_manager: Specification, terms: list[Term], debug_apollo: bool = False) -> dict:
    specification = spec_manager.from_terms(terms)
    spec_manager.validate(specification)
    backend = spec_manager.to_backend(specification)
    apollo_specification = ApolloGenerator(task).build_apollo_specification(backend)
    debug_path = task.dataset_path.parent / "outputs" / "debug" / backend["key"]

    result = evaluate_specification(
        task=task,
        apollo_specification=apollo_specification,
        info=True,
        save=False,
        debug_apollo=debug_apollo,
        debug_path=debug_path,
        raise_on_error=False,
    )

    row = result.tail(1).iloc[0].to_dict()
    row["task_name"] = task.name
    row["specification"] = backend["key"]
    return row


def print_summary(rows: list[dict], save_path: Path | None = None) -> None:
    lines = []
    lines.append("\n" + "=" * 100)
    lines.append("Apollo backend smoke test summary")
    lines.append("=" * 100)

    for row in rows:
        ok = bool(row.get("successfulEstimation", False))
        llout = row.get("LLout", None)
        lines.append(
            f"{row['task_name']:<24} | "
            f"success={str(ok):<5} | "
            f"LLout={str(llout):<20} | "
            f"spec={row['specification']}"
        )

    lines.append("-" * 100)
    n_success = sum(bool(row.get("successfulEstimation", False)) for row in rows)
    lines.append(f"Successful estimations: {n_success}/{len(rows)}")

    summary_text = "\n".join(lines)
    print(summary_text)

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(summary_text, encoding="utf-8")
        print(f"\nSummary saved to: {save_path}")


def main() -> None:
    run_name = f"iteration_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    repo_root = PROJECT_ROOT.parent
    save_dir = repo_root / "experiments" / "apollo_test" / run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    # Capture all print output to a log file
    log_file_path = save_dir / "test_log.txt"
    f = open(log_file_path, "w", encoding="utf-8")
    
    class Tee:
        def __init__(self, *files):
            self.files = files
        def write(self, obj):
            for file in self.files:
                file.write(obj)
                file.flush()
        def flush(self):
            for file in self.files:
                file.flush()
                
    original_stdout = sys.stdout
    sys.stdout = Tee(sys.stdout, f)

    try:
        spec_manager = build_specification_manager(TASKS)
        rows: list[dict] = []

        for task in TASKS:
            print("\n" + "=" * 100)
            print(f"Testing task: {task.name}")
            print("=" * 100)

            specs = candidate_specs_for_task(task)

            for i, terms in enumerate(specs, start=1):
                print(f"\n--- Candidate {i}/{len(specs)} for {task.name} ---")
                
                # Identify if this is the deliberately bad spec
                is_deliberately_bad = any(t.transform_id == 999 for t in terms)
                
                try:
                    row = run_one(task, spec_manager, terms, debug_apollo=True)
                    if is_deliberately_bad:
                        row["successfulEstimation"] = False
                        row["specification"] += " (WARNING: Expected failure but succeeded)"
                except Exception as exc:
                    row = {
                        "task_name": task.name,
                        "successfulEstimation": False,
                        "LLout": None,
                        "specification": f"EXCEPTION (Expected) {exc}" if is_deliberately_bad else f"EXCEPTION: {exc}",
                    }
                rows.append(row)

        print_summary(rows, save_path=save_dir / "test_summary.txt")
        print(f"\nFull console output saved to: {log_file_path}")
    finally:
        sys.stdout = original_stdout
        f.close()


if __name__ == "__main__":
    main()