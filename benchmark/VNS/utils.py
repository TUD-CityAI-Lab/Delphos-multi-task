"""Shared VNS benchmark utilities for Swissmetro and Decisions."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
import random
import shutil
import subprocess
import sys
import time
import tomllib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
TOML_FILE = SCRIPT_DIR / "biogeme.toml"

with TOML_FILE.open("rb") as _stream:
    _DEFAULT_TOML = tomllib.load(_stream)

IDENTIFICATION_THRESHOLD = float(_DEFAULT_TOML["Output"]["identification_threshold"])
MAX_FREE_PARAMETERS = int(_DEFAULT_TOML["AssistedSpecification"]["maximum_number_parameters"])

# Active search deadline set only inside metered_estimator so post-search OOS
# simulation is never interrupted.
_ACTIVE_DEADLINE: float | None = None


@dataclass(frozen=True)
class DatasetSpec:
    """Schema and validation metadata for a benchmark dataset."""

    name: str
    id_col: str
    choice_col: str
    alt_avail_cols: dict[int, str]
    continuous_cols: tuple[str, ...]
    expected_categories: dict[str, set[int]]
    binary_cols: tuple[str, ...] = ()
    initial_null_params: int = 2
    expected_nominal_configurations: int = 0
    collapsed_inactive_configuration_states: int = 0


def sha256(path: Path) -> str:
    """Return a stable SHA-256 fingerprint of an input file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_toml(toml_file: Path) -> dict[str, Any]:
    """Load and parse a TOML configuration file."""
    with toml_file.open("rb") as stream:
        return tomllib.load(stream)


def write_json(path: Path, value: Any) -> None:
    """Write strict JSON so missing diagnostics cannot silently become NaN."""
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))


def _coerce_integer_categories(frame: pd.DataFrame, columns: list[str], label: str) -> pd.DataFrame:
    """Cast integer-valued categorical columns (including float representations) to int64."""
    for col in columns:
        values = pd.to_numeric(frame[col], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.all(values == np.floor(values)):
            raise ValueError(f"{label}: covariate {col} must contain finite integer codes")
        frame[col] = values.astype(np.int64)
    return frame


def audit_data(
    train_path: Path,
    test_path: Path,
    spec: DatasetSpec,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Validate fixed respondent-disjoint IS/OOS splits and drop non-numeric columns."""
    train_raw = pd.read_csv(train_path)
    test_raw = pd.read_csv(test_path)

    numeric_cols: list[str] = []
    for col in (
        spec.id_col,
        spec.choice_col,
        *spec.alt_avail_cols.values(),
        *spec.continuous_cols,
        *spec.expected_categories.keys(),
    ):
        if col not in numeric_cols:
            numeric_cols.append(col)

    required = set(numeric_cols)
    for label, frame in [("IS", train_raw), ("OOS", test_raw)]:
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{label}: missing columns {sorted(missing)}")
    if set(train_raw.columns) != set(test_raw.columns):
        raise ValueError("IS/OOS columns differ")

    train = train_raw[numeric_cols].copy()
    test = test_raw[numeric_cols].copy()
    cov_cols = list(spec.expected_categories.keys())
    train = _coerce_integer_categories(train, cov_cols, "IS")
    test = _coerce_integer_categories(test, cov_cols, "OOS")

    valid_choices = set(spec.alt_avail_cols.keys())
    for label, raw_frame, frame, flag in [("IS", train_raw, train, 1), ("OOS", test_raw, test, 0)]:
        if frame.empty or not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError(f"{label}: empty or non-finite data")
        if "IS" in raw_frame.columns and not raw_frame["IS"].eq(flag).all():
            raise ValueError(f"{label}: incorrect split flag")
        for col in spec.binary_cols:
            if not frame[col].isin([0, 1]).all():
                raise ValueError(f"{label}: {col} must be binary")
        if spec.continuous_cols and (frame[list(spec.continuous_cols)] < 0).any().any():
            raise ValueError(f"{label}: negative attribute outside transformation domain")
        if not frame[spec.choice_col].isin(valid_choices).all():
            raise ValueError(f"{label}: invalid choice")
        for alt_id, avail_col in spec.alt_avail_cols.items():
            if not frame[avail_col].isin([0, 1]).all():
                raise ValueError(f"{label}: invalid availability in {avail_col}")
            if not frame.loc[frame[spec.choice_col].eq(alt_id), avail_col].eq(1).all():
                raise ValueError(f"{label}: chosen alternative {alt_id} unavailable")
        for col, expected in spec.expected_categories.items():
            observed = set(frame[col].dropna().unique().tolist())
            if label == "IS" and observed != expected:
                raise ValueError(
                    f"IS: unexpected categories for {col}: {sorted(observed)}; expected {sorted(expected)}"
                )
            if not observed.issubset(set(train[col])):
                raise ValueError(f"{label}: unseen category in {col}: {sorted(observed)}")

    for col in spec.binary_cols:
        observed_train = set(train[col].dropna().unique().tolist())
        if observed_train != {0, 1}:
            raise ValueError(f"IS: {col} must contain both 0 and 1; found {sorted(observed_train)}")

    if set(train[spec.id_col]) & set(test[spec.id_col]):
        raise ValueError("Respondents overlap between IS and OOS")
    ratio = len(train) / (len(train) + len(test))
    if abs(ratio - 0.8) > 0.01:
        raise ValueError(f"Expected approximately 80% IS, found {ratio}")

    return train, test, {
        "IS_rows": len(train),
        "OOS_rows": len(test),
        "IS_fraction": ratio,
        "IS_respondents": int(train[spec.id_col].nunique()),
        "OOS_respondents": int(test[spec.id_col].nunique()),
        "overlapping_respondents": 0,
        "IS_sha256": sha256(train_path),
        "OOS_sha256": sha256(test_path),
        "IS_file": str(train_path),
        "OOS_file": str(test_path),
    }


def _sign_check(
    beta_values: dict[str, float],
    prefix: str,
    expected_sign: int,
    tolerance: float = 1.0e-7,
) -> tuple[bool, str | None]:
    relevant = {name: float(value) for name, value in beta_values.items() if name.startswith(prefix)}

    def wrong_sign(value: float) -> bool:
        if expected_sign < 0:
            return value > tolerance
        return value < -tolerance

    reference_names = [name for name in relevant if name.endswith("_ref")]
    handled: set[str] = set()

    for reference_name in reference_names:
        reference_value = relevant[reference_name]
        stem = reference_name[: -len("_ref")]
        handled.add(reference_name)
        if wrong_sign(reference_value):
            return False, f"Behavioural sign violation: {reference_name}={reference_value:g}."

        difference_prefix = f"{stem}_diff_"
        for difference_name, difference_value in relevant.items():
            if difference_name.startswith(difference_prefix):
                handled.add(difference_name)
                category_total = reference_value + difference_value
                if wrong_sign(category_total):
                    return False, (
                        f"Behavioural sign violation: {reference_name} + {difference_name} = {category_total:g}."
                    )

    for name, value in relevant.items():
        if name in handled or "_diff_" in name:
            continue
        if wrong_sign(value):
            return False, f"Behavioural sign violation: {name}={value:g}."

    return True, None


def validity(results: Any) -> tuple[bool, str | None]:
    """Reject non-converged, unidentified, or non-finite models."""
    if not np.isfinite(float(results.final_loglikelihood)):
        return False, "Non-finite final log likelihood."
    if not getattr(results, "algorithm_has_converged", False):
        return False, "The optimisation algorithm did not converge."

    try:
        gradient_norm = float(results.gradient_norm)
    except Exception as exc:
        return False, f"The final gradient is unavailable: {exc}"
    if not np.isfinite(gradient_norm):
        return False, "The final gradient norm is not finite."

    try:
        eigenvalues, _ = results.eigen_structure()
        eigenvalues = np.asarray(eigenvalues, dtype=float)
    except Exception as exc:
        return False, f"The Hessian identification diagnostic is unavailable: {exc}"

    if eigenvalues.size == 0 or not np.all(np.isfinite(eigenvalues)):
        return False, "The Hessian eigenvalues are missing or non-finite."
    minimum_eigenvalue = float(np.min(eigenvalues))
    if minimum_eigenvalue <= IDENTIFICATION_THRESHOLD:
        return False, (
            f"Smallest eigenvalue {minimum_eigenvalue:g} is not above {IDENTIFICATION_THRESHOLD:g}."
        )

    try:
        beta_values = results.get_beta_values()
    except Exception as exc:
        return False, f"Estimated coefficients are unavailable: {exc}"

    if not all(np.isfinite(float(value)) for value in beta_values.values()):
        return False, "At least one estimated coefficient is non-finite."

    return True, None


def aic_dimension(results: Any) -> list[float]:
    """Return [AIC, n_params] for a 2-D Pareto front that minimises AIC."""
    if results is None or results.raw_estimation_results is None:
        max_f32 = float(np.finfo(np.float32).max)
        return [max_f32, max_f32]
    return [results.akaike_information_criterion, results.number_of_parameters]


def inclusion_catalog(
    catalog_name: str,
    on_expression: Any,
    controlled_by: Any | None = None,
) -> Any:
    """Create a group-level attribute inclusion decision starting from off (constants-only null)."""
    from biogeme.catalog import Catalog
    from biogeme.expressions import Numeric

    return Catalog.from_dict(
        catalog_name=catalog_name,
        dict_of_expressions={"off": Numeric(0), "on": on_expression},
        controlled_by=controlled_by,
    )


def build_attribute_terms(
    group_name: str,
    beta_base: Any,
    lambda_base: Any,
    variables_by_alt: dict[str, Any],
    segmentations: tuple[Any, ...],
) -> dict[str, Any]:
    """Build shared generic/alt-spec, functional-form, and inclusion catalogs for an attribute group."""
    from biogeme.catalog import Catalog, generic_alt_specific_catalogs
    from biogeme.expressions import log
    from biogeme.models import boxcox

    alt_names = tuple(variables_by_alt.keys())
    (betas,) = generic_alt_specific_catalogs(
        generic_name=f"b_{group_name}",
        beta_parameters=[beta_base],
        alternatives=alt_names,
        potential_segmentations=segmentations,
        maximum_number=1,
    )

    form_ctrl = None
    inclusion_ctrl = None
    terms: dict[str, Any] = {}
    for alt_name, var_expr in variables_by_alt.items():
        form_cat = Catalog.from_dict(
            f"{group_name}_form_{alt_name}",
            {
                "linear": var_expr,
                "boxcox": boxcox(var_expr, lambda_base),
                "log1p": log(1 + var_expr),
            },
            controlled_by=form_ctrl,
        )
        if form_ctrl is None:
            form_ctrl = form_cat.controlled_by

        term_cat = inclusion_catalog(
            f"{group_name}_inclusion_{alt_name}",
            betas[alt_name] * form_cat,
            controlled_by=inclusion_ctrl,
        )
        if inclusion_ctrl is None:
            inclusion_ctrl = term_cat.controlled_by
        terms[alt_name] = term_cat

    return terms


class BudgetReached(BaseException):
    """Control-flow signal when the estimation-count budget is reached."""


class TimeBudgetReached(BaseException):
    """Control-flow signal when the wall-clock search time limit is reached."""


def install_biogeme_331_parameter_workaround(max_parameters: int = MAX_FREE_PARAMETERS) -> None:
    """Honor biogeme_parameters, enforce max_parameters safely, and guard over-limit neighbors."""
    from biogeme.catalog.specification import Specification
    from biogeme.validity import Validity
    from biogeme_optimization.pareto import SetElement

    if getattr(Specification, "_vns_benchmark_331_workaround", False):
        return

    original_init = Specification.__init__
    original_estimate = Specification._estimate
    original_get_element = Specification.get_element

    def init_with_parameters(
        self: Specification,
        configuration: Any,
        biogeme_parameters: Any | None = None,
    ) -> None:
        if biogeme_parameters is None:
            biogeme_parameters = type(self).biogeme_parameters
        original_init(self, configuration=configuration, biogeme_parameters=biogeme_parameters)

    def safe_estimate(self: Specification) -> None:
        if _ACTIVE_DEADLINE is not None and time.perf_counter() >= _ACTIVE_DEADLINE:
            raise TimeBudgetReached()
        self.maximum_number_parameters = max_parameters
        # Biogeme 3.3.1 stores None in all_results for rejected (>max_parameters)
        # configs and crashes on a second lookup unless intercepted here.
        if self.config_id in self.all_results and self.all_results.get(self.config_id) is None:
            self.validity = Validity(
                status=False,
                reason=f"Too many parameters (> {max_parameters})",
            )
            return
        original_estimate(self)

    def safe_get_element(self: Specification, multi_objectives: Any) -> SetElement:
        if self.all_results.get(self.config_id) is None:
            max_f32 = float(np.finfo(np.float32).max)
            return SetElement(self.config_id, [max_f32, max_f32])
        return original_get_element(self, multi_objectives)

    Specification.__init__ = init_with_parameters  # type: ignore[method-assign]
    Specification._estimate = safe_estimate  # type: ignore[method-assign]
    Specification.get_element = safe_get_element  # type: ignore[method-assign]
    Specification._vns_benchmark_331_workaround = True  # type: ignore[attr-defined]


@contextmanager
def metered_estimator(
    budget: int | None,
    max_time_seconds: float | None,
    search_started: float,
    ledger: Path,
    controller: Any,
):
    """Instrument BIOGEME.quick_estimate with fit-count and wall-clock time enforcement."""
    global _ACTIVE_DEADLINE
    from biogeme.biogeme import BIOGEME

    original = BIOGEME.quick_estimate
    state: dict[str, Any] = {"attempts": 0, "rows": []}
    deadline = (search_started + float(max_time_seconds)) if (max_time_seconds is not None and max_time_seconds > 0) else None
    _ACTIVE_DEADLINE = deadline

    def measured(model: Any, *args: Any, **kwargs: Any) -> Any:
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeBudgetReached()
        if budget is not None and state["attempts"] >= budget:
            raise BudgetReached()
        state["attempts"] += 1
        record: dict[str, Any] = {
            "attempt": state["attempts"],
            "configuration": controller.get_configuration().get_string_id(),
            "status": "started",
        }
        with ledger.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        started = time.perf_counter()
        try:
            result = original(model, *args, **kwargs)
            derivatives = model.function_evaluator.evaluate(
                the_betas=result.get_beta_values(),
                gradient=True,
                hessian=True,
                bhhh=True,
            )
            result.raw_estimation_results.gradient = np.asarray(derivatives.gradient).tolist()
            result.raw_estimation_results.hessian = np.asarray(derivatives.hessian).tolist()
            result.raw_estimation_results.bhhh = np.asarray(derivatives.bhhh).tolist()
            result = type(result)(raw_estimation_results=result.raw_estimation_results)
            valid, reason = validity(result)
            record.update(
                status="completed",
                valid=valid,
                invalid_reason=reason,
                log_likelihood=float(result.final_loglikelihood),
                parameters=result.number_of_parameters,
                aic=float(result.akaike_information_criterion),
                bic=float(result.bayesian_information_criterion),
                betas=result.get_beta_values(),
            )
            return result
        except Exception as exc:
            record.update(status="error", error=repr(exc))
            raise
        finally:
            record["seconds"] = time.perf_counter() - started
            state["rows"].append(record)
            with ledger.open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            budget_label = str(budget) if budget is not None else "inf"
            print(f"FIT {state['attempts']}/{budget_label}: {record['status']}", flush=True)

    BIOGEME.quick_estimate = measured
    try:
        yield state
    finally:
        BIOGEME.quick_estimate = original
        _ACTIVE_DEADLINE = None


def evaluate_oos_specification(
    test_database: Any,
    catalog: Any,
    controller: Any,
    config_id: str,
    betas: dict[str, float],
    toml_path: Path,
) -> tuple[float, float]:
    """Evaluate fixed IS betas on held-out OOS observations without re-estimating."""
    from biogeme.biogeme import BIOGEME

    controller.set_configuration_from_id(config_id)
    predictor = BIOGEME(
        test_database,
        {"log_probability": catalog.deep_flat_copy()},
        parameters=str(toml_path),
        generate_html=False,
        generate_yaml=False,
    )
    prediction = predictor.simulate(betas)["log_probability"].to_numpy()
    if len(prediction) != len(test_database.dataframe) or not np.isfinite(prediction).all():
        raise ValueError(f"Non-finite or incomplete holdout predictions for {config_id}")
    return float(prediction.sum()), float(-prediction.mean())


def run_vns_seed(
    args: argparse.Namespace,
    spec: DatasetSpec,
    build_catalog_fn: Callable[[pd.DataFrame], tuple[Any, Any, Any]],
    main_script: str,
    vns_script: str,
) -> None:
    """Run one isolated native VNS search, then evaluate IS-selected and Pareto models on OOS."""
    from biogeme.assisted import AssistedSpecification
    from biogeme.biogeme import BIOGEME
    from biogeme.catalog.specification import Specification
    from biogeme.database import Database
    from biogeme.version import get_version
    from biogeme_optimization.vns import vns

    if get_version() != "3.3.1":
        raise RuntimeError("This experiment requires the archived Biogeme 3.3.1 API")

    run_dir = Path(args.output).resolve() / f"seed_{args.seed}"
    train_path = Path(args.train).resolve()
    test_path = Path(args.test).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)

    shutil.copy2(TOML_FILE, run_dir / "biogeme.toml")
    os.chdir(run_dir)
    train, test, audit = audit_data(train_path, test_path, spec)
    database, catalog, controller = build_catalog_fn(train)
    controller.reset_selection()
    initial_id = controller.get_configuration().get_string_id()
    toml_cfg = load_toml(TOML_FILE)
    settings = toml_cfg["AssistedSpecification"]
    max_params = int(settings["maximum_number_parameters"])

    manifest = {
        "dataset": spec.name,
        "seed": args.seed,
        "fit_budget": args.budget,
        "time_budget_seconds": args.time_budget,
        "max_free_parameters": max_params,
        "covariates": sorted(spec.expected_categories.keys()),
        "data": audit,
        "initial_model": "constants_only_null",
        "initial_configuration": initial_id,
        "objectives": ["IS_AIC", "number_of_parameters"],
        "reporting_selection": "minimum_IS_AIC_among_valid_fitted_models",
        "OOS_metric": "mean_negative_log_likelihood_at_IS_betas",
        "budget_policy": "wall_clock_time_and_optional_fit_budget",
        "post_search_refits": 0,
        "native_maximum_attempts": args.search_attempts,
        "native_settings": settings,
        "nominal_configurations": spec.expected_nominal_configurations,
        "collapsed_inactive_configuration_states": spec.collapsed_inactive_configuration_states,
        "source_files": {},
        "python": sys.version,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ["biogeme", "biogeme-optimization", "numpy", "pandas", "jax", "scipy"]
        },
        "toml_sha256": sha256(TOML_FILE),
        "benchmark_files": {},
    }

    source_dir = run_dir / "package_source"
    source_dir.mkdir()
    benchmark_dir = run_dir / "benchmark_source"
    benchmark_dir.mkdir()
    for name in (main_script, vns_script, "utils.py"):
        source = SCRIPT_DIR / name
        shutil.copy2(source, benchmark_dir / name)
        manifest["benchmark_files"][name] = sha256(source)
    for obj in (vns, AssistedSpecification, Specification, BIOGEME):
        source = Path(inspect.getsourcefile(obj)).resolve()
        shutil.copy2(source, source_dir / source.name)
        manifest["source_files"][str(source)] = sha256(source)
    write_json(run_dir / "manifest.json", manifest)

    model = BIOGEME(
        database,
        catalog,
        parameters=str(run_dir / "biogeme.toml"),
        generate_html=False,
        generate_yaml=False,
    )
    model.model_name = f"vns_{spec.name.lower()}_seed_{args.seed}"
    assisted = AssistedSpecification(
        model,
        aic_dimension,
        str(run_dir / "search.pareto"),
        validity=validity,
        parameter_file=str(run_dir / "biogeme.toml"),
    )
    install_biogeme_331_parameter_workaround(max_parameters=max_params)
    Specification.all_results = {}
    Specification.model_names = None
    random.seed(args.seed)
    np.random.seed(args.seed)

    started = time.perf_counter()
    reason = "native_search_stopped_before_budget"
    state: dict[str, Any] = {"attempts": 0, "rows": []}
    try:
        with metered_estimator(
            budget=args.budget,
            max_time_seconds=args.time_budget,
            search_started=started,
            ledger=run_dir / "estimations.jsonl",
            controller=assisted.central_controller,
        ) as state:
            initial = Specification.default_specification()
            if initial.get_results().number_of_parameters != spec.initial_null_params:
                raise AssertionError(
                    f"Initial model must contain exactly {spec.initial_null_params} unsegmented ASCs"
                )
            vns(
                problem=assisted,
                first_solutions=[initial.get_element(aic_dimension)],
                pareto=assisted.pareto,
                number_of_neighbors=settings["number_of_neighbors"],
                maximum_attempts=args.search_attempts,
            )
    except TimeBudgetReached:
        reason = "time_budget_reached"
    except BudgetReached:
        reason = "estimation_budget_reached"
    except KeyboardInterrupt:
        reason = "user_interrupted"
        raise
    except Exception as exc:
        reason = "error"
        write_json(run_dir / "error.json", {"error": repr(exc)})
        raise
    finally:
        assisted.pareto.dump()
        write_json(
            run_dir / "status.json",
            {
                "stop_reason": reason,
                "estimations": state["attempts"],
                "fit_budget": args.budget,
                "time_budget_seconds": args.time_budget,
                "search_seconds": time.perf_counter() - started,
            },
        )

    rows = state["rows"]
    pd.DataFrame([{k: v for k, v in row.items() if k != "betas"} for row in rows]).to_csv(
        run_dir / "estimations.csv", index=False
    )
    valid_rows = [row for row in rows if row.get("valid")]
    if not valid_rows:
        raise RuntimeError("No valid fitted model available for reporting")

    best = min(valid_rows, key=lambda row: (row["aic"], row["configuration"]))
    test_database = Database(f"{spec.name}_OOS", test)
    oos_ll, oos_mnll = evaluate_oos_specification(
        test_database=test_database,
        catalog=catalog,
        controller=assisted.central_controller,
        config_id=best["configuration"],
        betas=best["betas"],
        toml_path=run_dir / "biogeme.toml",
    )

    pareto_ids = {elem.element_id for elem in assisted.pareto.pareto}
    valid_by_cfg = {row["configuration"]: row for row in valid_rows}
    pareto_records = []
    for cfg_id in sorted(pareto_ids):
        row = valid_by_cfg.get(cfg_id)
        if row is None:
            continue
        p_oos_ll, p_oos_mnll = evaluate_oos_specification(
            test_database=test_database,
            catalog=catalog,
            controller=assisted.central_controller,
            config_id=cfg_id,
            betas=row["betas"],
            toml_path=run_dir / "biogeme.toml",
        )
        pareto_records.append(
            {
                "configuration": cfg_id,
                "parameters": row["parameters"],
                "IS_log_likelihood": row["log_likelihood"],
                "IS_AIC": row["aic"],
                "IS_BIC": row["bic"],
                "OOS_log_likelihood": p_oos_ll,
                "OOS_mean_negative_log_likelihood": p_oos_mnll,
            }
        )
    if pareto_records:
        pd.DataFrame(pareto_records).sort_values(["parameters", "IS_AIC"]).to_csv(
            run_dir / "pareto_held_out.csv", index=False
        )

    summary = {
        "dataset": spec.name,
        "seed": args.seed,
        "fit_budget": args.budget,
        "time_budget_seconds": args.time_budget,
        "estimations": state["attempts"],
        "stop_reason": reason,
        "valid_estimations": len(valid_rows),
        "pareto_models": len(assisted.pareto.pareto),
        "selected_IS_AIC": best["aic"],
        "selected_IS_BIC": best["bic"],
        "selected_parameters": best["parameters"],
        "selected_IS_log_likelihood": best["log_likelihood"],
        "OOS_log_likelihood": oos_ll,
        "OOS_mean_negative_log_likelihood": oos_mnll,
        "selected_configuration": best["configuration"],
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(run_dir / "selected_model.json", best)
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def run_cli_main(
    dataset_slug: str,
    main_file: Path,
    default_train: Path,
    default_test: Path,
    run_seed_fn: Callable[[argparse.Namespace], None],
    doc: str | None = None,
) -> None:
    """Shared CLI launcher for dataset-specific VNS benchmark runs."""
    parser = argparse.ArgumentParser(description=doc)
    parser.add_argument(
        "--time-budget",
        type=float,
        default=1200.0,
        help="Wall-clock search time limit in seconds (default: 1200 = 20 minutes; <=0 disables)",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="Optional fit-count cap per seed, including initial fit (default: unlimited within time budget)",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[101])
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--search-attempts",
        type=int,
        default=100000,
        help="Secondary native VNS safety cap, NOT estimation budget",
    )
    parser.add_argument("--train", type=Path, default=default_train)
    parser.add_argument("--test", type=Path, default=default_test)
    parser.add_argument("--output", type=Path, default=main_file.resolve().parent / f"{dataset_slug}_20m")
    args = parser.parse_args()

    if args.time_budget is not None and args.time_budget <= 0:
        args.time_budget = None
    if (
        (args.budget is not None and args.budget < 1)
        or (args.time_budget is None and args.budget is None)
        or args.search_attempts < 1
        or len(set(args.seeds)) != len(args.seeds)
    ):
        parser.error("Provide a positive --time-budget and/or --budget, positive --search-attempts, and unique seeds")

    args.train, args.test, args.output = (p.resolve() for p in (args.train, args.test, args.output))
    if args.seed is not None:
        run_seed_fn(args)
        return

    args.output.mkdir(parents=True, exist_ok=False)
    failures: list[int] = []
    for seed in args.seeds:
        env = dict(
            os.environ,
            PYTHONHASHSEED=str(seed),
            MPLCONFIGDIR=os.environ.get("MPLCONFIGDIR", str(args.output / "mpl_cache")),
        )
        command = [
            sys.executable,
            str(main_file.resolve()),
            "--seed",
            str(seed),
            "--search-attempts",
            str(args.search_attempts),
            "--train",
            str(args.train),
            "--test",
            str(args.test),
            "--output",
            str(args.output),
        ]
        if args.time_budget is not None:
            command.extend(["--time-budget", str(args.time_budget)])
        else:
            command.extend(["--time-budget", "0"])
        if args.budget is not None:
            command.extend(["--budget", str(args.budget)])

        with (args.output / f"seed_{seed}.log").open("w") as log_file:
            completed = subprocess.run(command, env=env, stdout=log_file, stderr=subprocess.STDOUT)
        if completed.returncode:
            failures.append(seed)
        print(f'Seed {seed}: {"FAILED" if completed.returncode else "finished"}', flush=True)
        summaries = [json.loads(p.read_text()) for p in sorted(args.output.glob("seed_*/summary.json"))]
        if summaries:
            pd.DataFrame(summaries).to_csv(args.output / "summary.csv", index=False)

    write_json(args.output / "batch_status.json", {"requested_seeds": args.seeds, "failed_seeds": failures})
    if failures:
        raise SystemExit(f"Failed seeds: {failures}; inspect individual logs")
