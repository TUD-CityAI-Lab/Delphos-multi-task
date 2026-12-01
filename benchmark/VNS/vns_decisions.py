"""
VNS Benchmark for Decisions aligned with Delphos (dataset_3/dataset.yaml).
"""
from __future__ import annotations

import pandas as pd
from biogeme.catalog import Catalog, CentralController, segmentation_catalogs
from biogeme.database import Database
from biogeme.expressions import Beta, Variable
from biogeme.models import loglogit

from utils import (
    DatasetSpec,
    build_attribute_terms,
    run_vns_seed,
)

# 7 ASC choices (no_seg + 6 covariates) x 3 attribute groups (2 inclusion * 3 form * 2 gen/altspec * 7 seg).
EXPECTED_NOMINAL_CONFIGURATIONS = 7 * (2 * 3 * 2 * 7) ** 3
COLLAPSED_INACTIVE_CONFIGURATION_STATES = 7 * (1 + 3 * 2 * 7) ** 3

DECISIONS_SPEC = DatasetSpec(
    name="Decisions",
    id_col="id",
    choice_col="choice",
    alt_avail_cols={
        1: "avail_car",
        2: "avail_bus",
        3: "avail_rail",
        4: "avail_taxi",
        5: "avail_cycling",
        6: "avail_walking",
    },
    continuous_cols=(
        "car_travel_time_min",
        "bus_ivt_time_min",
        "rail_ivt_time_min",
        "taxi_travel_time_min",
        "cycling_travel_time_min",
        "walking_travel_time_min",
        "total_car_cost",
        "bus_cost_total_per_leg",
        "rail_cost_total_per_leg",
        "taxi_cost",
        "ovt_bus_min",
        "ovt_rail_min",
    ),
    # Covariates aligned with Delphos dataset_3/dataset.yaml (non-null id).
    # age and education only take observed codes {1, 2, 3} in the Decisions dataset;
    # Biogeme generate_segmentation rejects mapping keys absent from the data.
    expected_categories={
        "female": {0, 1},
        "income_perso": {1, 2, 3, 4, 5, 6},
        "age": {1, 2, 3},
        "purpose": {1, 2, 3, 4},
        "n_car": {0, 1, 2},
        "education": {1, 2, 3},
    },
    binary_cols=(),
    initial_null_params=5,
    expected_nominal_configurations=EXPECTED_NOMINAL_CONFIGURATIONS,
    collapsed_inactive_configuration_states=COLLAPSED_INACTIVE_CONFIGURATION_STATES,
)


def build_catalog(data: pd.DataFrame) -> tuple[Database, Catalog, CentralController]:
    """Declare the Decisions candidate space aligned with Delphos dataset_3/dataset.yaml."""
    database = Database("decisions_vns_benchmark", data)

    avail_car = Variable("avail_car")
    avail_bus = Variable("avail_bus")
    avail_rail = Variable("avail_rail")
    avail_taxi = Variable("avail_taxi")
    avail_cycling = Variable("avail_cycling")
    avail_walking = Variable("avail_walking")
    choice = Variable("choice")

    tt_car = Variable("car_travel_time_min")
    tt_bus = Variable("bus_ivt_time_min")
    tt_rail = Variable("rail_ivt_time_min")
    tt_taxi = Variable("taxi_travel_time_min")
    tt_cycling = Variable("cycling_travel_time_min")
    tt_walking = Variable("walking_travel_time_min")

    cost_car = Variable("total_car_cost")
    cost_bus = Variable("bus_cost_total_per_leg")
    cost_rail = Variable("rail_cost_total_per_leg")
    cost_taxi = Variable("taxi_cost")

    ovt_bus = Variable("ovt_bus_min")
    ovt_rail = Variable("ovt_rail_min")

    # Walking (alt 6) is the fixed reference alternative matching ApolloGenerator.
    asc_car = Beta("asc_car", 0, None, None, 0)
    asc_bus = Beta("asc_bus", 0, None, None, 0)
    asc_rail = Beta("asc_rail", 0, None, None, 0)
    asc_taxi = Beta("asc_taxi", 0, None, None, 0)
    asc_cycling = Beta("asc_cycling", 0, None, None, 0)

    b_time = Beta("b_time_base", 0, None, 0, 0)
    b_cost = Beta("b_cost_base", 0, None, 0, 0)
    b_ovt = Beta("b_ovt_base", 0, None, 0, 0)
    lambda_time = Beta("lambda_time", 1, -10, 10, 0)
    lambda_cost = Beta("lambda_cost", 1, -10, 10, 0)
    lambda_ovt = Beta("lambda_ovt", 1, -10, 10, 0)

    segmentations = (
        database.generate_segmentation(variable="female", mapping={0: "f0", 1: "f1"}),
        database.generate_segmentation(
            variable="income_perso",
            mapping={1: "I1", 2: "I2", 3: "I3", 4: "I4", 5: "I5", 6: "I6"},
        ),
        database.generate_segmentation(variable="age", mapping={1: "a1", 2: "a2", 3: "a3"}),
        database.generate_segmentation(variable="purpose", mapping={1: "p1", 2: "p2", 3: "p3", 4: "p4"}),
        database.generate_segmentation(variable="n_car", mapping={0: "c0", 1: "c1", 2: "c2"}),
        database.generate_segmentation(variable="education", mapping={1: "e1", 2: "e2", 3: "e3"}),
    )

    asc_car_cat, asc_bus_cat, asc_rail_cat, asc_taxi_cat, asc_cycling_cat = segmentation_catalogs(
        generic_name="asc",
        beta_parameters=[asc_car, asc_bus, asc_rail, asc_taxi, asc_cycling],
        potential_segmentations=segmentations,
        maximum_number=1,
    )

    time_terms = build_attribute_terms(
        group_name="time",
        beta_base=b_time,
        lambda_base=lambda_time,
        variables_by_alt={
            "car": tt_car,
            "bus": tt_bus,
            "rail": tt_rail,
            "taxi": tt_taxi,
            "cycling": tt_cycling,
            "walking": tt_walking,
        },
        segmentations=segmentations,
    )
    cost_terms = build_attribute_terms(
        group_name="cost",
        beta_base=b_cost,
        lambda_base=lambda_cost,
        variables_by_alt={
            "car": cost_car,
            "bus": cost_bus,
            "rail": cost_rail,
            "taxi": cost_taxi,
        },
        segmentations=segmentations,
    )
    ovt_terms = build_attribute_terms(
        group_name="ovt",
        beta_base=b_ovt,
        lambda_base=lambda_ovt,
        variables_by_alt={
            "bus": ovt_bus,
            "rail": ovt_rail,
        },
        segmentations=segmentations,
    )

    v_car = asc_car_cat + time_terms["car"] + cost_terms["car"]
    v_bus = asc_bus_cat + time_terms["bus"] + cost_terms["bus"] + ovt_terms["bus"]
    v_rail = asc_rail_cat + time_terms["rail"] + cost_terms["rail"] + ovt_terms["rail"]
    v_taxi = asc_taxi_cat + time_terms["taxi"] + cost_terms["taxi"]
    v_cycling = asc_cycling_cat + time_terms["cycling"]
    v_walking = time_terms["walking"]

    utilities = {1: v_car, 2: v_bus, 3: v_rail, 4: v_taxi, 5: v_cycling, 6: v_walking}
    availability = {
        1: avail_car,
        2: avail_bus,
        3: avail_rail,
        4: avail_taxi,
        5: avail_cycling,
        6: avail_walking,
    }

    log_probability = loglogit(utilities, availability, choice)
    model_catalog = Catalog.from_dict("choice_model", {"mnl": log_probability})

    controller = CentralController(expression=model_catalog)
    number_of_configurations = controller.number_of_configurations()
    if number_of_configurations != EXPECTED_NOMINAL_CONFIGURATIONS:
        raise RuntimeError(f"Unexpected catalogue size: {number_of_configurations}")
    print(f"Number of configurations: {number_of_configurations}")
    return database, model_catalog, controller


def run_seed(args) -> None:
    """Run one isolated native VNS search for Decisions."""
    run_vns_seed(
        args=args,
        spec=DECISIONS_SPEC,
        build_catalog_fn=build_catalog,
        main_script="main_decisions.py",
        vns_script="vns_decisions.py",
    )


if __name__ == "__main__":
    raise SystemExit("Run main_decisions.py to launch the experiment.")
