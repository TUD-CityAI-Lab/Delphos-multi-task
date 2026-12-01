"""
VNS Benchmark for Swissmetro aligned with Delphos (dataset_4/dataset.yaml).
"""
from __future__ import annotations

import pandas as pd
from biogeme.catalog import Catalog, CentralController, segmentation_catalogs
from biogeme.database import Database
from biogeme.expressions import Beta, Variable, log
from biogeme.models import boxcox, loglogit

from utils import (
    DatasetSpec,
    build_attribute_terms,
    inclusion_catalog,
    run_vns_seed,
)

# 6 ASC choices (no_seg + 5 covariates) x 4 attribute groups (2 inclusion * 3 form * 2 gen/altspec * 6 seg).
EXPECTED_NOMINAL_CONFIGURATIONS = 6 * (2 * 3 * 2 * 6) ** 4
COLLAPSED_INACTIVE_CONFIGURATION_STATES = 6 * (1 + 3 * 2 * 6) ** 4

SWISSMETRO_SPEC = DatasetSpec(
    name="Swissmetro",
    id_col="id",
    choice_col="choice",
    alt_avail_cols={1: "train_av", 2: "sm_av", 3: "car_av"},
    continuous_cols=(
        "train_tt_scaled",
        "sm_tt_scaled",
        "car_tt_scaled",
        "train_cost_scaled",
        "sm_cost_scaled",
        "car_co_scaled",
        "train_he_scaled",
        "sm_he_scaled",
        "sm_seats_scaled",
    ),
    expected_categories={
        "male": {0, 1},
        "income": {1, 2, 3, 4},
        "age": {1, 2, 3, 4, 5},
        "purpose": {1, 2},
        "first": {0, 1},
    },
    binary_cols=("sm_seats_scaled",),
    initial_null_params=2,
    expected_nominal_configurations=EXPECTED_NOMINAL_CONFIGURATIONS,
    collapsed_inactive_configuration_states=COLLAPSED_INACTIVE_CONFIGURATION_STATES,
)


def build_catalog(data: pd.DataFrame) -> tuple[Database, Catalog, CentralController]:
    """Declare the Swissmetro candidate space aligned with Delphos dataset_4/dataset.yaml."""
    database = Database("swissmetro_vns_benchmark", data)

    avail_1 = Variable("train_av")
    avail_2 = Variable("sm_av")
    avail_3 = Variable("car_av")
    choice = Variable("choice")

    train_tt, sm_tt, car_tt = Variable("train_tt_scaled"), Variable("sm_tt_scaled"), Variable("car_tt_scaled")
    train_cost, sm_cost, car_cost = Variable("train_cost_scaled"), Variable("sm_cost_scaled"), Variable("car_co_scaled")
    train_he, sm_he = Variable("train_he_scaled"), Variable("sm_he_scaled")
    sm_seats = Variable("sm_seats_scaled")

    asc_1 = Beta("asc1", 0, None, None, 0)
    asc_2 = Beta("asc2", 0, None, None, 0)
    b_time = Beta("b_time_base", 0, None, 0, 0)
    b_cost = Beta("b_cost_base", 0, None, 0, 0)
    b_headway = Beta("b_headway_base", 0, None, 0, 0)
    b_seat = Beta("b_seat_base", 0, 0, None, 0)
    lambda_time = Beta("lambda_time", 1, -10, 10, 0)
    lambda_cost = Beta("lambda_cost", 1, -10, 10, 0)
    lambda_headway = Beta("lambda_headway", 1, -10, 10, 0)
    lambda_seat = Beta("lambda_seat", 1, -10, 10, 0)

    # Covariate segmentation aligned with Delphos dataset_4/dataset.yaml (covariates with non-null id)
    segmentations = (
        database.generate_segmentation(variable="male", mapping={0: "m0", 1: "m1"}),
        database.generate_segmentation(variable="income", mapping={1: "I1", 2: "I2", 3: "I3", 4: "I4"}),
        database.generate_segmentation(variable="age", mapping={1: "a1", 2: "a2", 3: "a3", 4: "a4", 5: "a5"}),
        database.generate_segmentation(variable="purpose", mapping={1: "p1", 2: "p2"}),
        database.generate_segmentation(variable="first", mapping={0: "f0", 1: "f1"}),
    )

    asc_1_catalog, asc_2_catalog = segmentation_catalogs(
        generic_name="asc",
        beta_parameters=[asc_1, asc_2],
        potential_segmentations=segmentations,
        maximum_number=1,
    )

    time_terms = build_attribute_terms(
        group_name="time",
        beta_base=b_time,
        lambda_base=lambda_time,
        variables_by_alt={"TRAIN": train_tt, "SM": sm_tt, "CAR": car_tt},
        segmentations=segmentations,
    )
    cost_terms = build_attribute_terms(
        group_name="cost",
        beta_base=b_cost,
        lambda_base=lambda_cost,
        variables_by_alt={"TRAIN": train_cost, "SM": sm_cost, "CAR": car_cost},
        segmentations=segmentations,
    )
    headway_terms = build_attribute_terms(
        group_name="headway",
        beta_base=b_headway,
        lambda_base=lambda_headway,
        variables_by_alt={"TRAIN": train_he, "SM": sm_he},
        segmentations=segmentations,
    )

    # Seat appears only in SM; mirror generic/altspec + functional-form + inclusion structure.
    seat_generic, seat_specific = segmentation_catalogs(
        generic_name="b_seat",
        beta_parameters=[b_seat, Beta("b_seat_base_SM", 0, 0, None, 0)],
        potential_segmentations=segmentations,
        maximum_number=1,
    )
    seat_beta = Catalog.from_dict("b_seat_gen_altspec", {"generic": seat_generic, "altspec": seat_specific})
    seat_form = Catalog.from_dict(
        "seat_form_SM",
        {"linear": sm_seats, "boxcox": boxcox(sm_seats, lambda_seat), "log1p": log(1 + sm_seats)},
    )
    seat_term_2 = inclusion_catalog("seat_inclusion_SM", seat_beta * seat_form)

    v_1 = asc_1_catalog + time_terms["TRAIN"] + cost_terms["TRAIN"] + headway_terms["TRAIN"]
    v_2 = asc_2_catalog + time_terms["SM"] + cost_terms["SM"] + headway_terms["SM"] + seat_term_2
    v_3 = time_terms["CAR"] + cost_terms["CAR"]

    log_probability = loglogit({1: v_1, 2: v_2, 3: v_3}, {1: avail_1, 2: avail_2, 3: avail_3}, choice)
    model_catalog = Catalog.from_dict("choice_model", {"mnl": log_probability})

    controller = CentralController(expression=model_catalog)
    number_of_configurations = controller.number_of_configurations()
    if number_of_configurations != EXPECTED_NOMINAL_CONFIGURATIONS:
        raise RuntimeError(f"Unexpected catalogue size: {number_of_configurations}")
    print(f"Number of configurations: {number_of_configurations}")
    return database, model_catalog, controller


def run_seed(args) -> None:
    """Run one isolated native VNS search for Swissmetro."""
    run_vns_seed(
        args=args,
        spec=SWISSMETRO_SPEC,
        build_catalog_fn=build_catalog,
        main_script="main_swissmetro.py",
        vns_script="vns_swissmetro.py",
    )


if __name__ == "__main__":
    raise SystemExit("Run main_swissmetro.py to launch the experiment.")
