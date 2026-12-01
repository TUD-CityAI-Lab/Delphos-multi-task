"""
VNS Benchmark launcher for Swissmetro (default 20-minute time limit).
"""

from pathlib import Path

from utils import run_cli_main
from vns_swissmetro import run_seed

SCRIPT_DIR = Path(__file__).resolve().parent


def main() -> None:
    """Default to a 20-minute (1200s) time-constrained run per seed."""
    run_cli_main(
        dataset_slug="swissmetro",
        main_file=Path(__file__),
        default_train=SCRIPT_DIR.parent / "dataset/IS_swissmetro.csv",
        default_test=SCRIPT_DIR.parent / "dataset/OOS_swissmetro.csv",
        run_seed_fn=run_seed,
        doc=__doc__,
    )


if __name__ == "__main__":
    main()
