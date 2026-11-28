"""Run the baseline settings defined in manuscript SI S6."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    repository = Path(__file__).resolve().parents[3]
    run_path(
        str(repository / "il_property_prediction/scripts/run_split_baselines.py"),
        run_name="__main__",
    )
