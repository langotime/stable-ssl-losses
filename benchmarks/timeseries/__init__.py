"""Optional bridge to the LeNEPA pilot. Only serializable settings cross this boundary."""

from typing import Any


def run_timeseries_benchmark(**kwargs: Any) -> dict[str, Any]:
    """Dispatch one preset entry to the model repository."""
    try:
        from lenepa_pilot.train_and_eval import run_timeseries_benchmark as run
    except ModuleNotFoundError as exc:
        if exc.name not in ("lenepa_pilot", "lenepa_pilot.train_and_eval"):
            raise
        raise ImportError(
            "Install the LeNEPA pilot or set PYTHONPATH to its checkout. "
            "See benchmarks/timeseries/README.md"
        ) from exc
    return run(**kwargs)
