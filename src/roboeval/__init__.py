"""roboeval — universal evaluation harness for robot policies."""

__version__ = "0.0.1"

# Stable public surface. Anything not re-exported here may change without notice.
from roboeval.schema import (
    SCHEMA_VERSION,
    EpisodeResult,
    EvalResult,
    Manifest,
    MetricValue,
)

__all__ = [
    "EpisodeResult",
    "EvalResult",
    "Manifest",
    "MetricValue",
    "SCHEMA_VERSION",
    "__version__",
]
