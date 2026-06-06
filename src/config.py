"""Default parameters shared by all experiments."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GrayScottParameters:
    """Dimensionless Gray-Scott model parameters."""

    Du: float = 0.16
    Dv: float = 0.08
    F: float = 0.029
    k: float = 0.057
    dx: float = 1.0


PARAMS = GrayScottParameters()
RANDOM_SEED = 1
SCAN_GRID_SIZE = 64
PATTERN_GRID_SIZE = 96
SCAN_FINAL_TIME = 500.0
REFERENCE_DT = 0.125
DT_SCAN = (0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0, 16.0)
MAX_ABS_CONCENTRATION = 10.0
