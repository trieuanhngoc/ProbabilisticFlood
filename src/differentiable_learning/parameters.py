"""Nine bounded parameters used by the final additive-bed calibration.

Vector order: three river-bed offsets (m), then six Manning coefficients.
The cell regions and river-core mask must come from the prepared model inputs.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ParameterSpace:
    lower: tuple = (-5.0,) * 3 + (0.015,) * 6
    upper: tuple = (5.0,) * 3 + (0.09,) * 6
    initial: tuple = (0.0,) * 3 + (0.055,) * 6

    def __post_init__(self):
        lo, hi, start = (np.asarray(x, dtype=float) for x in
                         (self.lower, self.upper, self.initial))
        if lo.shape != (9,) or hi.shape != (9,) or start.shape != (9,):
            raise ValueError("Expected three bed offsets and six Manning coefficients.")
        if not all(np.isfinite(x).all() for x in (lo, hi, start)) or np.any(hi <= lo):
            raise ValueError("Parameter bounds must be finite and strictly ordered.")
        if np.any(start < lo) or np.any(start > hi):
            raise ValueError("Initial parameters lie outside their bounds.")

    @property
    def width(self):
        return np.asarray(self.upper) - np.asarray(self.lower)

    def to_scaled(self, parameters):
        return (np.asarray(parameters, dtype=float) - self.lower) / self.width

    def to_physical(self, scaled):
        return np.asarray(self.lower) + np.asarray(scaled, dtype=float) * self.width


DEFAULT_SPACE = ParameterSpace()
PARAMETER_NAMES = tuple(f"bed_offset_region_{i}_m" for i in range(1, 4)) + tuple(
    f"manning_region_{i}" for i in range(1, 7))


def make_cell_parameter_mapping(baseline_bed_m, region_id, river_core):
    """Return a JAX-differentiable map from nine parameters to bed and Manning.

    Offsets apply only to river-core cells in regions 1, 2, and 3. Land and
    transition cells retain the baseline bed, including any prior blending.
    This function performs no hydraulic update.
    """
    import jax.numpy as jnp
    bed = np.asarray(baseline_bed_m)
    regions = np.asarray(region_id)
    core = np.asarray(river_core, dtype=bool)
    if bed.ndim != 1 or regions.shape != bed.shape or core.shape != bed.shape:
        raise ValueError("Bed, region IDs, and river-core mask must be matching vectors.")
    if not np.isfinite(bed).all() or not np.isin(regions, np.arange(1, 7)).all():
        raise ValueError("Use finite baseline elevations and integer region IDs 1..6.")
    if np.any(core & (regions > 3)):
        raise ValueError("River-core cells must belong to river regions 1..3.")
    ids = jnp.asarray(regions, dtype=jnp.int32) - 1
    bed0, is_core = jnp.asarray(bed), jnp.asarray(core)

    def map_parameters(parameters):
        theta = jnp.asarray(parameters)
        if theta.shape != (9,):
            raise ValueError("Expected a nine-element parameter vector.")
        offsets = theta[jnp.clip(ids, 0, 2)]
        new_bed = bed0 + jnp.where(is_core, offsets, 0.0)
        manning = theta[3 + ids]
        return new_bed, manning

    return map_parameters
