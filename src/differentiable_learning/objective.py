"""MSE and reverse-mode differentiation around a user-supplied JAX predictor."""
import numpy as np


def make_value_and_gradient(predict, times_seconds, observed_water_level_m,
                            *, loss_start_seconds=259200.0,
                            loss_end_seconds=864000.0,
                            gauge_to_mesh_offset_m=0.0, jit=False):
    """Build the physical-parameter objective used by ``calibrate``.

    ``predict(parameters, times_seconds)`` must return water-surface elevations
    with exactly the observation shape: (time,) or (time, station). It must run
    the entire event from t=0, retain the gradient through the three-day warm-up,
    and return values at the requested times. It must use JAX operations or a
    custom derivative. The callback owns all solver state and checkpointing.

    The loss is the mean squared water-level residual in m^2, pooled across
    finite observations from 72 through 240 hours, endpoints included. This
    helper supports missing observations without changing the loss weight of
    retained records. The final paper calibration uses Cho Trang only.
    """
    import jax
    import jax.numpy as jnp
    times = np.asarray(times_seconds, dtype=float)
    observations = np.asarray(observed_water_level_m, dtype=float)
    if (times.ndim != 1 or times.size == 0 or observations.ndim not in (1, 2)
            or observations.shape[0] != times.size or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError("Use increasing finite times and matching observation rows.")
    if not np.isfinite(gauge_to_mesh_offset_m).all():
        raise ValueError("The gauge-to-mesh datum correction must be finite.")
    if not (0 <= loss_start_seconds <= loss_end_seconds):
        raise ValueError("The loss window must be ordered and nonnegative.")
    in_window = (times >= loss_start_seconds) & (times <= loss_end_seconds)
    if observations.ndim == 2:
        in_window = in_window[:, None]
    valid = np.isfinite(observations) & in_window
    if not valid.any():
        raise ValueError("No finite observations occur inside the loss window.")
    mask = jnp.asarray(valid)
    target = jnp.asarray(np.where(valid, observations + gauge_to_mesh_offset_m, 0.0))
    sample_times = jnp.asarray(times)
    count = int(valid.sum())

    def loss(parameters):
        predictions = jnp.asarray(predict(parameters, sample_times))
        if predictions.shape != observations.shape:
            raise ValueError("The predictor must return one value per observation.")
        # Mask before subtraction so missing targets cannot enter the gradient.
        residual = jnp.where(mask, predictions, 0.0) - target
        return jnp.sum(residual ** 2) / count

    evaluate = jax.value_and_grad(loss)
    return jax.jit(evaluate) if jit else evaluate
