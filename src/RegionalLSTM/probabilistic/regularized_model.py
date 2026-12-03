"""Optional covariance shrinkage for the probabilistic regional model.

Shrinkage preserves every marginal variance and changes only cross-lead
correlation. The effective covariance is used during training, validation,
and predictive sampling. The published model uses zero shrinkage.
"""

from __future__ import annotations

import torch

from .model import ProbabilisticRegionalMultiFrequencyLSTM, _distribution_tensors


def _validated_alpha(alpha, reference: torch.Tensor) -> torch.Tensor:
    value = torch.as_tensor(alpha, dtype=reference.dtype, device=reference.device)
    if value.numel() != 1:
        raise ValueError("Correlation shrinkage must be scalar.")
    value = value.reshape(())
    if not torch.isfinite(value) or value < 0 or value >= 1:
        raise ValueError("Correlation shrinkage must be finite and in [0, 1).")
    return value


def transform_parameters(
    raw: dict[str, torch.Tensor], alpha: float | torch.Tensor
) -> dict[str, torch.Tensor]:
    """Return Sigma' = (1-alpha) Sigma + alpha diag(diag(Sigma)).

    For Sigma = F F.T + diag(d**2), use F' = sqrt(1-alpha) F and
    d' = sqrt(d**2 + alpha sum(F**2, rank)). Marginal lognormal moments and
    intervals remain unchanged for a fixed raw distribution. The effective
    diagonal std may exceed the raw diagonal head's upper bound because it
    also contains the reassigned factor variance; total variance is preserved.
    """
    location, diagonal, factor = _distribution_tensors(raw)
    shrinkage = _validated_alpha(alpha, location)
    reassigned_variance = shrinkage * factor.square().sum(dim=-1)
    return {
        "loc": location,
        "diagonal": torch.sqrt(diagonal.square() + reassigned_variance),
        "factor": torch.sqrt(1.0 - shrinkage) * factor,
    }


class RegularizedRegionalMultiFrequencyLSTM(ProbabilisticRegionalMultiFrequencyLSTM):
    """Encoder with one saved, non-learned correlation-shrinkage value.

    All parent inputs, normalization statistics, and likelihood conventions
    are unchanged. The returned parameters are already transformed. Inherited
    sampling therefore applies no second shrinkage operation.
    """

    def __init__(self, *args, correlation_shrinkage: float = 0.0, **kwargs):
        if len(args) < 4:
            kwargs.setdefault("hidden_size", 64)
        if len(args) < 9:
            kwargs.setdefault("dropout", 0.1)
        super().__init__(*args, **kwargs)
        alpha = _validated_alpha(correlation_shrinkage, self.q_mean).detach().clone()
        self.register_buffer("correlation_shrinkage", alpha)

    def forward(self, daily, hourly, static, last_q) -> dict[str, torch.Tensor]:
        raw = super().forward(daily, hourly, static, last_q)
        return transform_parameters(raw, self.correlation_shrinkage)
