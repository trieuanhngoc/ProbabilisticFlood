"""Joint multi-lead runoff distributions using the existing regional encoders.

The model describes normalized natural-log runoff, not a Gaussian streamflow
that can become negative. Diagonal noise is independent across leads, while
the low-rank factors share a random draw across all leads of each trajectory.
"""

from __future__ import annotations

import math

import torch
from torch import nn


from ..model import RegionalMultiFrequencyLSTM


class ProbabilisticRegionalMultiFrequencyLSTM(
    RegionalMultiFrequencyLSTM
):
    """Conditional Gaussian in normalized ln-runoff, hence lognormal runoff.

    Inputs use the shared encoder’s daily, fine-frequency, and static
    features. ``last_q`` is standardized log1p runoff. ``q_mean`` and ``q_std``
    are its training-only normalization statistics, also used to standardize
    the natural-log target. Returned ``diagonal`` values are standard deviations,
    and the covariance is ``factor @ factor.T + diag(diagonal ** 2)``.
    """

    def __init__(
        self,
        static_size: int,
        q_mean: float | torch.Tensor,
        q_std: float | torch.Tensor,
        hidden_size: int = 64,
        static_embedding_size: int = 16,
        lead_hours: int = 48,
        feature_size: int = 5,
        num_layers: int = 1,
        dropout: float = 0.1,
        forecast_steps: int | None = 16,
        covariance_rank: int = 3,
        min_diagonal_std: float = 0.03,
        max_diagonal_std: float = 2.0,
        factor_limit: float = 1.5,
        initial_diagonal_std: float = 0.35,
    ) -> None:
        super().__init__(
            static_size=static_size,
            hidden_size=hidden_size,
            static_embedding_size=static_embedding_size,
            lead_hours=lead_hours,
            feature_size=feature_size,
            num_layers=num_layers,
            dropout=dropout,
            forecast_steps=forecast_steps,
        )
        if (
            isinstance(covariance_rank, bool)
            or not isinstance(covariance_rank, int)
            or covariance_rank < 1
        ):
            raise ValueError("The covariance rank must be a positive integer.")
        if not all(
            math.isfinite(value)
            for value in (
                min_diagonal_std,
                max_diagonal_std,
                factor_limit,
                initial_diagonal_std,
            )
        ):
            raise ValueError("Distribution bounds must be finite.")
        if not 0 < min_diagonal_std < initial_diagonal_std < max_diagonal_std:
            raise ValueError("Require 0 < minimum std < initial std < maximum std.")
        if factor_limit <= 0:
            raise ValueError("The factor limit must be positive.")
        mean = torch.as_tensor(q_mean, dtype=torch.get_default_dtype()).detach().clone()
        std = torch.as_tensor(q_std, dtype=torch.get_default_dtype()).detach().clone()
        if mean.numel() != 1 or std.numel() != 1:
            raise ValueError("Runoff normalization mean and std must each be scalar.")
        mean, std = mean.reshape(()), std.reshape(())
        if not torch.isfinite(mean) or not torch.isfinite(std) or std <= 0:
            raise ValueError(
                "Runoff normalization needs a finite mean and positive finite std."
            )
        self.register_buffer("q_mean", mean)
        self.register_buffer("q_std", std)
        self.covariance_rank = covariance_rank
        self.min_diagonal_std = float(min_diagonal_std)
        self.max_diagonal_std = float(max_diagonal_std)
        self.factor_limit = float(factor_limit)

        # Keep the shared encoders and shared head trunk unchanged.
        self.head = nn.Sequential(*list(self.head.children())[:-1])
        self.loc_head = nn.Linear(hidden_size, self.forecast_steps)
        self.diagonal_head = nn.Linear(hidden_size, self.forecast_steps)
        self.factor_head = nn.Linear(hidden_size, self.forecast_steps * covariance_rank)
        for layer in (self.loc_head, self.diagonal_head, self.factor_head):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.loc_head.bias)
        fraction = (initial_diagonal_std - min_diagonal_std) / (
            max_diagonal_std - min_diagonal_std
        )
        nn.init.constant_(
            self.diagonal_head.bias, math.log(fraction / (1.0 - fraction))
        )

        # Nonzero smooth factors let cross-lead covariance learn immediately.
        phase = torch.linspace(0.0, math.pi, self.forecast_steps)
        modes = [torch.ones_like(phase)]
        for index in range(1, covariance_rank):
            frequency = (index + 1) // 2
            modes.append(
                torch.sin(frequency * phase)
                if index % 2
                else torch.cos(frequency * phase)
            )
        amplitude = min(0.08, self.factor_limit * 0.1)
        initial_factor = amplitude * torch.stack(modes, dim=-1)
        with torch.no_grad():
            self.factor_head.bias.copy_(
                torch.atanh(initial_factor / self.factor_limit).reshape(-1)
            )

    def persistence_location(self, last_q: torch.Tensor) -> torch.Tensor:
        """Convert standardized log1p runoff into standardized ln runoff.

        Small negative inverse values can occur through floating-point
        cancellation. Only that numerical roundoff is clamped. Genuinely
        negative or nonfinite runoff inputs are rejected.
        """
        if not torch.is_floating_point(last_q):
            raise TypeError("The previous runoff input must be floating point.")
        log1p_runoff = last_q * self.q_std + self.q_mean
        roundoff = (
            8
            * torch.finfo(last_q.dtype).eps
            * ((last_q * self.q_std).abs() + self.q_mean.abs() + 1.0)
        )
        if not torch.isfinite(log1p_runoff).all() or (log1p_runoff < -roundoff).any():
            raise ValueError(
                "Previous runoff must be finite and strictly positive before normalization."
            )
        positive_log1p = log1p_runoff.clamp_min(torch.finfo(last_q.dtype).tiny)
        # log(expm1(x)) in a form that does not overflow for large x.
        log_runoff = positive_log1p + torch.log(-torch.expm1(-positive_log1p))
        return (log_runoff - self.q_mean) / self.q_std

    def forward(
        self,
        daily: torch.Tensor,
        hourly: torch.Tensor,
        static: torch.Tensor,
        last_q: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        embedding = self.static_embedding(static)
        daily_embedding = embedding.unsqueeze(1).expand(-1, daily.shape[1], -1)
        hourly_embedding = embedding.unsqueeze(1).expand(-1, hourly.shape[1], -1)
        _, (hidden, cell) = self.daily_lstm(torch.cat((daily, daily_embedding), dim=-1))
        initial_hidden = torch.tanh(self.hidden_transfer(hidden))
        initial_cell = torch.tanh(self.cell_transfer(cell))
        hourly_output, _ = self.hourly_lstm(
            torch.cat((hourly, hourly_embedding), dim=-1),
            (initial_hidden.contiguous(), initial_cell.contiguous()),
        )
        if last_q.numel() != daily.shape[0]:
            raise ValueError("Provide one previous runoff value per sample.")
        last_q = last_q.reshape(-1, 1)
        encoded = self.head(
            torch.cat((hourly_output[:, -1], embedding, last_q), dim=-1)
        )
        location = self.persistence_location(last_q) + self.loc_head(encoded)
        diagonal = self.min_diagonal_std + (
            self.max_diagonal_std - self.min_diagonal_std
        ) * torch.sigmoid(self.diagonal_head(encoded))
        factor = self.factor_limit * torch.tanh(self.factor_head(encoded)).reshape(
            -1, self.forecast_steps, self.covariance_rank
        )
        return {"loc": location, "diagonal": diagonal, "factor": factor}

    @staticmethod
    def sample(
        parameters: dict[str, torch.Tensor],
        members: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return sample(parameters, members, generator)


def _distribution_tensors(parameters: dict[str, torch.Tensor]):
    location, diagonal, factor = (
        parameters[key] for key in ("loc", "diagonal", "factor")
    )
    if location.ndim != 2 or diagonal.shape != location.shape:
        raise ValueError(
            "Location and diagonal std must have matching [batch, lead] shapes."
        )
    if factor.ndim != 3 or factor.shape[:2] != location.shape or factor.shape[-1] < 1:
        raise ValueError("Factors must have shape [batch, lead, positive_rank].")
    if not all(
        torch.is_floating_point(value) for value in (location, diagonal, factor)
    ):
        raise TypeError("Distribution parameters must be floating point.")
    if any(
        value.device != location.device or value.dtype != location.dtype
        for value in (diagonal, factor)
    ):
        raise ValueError("Distribution parameters must use one device and dtype.")
    return location, diagonal, factor


def sample(
    parameters: dict[str, torch.Tensor],
    members: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw normalized ln-runoff trajectories of shape [batch, member, lead].

    A CPU generator can be used with accelerator parameters: random variates
    are generated on the generator's device, then moved to the model device.
    The same factor variate is shared across every lead of one trajectory.
    """
    if isinstance(members, bool) or not isinstance(members, int) or members < 1:
        raise ValueError("The number of ensemble members must be a positive integer.")
    location, diagonal, factor = _distribution_tensors(parameters)
    batch, leads = location.shape
    random_device = (
        location.device if generator is None else torch.device(generator.device)
    )

    def noise(shape):
        return torch.randn(
            shape, dtype=location.dtype, device=random_device, generator=generator
        ).to(location.device)

    independent = noise((batch, members, leads))
    shared = noise((batch, members, factor.shape[-1]))
    return (
        location[:, None, :]
        + diagonal[:, None, :] * independent
        + torch.einsum("blr,bmr->bml", factor, shared)
    )


def masked_gaussian_nll(
    parameters: dict[str, torch.Tensor],
    target_w: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Exact marginal joint Gaussian NLL, divided by native target count.

    Missing dimensions receive zero residual, zero factor, and identity
    variance. Their log determinant and quadratic contributions are zero;
    only the observed dimensions contribute to the normalizing constant.
    Neither NaN targets nor entirely unobserved rows enter the likelihood.
    """
    location, diagonal, factor = _distribution_tensors(parameters)
    if target_w.shape != location.shape or mask.shape != location.shape:
        raise ValueError("Targets and native mask must match [batch, lead].")
    if target_w.device != location.device or mask.device != location.device:
        raise ValueError("Targets, native mask, and distribution must use one device.")
    selected = mask.bool() & torch.isfinite(target_w)
    work_dtype = torch.float64 if location.dtype == torch.float64 else torch.float32
    safe_target = torch.where(selected, target_w, 0.0).to(work_dtype)
    safe_location = torch.where(selected, location, 0.0).to(work_dtype)
    safe_diagonal = torch.where(selected, diagonal, 1.0).to(work_dtype)
    safe_factor = torch.where(selected[..., None], factor, 0.0).to(work_dtype)
    residual = safe_target - safe_location
    covariance = safe_factor @ safe_factor.transpose(-1, -2) + torch.diag_embed(
        safe_diagonal.square()
    )
    cholesky = torch.linalg.cholesky(covariance)
    whitened = torch.linalg.solve_triangular(cholesky, residual[..., None], upper=False)
    squared_distance = whitened.square().sum(dim=(-2, -1))
    log_determinant = 2.0 * torch.log(cholesky.diagonal(dim1=-2, dim2=-1)).sum(-1)
    count = selected.sum(-1).to(work_dtype)
    nll = 0.5 * (squared_distance + log_determinant + count * math.log(2.0 * math.pi))
    return nll.sum() / count.sum().clamp_min(1)
