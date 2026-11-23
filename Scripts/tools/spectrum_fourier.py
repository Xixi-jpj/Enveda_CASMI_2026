"""Fixed Fourier features for checked mass spectra and measurement conditions."""

from copy import deepcopy
import json
import math
from numbers import Integral, Real

import torch
from torch import nn

from .spectrum_inputs import (
    _metadata_feature_names, _spectrum_config_signature,
    _validate_spectrum_metadata_config,
)


class FourierMassEncoding(nn.Module):
    """Encode masses with sine and cosine at fixed logarithmic periods.

    Parameters
    ----------
    num_periods : int, default 32
        Number of periods. The output has twice this many features.
    min_period, max_period : float, default 0.01, 1000
        Positive endpoint periods, in the same m/z units as the input.

    Notes
    -----
    Output features are sin(2*pi*x/period) followed by cos(2*pi*x/period).
    Periods are registered buffers, not trainable parameters. Phase reduction
    and trigonometry use float64 to retain accuracy at the smallest periods;
    the output is float32. Signed mass differences use the same encoding.
    """

    def __init__(self, num_periods: int = 32, min_period: float = 0.01, max_period: float = 1000.0):
        super().__init__()
        if isinstance(num_periods, bool) or not isinstance(num_periods, Integral) or num_periods < 1:
            raise ValueError("num_periods must be a positive integer.")
        for name, value in (("min_period", min_period), ("max_period", max_period)):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if min_period > max_period:
            raise ValueError("min_period must not exceed max_period.")
        self.num_periods = int(num_periods)
        self.min_period = float(min_period)
        self.max_period = float(max_period)
        self.register_buffer("periods", self._make_periods())

    def _make_periods(self, device=None):
        return torch.logspace(
            math.log10(self.min_period), math.log10(self.max_period),
            self.num_periods, dtype=torch.float64, device=device,
        )

    def _apply(self, fn, recurse=True):
        # Moving or casting a module must preserve the exact float64 periods.
        original_periods = self.periods
        super()._apply(fn, recurse=recurse)
        self.periods = original_periods.to(device=self.periods.device, dtype=torch.float64)
        return self

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Return float32 Fourier features with shape values.shape + (2*N,)."""
        if not isinstance(values, torch.Tensor) or values.dtype == torch.bool or values.is_complex():
            raise TypeError("Mass values must be a real numeric tensor.")
        if not torch.isfinite(values).all():
            raise ValueError("Mass values must be finite.")
        values = values.to(device=self.periods.device, dtype=torch.float64)
        phase = torch.remainder(values.unsqueeze(-1), self.periods) / self.periods * (2 * math.pi)
        return torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1).float()


class SpectrumFourierEncoder(nn.Module):
    """Build fixed peak and condition features without learned projections.

    Parameters
    ----------
    config : dict
        Version-4 feature configuration fitted on the training data. Metadata column
        order and Fourier settings are copied so later edits cannot silently
        change this encoder's behavior.

    Notes
    -----
    Each peak becomes fragment Fourier features, its already transformed
    intensity, and signed-difference Fourier features: 64 + 1 + 64 = 129
    columns with the default periods. Each spectrum's conditions combine
    precursor Fourier features and metadata: 64 + metadata_dim columns with
    the default periods. The metadata excludes base-peak intensity and its
    missing flag; its width depends on the adduct vocabulary and optional
    peak-count feature. These are separate feature tensors, not a
    sequence of equal-width model tokens. This module has no trainable
    parameters, random initialization, learned layers, or checkpoint helpers.
    """

    def __init__(self, config: dict):
        super().__init__()
        _validate_spectrum_metadata_config(config)
        json.dumps(config, allow_nan=False)
        self._feature_config = deepcopy(config)
        self._feature_signature = _spectrum_config_signature(config)
        self.metadata_dim = len(_metadata_feature_names(config))
        self.fourier = FourierMassEncoding(
            config["fourier_num_periods"],
            config["fourier_min_period"],
            config["fourier_max_period"],
        )
        self.peak_feature_dim = 4 * self.fourier.num_periods + 1
        self.condition_feature_dim = 2 * self.fourier.num_periods + self.metadata_dim

    @property
    def feature_config(self) -> dict:
        """Return an independent copy of the fixed input configuration."""
        return deepcopy(self._feature_config)

    @property
    def device(self) -> torch.device:
        """Return the device holding the fixed Fourier periods."""
        return self.fourier.periods.device

    def forward(self, batch: dict) -> dict:
        """Transform a checked batch while preserving masks and row associations.

        Parameters
        ----------
        batch : dict
            Output from collate_spectra or iter_dataframe_batches.
            Required fields are peaks, metadata,
            precursor_mz, and padding_mask. Tensor inputs move to the device
            of the Fourier buffers. Intensity is already sqrt-normalized and
            is not transformed again. Padding must occur only at the end.

        Returns
        -------
        features : dict
            Float32 peak_features (B, L, peak_feature_dim) and
            condition_features (B, condition_feature_dim). Padded peak
            features are zero. Also contains padding_mask (B, L+1), targets,
            row_indices, file_positions, structure_keys, and df_issues when
            supplied. The leading mask position remains reserved for a future
            condition representation; no condition token is constructed here.
            Empty batches remain empty and retain their issue records.
            feature_config_signature identifies the encoding settings for
            downstream models, including the order of categorical features.
        """
        if not isinstance(batch, dict):
            raise TypeError("batch must be a dictionary from collate_spectra.")
        if batch.get("feature_config_signature", self._feature_signature) != self._feature_signature:
            raise ValueError("Batch feature configuration does not match the Fourier encoder.")
        for name in ("peaks", "metadata", "precursor_mz", "padding_mask"):
            if name not in batch or not isinstance(batch[name], torch.Tensor):
                raise ValueError(f"batch[{name!r}] must be a tensor.")
        peaks = batch["peaks"].to(device=self.device, dtype=torch.float32)
        metadata = batch["metadata"].to(device=self.device, dtype=torch.float32)
        precursor = batch["precursor_mz"].to(device=self.device, dtype=torch.float32)
        mask = batch["padding_mask"].to(device=self.device)
        if peaks.ndim != 3 or peaks.shape[-1] != 3:
            raise ValueError("peaks must have shape (B, L, 3).")
        size, length, _ = peaks.shape
        if metadata.shape != (size, self.metadata_dim) or precursor.shape != (size,):
            raise ValueError("metadata and precursor_mz must align with B and the Fourier configuration.")
        if mask.dtype != torch.bool or mask.shape != (size, length + 1):
            raise ValueError("padding_mask must be bool with shape (B, L+1).")
        if mask[:, 0].any() or (mask[:, :-1] & ~mask[:, 1:]).any():
            raise ValueError("The leading condition slot must be valid and peak padding must be trailing.")
        if size and (length == 0 or mask[:, 1:].all(dim=1).any()):
            raise ValueError("Each retained spectrum must have at least one valid peak.")
        if not torch.isfinite(metadata).all() or not torch.isfinite(precursor).all() or (precursor <= 0).any():
            raise ValueError("Metadata must be finite and precursor_mz must be finite and positive.")

        # cos(0) is one, so clear padded features after applying Fourier too.
        peak_padding = mask[:, 1:].unsqueeze(-1)
        safe_peaks = peaks.masked_fill(peak_padding, 0)
        if not torch.isfinite(safe_peaks).all():
            raise ValueError("Valid peak positions must contain finite values.")
        peak_features = torch.cat((
            self.fourier(safe_peaks[..., 0]), safe_peaks[..., 1:2],
            self.fourier(safe_peaks[..., 2]),
        ), dim=-1).masked_fill(peak_padding, 0)
        condition_features = torch.cat((self.fourier(precursor), metadata), dim=-1)
        targets = batch.get("targets")
        if targets is not None:
            if not isinstance(targets, torch.Tensor) or targets.shape != (size, 2048):
                raise ValueError("targets must have shape (B, 2048) or be None.")
            targets = targets.to(device=self.device, dtype=torch.float32)
        result = {
            "peak_features": peak_features, "condition_features": condition_features,
            "padding_mask": mask, "targets": targets,
            "feature_config_signature": self._feature_signature,
        }
        for name in ("row_indices", "file_positions", "structure_keys", "df_issues"):
            if name in batch:
                if name != "df_issues" and len(batch[name]) != size:
                    raise ValueError(f"{name} must have one entry per retained spectrum.")
                result[name] = batch[name]
        return result
