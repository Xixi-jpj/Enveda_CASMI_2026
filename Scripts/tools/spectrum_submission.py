"""Standalone spectrum encoding, checkpoint inference and candidate submission.

The inference definitions intentionally live here rather than importing project
modules. They reproduce the feature-version-4 training contract and current
384-wide Transformer checkpoint names. Tests compare them with training code.
"""

from collections import OrderedDict
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
import math
import re
from functools import lru_cache
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm.auto import tqdm



_SPECTRUM_INPUT_COLUMNS = (
    "ms2_mzs", "ms2_normalized_intensities", "precursor_mz",
    "adduct", "ionization_mode", "collision_energy_ev",
)


_SPECTRUM_ISSUE_COLUMNS = (
    "path", "file_position", "row_index", "canonicalize_inchikey14",
    "field", "issue_code", "severity", "action", "message",
)


_SPECTRUM_CONFIG_FIELDS = {
    "feature_version", "adduct_to_id", "precursor_scale", "energy_scale",
    "energy_count_scale", "include_peak_count", "max_peaks",
    "fingerprint_size", "fourier_num_periods", "fourier_min_period",
    "fourier_max_period", "metadata_features", "metadata_dim",
}


def _missing_scalar(value) -> bool:
    """Recognize scalar missing values without testing array truth values."""
    return bool(pd.api.types.is_scalar(value) and pd.isna(value))


def _category_name(value, *, lower: bool = False) -> str:
    """Normalize a string category, reserving an empty string for missing data."""
    if _missing_scalar(value):
        return ""
    if not isinstance(value, str):
        raise ValueError("Category must be a string or a missing scalar.")
    name = value.strip()
    return name.lower() if lower else name


def _read_collision_energy(value) -> np.ndarray:
    """Read an eV list; a missing scalar or an empty list means unknown energy."""
    energy = np.empty(0, dtype=np.float64) if _missing_scalar(value) else np.asarray(value, dtype=np.float64)
    if energy.ndim != 1 or not np.isfinite(energy).all() or (energy < 0).any():
        raise ValueError("Energy must be a finite nonnegative 1-D sequence in eV.")
    return energy


def _metadata_feature_names(config: dict) -> list[str]:
    """Describe the condition-feature order used by spectrum batches."""
    names = ["precursor_mz_scaled", "adduct_unknown"]
    names.extend(f"adduct_{name}" for name, _ in sorted(config["adduct_to_id"].items(), key=lambda item: item[1]))
    names.extend([
        "ion_mode_unknown", "ion_mode_positive", "ion_mode_negative",
        "energy_mean_scaled", "energy_min_scaled", "energy_max_scaled",
        "energy_count_scaled", "energy_missing",
    ])
    if config["include_peak_count"]:
        names.append("peak_count_log1p")
    return names


def _spectrum_config_signature(config: dict) -> str:
    """Identify the complete feature configuration carried by model inputs."""
    content = json.dumps(config, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def _spectrum_issue(row: dict, field: str, message: str, *, warning: bool = False) -> dict:
    """Record a row-level issue without copying its peak or fingerprint arrays."""
    return {
        "path": row.get("path"),
        "file_position": row.get("file_position"),
        "row_index": row.get("row_index"),
        "canonicalize_inchikey14": row.get("canonicalize_inchikey14"),
        "field": field,
        "issue_code": "unknown_category" if warning else "invalid_value",
        "severity": "warning" if warning else "error",
        "action": "use_unknown" if warning else "skip_spectrum",
        "message": message,
    }


def _validate_spectrum_metadata_config(config: dict) -> dict:
    """Validate the peak, condition and Fourier settings and return the adduct map."""
    if not isinstance(config, dict):
        raise TypeError("config must be a dictionary returned by fit_feature_config.")
    version = config.get("feature_version")
    if isinstance(version, bool) or not isinstance(version, Integral) or version != 4:
        raise ValueError("Feature configuration version 4 is required; regenerate config and prepared, then recreate the model without base-peak features.")
    missing = _SPECTRUM_CONFIG_FIELDS - config.keys()
    if missing:
        raise KeyError(f"Missing feature configuration fields: {sorted(missing)}")
    unexpected = config.keys() - _SPECTRUM_CONFIG_FIELDS
    if unexpected:
        raise ValueError(f"Unexpected feature configuration fields: {sorted(unexpected, key=str)}. Regenerate with fit_feature_config.")
    adduct_map = config["adduct_to_id"]
    if not isinstance(adduct_map, dict):
        raise ValueError("adduct_to_id must be a dictionary.")
    if any(
        not isinstance(name, str) or not name or name != name.strip()
        for name in adduct_map
    ):
        raise ValueError("Adduct labels must be nonempty, whitespace-trimmed strings.")
    ids = list(adduct_map.values())
    if (
        any(isinstance(i, bool) or not isinstance(i, Integral) for i in ids)
        or sorted(ids) != list(range(1, len(ids) + 1))
    ):
        raise ValueError("Adduct IDs must be consecutive integers starting at 1.")

    for name in ("precursor_scale", "energy_scale", "energy_count_scale", "fourier_min_period", "fourier_max_period"):
        value = config[name]
        if (
            isinstance(value, bool) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0
        ):
            raise ValueError(f"{name} must be a finite positive real number.")
    for name in ("max_peaks", "fingerprint_size", "fourier_num_periods", "metadata_dim"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if config["fingerprint_size"] != 2048:
        raise ValueError("This pipeline requires 2048-bit Morgan fingerprints.")
    if config["fourier_min_period"] > config["fourier_max_period"]:
        raise ValueError("fourier_min_period must not exceed fourier_max_period.")
    if not isinstance(config["include_peak_count"], bool):
        raise ValueError("include_peak_count must be a boolean.")
    names = _metadata_feature_names(config)
    if config["metadata_dim"] != len(names):
        raise ValueError("metadata_dim must agree with the metadata configuration.")
    if config["metadata_features"] != names:
        raise ValueError("metadata_features must agree with the encoded column order.")
    return adduct_map


def _encode_spectrum_metadata(
    out: np.ndarray, precursor: float, adduct, ion_mode, raw_energy, config: dict,
    *, peak_count: int = 0,
) -> None:
    """Write scaled precursor, adduct, ion mode, and eV features to a zeroed row."""
    adduct_map = config["adduct_to_id"]
    mode_start = 1 + len(adduct_map) + 1
    adduct_name = _category_name(adduct)
    mode_name = _category_name(ion_mode, lower=True)
    out[0] = precursor / config["precursor_scale"]
    out[1 + adduct_map.get(adduct_name, 0)] = 1
    out[mode_start + {"positive": 1, "negative": 2}.get(mode_name, 0)] = 1

    energy = _read_collision_energy(raw_energy)
    energy_start = mode_start + 3
    if energy.size:
        out[energy_start:energy_start + 5] = (
            energy.mean() / config["energy_scale"],
            energy.min() / config["energy_scale"],
            energy.max() / config["energy_scale"],
            energy.size / config["energy_count_scale"],
            0,
        )
    else:
        out[energy_start + 4] = 1

    if config["include_peak_count"]:
        out[-1] = np.log1p(peak_count)


def _inspect_spectrum(row: dict, config: dict) -> tuple[dict | None, list[dict]]:
    """Validate independent fields, collecting all detected issues for one row."""
    issues = []

    def check(field, operation):
        try:
            return operation()
        except (KeyError, TypeError, ValueError, FloatingPointError, OverflowError) as exc:
            issues.append(_spectrum_issue(row, field, f"{type(exc).__name__}: {exc}"))
            return None

    def read_mz():
        values = np.asarray(row["ms2_mzs"], dtype=np.float64)
        if values.ndim != 1 or not values.size or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Fragment m/z must be a nonempty finite positive 1-D array.")
        if (values > np.finfo(np.float32).max).any():
            raise ValueError("Fragment m/z cannot be represented as float32.")
        return values

    def read_intensity():
        values = np.asarray(row["ms2_normalized_intensities"], dtype=np.float64)
        if (
            values.ndim != 1 or not values.size or not np.isfinite(values).all()
            or (values < 0).any() or (values > 1 + 1e-6).any()
        ):
            raise ValueError("Normalized intensities must be a nonempty finite 1-D array in [0, 1].")
        if not (values > 0).any():
            raise ValueError("Expected at least one positive-intensity peak.")
        return values

    def read_precursor():
        value = float(row["precursor_mz"])
        if not np.isfinite(value) or value <= 0 or value > np.finfo(np.float32).max:
            raise ValueError("precursor_mz must be positive, finite, and representable as float32.")
        return value

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        mz = check("ms2_mzs", read_mz)
        intensity = check("ms2_normalized_intensities", read_intensity)
        if mz is not None and intensity is not None and len(mz) != len(intensity):
            issues.append(_spectrum_issue(row, "peaks", "m/z and intensity arrays must have equal lengths."))
        precursor = check("precursor_mz", read_precursor)
        adduct = check("adduct", lambda: _category_name(row["adduct"]))
        mode = check("ionization_mode", lambda: _category_name(row["ionization_mode"], lower=True))
        check("collision_energy_ev", lambda: _read_collision_energy(row["collision_energy_ev"]))

        for field, value, vocabulary in (
            ("adduct", adduct, config["adduct_to_id"]),
            ("ionization_mode", mode, {"positive", "negative"}),
        ):
            if value and value not in vocabulary:
                issues.append(_spectrum_issue(
                    row, field, f"Unseen category {value[:100]!r}; using the unknown slot.", warning=True,
                ))

        if any(issue["severity"] == "error" for issue in issues):
            return None, issues

        metadata = np.zeros(len(_metadata_feature_names(config)), dtype=np.float32)

        def encode_metadata():
            _encode_spectrum_metadata(
                metadata, precursor, adduct, mode, row["collision_energy_ev"], config,
                peak_count=len(mz),
            )
            if not np.isfinite(metadata).all():
                raise ValueError("Encoded metadata contain a nonfinite value.")

        check("metadata", encode_metadata)
        if any(issue["severity"] == "error" for issue in issues):
            return None, issues

    prepared = dict(row)
    prepared.update(ms2_mzs=mz, ms2_normalized_intensities=intensity,
                    precursor_mz=precursor, encoded_metadata=metadata)
    return prepared, issues


def _collate_submission_spectra(df_batch: pd.DataFrame, config: dict) -> dict:
    """Check a DataFrame batch and retain the training-time peak/metadata rules.

    Returns CPU float32 peaks, metadata and precursor_mz, plus a bool padding
    mask. row_positions contains accepted zero-based positions within this
    batch, independent of duplicate input index labels. df_issues includes
    every detected row issue; warning-only unknown categories remain usable.
    Original peak count enters metadata, before the strongest-peak cap.
    """
    _validate_spectrum_metadata_config(config)
    if not isinstance(df_batch, pd.DataFrame):
        raise TypeError("df_batch must be a pandas DataFrame.")
    if not df_batch.columns.is_unique:
        raise ValueError("Spectrum column names must be unique.")
    missing = [name for name in _SPECTRUM_INPUT_COLUMNS if name not in df_batch]
    if missing:
        raise KeyError(f"Missing spectrum columns: {missing}")
    accepted, peak_lists, issues = [], [], []
    columns = list(_SPECTRUM_INPUT_COLUMNS)
    rows = df_batch[columns].itertuples(index=False, name=None)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for position, values in enumerate(rows):
            row = dict(zip(columns, values))
            row.update(row_index=df_batch.index[position], file_position=position)
            prepared, detected = _inspect_spectrum(row, config)
            issues.extend(detected)
            if prepared is None:
                continue
            try:
                mz = prepared["ms2_mzs"]
                intensity = prepared["ms2_normalized_intensities"]
                precursor = prepared["precursor_mz"]
                maximum = intensity.max()
                if len(mz) > config["max_peaks"]:
                    strongest = np.argsort(-intensity, kind="stable")[:config["max_peaks"]]
                    keep = np.sort(strongest)
                    mz, intensity = mz[keep], intensity[keep]
                order = np.argsort(mz, kind="stable")
                mz = mz[order]
                encoded_peaks = np.column_stack((
                    mz, np.sqrt(intensity[order] / maximum), precursor - mz,
                )).astype(np.float32)
                if not np.isfinite(encoded_peaks).all():
                    raise ValueError("Encoded peaks contain a nonfinite value.")
            except (KeyError, TypeError, ValueError, FloatingPointError, OverflowError) as exc:
                issues.append(_spectrum_issue(row, "peaks", f"{type(exc).__name__}: {exc}"))
                continue
            peak_lists.append(encoded_peaks)
            accepted.append(prepared)

    batch_size = len(accepted)
    length = max(map(len, peak_lists), default=0)
    peaks = np.zeros((batch_size, length, 3), dtype=np.float32)
    mask = np.ones((batch_size, length + 1), dtype=bool)
    for position, values in enumerate(peak_lists):
        peaks[position, :len(values)] = values
        mask[position, :len(values) + 1] = False
    metadata = (np.stack([row["encoded_metadata"] for row in accepted]) if accepted else
                np.empty((0, config["metadata_dim"]), dtype=np.float32))
    positions = [row["file_position"] for row in accepted]
    return {
        "peaks": torch.from_numpy(peaks), "metadata": torch.from_numpy(metadata),
        "padding_mask": torch.from_numpy(mask), "targets": None,
        "precursor_mz": torch.tensor([row["precursor_mz"] for row in accepted], dtype=torch.float32),
        "row_positions": positions, "file_positions": positions.copy(),
        "row_indices": [row["row_index"] for row in accepted],
        "df_issues": pd.DataFrame(issues, columns=_SPECTRUM_ISSUE_COLUMNS),
        "feature_config_signature": _spectrum_config_signature(config),
    }



class _SubmissionMassEncoding(nn.Module):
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


class _SubmissionFourierEncoder(nn.Module):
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
        self.fourier = _SubmissionMassEncoding(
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


class _SubmissionTransformer(nn.Module):
    """Inference-only copy of the feature-v4 384-wide six-layer Transformer.

    State names, tensor shapes, activation, layer norms and attention match the
    trained SpectrumTransformer. The learned ranking temperature is loaded as
    part of the state but never rescales fingerprint logits during inference.
    """

    def __init__(
        self, config: dict, *, dropout: float = 0.1,
        ranking_temperature: float = 10.0,
    ):
        super().__init__()
        _validate_spectrum_metadata_config(config)
        if (
            isinstance(dropout, bool) or not isinstance(dropout, Real)
            or not math.isfinite(dropout) or not 0 <= dropout < 1
        ):
            raise ValueError("dropout must be a finite real number in [0, 1).")
        if (
            isinstance(ranking_temperature, bool) or not isinstance(ranking_temperature, Real)
            or not math.isfinite(ranking_temperature) or ranking_temperature <= 0
        ):
            raise ValueError("ranking_temperature must be a finite positive real number.")

        self._feature_config = deepcopy(config)
        self._feature_signature = _spectrum_config_signature(config)
        self.peak_feature_dim = 4 * int(config["fourier_num_periods"]) + 1
        self.condition_feature_dim = 2 * int(config["fourier_num_periods"]) + int(config["metadata_dim"])
        self.max_peaks = int(config["max_peaks"])
        self.fingerprint_size = 2048
        self.d_model = 384
        self.nhead = 8
        self.num_layers = 6
        self.dim_feedforward = 1536
        self.dropout = float(dropout)

        self.peak_mlp = nn.Sequential(
            nn.Linear(self.peak_feature_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.condition_mlp = nn.Sequential(
            nn.Linear(self.condition_feature_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        # Construct layers separately rather than cloning identical weights.
        self.transformer = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=self.nhead,
                dim_feedforward=self.dim_feedforward,
                dropout=self.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(self.num_layers)
        ])
        self.output_norm = nn.LayerNorm(self.d_model)
        self.output_head = nn.Linear(self.d_model, self.fingerprint_size)
        self.log_temperature = nn.Parameter(
            self.output_head.bias.new_tensor(math.log(float(ranking_temperature)))
        )
        self.register_buffer("_output_bias_initialized", torch.tensor(False, dtype=torch.bool))
        # Reject values that overflow or underflow the parameter dtype.
        self.ranking_temperature

    @property
    def feature_config(self) -> dict:
        """Return an independent copy of the feature configuration."""
        return deepcopy(self._feature_config)

    @property
    def device(self) -> torch.device:
        """Return the device holding this model's projection parameters."""
        return self.peak_mlp[0].weight.device

    @property
    def dtype(self) -> torch.dtype:
        """Return the parameter dtype used for incoming floating features."""
        return self.peak_mlp[0].weight.dtype

    @property
    def ranking_temperature(self) -> torch.Tensor:
        """Return the positive learnable scalar used only by ranking loss."""
        temperature = self.log_temperature.exp()
        if not bool(torch.isfinite(temperature) & (temperature > 0)):
            raise ValueError("The learned ranking temperature must remain finite and positive.")
        return temperature

    def _prepare_inputs(self, encoded: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Validate encoded inputs and move only model features to its device."""
        if not isinstance(encoded, dict):
            raise TypeError("encoded must be a dictionary from SpectrumFourierEncoder.")
        if encoded.get("feature_config_signature", self._feature_signature) != self._feature_signature:
            raise ValueError("Encoded feature configuration does not match the model.")
        for name in ("peak_features", "condition_features", "padding_mask"):
            if name not in encoded:
                raise KeyError(f"Missing encoded field: {name!r}")
            if not isinstance(encoded[name], torch.Tensor):
                raise TypeError(f"encoded[{name!r}] must be a tensor.")

        peaks = encoded["peak_features"]
        conditions = encoded["condition_features"]
        mask = encoded["padding_mask"]
        if not peaks.is_floating_point() or not conditions.is_floating_point():
            raise TypeError("Peak and condition features must be real floating-point tensors.")
        if peaks.ndim != 3 or peaks.shape[-1] != self.peak_feature_dim:
            raise ValueError(f"peak_features must have shape (B, L, {self.peak_feature_dim}).")
        size, length, _ = peaks.shape
        if length > self.max_peaks:
            raise ValueError(f"Encoded peak length exceeds config max_peaks={self.max_peaks}.")
        if conditions.shape != (size, self.condition_feature_dim):
            raise ValueError(f"condition_features must have shape (B, {self.condition_feature_dim}).")
        if mask.dtype != torch.bool or mask.shape != (size, length + 1):
            raise ValueError("padding_mask must be bool with shape (B, L+1).")

        mask = mask.to(device=self.device)
        if mask[:, 0].any() or (mask[:, :-1] & ~mask[:, 1:]).any():
            raise ValueError("The condition position must be valid and peak padding must be trailing.")
        if size and (length == 0 or mask[:, 1:].all(dim=1).any()):
            raise ValueError("Each retained spectrum must have at least one valid peak.")

        peaks = peaks.to(device=self.device, dtype=self.dtype)
        conditions = conditions.to(device=self.device, dtype=self.dtype)
        # Clear padding before either linear layer; 0 * NaN is still NaN.
        peaks = peaks.masked_fill(mask[:, 1:].unsqueeze(-1), 0)
        if not torch.isfinite(peaks).all() or not torch.isfinite(conditions).all():
            raise ValueError("Valid peak features and condition features must be finite.")
        return peaks, conditions, mask

    def _project_tokens(
        self, peaks: torch.Tensor, conditions: torch.Tensor, mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the two MLPs and prepend the condition token to peak tokens."""
        peak_tokens = self.peak_mlp(peaks)
        # Linear biases can make padded tokens nonzero even from zero inputs.
        peak_tokens = peak_tokens.masked_fill(mask[:, 1:].unsqueeze(-1), 0)
        condition_token = self.condition_mlp(conditions).unsqueeze(1)
        return torch.cat((condition_token, peak_tokens), dim=1)

    def forward(self, encoded: dict) -> torch.Tensor:
        """Return one 2048-bit fingerprint logit vector per retained spectrum.

        Parameters
        ----------
        encoded : dict
            Output from SpectrumFourierEncoder. Required floating tensors
            are peak_features (B, L, peak_feature_dim) and condition_features
            (B, condition_feature_dim). padding_mask must be bool (B, L+1),
            with False at position zero, False for real peaks and True for
            trailing padding. Nonempty batches require at least one valid
            peak per spectrum and L <= config['max_peaks'].
            Features move to the model's device and parameter dtype without
            changing the input dictionary. targets and association fields
            are optional and ignored; they remain with the caller.

        Returns
        -------
        logits : torch.Tensor
            Shape (B, 2048), on the model device, in the same row order as
            encoded. No sigmoid or threshold is applied. An empty batch
            returns shape (0, 2048) without entering attention layers.

        Raises
        ------
        KeyError
            If a required feature field is missing.
        TypeError
            If encoded or its feature tensors have unsupported types.
        ValueError
            If shapes, padding, finite values or a supplied configuration
            signature do not match this model's input contract.

        Notes
        -----
        Use model.eval() with torch.inference_mode() for output inspection.
        As with other PyTorch modules, construction alone does not select
        evaluation mode; training-mode attention uses dropout. This method
        never skips or reorders rows. Row-level issues should be inspected
        in encoded['df_issues'] before model execution.
        """
        peaks, conditions, mask = self._prepare_inputs(encoded)
        tokens = self._project_tokens(peaks, conditions, mask)
        if tokens.shape[0]:
            for layer in self.transformer:
                tokens = layer(tokens, src_key_padding_mask=mask)
        return self.output_head(self.output_norm(tokens[:, 0]))


def _load_checkpoint(best_path, device=None):
    """Load a full project checkpoint using safe weights-only deserialization.

    Requires checkpoint version 1, feature configuration version 4, the
    SpectrumTransformer class, an intact feature signature and strict model
    state compatibility. CPU loading precedes the requested device transfer.
    None selects CUDA when available, otherwise CPU. No training is performed.
    """
    path = Path(best_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("best.pt must contain the complete project checkpoint dictionary.")
    version = checkpoint.get("checkpoint_version")
    if isinstance(version, bool) or not isinstance(version, Integral) or version != 1:
        raise ValueError("Checkpoint version 1 is required; a bare state_dict lacks the fitted feature configuration.")
    if checkpoint.get("model_class") != "SpectrumTransformer":
        raise ValueError("Checkpoint model_class must be SpectrumTransformer.")
    required = ("feature_config", "feature_config_signature", "model_state_dict")
    missing = [name for name in required if name not in checkpoint]
    if missing:
        raise KeyError(f"Missing checkpoint fields: {missing}")
    config = deepcopy(checkpoint["feature_config"])
    _validate_spectrum_metadata_config(config)
    if checkpoint["feature_config_signature"] != _spectrum_config_signature(config):
        raise ValueError("Checkpoint feature_config_signature does not match feature_config.")
    model_config = checkpoint.get("model_config", {})
    if not isinstance(model_config, Mapping) or set(model_config) - {"dropout", "ranking_temperature"}:
        raise ValueError("Unsupported checkpoint model_config.")
    state = checkpoint["model_state_dict"]
    if not isinstance(state, Mapping):
        raise TypeError("model_state_dict must be a parameter mapping.")
    selected_device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this Python environment.")
    with torch.random.fork_rng(devices=[]):
        model = _SubmissionTransformer(config, **dict(model_config))
    model.load_state_dict(state, strict=True)
    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Checkpoint contains nonfinite values in {name!r}.")
    encoder = _SubmissionFourierEncoder(config)
    model.to(selected_device).eval()
    encoder.to(selected_device).eval()
    return model, encoder, config


@lru_cache(maxsize=1)
def _adduct_shifts():
    """Return mass changes using the training RDKit version's frozen values.

    These neutral-atom, most-common-isotope masses (Da) are the exact float
    values returned by RDKit 2026.03.3 GetMostCommonIsotopeMass. Keep their
    precision and the arithmetic below unchanged so mass windows match the
    original inference implementation without requiring RDKit at runtime.
    """
    masses = {
        "H": 1.007825032,
        "C": 12.0,
        "N": 14.003074,
        "O": 15.99491462,
        "Na": 22.98976928,
        "K": 38.96370668,
        "Cl": 34.96885268,
    }
    hydrogen = masses["H"]
    water = 2 * hydrogen + masses["O"]
    formic_acid = masses["C"] + 2 * hydrogen + 2 * masses["O"]
    return {
        "[M+H]+": (hydrogen, 1),
        "[M+NH4]+": (masses["N"] + 4 * hydrogen, 1),
        "[M-H2O+H]+": (-water + hydrogen, 1),
        "[M-2H2O+H]+": (-2 * water + hydrogen, 1),
        "[M+Na]+": (masses["Na"], 1),
        "[M+K]+": (masses["K"], 1),
        "[M-H]-": (-hydrogen, -1),
        "[M-H2O-H]-": (-water - hydrogen, -1),
        "[M+CH2O2-H]-": (formic_acid - hydrogen, -1),
        "[M+Cl]-": (masses["Cl"], -1),
    }


def _neutral_mass(precursor_mz, adduct):
    """Infer neutral mass from original float64 m/z, including electron mass."""
    if isinstance(precursor_mz, (bool, np.bool_)) or not isinstance(precursor_mz, Real):
        raise ValueError("precursor_mz must be a finite positive real number.")
    mz = float(precursor_mz)
    if not math.isfinite(mz) or mz <= 0:
        raise ValueError("precursor_mz must be a finite positive real number.")
    if not isinstance(adduct, str) or adduct not in _adduct_shifts():
        raise ValueError(f"Unsupported submission adduct: {adduct!r}.")
    delta, charge = _adduct_shifts()[adduct]
    mass = (mz - delta) + charge * 0.000548579909065
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError("Inferred neutral mass must be finite and positive.")
    return mass


# Kept standalone; parity tests compare this kernel with spectrum_similarity.
_SIMILARITY_MODE_ALIASES = {
    "positive": "positive", "pos": "positive", "+": "positive",
    "negative": "negative", "neg": "negative", "-": "negative",
}

def _similarity_positive_number(value, name, *, allow_zero=False):
    """Check real scalar inputs without silently accepting boolean flags."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number.")
    value = float(value)
    if not np.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}.")
    return value

def _similarity_condition(row):
    """Read cleaned adduct text and normalize common polarity spellings."""
    mode = row["ionization_mode"]
    mode = _SIMILARITY_MODE_ALIASES.get(mode.strip().lower()) if isinstance(mode, str) else None
    if mode is None:
        raise ValueError("ionization_mode must identify positive or negative mode.")
    adduct = row["adduct"]
    if not isinstance(adduct, str):
        raise ValueError("adduct must be a nonempty cleaned string.")
    adduct = re.sub(r"\s+", "", adduct.replace("\u2212", "-"))
    if re.fullmatch(r"\[[^\[\]]+\]\d*[+-]", adduct) is None:
        raise ValueError("adduct must use bracketed notation, such as [M+H]+.")
    if (adduct.endswith("+") and mode != "positive") or (
        adduct.endswith("-") and mode != "negative"
    ):
        raise ValueError("adduct charge sign conflicts with ionization_mode.")
    return adduct, mode

def _prepare_similarity_spectrum(row, *, precursor_exclusion_da, relative_intensity_floor, max_peaks):
    """Validate and prepare a private peak copy for similarity calculations."""
    try:
        mz = np.asarray(row["ms2_mzs"], dtype=np.float64).copy()
        intensity = np.asarray(row["ms2_normalized_intensities"], dtype=np.float64).copy()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Peak arrays must contain numeric values.") from exc
    if mz.ndim != 1 or intensity.ndim != 1 or len(mz) != len(intensity) or not len(mz):
        raise ValueError("Peak arrays must be nonempty, one-dimensional and equally long.")
    if not np.isfinite(mz).all() or not np.isfinite(intensity).all():
        raise ValueError("Peak arrays contain NaN or infinite values.")
    if np.any(mz <= 0) or np.any(intensity < 0) or not np.any(intensity > 0):
        raise ValueError("Peak m/z must be positive; intensities must be nonnegative with a positive peak.")

    counts = {"input_peaks": len(mz)}
    keep = intensity > 0
    counts["zero_intensity_removed"] = int((~keep).sum())
    mz, intensity = mz[keep], intensity[keep]
    # Scale first so even very large finite intensity values cannot overflow sums.
    intensity = intensity / intensity.max()
    order = np.argsort(mz, kind="stable")
    mz, intensity = mz[order], intensity[order]
    unique_mz, starts = np.unique(mz, return_index=True)
    counts["duplicate_peaks_merged"] = len(mz) - len(unique_mz)
    intensity = np.add.reduceat(intensity, starts)
    mz = unique_mz

    counts["precursor_region_removed"] = 0
    if precursor_exclusion_da is not None:
        precursor = _similarity_positive_number(row["precursor_mz"], "precursor_mz")
        keep = mz < precursor - precursor_exclusion_da
        counts["precursor_region_removed"] = int((~keep).sum())
        mz, intensity = mz[keep], intensity[keep]
    if not len(mz):
        raise ValueError("No positive peaks remain after precursor-region removal.")
    if not np.any(intensity > 0):
        raise ValueError("All remaining intensities underflowed during scaling; no usable peaks remain.")

    keep = intensity >= relative_intensity_floor * intensity.max()
    counts["weak_peaks_removed"] = int((~keep).sum())
    mz, intensity = mz[keep], intensity[keep]
    counts["excess_peaks_removed"] = 0
    if max_peaks is not None and len(mz) > max_peaks:
        # Tied intensities retain lower m/z first; then restore ascending m/z.
        selected = np.sort(np.argsort(-intensity, kind="stable")[:max_peaks])
        counts["excess_peaks_removed"] = len(mz) - max_peaks
        mz, intensity = mz[selected], intensity[selected]
    p = intensity / intensity.sum()
    # Extremely small positive floats may underflow during normalization.
    positive = p > 0
    counts["underflow_peaks_removed"] = int((~positive).sum())
    mz, p = mz[positive], p[positive]
    p = p / p.sum()
    entropy = -float(np.dot(p, np.log(p)))
    power = 0.25 + 0.25 * entropy if entropy < 3.0 else 1.0
    weighted = p ** power
    weighted /= weighted.sum()
    counts["output_peaks"] = len(mz)
    return {"mz": mz, "p": p, "weighted": weighted, "counts": counts}

def _similarity_assignment(weights, allowed):
    """Maximize the total allowed contribution without reusing either peak."""
    from scipy.optimize import linear_sum_assignment

    rows, columns = linear_sum_assignment(np.where(allowed, weights, 0.0), maximize=True)
    keep = allowed[rows, columns] & (weights[rows, columns] > 0)
    rows, columns = rows[keep], columns[keep]
    score = float(np.clip(weights[rows, columns].sum(), 0.0, 1.0))
    return score, rows, columns

def _compare_similarity_spectra(query, reference, tolerance):
    """Score both methods with unmatched peaks retained in their denominators."""
    # One floating-point ULP admits a boundary expressed as mz + tolerance.
    if tolerance == 0:
        allowed = query["mz"][:, None] == reference["mz"][None, :]
    else:
        allowed = (
            reference["mz"][None, :] >= np.nextafter(query["mz"][:, None] - tolerance, -np.inf)
        ) & (
            reference["mz"][None, :] <= np.nextafter(query["mz"][:, None] + tolerance, np.inf)
        )
    p, q = query["weighted"][:, None], reference["weighted"][None, :]
    total = p + q
    contributions = 0.5 * (total * np.log2(total) - p * np.log2(p) - q * np.log2(q))
    entropy = _similarity_assignment(contributions, allowed)
    cosine = _similarity_assignment(np.sqrt(query["p"][:, None] * reference["p"][None, :]), allowed)
    return {"entropy": entropy, "cosine": cosine}

class _CandidateIndex:
    """Search mass-sorted candidates and unpack only matching fingerprints."""

    def __init__(self, frame):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("df_candidate must be a pandas DataFrame.")
        if not frame.columns.is_unique:
            raise ValueError("Candidate column names must be unique.")
        required = ("canonicalize_smiles", "canonicalize_inchikey14", "canonicalize_exact_mass", "fingerprint")
        missing = [name for name in required if name not in frame]
        if missing:
            raise KeyError(f"Missing candidate columns: {missing}")
        checks = {
            "canonicalize_smiles": lambda value: isinstance(value, str) and bool(value.strip()) and not any(mark in value for mark in ";\r\n"),
            "canonicalize_inchikey14": lambda value: isinstance(value, str) and re.fullmatch(r"[A-Z]{14}", value) is not None,
            "fingerprint": lambda value: isinstance(value, bytes) and len(value) == 256,
            "canonicalize_exact_mass": lambda value: isinstance(value, Real) and not isinstance(value, (bool, np.bool_)),
        }
        for name, check in checks.items():
            invalid = np.flatnonzero(~frame[name].map(check).to_numpy(dtype=bool))
            if invalid.size:
                raise ValueError(f"Invalid candidate {name}; row positions: {invalid[:10].tolist()}.")
        self.masses = frame["canonicalize_exact_mass"].to_numpy(dtype=np.float64, copy=True)
        if not np.isfinite(self.masses).all() or (self.masses <= 0).any():
            raise ValueError("Candidate exact masses must be finite and positive.")
        config = frame.attrs.get("fingerprint_config")
        expected = {"radius": 2, "fp_size": 2048, "include_chirality": False, "count_simulation": False,
                    "bitorder": "big", "storage": "packed_bytes", "packed_size_bytes": 256,
                    "fingerprint_type": "Morgan", "rdkit_version": "2026.03.3"}
        if config is not None and (not isinstance(config, Mapping) or any(config.get(k) != v for k, v in expected.items())):
            raise ValueError("Candidate fingerprint_config is incompatible with this model.")
        self.config_verified = config is not None
        self.smiles = frame["canonicalize_smiles"].to_numpy(dtype=object, copy=True)
        self.keys = frame["canonicalize_inchikey14"].to_numpy(dtype=object, copy=True)
        self.packed = frame["fingerprint"].to_numpy(dtype=object, copy=True)
        self.order = np.argsort(self.masses, kind="stable")
        self.sorted_masses = self.masses[self.order]

    def _mass_positions(self, query_mass, ppm):
        if isinstance(ppm, (bool, np.bool_)) or not isinstance(ppm, Real) or not math.isfinite(ppm) or not 0 < ppm < 1e6:
            raise ValueError("mass_tolerance_ppm must be finite and between 0 and 1e6.")
        values = np.asarray(query_mass)
        if values.dtype.kind not in "fiu" or values.ndim > 1 or not values.size:
            raise ValueError("Query mass must be a positive scalar or one-dimensional mass list.")
        values = values.astype(np.float64, copy=False).reshape(-1)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Query masses must be finite and positive.")
        matches = []
        for mass in np.unique(values):
            radius = mass * ppm * 1e-6
            lower = np.nextafter(mass - radius, -np.inf)
            upper = np.nextafter(mass + radius, np.inf)
            left = np.searchsorted(self.sorted_masses, lower, side="left")
            right = np.searchsorted(self.sorted_masses, upper, side="right")
            matches.append(self.order[left:right])
        return matches[0] if len(matches) == 1 else np.unique(np.concatenate(matches))

    def _score_positions(self, logits, positions):
        """Return all matched variants before any structure-key reduction."""
        logits = np.asarray(logits, dtype=np.float64)
        if logits.shape != (2048,) or not np.isfinite(logits).all():
            raise ValueError("Mean logits must be a finite vector with shape (2048,).")
        results = []
        # Bound the temporary dense float64 matrix to at most 16 MiB.
        for start in range(0, len(positions), 1024):
            selected = positions[start:start + 1024]
            packed = np.frombuffer(b"".join(self.packed[selected]), dtype=np.uint8).reshape(-1, 256)
            fingerprints = np.unpackbits(packed, axis=1, bitorder="big")
            scores = fingerprints.astype(np.float64) @ logits
            if not np.isfinite(scores).all():
                raise ValueError("Candidate scoring produced a nonfinite value.")
            for position, score in zip(selected, scores):
                position = int(position)
                key, smiles, mass = self.keys[position], self.smiles[position], float(self.masses[position])
                result = {"key": key, "smiles": smiles, "score": float(score), "mass": mass, "position": position}
                results.append(result)
        return results

    def _rank_positions(self, logits, positions):
        return _reduce_candidate_keys(self._score_positions(logits, positions))

    def rank(self, mean_logits, query_mass, ppm, top_k=25):
        """Rank every mass match, deduplicate keys by maximum score, then cut."""
        if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, Integral) or not 1 <= top_k <= 25:
            raise ValueError("top_k must be an integer in [1, 25].")
        return self._rank_positions(mean_logits, self._mass_positions(query_mass, ppm))[:int(top_k)]


def _reduce_candidate_keys(variants):
    """Choose the best fully scored variant for each key, then order keys."""
    best = {}
    for item in variants:
        previous = best.get(item["key"])
        if previous is None or item["score"] > previous["score"] or (
            item["score"] == previous["score"]
            and (item["smiles"], item["mass"], item["position"])
            < (previous["smiles"], previous["mass"], previous["position"])
        ):
            best[item["key"]] = item
    return sorted(best.values(), key=lambda item: (-item["score"], item["key"], item["smiles"]))


def _validate_fusion_config(value):
    """Resolve explicit manual weights; there are no fitted fusion parameters."""
    if not isinstance(value, Mapping):
        raise TypeError("fusion_config must be a mapping of manual fusion settings.")
    defaults = {
        "transformer_weight": 1.0, "score_method": "entropy",
        "fragment_tolerance_da": 0.02, "precursor_exclusion_da": 1.6,
        "relative_intensity_floor": 0.001, "max_peaks": 127,
        "min_matched_peaks": 3, "min_similarity": 0.0,
        "min_query_coverage": 0.0, "min_reference_coverage": 0.0,
    }
    unknown = set(value) - set(defaults) - {"similarity_weight"}
    if unknown:
        raise ValueError(f"Unknown fusion settings: {sorted(unknown)}.")
    if "similarity_weight" not in value:
        raise ValueError("Set similarity_weight explicitly; no calibrated default is available.")
    config = {**defaults, **value}
    for name in ("transformer_weight", "similarity_weight", "fragment_tolerance_da",
                 "relative_intensity_floor", "min_similarity", "min_query_coverage", "min_reference_coverage"):
        config[name] = _similarity_positive_number(config[name], name, allow_zero=name != "transformer_weight")
    for name in ("min_similarity", "min_query_coverage", "min_reference_coverage"):
        if config[name] > 1:
            raise ValueError(f"{name} must be in [0, 1].")
    if config["relative_intensity_floor"] >= 1:
        raise ValueError("relative_intensity_floor must be in [0, 1).")
    if config["precursor_exclusion_da"] is not None:
        config["precursor_exclusion_da"] = _similarity_positive_number(
            config["precursor_exclusion_da"], "precursor_exclusion_da", allow_zero=True,
        )
    for name in ("max_peaks", "min_matched_peaks"):
        val = config[name]
        if val is None and name == "max_peaks":
            continue
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, Integral) or val < 1:
            raise ValueError(f"{name} must be a positive integer" + (" or None." if name == "max_peaks" else "."))
        config[name] = int(val)
    if config["score_method"] not in ("entropy", "cosine"):
        raise ValueError("score_method must be 'entropy' or 'cosine'.")
    return config


def _fusion_issue(issues, code, message, *, reference_position=None, query_position=None, molecule_id=None):
    """Record optional spectral-evidence failures without dropping model logits."""
    issues.append({
        "issue_code": code, "message": str(message), "severity": "warning",
        "action": "skip_reference" if reference_position is not None else "use_transformer_only_for_spectrum",
        "reference_row_position": reference_position, "row_position": query_position,
        "molecule_id": molecule_id,
    })


class _ReferenceIndex:
    """Index labels once and prepare only mass-matched reference peak arrays."""

    def __init__(self, frame, config, issues):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("df_reference must be a pandas DataFrame.")
        if not frame.columns.is_unique:
            raise ValueError("Reference column names must be unique.")
        required = {"canonicalize_inchikey14", "canonicalize_exact_mass", "fingerprint",
                    "adduct", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities"}
        if config["precursor_exclusion_da"] is not None:
            required.add("precursor_mz")
        if required.difference(frame.columns):
            raise KeyError(f"Missing reference columns: {sorted(required.difference(frame.columns))}.")
        expected = {"radius": 2, "fp_size": 2048, "include_chirality": False, "count_simulation": False,
                    "bitorder": "big", "storage": "packed_bytes", "packed_size_bytes": 256,
                    "fingerprint_type": "Morgan", "rdkit_version": "2026.03.3"}
        metadata = frame.attrs.get("fingerprint_config")
        if metadata is not None and (not isinstance(metadata, Mapping) or any(metadata.get(k) != v for k, v in expected.items())):
            raise ValueError("Reference fingerprint_config is incompatible with candidates/model.")
        self.config_verified = metadata is not None
        self.frame, self.config, self.issues = frame, config, issues
        self.keys = frame["canonicalize_inchikey14"].to_numpy(dtype=object, copy=False)
        self.packed = frame["fingerprint"].to_numpy(dtype=object, copy=False)

        def valid_mass(value):
            if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
                return False
            try:
                number = float(value)
                return math.isfinite(number) and number > 0
            except (TypeError, ValueError, OverflowError):
                return False

        checks = {
            "canonicalize_inchikey14": lambda x: isinstance(x, str) and re.fullmatch(r"[A-Z]{14}", x) is not None,
            "fingerprint": lambda x: isinstance(x, bytes) and len(x) == 256,
            "canonicalize_exact_mass": valid_mass,
        }
        valid = np.ones(len(frame), dtype=bool)
        for name, check in checks.items():
            bad = ~frame[name].map(check).to_numpy(dtype=bool)
            valid &= ~bad
            for position in np.flatnonzero(bad):
                _fusion_issue(issues, "invalid_reference_label", f"Invalid reference {name}.", reference_position=int(position))
        self.masses = np.full(len(frame), np.nan, dtype=np.float64)
        self.masses[valid] = frame.loc[valid, "canonicalize_exact_mass"].to_numpy(dtype=np.float64)
        positions = np.flatnonzero(valid)
        self.order = positions[np.argsort(self.masses[positions], kind="stable")]
        self.sorted_masses = self.masses[self.order]
        self.cache = OrderedDict()
        self.failed_positions = set()
        self.summary = {"input_reference_rows": len(frame), "invalid_reference_label_rows": int((~valid).sum()),
                        "invalid_reference_spectrum_rows": 0, "reference_preparation_calls": 0,
                        "reference_config_verified": self.config_verified, "peak_cache_limit": 4096}

    def _prepare(self, position):
        if position in self.failed_positions:
            return None
        if position in self.cache:
            self.cache.move_to_end(position)
            return self.cache[position]
        row = self.frame.iloc[position]
        try:
            condition = _similarity_condition(row)
            prepared = _prepare_similarity_spectrum(row, **{
                k: self.config[k] for k in ("precursor_exclusion_da", "relative_intensity_floor", "max_peaks")
            })
        except (KeyError, TypeError, ValueError, OverflowError, FloatingPointError) as exc:
            _fusion_issue(self.issues, "invalid_reference_spectrum", exc, reference_position=position)
            self.failed_positions.add(position)
            self.summary["invalid_reference_spectrum_rows"] += 1
            return None
        self.summary["reference_preparation_calls"] += 1
        # Identical prepared signals give identical scores; CE is not a weight.
        signature = (condition, prepared["mz"].tobytes(), prepared["p"].tobytes())
        result = (condition, prepared, signature)
        self.cache[position] = result
        if len(self.cache) > 4096:
            self.cache.popitem(last=False)
        return result

    def evidence(self, candidates, variants, query_rows, query_masses, molecule_id, ppm):
        """Average best qualified matches over every original query spectrum."""
        options = {k: self.config[k] for k in ("precursor_exclusion_da", "relative_intensity_floor", "max_peaks")}
        queries = []
        for query_position, row in query_rows:
            try:
                queries.append((_similarity_condition(row), _prepare_similarity_spectrum(row, **options)))
            except (KeyError, TypeError, ValueError, OverflowError, FloatingPointError) as exc:
                _fusion_issue(self.issues, "query_similarity_unavailable", exc,
                              query_position=query_position, molecule_id=molecule_id)
                queries.append(None)
        grouped = {}
        for item in variants:
            position = item["position"]
            identity = (item["key"], candidates.packed[position], item["mass"])
            grouped.setdefault(identity, {"positions": [], "references": [], "signatures": set()})["positions"].append(position)
        matched_refs = _CandidateIndex._mass_positions(self, query_masses, ppm)
        for position in sorted(matched_refs.tolist()):
            identity = (self.keys[position], self.packed[position], float(self.masses[position]))
            group = grouped.get(identity)
            if group is None:
                continue
            result = self._prepare(position)
            if result is None:
                continue
            condition, prepared, signature = result
            if signature not in group["signatures"]:
                group["signatures"].add(signature)
                group["references"].append((position, condition, prepared))

        evidence = {}
        for identity, group in grouped.items():
            mass = identity[2]
            best_matches = []
            comparable_queries = 0
            used_references = set()
            for number, query in enumerate(queries):
                if query is None:
                    continue
                query_mass = query_masses[number]
                radius = query_mass * ppm * 1e-6
                if not np.nextafter(query_mass - radius, -np.inf) <= mass <= np.nextafter(query_mass + radius, np.inf):
                    continue
                condition, prepared = query
                references = [r for r in group["references"] if r[1] == condition]
                if not references:
                    continue
                comparable_queries += 1
                used_references.update(r[0] for r in references)
                best = None
                for position, _, reference in references:
                    scores = _compare_similarity_spectra(prepared, reference, self.config["fragment_tolerance_da"])
                    score, qi, ri = scores[self.config["score_method"]]
                    qcov = float(prepared["p"][qi].sum())
                    rcov = float(reference["p"][ri].sum())
                    if (len(qi) < self.config["min_matched_peaks"] or score < self.config["min_similarity"]
                            or qcov < self.config["min_query_coverage"] or rcov < self.config["min_reference_coverage"]):
                        continue
                    entry = {"query_row_position": query_rows[number][0], "reference_row_position": position,
                             "similarity": score, "entropy_similarity": scores["entropy"][0],
                             "cosine_similarity": scores["cosine"][0], "matched_peaks": len(qi),
                             "query_coverage": qcov, "reference_coverage": rcov}
                    if best is None or (-score, -len(qi), position) < (-best["similarity"], -best["matched_peaks"], best["reference_row_position"]):
                        best = entry
                if best is not None:
                    best_matches.append(best)
            result = {"spectral_score": sum(x["similarity"] for x in best_matches) / len(query_rows),
                      "has_evidence": bool(best_matches), "n_supported_queries": len(best_matches),
                      "n_comparable_queries": comparable_queries, "n_reference_spectra": len(used_references),
                      "best_matches": best_matches}
            for position in group["positions"]:
                evidence[position] = result
        return evidence


def _fuse_candidate_variants(variants, evidence, config):
    """Apply manual weights to each variant before reducing duplicate keys."""
    result = []
    for variant in variants:
        data = evidence.get(variant["position"], {"spectral_score": 0.0, "has_evidence": False,
                            "n_supported_queries": 0, "n_comparable_queries": 0,
                            "n_reference_spectra": 0, "best_matches": []})
        item = {**variant, **data, "transformer_score": variant["score"]}
        item["score"] = config["transformer_weight"] * variant["score"] + config["similarity_weight"] * data["spectral_score"]
        if not math.isfinite(item["score"]):
            raise ValueError("Fusion produced a nonfinite score; reduce the manual weights.")
        result.append(item)
    return _reduce_candidate_keys(result)


def _filter_submission_peaks(frame, max_peaks=127):
    """Apply training peak cuts/cap before metadata, retaining short spectra."""
    result = frame.copy()
    mz_values, intensity_values = [], []
    for position, (mz, intensity, precursor) in enumerate(zip(
        frame["ms2_mzs"], frame["ms2_normalized_intensities"], frame["precursor_mz"],
    )):
        mz, intensity = np.asarray(mz, dtype=np.float64), np.asarray(intensity, dtype=np.float64)
        if (mz.ndim != 1 or intensity.ndim != 1 or len(mz) != len(intensity) or not len(mz)
                or not np.isfinite(mz).all() or not np.isfinite(intensity).all()
                or (mz <= 0).any() or (intensity < 0).any() or (intensity > 1 + 1e-6).any() or intensity.max() <= 0):
            raise ValueError(f"Invalid peak arrays before filtering at test row position {position}.")
        keep = (mz <= float(precursor) + 2.0) & (intensity >= intensity.max() * 0.001)
        if not keep.any() or intensity[keep].max() <= 0:
            raise ValueError(f"Peak filtering leaves no positive-intensity peaks at test row position {position}.")
        selected = np.flatnonzero(keep)
        if len(selected) > max_peaks:
            strongest = np.argsort(-intensity[selected], kind="stable")[:max_peaks]
            selected = np.sort(selected[strongest])
        mz_values.append(mz[selected])
        intensity_values.append(intensity[selected] / intensity[selected].max())
    result["ms2_mzs"] = pd.Series(mz_values, index=frame.index, dtype=object)
    result["ms2_normalized_intensities"] = pd.Series(intensity_values, index=frame.index, dtype=object)
    return result


def predict_submission(
    df_candidate: pd.DataFrame,
    test_path,
    checkpoint_path,
    *,
    mass_tolerance_ppm: float = 10.0,
    batch_size: int = 32,
    device=None,
    df_reference: pd.DataFrame | None = None,
    fusion_config: Mapping | None = None,
    mass_aggregation: str = "median",
    on_insufficient: str = "error",
    filter_peaks: bool = True,
    show_progress: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Predict mass-filtered, key-distinct SMILES lists for competition spectra.

    Parameters
    ----------
    df_candidate : pandas.DataFrame
        Candidate table from structure merging. Requires canonicalize_smiles,
        canonicalize_inchikey14, canonicalize_exact_mass and 256-byte packed
        Morgan fingerprints. Supplied configuration metadata is checked.
    test_path, checkpoint_path : str or pathlib.Path
        Test Parquet and complete best.pt checkpoint, respectively. The fitted
        feature configuration is loaded from the checkpoint, never refitted.
    mass_tolerance_ppm : float, default 10
        Inclusive mass window with observed query mass as the denominator.
    batch_size : int, default 32
        Number of spectra per inference batch. Logits are averaged across all
        retained spectra of each molecule, even across batch boundaries.
    device : str or torch.device or None
        None selects CUDA if available, otherwise CPU. Inference uses eval
        mode and inference_mode; no gradients, sigmoid or training-temperature
        scaling. Fusion weights, when supplied, affect candidate scores only.
    df_reference : pandas.DataFrame or None
        Cleaned official reference spectra with canonicalize_inchikey14,
        canonicalize_exact_mass, packed fingerprint and spectrum fields.
        Supply together with fusion_config to enable manual score fusion.
        References are associated by the exact (key, fingerprint, mass) tuple.
    fusion_config : mapping or None
        Requires explicit similarity_weight >= 0; transformer_weight defaults
        to 1 and must be positive. Final variant score is transformer_weight
        * fingerprint_dot_mean_logits + similarity_weight * spectral_score.
        No weights are learned or read from the Transformer checkpoint.
        spectral_score is the mean best qualified match over ALL molecule
        spectra, with absent/invalid/unqualified spectral evidence contributing
        zero. Same adduct/polarity and each individual observed-mass window
        are required, including in union mode. Defaults: score_method='entropy',
        fragment_tolerance_da=0.02, precursor_exclusion_da=1.6 (None disables),
        relative_intensity_floor=0.001, max_peaks=127, min_matched_peaks=3,
        min_similarity=0, min_query_coverage=0, min_reference_coverage=0.
        Similarity uses a separate copy of raw query peaks and its own cuts.
        All unique reference signals are compared; max-over-reference scores
        can still favor candidates having more independent reference spectra.
        similarity_weight=0 skips reference scoring; use this for a baseline.
    mass_aggregation : {'median', 'union'}, default 'median'
        Median uses one median neutral mass per molecule. Union accepts a
        candidate matching any retained spectrum's neutral-mass window.
    on_insufficient : {'error', 'allow'}, default 'error'
        Error requires 25 distinct keys for every molecule. Allow returns
        fewer answers when necessary, including '' for zero candidates, and
        records each shortfall in attrs['issues']. No repeats or out-of-window
        fillers are inserted and no mass window is widened automatically.
    filter_peaks : bool, default True
        Before Transformer encoding, remove fragments above precursor+2 Da or below 0.1% of
        the original maximum intensity, cap to the checkpoint's max_peaks,
        then renormalize. This now defaults to True. Capping occurs before peak-count metadata, matching
        the training-cleaning order. Spectra with fewer
        than five remaining peaks are retained and reported; empty spectra raise. In either
        mode the checkpoint encoding selects its strongest max_peaks peaks,
        applies the original intensity/Fourier/metadata transformations.
    show_progress, verbose : bool, default True
        Show inference/ranking progress bars and print summary counts.

    Returns
    -------
    dfresult : pandas.DataFrame
        Exactly molecule_id and smiles columns, one row per molecule in first
        test occurrence order. Up to 25 standardized SMILES separated by ';',
        highest score first. For each key, only mass-matched variants compete;
        choose the highest-scoring variant's existing canonicalize_smiles.
        Variant ties use SMILES/mass/input position; tied keys use key order.
        attrs['issues'] and attrs['molecule_diagnostics'] are record lists;
        attrs['inference_summary'] records settings and counts. When fusion is
        enabled, attrs['ranking_diagnostics'] lists top-25 component scores,
        supporting reference/query positions and match diagnostics;
        attrs['reference_summary'] reports reference checking/cache counts.
        No file is saved. Invalid references and query-similarity failures are
        recorded; query failures never remove that query's Transformer logits.

    Notes
    -----
    Uses float64 observed precursor/adduct masses including electron correction,
    independently of the float32 precursor used by the trained Fourier inputs.
    Candidate scoring starts with binary fingerprint dot mean raw logits,
    accumulated in float64. Optional manual spectral evidence is fused for
    each mass-matched variant before selecting distinct keys. Missing evidence
    never incurs a penalty and is explicitly distinguished in diagnostics.
    These are ranked predictions, not a measured MRR (test labels are unknown).
    Unsupported candidate data, checkpoint or spectrum inputs raise explicitly;
    no invalid spectrum is silently omitted from a molecule's average.
    The module can be copied/imported independently of all other tools modules.
    """
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    for name, value in (("filter_peaks", filter_peaks), ("show_progress", show_progress), ("verbose", verbose)):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean.")
    if mass_aggregation not in {"median", "union"} or on_insufficient not in {"error", "allow"}:
        raise ValueError("Choose mass_aggregation='median'/'union' and on_insufficient='error'/'allow'.")
    if (df_reference is None) != (fusion_config is None):
        raise ValueError("Supply both df_reference and fusion_config to enable fusion, or neither.")
    fusion = None if fusion_config is None else _validate_fusion_config(fusion_config)
    issues = []
    reference = None
    if fusion is not None:
        if not isinstance(df_reference, pd.DataFrame):
            raise TypeError("df_reference must be a pandas DataFrame.")
        if fusion["similarity_weight"] > 0:
            # Fail before expensive model inference if the optional dependency is absent.
            from scipy.optimize import linear_sum_assignment

            reference = _ReferenceIndex(df_reference, fusion, issues)
    index = _CandidateIndex(df_candidate)
    index._mass_positions(1., mass_tolerance_ppm)  # Validate ppm even for empty input.
    test_path = Path(test_path).expanduser()
    columns = ["molecule_id", *_SPECTRUM_INPUT_COLUMNS]
    spectra = pd.read_parquet(test_path, columns=columns)
    raw_spectra = spectra
    invalid_ids = np.flatnonzero(~spectra["molecule_id"].map(lambda value: isinstance(value, str) and bool(value.strip())).to_numpy(dtype=bool))
    if invalid_ids.size:
        raise ValueError(f"Invalid molecule_id at test positions {invalid_ids[:10].tolist()}.")
    neutral_masses = []
    for position, (mz, adduct) in enumerate(zip(spectra["precursor_mz"], spectra["adduct"])):
        try:
            neutral_masses.append(_neutral_mass(mz, adduct))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid precursor/adduct at test row position {position}: {exc}") from exc
    neutral_masses = np.asarray(neutral_masses, dtype=np.float64)
    model, encoder, config = _load_checkpoint(checkpoint_path, device=device)
    if filter_peaks:
        try:
            spectra = _filter_submission_peaks(spectra, max_peaks=config["max_peaks"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid test spectra during training-style peak filtering: {exc}") from exc
        for position in np.flatnonzero(spectra["ms2_mzs"].map(len).to_numpy() < 5):
            issues.append({"row_position": int(position), "molecule_id": spectra.iloc[position]["molecule_id"],
                           "issue_code": "fewer_than_five_peaks", "severity": "warning", "action": "keep_spectrum",
                           "message": "Fewer than five peaks remain; kept for inference rather than dropping the test spectrum."})
    molecule_ids = spectra["molecule_id"].drop_duplicates().tolist()
    molecule_to_position = {key: i for i, key in enumerate(molecule_ids)}
    sums = np.zeros((len(molecule_ids), 2048), dtype=np.float64)
    counts = np.zeros(len(molecule_ids), dtype=np.int64)
    model.eval()
    encoder.eval()
    with torch.inference_mode(), tqdm(total=len(spectra), desc="Predict spectrum logits", unit="spectrum", disable=not show_progress) as progress:
        for start in range(0, len(spectra), int(batch_size)):
            frame = spectra.iloc[start:start + int(batch_size)]
            batch = _collate_submission_spectra(frame, config)
            records = batch["df_issues"].to_dict("records")
            for record in records:
                local = int(record["file_position"])
                record["row_position"] = start + local
                record["molecule_id"] = frame.iloc[local]["molecule_id"]
                issues.append(record)
            errors = [record for record in records if record["severity"] == "error"]
            positions = np.asarray(batch["row_positions"], dtype=np.int64)
            if errors or not np.array_equal(positions, np.arange(len(frame))):
                raise ValueError(f"Invalid test spectra; refusing to omit them from the molecule average. First issues: {errors[:5]}")
            logits = model(encoder(batch)).detach().to(device="cpu", dtype=torch.float64).numpy()
            if logits.shape != (len(frame), 2048) or not np.isfinite(logits).all():
                raise ValueError("Model must return finite logits with shape (batch_size, 2048).")
            destinations = np.array([molecule_to_position[key] for key in frame["molecule_id"]], dtype=np.int64)
            np.add.at(sums, destinations, logits)
            np.add.at(counts, destinations, 1)
            progress.update(len(frame))
    rows, diagnostics, shortages, ranking_diagnostics = [], [], [], []
    mass_groups = {key: [] for key in molecule_ids}
    query_positions = {key: [] for key in molecule_ids}
    for position, (key, mass) in enumerate(zip(spectra["molecule_id"], neutral_masses)):
        mass_groups[key].append(float(mass))
        query_positions[key].append(position)
    with tqdm(total=len(molecule_ids), desc="Rank molecular candidates", unit="molecule", disable=not show_progress) as progress:
        for number, molecule_id in enumerate(molecule_ids):
            masses = np.asarray(mass_groups[molecule_id], dtype=np.float64)
            median_mass = float(np.median(masses))
            query = median_mass if mass_aggregation == "median" else masses
            matched = index._mass_positions(query, mass_tolerance_ppm)
            if fusion is None:
                ranked = index._rank_positions(sums[number] / counts[number], matched)
            else:
                variants = index._score_positions(sums[number] / counts[number], matched)
                evidence = {} if reference is None else reference.evidence(
                    index, variants, [(p, raw_spectra.iloc[p]) for p in query_positions[molecule_id]],
                    masses, molecule_id, mass_tolerance_ppm,
                )
                ranked = _fuse_candidate_variants(variants, evidence, fusion)
            selected = ranked[:25]
            if fusion is not None:
                for rank, item in enumerate(selected, 1):
                    ranking_diagnostics.append({
                        "molecule_id": molecule_id, "rank": rank, "key": item["key"], "smiles": item["smiles"],
                        "candidate_position": item["position"], "mass": item["mass"],
                        "transformer_score": item["transformer_score"], "spectral_score": item["spectral_score"],
                        "fusion_score": item["score"], "has_evidence": item["has_evidence"],
                        "n_supported_queries": item["n_supported_queries"],
                        "n_comparable_queries": item["n_comparable_queries"],
                        "n_reference_spectra": item["n_reference_spectra"], "best_matches": item["best_matches"],
                    })
            rows.append({"molecule_id": molecule_id, "smiles": ";".join(item["smiles"] for item in selected)})
            diagnostics.append({
                "molecule_id": molecule_id, "n_spectra": int(counts[number]),
                "median_neutral_mass": median_mass, "min_neutral_mass": float(masses.min()), "max_neutral_mass": float(masses.max()),
                "mass_spread_ppm": float((masses.max() - masses.min()) / median_mass * 1e6),
                "n_matching_variants": len(matched), "n_candidate_keys": len(ranked), "n_returned": len(selected),
            })
            if len(selected) < 25:
                shortages.append(molecule_id)
                issues.append({"molecule_id": molecule_id, "issue_code": "insufficient_candidates", "severity": "warning",
                               "message": f"Found {len(ranked)} distinct keys within the requested mass window; returned {len(selected)}.",
                               "action": "empty_answer" if not selected else "short_answer"})
            progress.update(1)
    if shortages and on_insufficient == "error":
        raise ValueError(f"{len(shortages)} molecules have fewer than 25 mass-matched distinct keys; examples: {shortages[:10]}. Set on_insufficient='allow' to return shorter lists without expanding the mass window.")
    result = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
    result.attrs["issues"] = issues
    result.attrs["molecule_diagnostics"] = diagnostics
    result.attrs["inference_summary"] = {
        "n_spectra": len(spectra), "n_molecules": len(result), "n_candidates": len(df_candidate),
        "molecules_below_25": len(shortages), "molecules_with_no_candidates": sum(row["n_returned"] == 0 for row in diagnostics),
        "mass_tolerance_ppm": float(mass_tolerance_ppm), "mass_aggregation": mass_aggregation,
        "filter_peaks": filter_peaks, "on_insufficient": on_insufficient,
        "candidate_config_verified": index.config_verified,
        "checkpoint_path": str(Path(checkpoint_path).expanduser().resolve()),
    }
    if fusion is not None:
        result.attrs["ranking_diagnostics"] = ranking_diagnostics
        result.attrs["reference_summary"] = (dict(reference.summary) if reference is not None else
                                             {"input_reference_rows": len(df_reference), "scoring_skipped_zero_weight": True})
        result.attrs["inference_summary"].update({"fusion_enabled": True, "fusion_config": fusion,
                                                  "fusion_weights_calibrated": False,
                                                  "similarity_query_input": "raw_spectra_before_transformer_filtering"})
    if verbose:
        summary = result.attrs["inference_summary"]
        print(f"Submission: {len(spectra):,} spectra -> {len(result):,} molecules; {len(shortages):,} below 25 candidates, {summary['molecules_with_no_candidates']:,} without candidates.")
    return result

