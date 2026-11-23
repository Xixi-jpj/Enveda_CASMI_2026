"""Build checked per-peak and condition inputs from in-memory spectrum tables."""

from collections.abc import Iterator, Sequence
import hashlib
import json
import pickle
from numbers import Integral, Real

import numpy as np
import pandas as pd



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


def fit_feature_config(
    df_train: pd.DataFrame,
    *,
    include_peak_count: bool = True,
) -> dict:
    """Configure peak and Fourier features using the training adduct vocabulary.

    Parameters
    ----------
    df_train : pandas.DataFrame
        Nonempty in-memory training table. Only the 'adduct' column is used.
        Nonempty, whitespace-trimmed string labels enter the vocabulary;
        malformed labels are excluded here and reported during input audit.
        Fingerprints and peak arrays are not inspected by this function.
    include_peak_count : bool, default True
        Append log1p of the original peak count before the batch peak cap.
        False omits this one feature. Base-peak intensity and its missing
        flag are never included, regardless of columns present in the input.

    Returns
    -------
    config : dict
        JSON-serializable version-4 peak, condition and Fourier settings.
        'adduct_to_id' maps sorted, case-sensitive training labels to IDs
        starting at 1.
        ID 0 is reserved for missing or unseen labels, including when the
        entire training column is missing. 'precursor_scale', 'energy_scale',
        and 'energy_count_scale' default to 2000, 100, and 10 respectively.
        'metadata_features' names every metadata column. 'metadata_dim' is
        len(adduct_to_id) + 11 with peak count, or + 10 without it.
        The defaults are max_peaks=127 and fingerprint_size=2048.
        Fourier settings describe 32 log-spaced periods from 0.01 to 1000;
        SpectrumFourierEncoder applies them to unscaled m/z values. Default
        outputs have 129 peak features and 64 + metadata_dim condition
        features. 'precursor_scale' only scales the additional scalar in
        metadata; it does not change Fourier periods or filter peak m/z.

    Raises
    ------
    KeyError
        If 'adduct' is missing.
    TypeError
        If df_train has an unsupported type or include_peak_count
        is not a boolean.
    ValueError
        If the training table is empty or its column names are duplicated.

    Notes
    -----
    Only the adduct vocabulary is learned from the data. Scaling constants
    are fixed. Save the returned configuration and reuse it for every training
    batch, validation, local testing, and inference. Earlier configuration
    versions must be regenerated rather than combined with version-4 batches.
    Version-3 configurations and models used different condition columns;
    recreate config, prepared data and model together instead of changing
    only a saved version number. The old include_quality_features argument
    is not supported.
    """
    if not isinstance(df_train, pd.DataFrame):
        raise TypeError("df_train must be a pandas DataFrame.")
    if not df_train.columns.is_unique:
        raise ValueError("DataFrame column names must be unique.")
    if not isinstance(include_peak_count, bool):
        raise TypeError("include_peak_count must be a boolean.")
    if "adduct" not in df_train:
        raise KeyError("Missing required columns: ['adduct']")
    if df_train.empty:
        raise ValueError("Cannot fit feature configuration on an empty training table.")
    names = sorted({
        value.strip() for value in df_train["adduct"]
        if isinstance(value, str) and value.strip()
    })
    adduct_to_id = {name: i for i, name in enumerate(names, start=1)}

    config = {
        "feature_version": 4,
        "adduct_to_id": adduct_to_id,
        "precursor_scale": 2000.0,
        "energy_scale": 100.0,
        "energy_count_scale": 10.0,
        "include_peak_count": include_peak_count,
        "max_peaks": 127,
        "fingerprint_size": 2048,
        "fourier_num_periods": 32,
        "fourier_min_period": 0.01,
        "fourier_max_period": 1000.0,
    }
    config["metadata_features"] = _metadata_feature_names(config)
    config["metadata_dim"] = len(config["metadata_features"])
    return config


def _inspect_spectrum(row: dict, config: dict, *, include_targets: bool) -> tuple[dict | None, list[dict]]:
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

    def read_target():
        value = row["fingerprint"]
        if not isinstance(value, bytes) or len(value) != 256:
            raise ValueError("fingerprint must be packed bytes of length 256 with bitorder='big'.")
        return np.unpackbits(np.frombuffer(value, dtype=np.uint8), bitorder="big")

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        mz = check("ms2_mzs", read_mz)
        intensity = check("ms2_normalized_intensities", read_intensity)
        if mz is not None and intensity is not None and len(mz) != len(intensity):
            issues.append(_spectrum_issue(row, "peaks", "m/z and intensity arrays must have equal lengths."))
        precursor = check("precursor_mz", read_precursor)
        adduct = check("adduct", lambda: _category_name(row["adduct"]))
        mode = check("ionization_mode", lambda: _category_name(row["ionization_mode"], lower=True))
        check("collision_energy_ev", lambda: _read_collision_energy(row["collision_energy_ev"]))
        fingerprint = check("fingerprint", read_target) if include_targets else None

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
    if include_targets:
        prepared["fingerprint"] = fingerprint
    return prepared, issues


def collate_spectra(
    spectra: Sequence[dict],
    config: dict,
    *,
    max_peaks: int | None = None,
    include_targets: bool | None = None,
    errors: str = "collect",
) -> dict:
    """Pad variable-length peak lists and build a Transformer batch on CPU.

    Parameters
    ----------
    spectra : sequence of dict
        Spectrum rows from an in-memory table, in the intended batch order.
        Invalid spectra are recorded and skipped as whole rows; individual
        invalid peaks are not repaired.
    config : dict
        Configuration from fit_feature_config on the training set. Only the
        metadata vocabulary, scaling constants, peak-count setting, and peak cap
        are used. No structure keys or fingerprints enter the feature tensors.
    max_peaks : int or None, default None
        Keep at most this many peaks per spectrum. Higher intensity takes
        priority; ties at the cutoff favor the original peak order. Retained
        peaks are returned in ascending m/z order. None uses config['max_peaks'],
        which defaults to 127 and reserves one additional condition position.
    include_targets : bool or None, default None
        True requires a 256-byte packed fingerprint on every retained row;
        False builds prediction inputs. None enables targets if any input row
        contains the fingerprint key. Labels are unpacked using big bit order
        for this batch only. A missing or invalid target never becomes zeros.
    errors : {'collect', 'raise'}, default 'collect'
        Collect all detected row issues in df_issues and retain valid rows.
        'raise' stops at the first invalid spectrum for debugging. Invalid
        configuration or function arguments always raise immediately.

    Returns
    -------
    batch : dict
        CPU tensors with B spectra and L retained peaks in the longest row:

        * peaks: float32 (B, L, 3). Each peak contains fragment m/z,
          sqrt(intensity / full-spectrum maximum), and signed precursor m/z
          minus fragment m/z. Padded peaks contain zeros.
        * metadata: float32 (B, metadata_dim). Columns match
          config['metadata_features']. Optional peak-count features use the
          original peak count before the top-peak cap. Base-peak intensity
          and its missing flag are never read or encoded.
        * padding_mask: bool (B, L + 1). The leading False reserves a
          precursor token for the model. True marks a padded fragment.
        * targets: float32 (B, 2048) containing binary Morgan fingerprints,
          or None for an unlabeled batch.
        * precursor_mz: float32 (B,), unscaled for the model's Fourier encoder.
        * row_indices, file_positions, structure_keys: lists aligned with B,
          used only for association, sampling, and prediction aggregation.
        * df_issues: one row per detected field issue, including file position,
          original index, field, severity, action, and message. Unseen nonempty
          categories generate warnings and use the unknown slot. Missing
          categories or energy lists use their documented
          unknown/missing encodings and are not errors.
        * feature_config_signature: identifies the vocabulary and encoding
          settings, allowing the Fourier encoder to reject mismatched inputs.

        When no valid spectra remain, peaks has shape (0, 0, 3), metadata
        (0, metadata_dim), and padding_mask (0, 1). Keep df_issues and skip
        model execution for that batch. Empty issue tables retain their schema.

    Raises
    ------
    ValueError
        If configuration or arguments are invalid, or errors='raise' and a row
        contains invalid peaks, metadata, or a malformed target. Row errors
        include row_index when available.
    """
    import torch

    _validate_spectrum_metadata_config(config)
    if errors not in {"collect", "raise"}:
        raise ValueError("errors must be 'collect' or 'raise'.")
    if include_targets is not None and not isinstance(include_targets, bool):
        raise TypeError("include_targets must be a boolean or None.")
    max_peaks = config["max_peaks"] if max_peaks is None else max_peaks
    if isinstance(max_peaks, bool) or not isinstance(max_peaks, Integral) or max_peaks < 1:
        raise ValueError("max_peaks must be a positive integer.")

    has_targets = any(isinstance(row, dict) and "fingerprint" in row for row in spectra) if include_targets is None else include_targets
    metadata_dim = len(_metadata_feature_names(config))
    accepted, peak_lists, issue_records = [], [], []

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for i, row in enumerate(spectra):
            if not isinstance(row, dict):
                issue = _spectrum_issue({"row_index": i}, "row", "Spectrum must be a dictionary.")
                if errors == "raise":
                    raise ValueError(f"Spectrum at index {i!r}: {issue['message']}")
                issue_records.append(issue)
                continue
            row = dict(row)
            row.setdefault("row_index", i)
            prepared, issues = _inspect_spectrum(row, config, include_targets=has_targets)
            issue_records.extend(issues)
            if prepared is None:
                if errors == "raise":
                    detail = "; ".join(issue["message"] for issue in issues if issue["severity"] == "error")
                    raise ValueError(f"Spectrum at index {row['row_index']!r}: {detail}")
                continue
            try:
                mz = prepared["ms2_mzs"]
                intensity = prepared["ms2_normalized_intensities"]
                precursor = prepared["precursor_mz"]
                maximum = intensity.max()

                # Use one set of indices for m/z, intensity and mass difference.
                if len(mz) > max_peaks:
                    strongest = np.argsort(-intensity, kind="stable")[:max_peaks]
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
                if errors == "raise":
                    raise ValueError(f"Spectrum at index {row['row_index']!r}: {exc}") from exc
                issue_records.append(_spectrum_issue(row, "peaks", f"{type(exc).__name__}: {exc}"))
                continue
            peak_lists.append(encoded_peaks)
            accepted.append(prepared)

    # Prepend only the mask slot; the model constructs the precursor token.
    batch_size = len(accepted)
    length = max(map(len, peak_lists), default=0)
    peaks = np.zeros((batch_size, length, 3), dtype=np.float32)
    padding_mask = np.ones((batch_size, length + 1), dtype=bool)
    for i, spectrum_peaks in enumerate(peak_lists):
        count = len(spectrum_peaks)
        peaks[i, :count] = spectrum_peaks
        padding_mask[i, :count + 1] = False

    metadata = np.stack([row["encoded_metadata"] for row in accepted]) if accepted else np.empty((0, metadata_dim), dtype=np.float32)
    targets = None
    if has_targets:
        targets = np.stack([row["fingerprint"] for row in accepted]).astype(np.float32) if accepted else np.empty((0, 2048), dtype=np.float32)

    return {
        "peaks": torch.from_numpy(peaks),
        "metadata": torch.from_numpy(metadata),
        "padding_mask": torch.from_numpy(padding_mask),
        "targets": torch.from_numpy(targets) if has_targets else None,
        "precursor_mz": torch.tensor([row["precursor_mz"] for row in accepted], dtype=torch.float32),
        "row_indices": [row["row_index"] for row in accepted],
        "file_positions": [row.get("file_position") for row in accepted],
        "structure_keys": [row.get("canonicalize_inchikey14") for row in accepted],
        "df_issues": pd.DataFrame(issue_records, columns=_SPECTRUM_ISSUE_COLUMNS),
        "feature_config_signature": _spectrum_config_signature(config),
    }


def _dataframe_source_identity(df: pd.DataFrame) -> dict:
    """Hash the retained source content without expanding labels or copying peaks.

    Column names/dtypes, index type/names, row order, index labels and every
    retained cell are covered. Serialization is transient and bounded by one
    row; it is never saved or unpickled. DataFrame attrs are excluded because
    they describe processing rather than model input. Identity checks detect
    edits to shared nested peak arrays as well as changes to scalar columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    digest = hashlib.sha256()

    def update(value):
        payload = pickle.dumps(value, protocol=5)
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)

    update((
        "spectrum_dataframe_v1", tuple(df.columns), tuple(str(dtype) for dtype in df.dtypes),
        type(df.index).__module__, type(df.index).__qualname__, tuple(df.index.names),
    ))
    for row in df.itertuples(index=True, name=None):
        update(row)
    return {"kind": "dataframe", "n_rows": len(df), "sha256": digest.hexdigest()}


def iter_dataframe_batches(
    df: pd.DataFrame,
    config: dict,
    *,
    batch_size: int = 32,
    include_targets: bool = True,
    df_index: pd.DataFrame | None = None,
    sampling: str = "all",
    seed: int = 42,
    epoch: int = 0,
) -> Iterator[dict]:
    """Build checked batches directly from an already loaded spectrum table.

    Parameters
    ----------
    df : pandas.DataFrame
        In-memory table with paired ms2_mzs/ms2_normalized_intensities,
        precursor_mz, adduct, ionization_mode and collision_energy_ev.
        A unique index is not required. The table and its peak/label arrays
        are not modified. fingerprint uses packed bytes of length 256.
    config : dict
        Feature configuration fitted on the training data.
    batch_size : int, default 32
        Maximum input rows per batch; invalid rows may reduce the output size.
    include_targets : bool, default True
        Require and validate packed bytes of length 256 in fingerprint.
        Labels are unpacked only for the current batch, using big bit order.
    df_index : pandas.DataFrame or None, default None
        Optional audited row index with unique integer file_position values
        referring to positions in the original DataFrame. Only these rows
        are visited. Structure sampling also requires the audited
        canonicalize_inchikey14 column, which must match the source rows.
    sampling : {'all', 'structure'}, default 'all'
        'all' visits selected rows in position order. 'structure' selects one row uniformly
        per canonicalize_inchikey14, then shuffles only the selected row
        positions. Missing or invalid structure keys are recorded and excluded.
        Use 'all' for a complete input audit before any structure sampling.
    seed, epoch : int, default 42, 0
        Nonnegative values defining a local reproducible sampling generator.

    Yields
    ------
    batch : dict
        Output of collate_spectra, including df_issues. row_indices preserve
        original labels, including tuples and duplicates; file_positions are
        zero-based positions in this DataFrame, not positions in a source file.
        A batch containing only invalid input still exposes its issue table.

    Notes
    -----
    Load the input table before calling this function. Iteration batches
    model inputs already in memory; it does not open or stream files.
    No random augmentation, instrument, source-library, or original-energy
    features are used.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not df.columns.is_unique:
        raise ValueError("DataFrame column names must be unique.")
    if df_index is not None and not isinstance(df_index, pd.DataFrame):
        raise TypeError("df_index must be a pandas DataFrame or None.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if not isinstance(include_targets, bool):
        raise TypeError("include_targets must be a boolean.")
    for name, value in (("seed", seed), ("epoch", epoch)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer.")
    if sampling not in {"all", "structure"}:
        raise ValueError("sampling must be 'all' or 'structure'.")
    collate_spectra([], config, include_targets=include_targets)
    columns = list(_SPECTRUM_INPUT_COLUMNS)
    if include_targets:
        columns.append("fingerprint")
    if sampling == "structure":
        columns.append("canonicalize_inchikey14")
    missing = [column for column in columns if column not in df]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    if "canonicalize_inchikey14" in df and "canonicalize_inchikey14" not in columns:
        columns.append("canonicalize_inchikey14")

    key_issues = []
    positions = range(len(df))
    if df_index is not None:
        required_index_columns = ["file_position"]
        if sampling == "structure":
            required_index_columns.append("canonicalize_inchikey14")
        missing = [column for column in required_index_columns if column not in df_index]
        if missing:
            raise KeyError(f"Missing row-index columns: {missing}")
        positions = df_index["file_position"].tolist()
        if any(
            isinstance(position, bool) or not isinstance(position, Integral)
            or position < 0 or position >= len(df) for position in positions
        ):
            raise ValueError("file_position values must be integers within the DataFrame's row range.")
        if len(set(positions)) != len(positions):
            raise ValueError("df_index contains duplicate file_position values.")
        if "canonicalize_inchikey14" in df_index:
            if "canonicalize_inchikey14" not in df:
                raise KeyError("Missing required column: canonicalize_inchikey14")
            source_keys = df.iloc[positions]["canonicalize_inchikey14"].tolist()
            audited_keys = df_index["canonicalize_inchikey14"].tolist()
            if any(
                not isinstance(source, str) or not isinstance(audited, str) or source != audited
                for source, audited in zip(source_keys, audited_keys)
            ):
                raise ValueError("Audited structure keys no longer match the source DataFrame rows.")
        positions = sorted(positions)
    if sampling == "structure":
        groups = {}
        source_keys = df["canonicalize_inchikey14"].to_numpy()
        for position in positions:
            key = source_keys[position]
            if not isinstance(key, str) or not key.strip():
                key_issues.append(_spectrum_issue(
                    {"file_position": position, "row_index": df.index[position],
                     "canonicalize_inchikey14": None},
                    "canonicalize_inchikey14", "Structure sampling requires a nonempty string key.",
                ))
                continue
            groups.setdefault(key, []).append(position)
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch)]))
        positions = [groups[key][int(rng.integers(len(groups[key])))] for key in sorted(groups)]
        rng.shuffle(positions)

    for start in range(0, len(positions), int(batch_size)):
        selected = list(positions[start:start + int(batch_size)])
        rows = []
        for position, values in zip(selected, df.iloc[selected][columns].itertuples(index=True, name=None)):
            row = dict(zip(columns, values[1:]))
            row.update(row_index=values[0], file_position=position, path=None)
            rows.append(row)
        batch = collate_spectra(rows, config, include_targets=include_targets)
        if key_issues:
            batch["df_issues"] = pd.concat([
                pd.DataFrame(key_issues, columns=_SPECTRUM_ISSUE_COLUMNS), batch["df_issues"],
            ], ignore_index=True)
            key_issues.clear()
        yield batch
    if key_issues:
        batch = collate_spectra([], config, include_targets=include_targets)
        batch["df_issues"] = pd.DataFrame(key_issues, columns=_SPECTRUM_ISSUE_COLUMNS)
        yield batch
