import pandas as pd
import numpy as np

from numbers import Integral, Real


def clean_enveda_pluskal_data(
    df_spectra: pd.DataFrame,
    *,
    relative_intensity_floor: float | None = 0.001,
    minimum_base_peak: float | None = 1000,
    maximum_mz_above_precursor: float | None = 2,
    minimum_peak_count: int | None = 5,
) -> tuple[pd.DataFrame, list[str]]:
    """Filter enveda-180 and pluskal_ms2 spectra and their fragment peaks.

    Identify each spectrum's source using 'ingest_lib'. Apply the
    base-peak filter only to enveda-180 spectra; pluskal_ms2 spectra
    skip this step because their base_peak_intensity values are NaN
    in the source data. Then apply relative-intensity, precursor-m/z, and
    minimum peak-count filters to both libraries, in that order.
    None disables a filter; zero remains a valid threshold.
    All threshold boundaries are inclusive.

    Parameters
    ----------
    df_spectra : pandas.DataFrame
        One spectrum per row. Requires 'ingest_lib', whose values must
        be 'enveda-180' or 'pluskal_ms2', with no missing values.
        Either library alone or a mixture is accepted.
        Also requires 'ms2_mzs' and
        'ms2_normalized_intensities', containing paired 1-D numeric
        arrays. Intensities are expected to be normalized to an
        original maximum of 1. If present, 'ms2_intensities' must
        align with these arrays and is filtered alongside them.
    relative_intensity_floor : float or None, default 0.001
        Minimum normalized intensity to retain, in [0, 1].
        The default corresponds to 0.1% of the original base peak.
    minimum_base_peak : float or None, default 1000
        Nonnegative minimum original base-peak intensity for enveda-180.
        Requires 'base_peak_intensity' only when enabled and at least
        one enveda-180 spectrum is present. Missing enveda-180 values
        do not pass this filter. pluskal_ms2 values are ignored,
        including missing values; a pluskal_ms2-only input may omit
        the column entirely.
    maximum_mz_above_precursor : float or None, default 2
        Nonnegative margin above precursor_mz, in m/z units.
        Requires finite numeric 'precursor_mz' values when enabled.
    minimum_peak_count : int or None, default 5
        Nonnegative minimum number of peaks after peak filtering.

    Returns
    -------
    cleaned : pandas.DataFrame
        Filtered table with updated peak arrays and 'num_peaks'.
        Retains original row labels, row order, and retained peak order.
        The input is not modified in place.
    info_list : list[str]
        Filtering messages, including input/output counts by library
        and which library skips the base-peak filter. Global row
        fractions refer to the original input; per-library row
        fractions refer to the original input rows of that library.
        Both peak-retention fractions use the peak count before any
        peak filtering, across both libraries after the optional
        enveda-180-only base-peak spectrum filter.
        The m/z-filter fraction is therefore cumulative across both
        peak filters, before the final minimum-peak-count filter.
        Zero denominators are reported as N/A.

    Raises
    ------
    TypeError
        If a threshold has an invalid type.
    ValueError
        If 'ingest_lib' contains missing or unsupported values,
        a threshold is invalid, paired arrays have invalid shapes,
        or an enabled m/z filter encounters an invalid precursor m/z.
    KeyError
        If a required column is missing.

    Notes
    -----
    Intensities are not renormalized. Original base_peak_intensity
    values and other metadata are not recomputed. The precursor-m/z
    cutoff may be unsuitable for multiply charged precursors.
    """

    def format_fraction(kept: int, total: int) -> str:
        return f"{kept / total:.2%}" if total else "N/A (no input)"

    # Validate filtering parameters.
    thresholds = {
        "relative_intensity_floor": relative_intensity_floor,
        "minimum_base_peak": minimum_base_peak,
        "maximum_mz_above_precursor": maximum_mz_above_precursor,
    }

    for name, value in thresholds.items():
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number or None.")
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")

    if relative_intensity_floor is not None and relative_intensity_floor > 1:
        raise ValueError("relative_intensity_floor must be in [0, 1].")

    if minimum_peak_count is not None:
        if isinstance(minimum_peak_count, bool) or not isinstance(
            minimum_peak_count, Integral
        ):
            raise TypeError("minimum_peak_count must be an integer or None.")
        if minimum_peak_count < 0:
            raise ValueError("minimum_peak_count must be nonnegative.")

    # Identify sources before deciding whether base-peak metadata is required.
    libraries = ("enveda-180", "pluskal_ms2")
    if "ingest_lib" not in df_spectra.columns:
        raise KeyError("Missing required columns: ['ingest_lib']")

    sources = df_spectra["ingest_lib"]
    unsupported_sources = ~sources.isin(libraries)
    if unsupported_sources.any():
        invalid = sources.loc[unsupported_sources].unique().tolist()
        raise ValueError(
            f"Unsupported or missing ingest_lib values: {invalid}. "
            f"Expected one of {libraries}."
        )

    enveda_mask = sources.eq("enveda-180").to_numpy(dtype=bool)
    initial_counts = {
        library: int(sources.eq(library).sum()) for library in libraries
    }

    # Check the columns required by the enabled filters.
    peak_columns = ["ms2_mzs", "ms2_normalized_intensities"]

    if maximum_mz_above_precursor is not None:
        peak_columns.append("precursor_mz")

    has_raw_intensities = "ms2_intensities" in df_spectra.columns
    if has_raw_intensities:
        peak_columns.append("ms2_intensities")

    required_columns = peak_columns.copy()
    if minimum_base_peak is not None and initial_counts["enveda-180"]:
        required_columns.append("base_peak_intensity")

    missing = [name for name in required_columns if name not in df_spectra]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    initial_rows = len(df_spectra)
    info_list = [f"Initial DataFrame shape: {df_spectra.shape}."]
    info_list.append(
        "Initial spectra by ingest_lib: "
        + ", ".join(f"{library}={initial_counts[library]}" for library in libraries)
        + "."
    )
    cleaned = df_spectra

    # Only read and compare base-peak values for enveda-180 spectra.
    # A positional mask preserves interleaved libraries and duplicate row labels.
    if minimum_base_peak is not None:
        enveda_count = initial_counts["enveda-180"]
        if enveda_count:
            keep_spectra = np.ones(initial_rows, dtype=bool)
            keep_spectra[enveda_mask] = (
                df_spectra.loc[enveda_mask, "base_peak_intensity"]
                .ge(minimum_base_peak)
                .fillna(False)
                .to_numpy(dtype=bool)
            )
            cleaned = cleaned.loc[keep_spectra]
            enveda_retained = int(np.count_nonzero(keep_spectra[enveda_mask]))
            info_list.append(
                "enveda-180: dropped spectra below minimum_base_peak "
                f"({minimum_base_peak}) or with missing base_peak_intensity; "
                f"retained {enveda_retained}/{enveda_count} "
                f"({format_fraction(enveda_retained, enveda_count)} "
                "of original enveda-180 spectra)."
            )
        else:
            info_list.append(
                "enveda-180: skipped minimum_base_peak filtering (no input spectra)."
            )

        info_list.append(
            "pluskal_ms2: skipped minimum_base_peak filtering for "
            f"{initial_counts['pluskal_ms2']} spectra; "
            "base_peak_intensity is not used."
        )
        info_list.append(f"Current DataFrame shape: {cleaned.shape}.")
        info_list.append(
            "Fraction of original spectra retained: "
            f"{format_fraction(len(cleaned), initial_rows)}"
        )
    else:
        info_list.append("Base-peak filtering disabled (minimum_base_peak=None).")

    # Copy before replacing columns, leaving the input unchanged.
    cleaned = cleaned.copy()

    new_mzs = []
    new_intensities = []
    new_raw_intensities = []

    intensity_before = intensity_after = 0
    mz_before = mz_after = 0

    # Filter paired peak arrays with a shared mask.
    for row in cleaned[peak_columns].itertuples():
        mzs = np.asarray(row.ms2_mzs)
        intensities = np.asarray(row.ms2_normalized_intensities)

        if mzs.ndim != 1 or intensities.ndim != 1:
            raise ValueError(f"Row {row.Index!r}: peak arrays must be 1-D.")

        if mzs.shape != intensities.shape:
            raise ValueError(
                f"Row {row.Index!r}: peak arrays must have equal lengths."
            )

        if has_raw_intensities:
            raw_intensities = np.asarray(row.ms2_intensities)
            if raw_intensities.ndim != 1 or raw_intensities.shape != mzs.shape:
                raise ValueError(
                    f"Row {row.Index!r}: raw intensities must align with mzs."
                )

        keep = np.ones(len(mzs), dtype=bool)

        if relative_intensity_floor is not None:
            intensity_before += len(mzs)
            keep &= intensities >= relative_intensity_floor
            intensity_after += int(np.count_nonzero(keep))

        if maximum_mz_above_precursor is not None:
            precursor_mz = row.precursor_mz

            if (
                isinstance(precursor_mz, bool)
                or not isinstance(precursor_mz, Real)
                or not np.isfinite(precursor_mz)
            ):
                raise ValueError(
                    f"Row {row.Index!r}: precursor_mz must be a finite number."
                )

            mz_before += int(np.count_nonzero(keep))
            keep &= mzs <= precursor_mz + maximum_mz_above_precursor
            mz_after += int(np.count_nonzero(keep))

        new_mzs.append(mzs[keep])
        new_intensities.append(intensities[keep])

        if has_raw_intensities:
            new_raw_intensities.append(raw_intensities[keep])

    # Replace peak arrays and always recompute peak counts.
    cleaned["ms2_mzs"] = pd.Series(
        new_mzs, index=cleaned.index, dtype=object
    )
    cleaned["ms2_normalized_intensities"] = pd.Series(
        new_intensities, index=cleaned.index, dtype=object
    )

    if has_raw_intensities:
        cleaned["ms2_intensities"] = pd.Series(
            new_raw_intensities, index=cleaned.index, dtype=object
        )

    cleaned["num_peaks"] = np.array(
        [len(mzs) for mzs in new_mzs], dtype=int
    )

    # Report peak-retention fractions.
    if relative_intensity_floor is not None:
        info_list.append("Dropped peaks below relative_intensity_floor.")
        info_list.append(
            "Fraction of peaks retained in intensity filtering: "
            f"{format_fraction(intensity_after, intensity_before)}"
        )

    if maximum_mz_above_precursor is not None:
        # Use the peak count before either peak filter as the denominator.
        cumulative_denominator = (
            intensity_before
            if relative_intensity_floor is not None
            else mz_before
        )

        info_list.append("Dropped peaks above the precursor m/z cutoff.")
        info_list.append(
            "Fraction of peaks retained in m/z filtering: "
            f"{format_fraction(mz_after, cumulative_denominator)}"
        )

    # Filter entire spectra by their remaining peak counts.
    if minimum_peak_count is not None:
        cleaned = cleaned.loc[cleaned["num_peaks"] >= minimum_peak_count]
        info_list.append("Dropped spectra below minimum_peak_count.")
        info_list.append(
            "Fraction of original spectra retained: "
            f"{format_fraction(len(cleaned), initial_rows)}"
        )

    info_list.append(f"Final DataFrame shape: {cleaned.shape}.")
    for library in libraries:
        retained = int(cleaned["ingest_lib"].eq(library).sum())
        original = initial_counts[library]
        info_list.append(
            f"Final spectra for {library}: {retained}/{original} retained "
            f"({format_fraction(retained, original)} of original {library} spectra)."
        )

    return cleaned, info_list


def group_spectra_by_structure(df_spectra: pd.DataFrame) -> pd.DataFrame:
    """Summarize spectra and precursor m/z spread by structure and adduct.

    Parameters
    ----------
    df_spectra : pandas.DataFrame
        One spectrum per row. Requires 'inchikey14', 'adduct', and
        'precursor_mz', with no missing values in these columns.
        Precursor m/z values must be finite, positive real numbers.
        Spectrum identifiers are taken from the input index, not row
        positions.

    Returns
    -------
    grouped : pandas.DataFrame
        One row per distinct (inchikey14, adduct) pair, with
        columns in this order:

        * 'inchikey14': the structure identifier.
        * 'adduct': the adduct annotation for this group.
        * 'precursor_mz': a list of distinct m/z values, sorted ascending.
        * 'spectrum_indices': a list of original input index labels.
        * 'num_spectra': the number of input rows in this group.
        * 'precursor_mz_range_ppm': the group's relative m/z range,
          calculated as (max - min) / ((max + min) / 2) * 1e6.
          A group containing only one distinct m/z has a range of 0.

        Groups follow their first appearance in the input. Index lists
        preserve input row order and duplicate labels; MultiIndex labels
        are stored as tuples. The result has a new RangeIndex. Empty
        input returns the same six columns with zero rows.

    Raises
    ------
    KeyError
        If a required column is missing.
    ValueError
        If a required column contains missing values, or a precursor
        m/z is not a finite, positive real number (booleans are rejected).

    Notes
    -----
    Different adducts of the same structure remain separate. Precursor
    m/z deduplication uses exact equality, without rounding or tolerance.
    The sorted, deduplicated m/z list does not correspond one-to-one to
    spectrum_indices. num_spectra counts all spectra, not unique m/z
    values or unique index labels. The ppm range uses the midpoint of
    the two endpoints as its reference; it is not an error against a
    theoretical precursor mass or a measurement of instrument accuracy.
    Only metadata and index labels are processed; peak arrays are not
    copied or merged, and the input is not modified.
    """
    group_columns = ["inchikey14", "adduct"]
    required_columns = [*group_columns, "precursor_mz"]
    missing = [name for name in required_columns if name not in df_spectra.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    missing_values = [
        name for name in required_columns if df_spectra[name].isna().any()
    ]
    if missing_values:
        raise ValueError(f"Required columns contain missing values: {missing_values}")

    mz_values = df_spectra["precursor_mz"]
    real_numeric_dtype = (
        pd.api.types.is_numeric_dtype(mz_values.dtype)
        and not pd.api.types.is_bool_dtype(mz_values.dtype)
        and not pd.api.types.is_complex_dtype(mz_values.dtype)
    )
    if not real_numeric_dtype and any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
        for value in mz_values
    ):
        raise ValueError("precursor_mz must contain finite, positive real numbers.")

    numeric_mzs = mz_values.to_numpy(dtype=float)
    if not np.all(np.isfinite(numeric_mzs) & (numeric_mzs > 0)):
        raise ValueError("precursor_mz must contain finite, positive real numbers.")

    # Reset only the small working table, avoiding index/column name ambiguity.
    working = df_spectra.loc[:, required_columns].reset_index(drop=True).copy()
    working["spectrum_indices"] = pd.Series(df_spectra.index.tolist(), dtype=object)

    grouped = working.groupby(
        group_columns, sort=False, observed=True, as_index=False
    ).agg(
        precursor_mz=("precursor_mz", lambda values: sorted(values.unique().tolist())),
        spectrum_indices=("spectrum_indices", list),
        num_spectra=("spectrum_indices", "size"),
    )
    grouped["precursor_mz"] = grouped["precursor_mz"].astype(object)
    grouped["spectrum_indices"] = grouped["spectrum_indices"].astype(object)
    grouped["num_spectra"] = grouped["num_spectra"].astype(np.int64)

    mz_min = grouped["precursor_mz"].map(lambda values: values[0]).astype(float)
    mz_max = grouped["precursor_mz"].map(lambda values: values[-1]).astype(float)
    mz_range = mz_max - mz_min
    # Scale by max so the midpoint cannot overflow or underflow.
    relative_midpoint = 0.5 + 0.5 * (mz_min / mz_max)
    grouped["precursor_mz_range_ppm"] = (mz_range / mz_max) / relative_midpoint * 1e6

    return grouped
