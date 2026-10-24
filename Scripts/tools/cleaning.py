import pandas as pd
import numpy as np

from numbers import Integral, Real


def clean_enveda_data(
    df_enveda: pd.DataFrame,
    *,
    relative_intensity_floor: float | None = 0.005,
    minimum_base_peak: float | None = 1000,
    maximum_mz_above_precursor: float | None = 2,
    minimum_peak_count: int | None = 5,
) -> tuple[pd.DataFrame, list[str]]:
    """Filter Enveda spectra and their fragment peaks.

    Apply base-peak, relative-intensity, precursor-m/z, and minimum
    peak-count filters in that order. None disables a filter; zero
    remains a valid threshold. All threshold boundaries are inclusive.

    Parameters
    ----------
    df_enveda : pandas.DataFrame
        One spectrum per row. Requires 'ms2_mzs' and
        'ms2_normalized_intensities', containing paired 1-D numeric
        arrays. Intensities are expected to be normalized to an
        original maximum of 1. If present, 'ms2_intensities' must
        align with these arrays and is filtered alongside them.
    relative_intensity_floor : float or None, default 0.005
        Minimum normalized intensity to retain, in [0, 1].
        The default corresponds to 0.5% of the original base peak.
    minimum_base_peak : float or None, default 1000
        Nonnegative minimum original base-peak intensity.
        Requires 'base_peak_intensity' when enabled.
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
        Filtering messages. Row fractions refer to the original input.
        Both peak-retention fractions use the peak count before any
        peak filtering, after the optional base-peak spectrum filter.
        The m/z-filter fraction is therefore cumulative across both
        peak filters, before the final minimum-peak-count filter.
        Zero denominators are reported as N/A.

    Raises
    ------
    TypeError
        If a threshold has an invalid type.
    ValueError
        If a threshold is invalid, paired arrays have invalid shapes,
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

    # Check the columns required by the enabled filters.
    peak_columns = ["ms2_mzs", "ms2_normalized_intensities"]

    if maximum_mz_above_precursor is not None:
        peak_columns.append("precursor_mz")

    has_raw_intensities = "ms2_intensities" in df_enveda.columns
    if has_raw_intensities:
        peak_columns.append("ms2_intensities")

    required_columns = peak_columns.copy()
    if minimum_base_peak is not None:
        required_columns.append("base_peak_intensity")

    missing = [name for name in required_columns if name not in df_enveda]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    initial_rows = len(df_enveda)
    info_list = [f"Initial DataFrame shape: {df_enveda.shape}."]
    cleaned = df_enveda

    # Filter entire spectra by their original base-peak intensity.
    if minimum_base_peak is not None:
        cleaned = cleaned.loc[
            cleaned["base_peak_intensity"] >= minimum_base_peak
        ]
        info_list.append("Dropped spectra below minimum_base_peak.")
        info_list.append(f"Current DataFrame shape: {cleaned.shape}.")
        info_list.append(
            "Fraction of original spectra retained: "
            f"{format_fraction(len(cleaned), initial_rows)}"
        )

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

    return cleaned, info_list