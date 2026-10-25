from numbers import Integral, Real

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


def select_spaced_peaks(
    ms2_mzs: ArrayLike,
    ms2_normalized_intensities: ArrayLike,
    *,
    ntop: int = 20,
    gap: float = 3,
    relative_intensity_floor: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Select intense peaks with a minimum separation in m/z.

    Select peaks greedily in descending intensity order. After each
    selection, remove candidates within the inclusive interval
    [selected_mz - gap, selected_mz + gap] and candidates below the
    intensity threshold. Stop after selecting ntop peaks or exhausting
    the candidates.

    Parameters
    ----------
    ms2_mzs : array-like
        One-dimensional array of finite, real-valued fragment m/z values.
    ms2_normalized_intensities : array-like
        One-dimensional array of finite intensities in [0, 1], paired
        with ms2_mzs by position and having the same length.
        For nonempty input, the maximum intensity is assumed to be 1.
    ntop : int, default=20
        Maximum number of peaks to select. Must be nonnegative.
    gap : float, default=3
        Nonnegative, finite exclusion radius in m/z units. The m/z
        distance between any two selected peaks is strictly greater
        than gap. Peaks exactly gap units apart cannot both be selected.
    relative_intensity_floor : float, default=0.02
        Minimum normalized intensity to retain, inclusive.
        Must be a finite number in [0, 1].

    Returns
    -------
    selected_mzs : numpy.ndarray
        One-dimensional array of selected m/z values, ordered by
        descending intensity rather than by m/z.
    selected_intensities : numpy.ndarray
        Original normalized intensities corresponding to selected_mzs.

    Raises
    ------
    TypeError
        If ntop is not an integer, or gap or relative_intensity_floor
        is not a real number. Boolean parameter values are rejected.
    ValueError
        If a parameter is outside its allowed range or is nonfinite,
        or the input arrays are not one-dimensional with equal lengths.

    Notes
    -----
    Equal-intensity peaks are considered in their original input order.
    Empty input or ntop=0 returns two empty arrays.
    Input arrays are not modified. Base-peak normalization is assumed
    rather than checked, and intensities are returned unchanged.
    """
    if isinstance(ntop, bool) or not isinstance(ntop, Integral):
        raise TypeError("ntop must be an integer.")
    if ntop < 0:
        raise ValueError("ntop must be nonnegative.")

    for name, value in (
        ("gap", gap),
        ("relative_intensity_floor", relative_intensity_floor),
    ):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")

    if gap < 0:
        raise ValueError("gap must be nonnegative.")
    if not 0 <= relative_intensity_floor <= 1:
        raise ValueError("relative_intensity_floor must be in [0, 1].")

    mzs = np.asarray(ms2_mzs)
    intensities = np.asarray(ms2_normalized_intensities)

    if mzs.ndim != 1 or intensities.ndim != 1:
        raise ValueError("Peak arrays must be one-dimensional.")
    if mzs.shape != intensities.shape:
        raise ValueError("Peak arrays must have the same length.")

    result_mzs_list = []
    result_intensities_list = []

    peaks = pd.DataFrame({
        "ms2_mzs": mzs,
        "ms2_normalized_intensities": intensities,
    })
    peaks = peaks.sort_values(
        by="ms2_normalized_intensities",
        ascending=False,
        kind="stable",
    )

    while not peaks.empty and len(result_mzs_list) < ntop:
        current_mz = peaks["ms2_mzs"].iloc[0]
        current_intensity = peaks["ms2_normalized_intensities"].iloc[0]

        result_mzs_list.append(current_mz)
        result_intensities_list.append(current_intensity)

        outside_gap = (
            (peaks["ms2_mzs"] < current_mz - gap)
            | (peaks["ms2_mzs"] > current_mz + gap)
        )
        strong_enough = (
            peaks["ms2_normalized_intensities"] >= relative_intensity_floor
        )

        peaks = peaks.loc[outside_gap & strong_enough]

    return np.asarray(result_mzs_list), np.asarray(result_intensities_list)


def count_matched_peaks(
    query_mzs: ArrayLike,
    reference_mzs: ArrayLike,
    *,
    mz_tolerance: float = 0.5,
) -> tuple[int, int]:
    """Count query peaks that match at least one reference peak.

    A query peak matches if its absolute m/z difference from any
    reference peak is less than or equal to mz_tolerance.

    Parameters
    ----------
    query_mzs : array-like
        One-dimensional array of finite m/z values to check.
    reference_mzs : array-like
        One-dimensional array of finite reference m/z values.
        Its length may differ from that of query_mzs.
    mz_tolerance : float, default=0.5
        Maximum absolute difference in m/z units for a match,
        inclusive. Must be finite and nonnegative.

    Returns
    -------
    matched_count : int
        Number of query peaks with at least one matching reference peak.
    total_count : int
        Total number of query peaks.

    Raises
    ------
    ValueError
        If mz_tolerance is negative or nonfinite, or either input array
        is not one-dimensional or contains nonfinite values.

    Notes
    -----
    Matching is directional and uses only m/z values, not intensities.
    Each query peak is counted at most once, but a reference peak may
    match multiple query peaks.

    Empty query input returns (0, 0). Empty reference input returns
    (0, len(query_mzs)). Input arrays are not modified.
    """
    if not np.isfinite(mz_tolerance) or mz_tolerance < 0:
        raise ValueError("mz_tolerance must be finite and nonnegative.")

    query_mzs = np.asarray(query_mzs, dtype=float)
    reference_mzs = np.asarray(reference_mzs, dtype=float)

    if query_mzs.ndim != 1 or reference_mzs.ndim != 1:
        raise ValueError("Both m/z arrays must be one-dimensional.")

    if (
        not np.isfinite(query_mzs).all()
        or not np.isfinite(reference_mzs).all()
    ):
        raise ValueError("All m/z values must be finite.")

    matched_count = 0
    total_count = len(query_mzs)

    for query_mz in query_mzs:
        differences = np.abs(reference_mzs - query_mz)

        if np.any(differences <= mz_tolerance):
            matched_count += 1

    return matched_count, total_count


def search_enveda_spectra(
    df_enveda: pd.DataFrame,
    ms2_mzs: ArrayLike,
    ms2_normalized_intensities: ArrayLike,
    precursor_mz: float,
    adduct: str,
    base_peak_intensity: float = 0,
    collision_energy_ev: float = 0,
) -> pd.DataFrame:
    """Search the Enveda spectral library by matched query peaks.

    Filter reference spectra by exact adduct equality and a precursor
    m/z difference strictly less than 1. Select spaced query peaks,
    count their matches in each candidate, and rank the candidates
    by descending match count.

    Parameters
    ----------
    df_enveda : pandas.DataFrame
        Reference spectral library. Must contain the columns
        'adduct', 'precursor_mz', and 'ms2_mzs'.
    ms2_mzs : array-like
        One-dimensional array of query fragment m/z values.
    ms2_normalized_intensities : array-like
        One-dimensional array of normalized query intensities in [0, 1],
        paired with ms2_mzs and having the same length. For nonempty
        input, the maximum intensity is assumed to be 1.
    precursor_mz : float
        Query precursor m/z. Candidates must fall within the open
        interval (precursor_mz - 1, precursor_mz + 1).
    adduct : str
        Query adduct. Candidates must have exactly the same adduct.
    base_peak_intensity : float, default=0
        Currently unused; does not affect filtering or ranking.
    collision_energy_ev : float, default=0
        Currently unused; does not affect filtering or ranking.

    Returns
    -------
    pandas.DataFrame
        Candidate spectra with their original columns and two
        additional columns:

        - 'match_count': number of selected query peaks matched.
        - 'total_count': total number of selected query peaks.

        Rows are sorted by descending match_count. Equal scores retain
        their original row order, and original index labels are
        preserved. If no candidates pass the filters, the result is
        empty but still includes both count columns.

    Notes
    -----
    Peak selection and matching use the default parameters of
    select_spaced_peaks and count_matched_peaks, respectively.
    Candidates are retained even if some or all query peaks fail
    to match. The input DataFrame is not modified.
    """
    adduct_mask = df_enveda["adduct"] == adduct
    precursor_mask = (
        (df_enveda["precursor_mz"] > precursor_mz - 1)
        & (df_enveda["precursor_mz"] < precursor_mz + 1)
    )

    candidate_spectra = df_enveda.loc[
        adduct_mask & precursor_mask
    ].copy()

    query_mzs, _ = select_spaced_peaks(
        ms2_mzs,
        ms2_normalized_intensities,
    )

    match_counts = []
    total_counts = []

    for reference_mzs in candidate_spectra["ms2_mzs"]:
        matched_count, total_count = count_matched_peaks(
            query_mzs,
            reference_mzs,
        )
        match_counts.append(matched_count)
        total_counts.append(total_count)

    candidate_spectra["match_count"] = match_counts
    candidate_spectra["total_count"] = total_counts

    return candidate_spectra.sort_values(
        by="match_count",
        ascending=False,
        kind="stable",
    )