"""Search a mass-filtered spectral library without models or chemistry packages.

Weighted spectral entropy and square-root cosine use independent optimal
one-to-one fragment assignments. The entropy formula follows Li et al. (2021),
but matching differs from MS Entropy's centroid-and-merge implementation.
Only NumPy, pandas, SciPy and tqdm are required; no other tools module is used.
"""

from numbers import Integral, Real
import re

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from tqdm.auto import tqdm


__all__ = ["search_spectral_library"]

_RESULT_COLUMNS = [
    "rank", "row_position", "row_index", "similarity", "entropy_similarity",
    "cosine_similarity", "matched_peaks", "query_matched_intensity_fraction",
    "reference_matched_intensity_fraction", "query_peak_count",
    "reference_peak_count", "passes_min_matches", "reference_exact_mass",
    "mass_error_ppm", "canonicalize_inchikey14", "canonicalize_smiles",
    "ingest_lib", "adduct", "ionization_mode", "collision_energy_ev",
    "collision_energy_distance_ev",
]
_ISSUE_COLUMNS = ["row_position", "row_index", "field", "issue_code", "message"]
_MODE_ALIASES = {
    "positive": "positive", "pos": "positive", "+": "positive",
    "negative": "negative", "neg": "negative", "-": "negative",
}


def _positive_number(value, name, *, allow_zero=False):
    """Check real scalar inputs without silently accepting boolean flags."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number.")
    value = float(value)
    if not np.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}.")
    return value


def _condition(row):
    """Read cleaned adduct text and normalize common polarity spellings."""
    mode = row["ionization_mode"]
    mode = _MODE_ALIASES.get(mode.strip().lower()) if isinstance(mode, str) else None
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


def _prepare_spectrum(row, *, precursor_exclusion_da, relative_intensity_floor, max_peaks):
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
        precursor = _positive_number(row["precursor_mz"], "precursor_mz")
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


def _assignment(weights, allowed):
    """Maximize the total allowed contribution without reusing either peak."""
    rows, columns = linear_sum_assignment(np.where(allowed, weights, 0.0), maximize=True)
    keep = allowed[rows, columns] & (weights[rows, columns] > 0)
    rows, columns = rows[keep], columns[keep]
    score = float(np.clip(weights[rows, columns].sum(), 0.0, 1.0))
    return score, rows, columns


def _compare_spectra(query, reference, tolerance):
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
    entropy = _assignment(contributions, allowed)
    cosine = _assignment(np.sqrt(query["p"][:, None] * reference["p"][None, :]), allowed)
    return {"entropy": entropy, "cosine": cosine}


def _energy_values(value):
    """Read eV only for diagnostics; missing energy is never replaced by zero."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        if np.isnan(value):
            return None
        value = [value]
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError("collision_energy_ev must be missing, a number or a one-dimensional list.")
    values = np.asarray(value, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("collision_energy_ev must be one-dimensional.")
    if not len(values):
        return None
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("collision_energy_ev contains invalid or negative values.")
    return values.tolist()


def search_spectral_library(
    df_extra_cleaned: pd.DataFrame,
    target_spectrum: pd.Series,
    *,
    mass_tolerance_ppm: float = 10.0,
    fragment_tolerance_da: float = 0.02,
    score_method: str = "entropy",
    match_adduct: bool = True,
    precursor_exclusion_da: float | None = 1.6,
    relative_intensity_floor: float = 0.001,
    max_peaks: int | None = 127,
    min_matched_peaks: int = 3,
    exclude_row_positions=None,
    library_mass_col: str = "canonicalize_exact_mass",
    query_mass_col: str | None = None,
    show_progress: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retrieve and score spectra using an already calculated neutral mass.

    Parameters
    ----------
    df_extra_cleaned : pandas.DataFrame
        Cleaned library. Requires the selected mass column, ms2_mzs,
        ms2_normalized_intensities, adduct and ionization_mode. precursor_mz
        is also required when precursor_exclusion_da is not None.
    target_spectrum : pandas.Series
        One query spectrum with the same fields. Its neutral mass is read
        from query_mass_col, which defaults to library_mass_col.
    mass_tolerance_ppm : float, default 10
        Inclusive neutral-mass window around the query: abs(lib-query)/query.
        This does not define the tolerance for matching fragment peaks.
    fragment_tolerance_da : float, default 0.02
        Inclusive absolute fragment m/z matching tolerance, in Da.
    score_method : {'entropy', 'cosine'}, default 'entropy'
        Sort by weighted spectral entropy or square-root intensity cosine.
        Both scores are returned and optimized independently, without bins.
    match_adduct : bool, default True
        Require the same cleaned adduct spelling. Polarity must always match.
        False allows same-polarity cross-adduct comparisons without shifts.
    precursor_exclusion_da : float or None, default 1.6
        Retain only fragment m/z < precursor_mz - this value. None disables
        removal. This can remove real fragments very close to the precursor.
    relative_intensity_floor : float, default 0.001
        Remove intensities below this fraction of the strongest remaining
        peak, after precursor removal. Both spectra use the same processing.
    max_peaks : int or None, default 127
        Retain the strongest peaks; None disables this additional cap.
    min_matched_peaks : int, default 3
        Evidence flag only: passes_min_matches. Does not filter or reweight.
    exclude_row_positions : iterable of int or None
        Explicit zero-based library row positions to exclude, e.g. [123].
        Series.name and index labels never trigger implicit self-exclusion.
    library_mass_col, query_mass_col : str
        Column names for precomputed neutral masses. No mass calculation,
        fingerprint, SMILES normalization or model inference is performed.
    show_progress, verbose : bool
        Display candidate-scoring progress and a short summary, respectively.

    Returns
    -------
    df_matches : pandas.DataFrame
        One row per scored library spectrum, ordered by similarity descending
        then original row position for exact ties. No structure deduplication
        or top-k truncation. Scores lie in [0, 1], not identity probabilities.
        Matched counts and intensity fractions refer to the sorting method.
        Fractions use L1 intensities before entropy weighting/square rooting.
        Energy distance is the minimum absolute eV difference between lists;
        it is diagnostic only and is NaN when either energy is unavailable.
        attrs['search_summary'] contains counts, settings and query processing.
    df_issues : pandas.DataFrame
        Invalid library mass, condition or peaks are recorded and skipped.
        Energy errors are recorded but do not prevent scoring. Query issues
        use row_position=-1. Invalid essential query data raise ValueError.
        Normal mass/condition exclusions are counts, not issue rows.

    Notes
    -----
    The entropy formula follows https://doi.org/10.1038/s41592-021-01331-z.
    This implementation uses optimal one-to-one assignments rather than the
    centroid-and-merge matching in the official MS Entropy package. Exact
    duplicate m/z are summed; other nearby peaks remain separate. Unmatched
    peaks remain in normalization, so unexplained signal reduces similarity.
    Inputs are not modified and no files are written.
    """
    if not isinstance(df_extra_cleaned, pd.DataFrame) or not isinstance(target_spectrum, pd.Series):
        raise TypeError("Provide a pandas DataFrame library and one pandas Series query.")
    if not df_extra_cleaned.columns.is_unique or not target_spectrum.index.is_unique:
        raise ValueError("Library columns and query field names must be unique.")
    mass_tolerance_ppm = _positive_number(mass_tolerance_ppm, "mass_tolerance_ppm", allow_zero=True)
    fragment_tolerance_da = _positive_number(fragment_tolerance_da, "fragment_tolerance_da", allow_zero=True)
    relative_intensity_floor = _positive_number(relative_intensity_floor, "relative_intensity_floor", allow_zero=True)
    if relative_intensity_floor >= 1:
        raise ValueError("relative_intensity_floor must be in [0, 1).")
    if precursor_exclusion_da is not None:
        precursor_exclusion_da = _positive_number(precursor_exclusion_da, "precursor_exclusion_da", allow_zero=True)
    for name, value in (("max_peaks", max_peaks), ("min_matched_peaks", min_matched_peaks)):
        if value is None and name == "max_peaks":
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer" + (" or None." if name == "max_peaks" else "."))
    if score_method not in ("entropy", "cosine"):
        raise ValueError("score_method must be 'entropy' or 'cosine'.")
    for name, value in (("match_adduct", match_adduct), ("show_progress", show_progress), ("verbose", verbose)):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a boolean.")
    query_mass_col = library_mass_col if query_mass_col is None else query_mass_col
    if not isinstance(library_mass_col, str) or not isinstance(query_mass_col, str):
        raise ValueError("Mass column names must be strings.")
    common = {"ms2_mzs", "ms2_normalized_intensities", "adduct", "ionization_mode"}
    if precursor_exclusion_da is not None:
        common.add("precursor_mz")
    for name, actual, required in (
        ("library", df_extra_cleaned.columns, common | {library_mass_col}),
        ("query", target_spectrum.index, common | {query_mass_col}),
    ):
        missing = required.difference(actual)
        if missing:
            raise ValueError(f"Missing {name} columns: {sorted(missing)}.")

    excluded = set()
    if exclude_row_positions is not None:
        for position in exclude_row_positions:
            if isinstance(position, (bool, np.bool_)) or not isinstance(position, Integral):
                raise ValueError("exclude_row_positions must contain integer row positions.")
            if position < 0 or position >= len(df_extra_cleaned):
                raise ValueError("exclude_row_positions contains an out-of-range position.")
            excluded.add(int(position))

    query_mass = _positive_number(target_spectrum[query_mass_col], "query neutral mass")
    query_adduct, query_mode = _condition(target_spectrum)
    peak_options = dict(precursor_exclusion_da=precursor_exclusion_da,
                        relative_intensity_floor=relative_intensity_floor, max_peaks=max_peaks)
    query = _prepare_spectrum(target_spectrum, **peak_options)
    issues = []

    def issue(position, row_index, field, code, message):
        issues.append(dict(row_position=position, row_index=row_index, field=field,
                           issue_code=code, message=str(message)))

    def energy(row, position, row_index):
        try:
            return _energy_values(row.get("collision_energy_ev"))
        except (TypeError, ValueError, OverflowError) as exc:
            issue(position, row_index, "collision_energy_ev", "invalid_energy", exc)
            return None

    query_energy = energy(target_spectrum, -1, target_spectrum.name)
    mass_values = df_extra_cleaned[library_mass_col]
    # Reject complex/boolean masses before conversion rather than losing their
    # imaginary part or treating True as 1 Da. Most libraries use float dtype.
    if pd.api.types.is_bool_dtype(mass_values.dtype) or pd.api.types.is_complex_dtype(mass_values.dtype):
        invalid_type = np.ones(len(mass_values), dtype=bool)
    elif mass_values.dtype == object:
        invalid_type = mass_values.map(
            lambda x: isinstance(x, (bool, np.bool_, complex, np.complexfloating))
        ).to_numpy(dtype=bool)
    else:
        invalid_type = np.zeros(len(mass_values), dtype=bool)
    masses = pd.to_numeric(mass_values.mask(invalid_type), errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan,
    ) if not invalid_type.all() else np.full(len(mass_values), np.nan)
    invalid_mass = ~np.isfinite(masses) | (masses <= 0) | invalid_type
    for position in np.flatnonzero(invalid_mass):
        issue(int(position), df_extra_cleaned.index[position], library_mass_col,
              "invalid_mass", "Library neutral mass is not finite and positive.")
    delta = query_mass * (mass_tolerance_ppm / 1e6)
    if not np.isfinite(delta) or not np.isfinite(query_mass + delta):
        raise ValueError("The query mass and ppm tolerance produce an unbounded mass window.")
    if mass_tolerance_ppm == 0:
        mass_hit = (~invalid_mass) & (masses == query_mass)
    else:
        mass_hit = (~invalid_mass) & (masses >= np.nextafter(query_mass - delta, -np.inf)) & (
            masses <= np.nextafter(query_mass + delta, np.inf)
        )
    positions = np.flatnonzero(mass_hit)
    summary = dict(
        input_library_rows=len(df_extra_cleaned), invalid_mass_rows=int(invalid_mass.sum()),
        mass_matched_rows=len(positions), self_excluded_rows=0,
        condition_excluded_rows=0, invalid_candidate_rows=0, scored_rows=0,
        query_mass=query_mass, mass_tolerance_ppm=mass_tolerance_ppm,
        fragment_tolerance_da=fragment_tolerance_da, score_method=score_method,
        match_adduct=bool(match_adduct), precursor_exclusion_da=precursor_exclusion_da,
        relative_intensity_floor=relative_intensity_floor, max_peaks=max_peaks,
        min_matched_peaks=int(min_matched_peaks), query_processing=query["counts"],
    )
    results = []
    for position in tqdm(positions, desc="Scoring library spectra", disable=not show_progress):
        position = int(position)
        if position in excluded:
            summary["self_excluded_rows"] += 1
            continue
        row = df_extra_cleaned.iloc[position]
        try:
            adduct, mode = _condition(row)
        except ValueError as exc:
            issue(position, row.name, "adduct/ionization_mode", "invalid_condition", exc)
            summary["invalid_candidate_rows"] += 1
            continue
        if mode != query_mode or (match_adduct and adduct != query_adduct):
            summary["condition_excluded_rows"] += 1
            continue
        try:
            reference = _prepare_spectrum(row, **peak_options)
        except (TypeError, ValueError, OverflowError) as exc:
            issue(position, row.name, "peaks/precursor_mz", "invalid_spectrum", exc)
            summary["invalid_candidate_rows"] += 1
            continue
        scores = _compare_spectra(query, reference, fragment_tolerance_da)
        score, query_indices, reference_indices = scores[score_method]
        reference_energy = energy(row, position, row.name)
        energy_distance = np.nan
        if query_energy is not None and reference_energy is not None:
            energy_distance = float(np.abs(np.asarray(query_energy)[:, None] - reference_energy).min())
        result = dict(
            row_position=position, row_index=row.name, similarity=score,
            entropy_similarity=scores["entropy"][0], cosine_similarity=scores["cosine"][0],
            matched_peaks=len(query_indices),
            query_matched_intensity_fraction=float(query["p"][query_indices].sum()),
            reference_matched_intensity_fraction=float(reference["p"][reference_indices].sum()),
            query_peak_count=len(query["mz"]), reference_peak_count=len(reference["mz"]),
            passes_min_matches=len(query_indices) >= min_matched_peaks,
            reference_exact_mass=float(masses[position]),
            mass_error_ppm=float((masses[position] - query_mass) / query_mass * 1e6),
            adduct=adduct, ionization_mode=mode, collision_energy_ev=reference_energy,
            collision_energy_distance_ev=energy_distance,
        )
        for field in ("canonicalize_inchikey14", "canonicalize_smiles", "ingest_lib"):
            result[field] = row.get(field)
        results.append(result)

    df_matches = pd.DataFrame(results, columns=_RESULT_COLUMNS)
    if len(df_matches):
        df_matches = df_matches.sort_values(["similarity", "row_position"], ascending=[False, True]).reset_index(drop=True)
    df_matches["rank"] = np.arange(1, len(df_matches) + 1, dtype=np.int64)
    for field in ("row_position", "matched_peaks", "query_peak_count", "reference_peak_count"):
        df_matches[field] = df_matches[field].astype(np.int64)
    df_matches["passes_min_matches"] = df_matches["passes_min_matches"].astype(bool)
    for field in ("similarity", "entropy_similarity", "cosine_similarity", "reference_exact_mass",
                  "mass_error_ppm", "query_matched_intensity_fraction",
                  "reference_matched_intensity_fraction", "collision_energy_distance_ev"):
        df_matches[field] = df_matches[field].astype(float)
    summary["scored_rows"] = len(df_matches)
    summary["low_evidence_rows"] = int((~df_matches["passes_min_matches"]).sum())
    summary["issue_rows"] = len(issues)
    df_matches.attrs["search_summary"] = summary
    df_issues = pd.DataFrame(issues, columns=_ISSUE_COLUMNS)
    if verbose:
        print(f"Library: {len(df_extra_cleaned):,} | mass matches: {len(positions):,} | "
              f"scored: {len(df_matches):,} | low evidence: {summary['low_evidence_rows']:,} | issues: {len(issues):,}")
    return df_matches, df_issues
